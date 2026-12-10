//! Pushes "something changed" to open pages, so charts update as soon as the
//! logger writes instead of on the page's next poll. One watcher thread looks
//! at file sizes and times under the log folder twice a second, and only
//! while a page is listening.

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::{self, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, UNIX_EPOCH};

const SCAN_EVERY: Duration = Duration::from_millis(500);
const PING_EVERY: Duration = Duration::from_secs(15);

#[derive(Default)]
struct Shared {
    generation: u64,
    listeners: usize,
}

#[derive(Default)]
pub struct Live {
    shared: Mutex<Shared>,
    changed: Condvar,
}

impl Live {
    pub fn start(self: &Arc<Self>, root: PathBuf) {
        let live = Arc::clone(self);
        thread::spawn(move || {
            let mut last = None;
            loop {
                thread::sleep(SCAN_EVERY);
                if live.shared.lock().map_or(0, |s| s.listeners) == 0 {
                    last = None; // a page that connects later starts from a fresh look
                    continue;
                }
                let now = fingerprint(&root);
                if last.is_some_and(|before| before != now) {
                    live.bump();
                }
                last = Some(now);
            }
        });
    }

    fn bump(&self) {
        if let Ok(mut shared) = self.shared.lock() {
            shared.generation += 1;
        }
        self.changed.notify_all();
    }

    /// Answers `/api/live` with a server-sent event stream until the page goes away.
    pub fn serve(&self, stream: &mut TcpStream) -> io::Result<()> {
        let _listening = Listening::new(self);
        // Noted before the page hears anything, so a change made the moment it
        // connects is still sent.
        let mut seen = self.shared.lock().map_or(0, |s| s.generation);
        stream.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n\
              Connection: keep-alive\r\n\r\nretry: 3000\n\ndata: hello\n\n",
        )?;
        loop {
            let guard = self.shared.lock().map_err(|_| io::Error::other("lock"))?;
            let (guard, _) = self
                .changed
                .wait_timeout_while(guard, PING_EVERY, |s| s.generation == seen)
                .map_err(|_| io::Error::other("lock"))?;
            let now = guard.generation;
            drop(guard);
            if now != seen {
                seen = now;
                stream.write_all(b"data: change\n\n")?;
            } else {
                stream.write_all(b": ping\n\n")?; // fails once the page is gone
            }
        }
    }
}

struct Listening<'a>(&'a Live);

impl<'a> Listening<'a> {
    fn new(live: &'a Live) -> Self {
        if let Ok(mut shared) = live.shared.lock() {
            shared.listeners += 1;
        }
        Listening(live)
    }
}

impl Drop for Listening<'_> {
    fn drop(&mut self) {
        if let Ok(mut shared) = self.0.shared.lock() {
            shared.listeners -= 1;
        }
    }
}

/// Names of the folders, and the names, sizes and modified times of every file
/// in each group and run folder. Folder times are left out: Windows updates
/// them on its own a moment after a write, which would look like a change.
pub fn fingerprint(root: &Path) -> u64 {
    let mut hasher = DefaultHasher::new();
    let add = |path: &Path, depth: usize, hasher: &mut DefaultHasher| {
        let Ok(entries) = fs::read_dir(path) else { return Vec::new() };
        let mut dirs = Vec::new();
        let mut names: Vec<_> = entries.flatten().collect();
        names.sort_by_key(|e| e.file_name());
        for entry in names {
            let Ok(meta) = entry.metadata() else { continue };
            entry.file_name().hash(hasher);
            if meta.is_dir() {
                if depth < 2 && !entry.file_name().to_string_lossy().starts_with('.') {
                    dirs.push(entry.path());
                }
            } else {
                meta.len().hash(hasher);
                let modified = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
                modified.hash(hasher);
            }
        }
        dirs
    };
    for group in add(root, 0, &mut hasher) {
        for run in add(&group, 1, &mut hasher) {
            add(&run, 2, &mut hasher);
        }
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    #[test]
    fn fingerprint_changes_when_a_run_grows() {
        let root = env::temp_dir().join(format!("alag-live-{}", std::process::id()));
        let run = root.join("g/e");
        fs::create_dir_all(&run).unwrap();
        fs::write(run.join("metrics.csv"), "step,time,metric,value\n").unwrap();
        let before = fingerprint(&root);
        assert_eq!(before, fingerprint(&root));
        fs::write(run.join("metrics.csv"), "step,time,metric,value\n1,2,loss,3\n").unwrap();
        assert_ne!(before, fingerprint(&root));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn pages_hear_about_changes() {
        let live = Arc::new(Live::default());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let serving = Arc::clone(&live);
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = serving.serve(&mut stream);
        });
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        // Fail instead of hanging if the change never arrives.
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut reader = BufReader::new(stream);
        let mut text = String::new();
        while !text.contains("data: hello") {
            reader.read_line(&mut text).unwrap();
        }
        while live.shared.lock().unwrap().listeners == 0 {
            thread::sleep(Duration::from_millis(5));
        }
        live.bump();
        let mut line = String::new();
        while !line.contains("data: change") {
            line.clear();
            reader.read_line(&mut line).unwrap();
        }
    }
}
