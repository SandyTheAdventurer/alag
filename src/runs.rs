//! Finds runs on disk. The viewer's list, the export, `alag status` and
//! `alag archive` all go through here, so they agree on what a run is.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::json::{self, Json};
use crate::status::{self, State};

/// For runs logged before status files: metrics this fresh may still be logging.
pub const LIVE_SECONDS: u64 = 15;

pub struct Run {
    pub group: String,
    pub name: String,
    pub dir: PathBuf,
    /// Size of metrics.csv in bytes, and seconds since it last changed.
    pub size: u64,
    pub age: u64,
    /// meta.json as written, for the page to parse, and parsed here.
    pub meta_text: String,
    pub meta: Json,
    pub state: State,
}

impl Run {
    pub fn id(&self) -> String {
        format!("{}/{}", self.group, self.name)
    }
    pub fn archived(&self) -> bool {
        self.meta.get("archived").truthy()
    }
    /// When the run last did anything, as Unix time.
    pub fn last_active(&self, now: f64) -> f64 {
        now - self.age as f64
    }
}

pub struct Group {
    pub name: String,
    pub dir: PathBuf,
    pub runs: Vec<Run>,
}

pub fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

pub fn age(path: &Path) -> Option<u64> {
    let modified = fs::metadata(path).ok()?.modified().ok()?;
    Some(SystemTime::now().duration_since(modified).map_or(0, |d| d.as_secs()))
}

/// Folders inside `path`, sorted, without hidden ones such as `.trash`.
pub fn sorted_dirs(path: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(path)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.is_dir() && !file_name(p).starts_with('.'))
        .collect();
    dirs.sort();
    dirs
}

pub fn is_run(dir: &Path) -> bool {
    dir.join("metrics.csv").is_file()
}

pub fn read_run(dir: &Path, now: f64) -> Option<Run> {
    let metrics = dir.join("metrics.csv");
    let size = fs::metadata(&metrics).ok()?.len();
    let age = age(&metrics)?;
    let mut state = status::read(dir, now);
    if state.name == "unknown" && age < LIVE_SECONDS {
        state.name = "running"; // logged before status files, but clearly still going
        state.alive = true;
    }
    let meta_text = fs::read_to_string(dir.join("meta.json")).unwrap_or_default();
    let meta = json::parse(&meta_text).unwrap_or(Json::Null);
    let group = dir.parent().map(file_name).unwrap_or_default();
    Some(Run { group, name: file_name(dir), dir: dir.to_path_buf(), size, age, meta_text, meta, state })
}

/// Every group with at least one run, in name order.
pub fn scan(root: &Path, now: f64) -> Vec<Group> {
    sorted_dirs(root)
        .into_iter()
        .filter_map(|dir| {
            let runs: Vec<Run> = sorted_dirs(&dir).iter().filter_map(|d| read_run(d, now)).collect();
            (!runs.is_empty()).then(|| Group { name: file_name(&dir), dir, runs })
        })
        .collect()
}

/// The runs under a path, which may be a run, a group or a whole logs folder.
pub fn find(path: &Path, now: f64) -> Vec<Run> {
    if is_run(path) {
        return read_run(path, now).into_iter().collect();
    }
    let children = sorted_dirs(path);
    if children.iter().any(|d| is_run(d)) {
        return children.iter().filter_map(|d| read_run(d, now)).collect();
    }
    scan(path, now).into_iter().flat_map(|g| g.runs).collect()
}

/// Expands `*` and `?` in a path, since Windows shells leave them to the program.
/// A path without them is returned as it is, even if it doesn't exist.
pub fn expand(pattern: &str) -> Vec<PathBuf> {
    if !pattern.contains(['*', '?']) {
        return vec![PathBuf::from(pattern)];
    }
    let path = Path::new(pattern);
    let mut found = vec![PathBuf::new()];
    for part in path.components() {
        let part = part.as_os_str().to_string_lossy();
        if !part.contains(['*', '?']) {
            for base in &mut found {
                base.push(part.as_ref());
            }
            continue;
        }
        let mut next = Vec::new();
        for base in &found {
            let dir = if base.as_os_str().is_empty() { Path::new(".") } else { base.as_path() };
            let mut names: Vec<String> = fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| file_name(&e.path()))
                .filter(|name| !name.starts_with('.') && matches(&part, name))
                .collect();
            names.sort();
            next.extend(names.into_iter().map(|name| base.join(name)));
        }
        found = next;
    }
    found
}

/// Glob match for one path segment: `*` is any run of characters, `?` one.
fn matches(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    let (mut pi, mut ni, mut star, mut mark) = (0, 0, None, 0);
    while ni < n.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ni;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ni = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_globs() {
        assert!(matches("lr-*", "lr-0.1"));
        assert!(matches("*", "x"));
        assert!(matches("a?c", "abc"));
        assert!(matches("*-seed*", "run-seed3"));
        assert!(!matches("lr-*", "bs-1"));
        assert!(!matches("a?c", "ac"));
    }

    #[test]
    fn finds_runs_from_any_level() {
        let root = std::env::temp_dir().join(format!("alag-runs-{}", std::process::id()));
        for name in ["g/a", "g/b", "h/c", ".trash/g/old"] {
            fs::create_dir_all(root.join(name)).unwrap();
            fs::write(root.join(name).join("metrics.csv"), "step,time,metric,value\n").unwrap();
        }
        fs::write(root.join("g/b/meta.json"), r#"{"archived": 1}"#).unwrap();
        let now = crate::now();
        assert_eq!(find(&root, now).len(), 3);
        assert_eq!(find(&root.join("g"), now).len(), 2);
        let one = find(&root.join("g/b"), now);
        assert_eq!((one.len(), one[0].id(), one[0].archived()), (1, "g/b".to_string(), true));
        let pattern = root.join("*").join("?").to_string_lossy().into_owned();
        assert_eq!(expand(&pattern).len(), 3);
        fs::remove_dir_all(&root).unwrap();
    }
}
