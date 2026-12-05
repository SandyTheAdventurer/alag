//! The `alag` command: serves the viewer page and the experiment files, waits
//! on runs (`alag watch`) and checks them (`alag check`).
//!
//! The server stays simple by not parsing metrics. The page asks for
//! `metrics.csv` from a byte offset, so each update sends only the new rows.

mod status;
mod watch;

use std::collections::hash_map::RandomState;
use std::fs::{self, File};
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use std::{env, process, thread};

const PAGE: &str = include_str!("index.html");
const DEFAULT_PORT: u16 = 6100;
const PORT_ATTEMPTS: u16 = 20;
const MAX_CHUNK: u64 = 16 * 1024 * 1024;
const MAX_BODY: usize = 1024 * 1024;
const MAX_HEADERS: u64 = 16 * 1024;
/// For runs logged before status files: metrics this fresh may still be logging.
const LIVE_SECONDS: u64 = 15;
const TRASH: &str = ".trash";
/// Run files the page can read as text, besides metrics.csv.
const JSON_FILES: [&str; 3] = ["config.json", "run.json", "meta.json"];
const LINE_FILES: [&str; 3] = ["metrics.csv", "samples.jsonl", "events.jsonl"];

const HELP: &str = "Serve ALAG experiments, wait for runs to end, and check them.

Usage: alag [LOGDIR] [--port PORT] [--host ADDRESS]
       alag [LOGDIR] --export FILE
       alag watch RUN [--every MINUTES]
       alag check RUN --expect KINDS

  LOGDIR           Folder of logged experiments (default: logs)
  --port PORT      Port to use (default: 6100, or the next free one)
  --host ADDRESS   Serve on another address, such as 0.0.0.0 for your home
                   network. Read-only, and only for the link alag prints.
  --export FILE    Write everything in LOGDIR to one read-only HTML file
  --version        Print the version
  --help           Print this help

alag watch waits until the run in folder RUN (such as logs/my-group/my-run)
ends, printing progress every few minutes (default 5, 0 for never). It exits
with 0 finished, 1 failed, 2 stalled, 3 NaN, 4 killed, 5 can't write logs,
6 no status (logged with ALAG before 0.2.0).

alag check tests that RUN logged each of KINDS, separated by commas:
metrics, images, samples, events, checkpoints, record, finished,
metric:NAME and sample:KIND. It exits with 1 if any is missing.";

struct Reply {
    content_type: &'static str,
    body: Vec<u8>,
}

/// What the server needs for every request.
struct Server {
    root: PathBuf,
    /// Set when serving beyond localhost: requests must carry it, and nothing
    /// can be changed.
    token: Option<String>,
}

enum Command {
    Serve { root: PathBuf, port: Option<u16>, host: Option<IpAddr> },
    Export { root: PathBuf, output: PathBuf },
    Watch { run: PathBuf, every: f64 },
    Check { run: PathBuf, expect: Vec<String> },
}

fn main() {
    match parse_args(env::args().skip(1).collect()) {
        Command::Export { root, output } => export(&root, &output),
        Command::Watch { run, every } => process::exit(watch::watch(&run, every)),
        Command::Check { run, expect } => process::exit(watch::check(&run, &expect)),
        Command::Serve { root, port, host } => serve(root, port, host),
    }
}

fn serve(root: PathBuf, port: Option<u16>, host: Option<IpAddr>) {
    let address = host.unwrap_or(IpAddr::from([127, 0, 0, 1]));
    let (listener, port) = bind(address, port);
    if !root.is_dir() {
        eprintln!("note: {} doesn't exist yet", root.display());
    }
    let token = host.map(|_| new_token());
    match &token {
        None => println!("ALAG is serving {} at http://localhost:{port}", root.display()),
        Some(token) => {
            let shown = if address.is_unspecified() { lan_address().unwrap_or(address) } else { address };
            let shown = match shown {
                IpAddr::V6(v6) => format!("[{v6}]"),
                v4 => v4.to_string(),
            };
            println!("ALAG is serving {} read-only. Open this link on another computer:", root.display());
            println!("  http://{shown}:{port}/?token={token}");
            println!("Anyone with the link can see your experiments. It's plain HTTP, so use it on a network you trust.");
        }
    }

    let server = Arc::new(Server { root, token });
    for stream in listener.incoming().flatten() {
        let server = Arc::clone(&server);
        thread::spawn(move || {
            let _ = handle(stream, &server);
        });
    }
}

fn parse_args(args: Vec<String>) -> Command {
    let mut args = args.into_iter().peekable();
    let sub = match args.peek().map(String::as_str) {
        Some("watch") | Some("check") => args.next(),
        _ => None,
    };
    let mut path = None;
    let mut port = None;
    let mut output = None;
    let mut host = None;
    let mut every = 5.0;
    let mut expect = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("alag {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            "--port" => match args.next().and_then(|p| p.parse().ok()) {
                Some(p) => port = Some(p),
                None => fail("--port needs a number"),
            },
            "--host" => match args.next().and_then(|h| h.trim_matches(['[', ']']).parse().ok()) {
                Some(h) => host = Some(h),
                None => fail("--host needs an IP address, such as 0.0.0.0"),
            },
            "--export" => match args.next() {
                Some(path) => output = Some(PathBuf::from(path)),
                None => fail("--export needs a file name"),
            },
            "--every" => match args.next().and_then(|m| m.parse::<f64>().ok()).filter(|m| *m >= 0.0) {
                Some(minutes) => every = if minutes == 0.0 { f64::INFINITY } else { minutes * 60.0 },
                None => fail("--every needs a number of minutes"),
            },
            "--expect" => match args.next() {
                Some(list) => expect = Some(list.split(',').map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect()),
                None => fail("--expect needs a list, such as metrics,samples"),
            },
            flag if flag.starts_with('-') => fail(&format!("unknown option {flag}")),
            p if path.is_none() => path = Some(PathBuf::from(p)),
            _ => fail("only one folder is allowed"),
        }
    }
    match sub.as_deref() {
        Some("watch") => Command::Watch { run: path.unwrap_or_else(|| fail("alag watch needs a run folder")), every },
        Some("check") => Command::Check {
            run: path.unwrap_or_else(|| fail("alag check needs a run folder")),
            expect: expect.unwrap_or_else(|| fail("alag check needs --expect")),
        },
        _ => {
            let root = path.unwrap_or_else(|| PathBuf::from("logs"));
            match output {
                Some(output) if port.is_some() || host.is_some() => {
                    let _ = output;
                    fail("--export can't be used with --port or --host")
                }
                Some(output) => Command::Export { root, output },
                None => Command::Serve { root, port, host },
            }
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("error: {message}\n\n{HELP}");
    process::exit(64);
}

/// Binds to the loopback address unless told otherwise, so experiments aren't
/// exposed to the network by default.
fn bind(address: IpAddr, port: Option<u16>) -> (TcpListener, u16) {
    let (first, attempts) = match port {
        Some(p) => (p, 1),
        None => (DEFAULT_PORT, PORT_ATTEMPTS),
    };
    for p in first..first.saturating_add(attempts) {
        if let Ok(listener) = TcpListener::bind((address, p)) {
            return (listener, p);
        }
    }
    eprintln!("error: couldn't find a free port starting at {first}");
    process::exit(1);
}

/// 128 random bits, from the operating system's randomness behind HashMap's seeds.
fn new_token() -> String {
    (0..2)
        .map(|i| {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(now().to_bits() ^ i);
            format!("{:016x}", hasher.finish())
        })
        .collect()
}

/// This machine's address on its network. Connecting a UDP socket sends nothing;
/// it only picks the network interface that traffic would leave from.
fn lan_address() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    Some(socket.local_addr().ok()?.ip())
}

pub(crate) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn handle(mut stream: TcpStream, server: &Server) -> std::io::Result<()> {
    let root = server.root.as_path();
    let mut reader = BufReader::new(stream.try_clone()?.take(MAX_HEADERS + MAX_BODY as u64));
    let mut request = String::new();
    reader.read_line(&mut request)?;
    let (mut length, mut host, mut marked, mut cookie) = (0, String::new(), false, String::new());
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 && line.trim() != "" {
        if let Some((name, value)) = line.split_once(':') {
            match name.to_ascii_lowercase().as_str() {
                "content-length" => length = value.trim().parse().unwrap_or(usize::MAX),
                "host" => host = value.trim().to_string(),
                "x-alag-write" => marked = true,
                "cookie" => cookie = value.trim().to_string(),
                _ => {}
            }
        }
        line.clear();
    }

    let mut parts = request.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));
    let mut set_cookie = None;
    let result = match &server.token {
        Some(token) => {
            let query = target.split_once('?').map_or("", |(_, q)| q);
            let from_link = parse_query(query).iter().any(|(k, v)| k == "token" && same(v, token));
            let from_cookie = cookie.split(';').any(|c| c.trim().strip_prefix("alag_token=").is_some_and(|v| same(v, token)));
            if !from_link && !from_cookie {
                Err(403)
            } else if method != "GET" {
                Err(403) // read-only beyond localhost
            } else {
                if from_link {
                    set_cookie = Some(format!("alag_token={token}; HttpOnly; SameSite=Strict; Path=/"));
                }
                route(target, root, true)
            }
        }
        None => match method {
            "GET" => route(target, root, false),
            // Any website can send requests to a localhost port. Browsers won't send
            // this header cross-site without a preflight, which this server refuses,
            // and the Host check stops a site that rebinds its own name to 127.0.0.1.
            "POST" if !marked || !is_local_host(&host) => Err(403),
            "POST" if length > MAX_BODY => Err(400),
            "POST" => {
                let mut body = vec![0; length];
                reader.read_exact(&mut body)?;
                if target.starts_with("/api/trash?") {
                    trash(target, root)
                } else {
                    save(target, root, &body)
                }
            }
            _ => Err(405),
        },
    };

    let (status, reply) = match result {
        Ok(reply) => ("200 OK", reply),
        Err(code) => {
            let status = match code {
                400 => "400 Bad Request",
                403 => "403 Forbidden",
                409 => "409 Conflict",
                405 => "405 Method Not Allowed",
                _ => "404 Not Found",
            };
            let body = if code == 403 && server.token.is_some() {
                b"403 Forbidden: open the link that alag printed, with its token.".to_vec()
            } else {
                status.as_bytes().to_vec()
            };
            (status, Reply { content_type: "text/plain", body })
        }
    };
    let cookie = set_cookie.map_or(String::new(), |c| format!("Set-Cookie: {c}\r\n"));
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {}\r\nContent-Length: {}\r\n{cookie}\
         Cache-Control: no-store\r\nConnection: close\r\n\r\n",
        reply.content_type,
        reply.body.len()
    )?;
    stream.write_all(&reply.body)
}

/// Compares without stopping at the first difference, so timing doesn't leak the token.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn is_local_host(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => host,
    };
    matches!(name, "localhost" | "127.0.0.1" | "[::1]")
}

fn parse_query(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(k, v)| (percent_decode(k), percent_decode(v)))
        .collect()
}

fn find<'a>(params: &'a [(String, String)], key: &str) -> Result<&'a str, u16> {
    params
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .ok_or(400)
}

/// Stores notes, tags, flags and chart layout. These files are the only ones the
/// page can change, and only in folders that already exist.
fn save(target: &str, root: &Path, body: &[u8]) -> Result<Reply, u16> {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let params = parse_query(query);
    let group = find(&params, "g")?;
    let file = match path {
        "/api/meta" => resolve(root, group, find(&params, "e")?)?.join("meta.json"),
        "/api/flags" if is_plain_name(group) => root.join(group).join("flags.json"),
        "/api/layout" if is_plain_name(group) => root.join(group).join("layout.json"),
        _ => return Err(404),
    };
    if !file.parent().is_some_and(Path::is_dir) {
        return Err(404);
    }
    write_atomic(&file, body).map_err(|_| 404u16)?;
    Ok(json("{}".to_string()))
}

/// Moves an experiment to `<root>/.trash/<group>/`. Nothing is deleted, so a
/// wrong click can be undone by moving the folder back.
fn trash(target: &str, root: &Path) -> Result<Reply, u16> {
    let params = parse_query(target.split_once('?').map_or("", |(_, q)| q));
    let (group, name) = (find(&params, "g")?, find(&params, "e")?);
    let dir = resolve(root, group, name)?;
    let Some(seconds) = age(&dir.join("metrics.csv")) else { return Err(404) };
    if still_logging(&dir, seconds) {
        return Err(409);
    }
    let bin = root.join(TRASH).join(group);
    fs::create_dir_all(&bin).map_err(|_| 404u16)?;
    let mut place = bin.join(name);
    for n in 2.. {
        if !place.exists() {
            break;
        }
        place = bin.join(format!("{name}-{n}"));
    }
    fs::rename(&dir, &place).map_err(|_| 409u16)?;
    Ok(json("{}".to_string()))
}

/// Whether a process may still be writing to this run. With a status file
/// that's its heartbeat, so a quiet run that's still going counts.
fn still_logging(dir: &Path, metrics_age: u64) -> bool {
    let state = status::read(dir, now());
    if state.name == "unknown" {
        metrics_age < LIVE_SECONDS
    } else {
        state.alive
    }
}

fn age(path: &Path) -> Option<u64> {
    let modified = fs::metadata(path).ok()?.modified().ok()?;
    Some(SystemTime::now().duration_since(modified).map_or(0, |d| d.as_secs()))
}

fn write_atomic(path: &Path, body: &[u8]) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!("{}.tmp", NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::write(&tmp, body)?;
    fs::rename(&tmp, path)
}

fn route(target: &str, root: &Path, read_only: bool) -> Result<Reply, u16> {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let params = parse_query(query);
    let param = |key: &str| find(&params, key);
    let experiment = || resolve(root, param("g")?, param("e")?);

    match path {
        "/" => {
            let page = if read_only {
                PAGE.replacen("<script>", "<script>window.ALAG_READONLY = true;</script>\n<script>", 1)
            } else {
                PAGE.to_string()
            };
            Ok(Reply { content_type: "text/html; charset=utf-8", body: page.into_bytes() })
        }
        "/api/tree" => Ok(json(tree(root, &root.display().to_string()))),
        "/api/metrics" => {
            let offset = param("offset")?.parse().map_err(|_| 400u16)?;
            lines(&experiment()?, "metrics.csv", offset)
        }
        "/api/lines" => {
            let name = LINE_FILES.iter().find(|f| f.split('.').next() == Some(param("f").unwrap_or(""))).ok_or(404u16)?;
            let offset = param("offset")?.parse().map_err(|_| 400u16)?;
            lines(&experiment()?, name, offset)
        }
        "/api/config" | "/api/json" => {
            let wanted = if path == "/api/config" { "config" } else { param("f")? };
            let name = JSON_FILES.iter().find(|f| f.split('.').next() == Some(wanted)).ok_or(404u16)?;
            let body = fs::read(experiment()?.join(name)).map_err(|_| 404u16)?;
            Ok(Reply { content_type: "application/json", body })
        }
        "/api/images" => Ok(json(images(&experiment()?))),
        "/file" => file(root, &experiment()?, param("p")?),
        _ => Err(404),
    }
}

fn json(body: String) -> Reply {
    Reply { content_type: "application/json", body: body.into_bytes() }
}

/// Returns the folder for a group and experiment name, refusing anything that
/// would step outside the log directory.
fn resolve(root: &Path, group: &str, experiment: &str) -> Result<PathBuf, u16> {
    if !is_plain_name(group) || !is_plain_name(experiment) {
        return Err(400);
    }
    Ok(root.join(group).join(experiment))
}

fn is_plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\'])
}

fn tree(root: &Path, label: &str) -> String {
    let groups: Vec<String> = sorted_dirs(root)
        .into_iter()
        .filter_map(|group| {
            let experiments: Vec<String> = sorted_dirs(&group)
                .iter()
                .filter_map(|dir| experiment_json(dir))
                .collect();
            if experiments.is_empty() {
                return None;
            }
            Some(format!(
                r#"{{"name":{},"flags":{},"layout":{},"experiments":[{}]}}"#,
                quote(&file_name(&group)),
                quote(&read_text(&group.join("flags.json"))),
                quote(&read_text(&group.join("layout.json"))),
                experiments.join(",")
            ))
        })
        .collect();
    format!(
        r#"{{"root":{},"now":{},"groups":[{}]}}"#,
        quote(label),
        now(),
        groups.join(",")
    )
}

fn experiment_json(dir: &Path) -> Option<String> {
    let meta = fs::metadata(dir.join("metrics.csv")).ok()?;
    let age = age(&dir.join("metrics.csv"))?;
    let mut state = status::read(dir, now());
    if state.name == "unknown" && age < LIVE_SECONDS {
        state.name = "running"; // logged before status files, but clearly still going
        state.alive = true;
    }
    Some(format!(
        r#"{{"name":{},"size":{},"age":{age},"meta":{},"state":{}}}"#,
        quote(&file_name(dir)),
        meta.len(),
        quote(&read_text(&dir.join("meta.json"))),
        status::to_json(&state)
    ))
}

/// Notes, flags and layout go to the page as strings for it to parse, so a hand-edited
/// file with a typo can't break the whole experiment list.
fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_default()
}

fn sorted_dirs(path: &Path) -> Vec<PathBuf> {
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

fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// Reads whole lines of a run file from `offset`. The logger may be partway
/// through a line, so anything after the last newline waits for the next request.
fn lines(dir: &Path, name: &str, offset: u64) -> Result<Reply, u16> {
    let mut file = match File::open(dir.join(name)) {
        Ok(file) => file,
        Err(_) if name != "metrics.csv" => return Ok(Reply { content_type: "text/plain", body: vec![] }),
        Err(_) => return Err(404),
    };
    file.seek(SeekFrom::Start(offset)).map_err(|_| 400u16)?;
    let mut body = Vec::new();
    file.take(MAX_CHUNK).read_to_end(&mut body).map_err(|_| 404u16)?;
    let complete = body.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    body.truncate(complete);
    Ok(Reply { content_type: "text/plain; charset=utf-8", body })
}

/// The complete lines of a run file, for an export.
fn complete_lines(path: &Path) -> String {
    let mut rows = fs::read(path).unwrap_or_default();
    let complete = rows.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    rows.truncate(complete);
    String::from_utf8_lossy(&rows).into_owned()
}

struct Image {
    name: String,
    step: u64,
    path: String,
}

pub(crate) fn image_list(dir: &Path) -> Vec<Image> {
    let base = dir.join("images");
    let mut found = Vec::new();
    collect_images(&base, &base, &mut found);
    found.sort_by(|a, b| (&a.name, a.step).cmp(&(&b.name, b.step)));
    found
}

fn images(dir: &Path) -> String {
    let items: Vec<String> = image_list(dir)
        .iter()
        .map(|i| {
            format!(r#"{{"name":{},"step":{},"path":{}}}"#, quote(&i.name), i.step, quote(&i.path))
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn collect_images(base: &Path, dir: &Path, found: &mut Vec<Image>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_images(base, &path, found);
            continue;
        }
        let Some(step) = path.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        if content_type(&path).is_none() {
            continue;
        }
        let name = path.parent().and_then(|p| p.strip_prefix(base).ok());
        let relative = path.strip_prefix(base).ok();
        if let (Some(name), Some(relative)) = (name, relative) {
            found.push(Image {
                name: slashes(name),
                step,
                path: format!("images/{}", slashes(relative)),
            });
        }
    }
}

fn slashes(path: &Path) -> String {
    let parts: Vec<_> = path.iter().map(|p| p.to_string_lossy()).collect();
    parts.join("/")
}

fn file(root: &Path, dir: &Path, relative: &str) -> Result<Reply, u16> {
    if !relative.split('/').all(is_plain_name) {
        return Err(400);
    }
    let path = dir.join(relative);
    let is_diff = !relative.contains('/') && relative.starts_with("git-") && relative.ends_with(".diff");
    let content_type = if is_diff { Some("text/plain; charset=utf-8") } else { content_type(&path) }.ok_or(404u16)?;
    // Canonical paths also catch a symlink that points out of the log directory.
    let real = path.canonicalize().map_err(|_| 404u16)?;
    let real_root = root.canonicalize().map_err(|_| 404u16)?;
    if !real.starts_with(real_root) {
        return Err(404);
    }
    let body = fs::read(real).map_err(|_| 404u16)?;
    Ok(Reply { content_type, body })
}

fn content_type(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "bmp" => Some("image/bmp"),
        _ => None,
    }
}

/// Writes the page with every experiment inside it, so the file needs no server.
fn export(root: &Path, output: &Path) {
    let Some(html) = export_html(root) else {
        eprintln!("error: no experiments in {}", root.display());
        process::exit(1);
    };
    if let Err(error) = write_atomic(output, html.as_bytes()) {
        eprintln!("error: couldn't write {}: {error}", output.display());
        process::exit(1);
    }
    let size = html.len() as f64 / 1e6;
    println!("Exported {} to {} ({size:.1} MB)", root.display(), output.display());
}

fn export_html(root: &Path) -> Option<String> {
    let mut experiments = Vec::new();
    for group in sorted_dirs(root) {
        for dir in sorted_dirs(&group) {
            if let Some(entry) = exported_experiment(root, &group, &dir) {
                experiments.push(entry);
            }
        }
    }
    if experiments.is_empty() {
        return None;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // The name only, so a shared file doesn't show where it came from on this machine.
    let label = root.canonicalize().map_or_else(|_| "logs".to_string(), |p| file_name(&p));
    let data = format!(
        r#"{{"exported":{now},"tree":{},"experiments":{{{}}}}}"#,
        tree(root, &label),
        experiments.join(",")
    );
    // Every < is inside a string here. Escaping them stops a metric or note
    // containing </script> from ending the script early.
    let data = data.replace('<', "\\u003c");
    let script = format!("<script>window.ALAG_EXPORT = {data};</script>\n<script>");
    Some(PAGE.replacen("<script>", &script, 1))
}

fn exported_experiment(root: &Path, group: &Path, dir: &Path) -> Option<String> {
    if !dir.join("metrics.csv").is_file() {
        return None;
    }
    let diffs: Vec<String> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| file_name(&e.path()))
        .filter(|n| n.starts_with("git-") && n.ends_with(".diff"))
        .map(|n| format!("{}:{}", quote(&n), quote(&read_text(&dir.join(&n)))))
        .collect();

    let images: Vec<String> = image_list(dir)
        .iter()
        .filter_map(|i| {
            let image = file(root, dir, &i.path).ok()?;
            Some(format!(
                r#"{{"name":{},"step":{},"path":{},"data":"data:{};base64,{}"}}"#,
                quote(&i.name),
                i.step,
                quote(&i.path),
                image.content_type,
                base64(&image.body)
            ))
        })
        .collect();
    Some(format!(
        r#"{}:{{"metrics":{},"samples":{},"events":{},"config":{},"run":{},"meta":{},"diffs":{{{}}},"images":[{}]}}"#,
        quote(&format!("{}/{}", file_name(group), file_name(dir))),
        quote(&complete_lines(&dir.join("metrics.csv"))),
        quote(&complete_lines(&dir.join("samples.jsonl"))),
        quote(&complete_lines(&dir.join("events.jsonl"))),
        quote(&read_text(&dir.join("config.json"))),
        quote(&read_text(&dir.join("run.json"))),
        quote(&read_text(&dir.join("meta.json"))),
        diffs.join(","),
        images.join(",")
    ))
}

fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let bits = byte(0) << 16 | byte(1) << 8 | byte(2);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(LETTERS[(bits >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

pub(crate) fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| bytes.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (hex, bytes[i]) {
            (Some(byte), _) => {
                out.push(byte);
                i += 3;
            }
            (None, b'+') => {
                out.push(b' ');
                i += 1;
            }
            (None, byte) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_paths_outside_the_log_directory() {
        let root = Path::new("logs");
        assert!(resolve(root, "..", "x").is_err());
        assert!(resolve(root, "a/b", "x").is_err());
        assert!(resolve(root, "a", "..").is_err());
        assert!(resolve(root, "a", "b").is_ok());
    }

    #[test]
    fn only_local_hosts_can_write() {
        assert!(is_local_host("localhost:6100"));
        assert!(is_local_host("127.0.0.1:6100"));
        assert!(is_local_host("[::1]:6100"));
        assert!(!is_local_host("evil.example:6100"));
        assert!(!is_local_host("localhost.evil.example"));
        assert!(!is_local_host(""));
    }

    #[test]
    fn decodes_query_values() {
        assert_eq!(percent_decode("a%2Fb+c"), "a/b c");
        assert_eq!(percent_decode("100%"), "100%");
    }

    #[test]
    fn escapes_json() {
        assert_eq!(quote("a\"b\\c\n\t"), r#""a\"b\\c\n\u0009""#);
    }

    #[test]
    fn encodes_base64() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(&[0xfb, 0xff]), "+/8=");
    }

    #[test]
    fn export_holds_everything_and_cannot_end_its_script_early() {
        let root = env::temp_dir().join(format!("alag-export-{}", process::id()));
        let dir = root.join("g").join("e");
        fs::create_dir_all(dir.join("images/plot")).unwrap();
        fs::write(
            dir.join("metrics.csv"),
            "step,time,metric,value\n1,2,</script>,3\n4,5,half-writ",
        )
        .unwrap();
        fs::write(dir.join("config.json"), r#"{"lr":0.1}"#).unwrap();
        fs::write(dir.join("images/plot/7.png"), b"foo").unwrap();

        let html = export_html(&root).unwrap();
        let data_end = html.find("</script>").unwrap();
        assert!(html[..data_end].contains("window.ALAG_EXPORT"));
        assert!(html[..data_end].contains(r"1,2,\u003c/script>,3\n"));
        assert!(html[..data_end].contains("data:image/png;base64,Zm9v"));
        assert!(!html[..data_end].contains("half-writ"));
        assert!(html[data_end..].contains("use strict"));

        fs::remove_dir_all(&root).unwrap();
        assert!(export_html(&root).is_none());
    }

    #[test]
    fn page_can_save_layout_but_not_other_files() {
        let root = env::temp_dir().join(format!("alag-save-{}", process::id()));
        fs::create_dir_all(root.join("g")).unwrap();
        assert!(save("/api/layout?g=g", &root, b"{}").is_ok());
        assert!(root.join("g/layout.json").is_file());
        assert!(save("/api/layout?g=..", &root, b"{}").is_err());
        assert!(save("/api/layout?g=missing", &root, b"{}").is_err());
        assert!(save("/api/other?g=g", &root, b"{}").is_err());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn trash_moves_finished_runs_and_hides_them() {
        let root = env::temp_dir().join(format!("alag-trash-{}", process::id()));
        for name in ["old", "live"] {
            fs::create_dir_all(root.join("g").join(name)).unwrap();
            fs::write(root.join("g").join(name).join("metrics.csv"), "step,time,metric,value\n").unwrap();
        }
        let old = SystemTime::now() - std::time::Duration::from_secs(60);
        File::options()
            .write(true)
            .open(root.join("g/old/metrics.csv"))
            .unwrap()
            .set_modified(old)
            .unwrap();

        assert_eq!(trash("/api/trash?g=g&e=live", &root).err(), Some(409));
        assert_eq!(trash("/api/trash?g=g&e=missing", &root).err(), Some(404));
        assert_eq!(trash("/api/trash?g=..&e=old", &root).err(), Some(400));
        assert!(trash("/api/trash?g=g&e=old", &root).is_ok());
        assert!(root.join(".trash/g/old/metrics.csv").is_file());
        assert!(!root.join("g/old").exists());

        let listing = tree(&root, "logs");
        assert!(listing.contains(r#""name":"live""#));
        assert!(!listing.contains(r#""name":"old""#) && !listing.contains(TRASH));
        fs::remove_dir_all(&root).unwrap();
    }

    fn server(token: Option<&str>) -> (Arc<Server>, u16) {
        let root = env::temp_dir().join(format!("alag-http-{}-{}", process::id(), token.is_some()));
        let dir = root.join("g/e");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("metrics.csv"), "step,time,metric,value\n1,2,loss,3\n").unwrap();
        fs::write(dir.join("events.jsonl"), "{\"kind\": \"event\"}\n{\"kind\": \"te").unwrap();
        fs::write(dir.join("run.json"), "{\"sessions\": []}").unwrap();
        fs::write(dir.join("git-1.diff"), "+lr = 2\n").unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = Arc::new(Server { root, token: token.map(str::to_string) });
        let shared = Arc::clone(&server);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let _ = handle(stream, &shared);
            }
        });
        (server, port)
    }

    fn request(port: u16, text: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.write_all(text.as_bytes()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        reply
    }

    #[test]
    fn serves_run_files_but_only_the_allowed_ones() {
        let (server, port) = server(None);
        let get = |path: &str| request(port, &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        assert!(get("/api/lines?g=g&e=e&f=events&offset=0").ends_with("{\"kind\": \"event\"}\n"));
        assert!(get("/api/lines?g=g&e=e&f=samples&offset=0").starts_with("HTTP/1.1 200"));
        assert!(get("/api/lines?g=g&e=e&f=status&offset=0").starts_with("HTTP/1.1 404"));
        assert!(get("/api/json?g=g&e=e&f=run").ends_with("{\"sessions\": []}"));
        assert!(get("/api/json?g=g&e=e&f=status").starts_with("HTTP/1.1 404"));
        assert!(get("/file?g=g&e=e&p=git-1.diff").ends_with("+lr = 2\n"));
        assert!(get("/file?g=g&e=e&p=run.json").starts_with("HTTP/1.1 404"));
        let tree = get("/api/tree");
        assert!(tree.contains(r#""state":{"name":"unknown""#) || tree.contains(r#""name":"running""#), "{tree}");
        assert!(!get("/").contains("window.ALAG_READONLY = true"));
        fs::remove_dir_all(&server.root).unwrap();
    }

    #[test]
    fn host_mode_needs_the_token_and_is_read_only() {
        let (server, port) = server(Some("abc123"));
        let get = |path: &str, extra: &str| request(port, &format!("GET {path} HTTP/1.1\r\nHost: x\r\n{extra}\r\n"));
        assert!(get("/", "").starts_with("HTTP/1.1 403"));
        assert!(get("/?token=wrong!", "").starts_with("HTTP/1.1 403"));
        let page = get("/?token=abc123", "");
        assert!(page.starts_with("HTTP/1.1 200") && page.contains("Set-Cookie: alag_token=abc123; HttpOnly"));
        assert!(page.contains("window.ALAG_READONLY = true"));
        assert!(get("/api/tree", "Cookie: other=1; alag_token=abc123\r\n").starts_with("HTTP/1.1 200"));
        let post = "POST /api/meta?g=g&e=e HTTP/1.1\r\nHost: localhost\r\nX-Alag-Write: 1\r\n\
                    Cookie: alag_token=abc123\r\nContent-Length: 2\r\n\r\n{}";
        assert!(request(port, post).starts_with("HTTP/1.1 403"));
        assert!(!server.root.join("g/e/meta.json").exists());
        fs::remove_dir_all(&server.root).unwrap();
    }

    #[test]
    fn parses_subcommands() {
        let args = |s: &str| s.split(' ').map(str::to_string).collect::<Vec<_>>();
        assert!(matches!(parse_args(args("watch logs/g/e --every 0")), Command::Watch { every, .. } if every.is_infinite()));
        assert!(matches!(parse_args(args("check logs/g/e --expect metrics,sample:trace")),
            Command::Check { expect, .. } if expect == ["metrics", "sample:trace"]));
        assert!(matches!(parse_args(args("logs --host 0.0.0.0")), Command::Serve { host: Some(_), .. }));
        assert!(matches!(parse_args(args("logs --export r.html")), Command::Export { .. }));
    }

    #[test]
    fn watch_and_check_report_how_a_run_ended() {
        let root = env::temp_dir().join(format!("alag-watch-{}", process::id()));
        let run = root.join("g/e");
        fs::create_dir_all(&run).unwrap();
        fs::write(run.join("metrics.csv"), "step,time,metric,value\n5,1,\"val,loss\",0.25\n5,1,acc,0.9\n").unwrap();
        let write = |status: &str| fs::write(run.join("status.json"), status).unwrap();
        let fresh = now();

        write(r#"{"state": "finished", "heartbeat": 1, "step": 5}"#);
        assert_eq!(watch::watch(&run, f64::INFINITY), watch::FINISHED);
        write(r#"{"state": "failed", "heartbeat": 1, "error": "x\nValueError: bad"}"#);
        assert_eq!(watch::watch(&run, f64::INFINITY), watch::FAILED);
        write(r#"{"state": "running", "heartbeat": 1}"#);
        assert_eq!(watch::watch(&run, f64::INFINITY), watch::KILLED);
        write(&format!(r#"{{"state": "running", "heartbeat": {fresh}, "started": 1, "last_log": 1}}"#));
        assert_eq!(watch::watch(&run, f64::INFINITY), watch::STALLED);
        write(&format!(r#"{{"state": "running", "heartbeat": {fresh}, "last_log": {fresh}, "nan": {{"metric": "loss", "step": 3, "value": "nan"}}}}"#));
        assert_eq!(watch::watch(&run, f64::INFINITY), watch::NAN);
        fs::remove_file(run.join("status.json")).unwrap();
        assert_eq!(watch::watch(&run, f64::INFINITY), watch::NO_STATUS);

        let state = status::State { name: "running", detail: String::new(), step: Some(4200.0), total: Some(10000.0), eta: None, alive: true };
        let text = watch::line(&run, &state, fresh);
        assert!(text.starts_with("running · step 4,200 of 10,000 · val,loss 0.25 · acc 0.9"), "{text}");

        let expect = |list: &str| list.split(',').map(str::to_string).collect::<Vec<_>>();
        assert_eq!(watch::check(&run, &expect("metrics,metric:acc")), 0);
        assert_eq!(watch::check(&run, &expect("metrics,samples")), 1);
        fs::write(run.join("events.jsonl"), "{\"kind\": \"checkpoint\"}\n").unwrap();
        fs::write(run.join("samples.jsonl"), "{\"kind\": \"trace\"}\n").unwrap();
        assert_eq!(watch::check(&run, &expect("samples,sample:trace,checkpoints")), 0);
        assert_eq!(watch::check(&run, &expect("events")), 1);
        fs::remove_dir_all(&root).unwrap();
    }
}
