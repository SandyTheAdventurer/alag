//! The `alag` command: serves the viewer page and the experiment files, waits
//! on runs (`alag watch`) and checks them (`alag check`).
//!
//! The server stays simple by not parsing metrics. The page asks for
//! `metrics.csv` from a byte offset, so each update sends only the new rows.

mod json;
mod live;
mod net;
mod report;
mod runs;
mod search;
mod series;
mod status;
mod watch;

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use runs::{age, file_name, LIVE_SECONDS};
use std::{env, process, thread};

const PAGE: &str = include_str!("index.html");
const DEFAULT_PORT: u16 = 6100;
const PORT_ATTEMPTS: u16 = 20;
const MAX_CHUNK: u64 = 16 * 1024 * 1024;
const MAX_BODY: usize = 1024 * 1024;
const MAX_HEADERS: u64 = 16 * 1024;
const DEFAULT_CACHE_MB: usize = 512;
/// Parsed long runs, for /api/series and /api/rows. Sized by --cache-mb.
static CACHE: OnceLock<series::Cache> = OnceLock::new();
fn cache() -> &'static series::Cache {
    CACHE.get_or_init(|| series::Cache::new(DEFAULT_CACHE_MB << 20))
}
const TRASH: &str = ".trash";
/// Run files the page can read as text, besides metrics.csv.
const JSON_FILES: [&str; 3] = ["config.json", "run.json", "meta.json"];
const LINE_FILES: [&str; 4] = ["metrics.csv", "samples.jsonl", "events.jsonl", "histograms.jsonl"];

const HELP: &str = "Serve ALAG experiments, check on runs, and wait for them to end.

Usage: alag [LOGDIR] [--port PORT] [--host ADDRESS]
       alag [LOGDIR] --export FILE [--include-archived] [--full]
       alag status [PATH...] [--json] [--live] [--all] [--everywhere] [--where SEARCH] [--remote LINK]
       alag show RUN [--json] [--curve METRIC] [--points N] [--remote LINK]
       alag watch RUN [--every MINUTES] [--exec COMMAND]
       alag check RUN --expect KINDS
       alag archive PATH... [--older-than AGE] [--dry-run] [--include-live]
       alag unarchive PATH...

  LOGDIR           Folder of logged experiments (default: logs)
  --port PORT      Port to use (default: 6100, or the next free one)
  --host ADDRESS   Serve on another address, such as 0.0.0.0 for your home
                   network. Read-only, and only for the link alag prints.
  --export FILE    Write everything in LOGDIR to one read-only HTML file.
                   Archived runs are left out, and runs over 16 MB keep
                   20,000 points per metric, unless --include-archived or
                   --full is given.
  --cache-mb MB    Memory for long runs the viewer has open (default: 512)
  --version        Print the version
  --help           Print this help

alag status lists runs with their state, step, ETA and latest values. PATH
is a logs folder (default: logs), a group or a run. --json prints JSON for
scripts, --live only runs still going, --all includes archived runs,
--everywhere every logs folder ALAG has written to on this machine, and
--where 'val/acc > 0.9 and lr < 1e-3' only runs that match: metrics (their
best value, or last:, min: or max: in front), settings, state, step, name,
group, tag and note, with < <= > >= = != and ~ (contains), and, or, not.
--remote LINK asks the alag --host server whose link you give.

alag show prints everything about one run: settings, how it was made, a
summary of each metric, events and checkpoints. --curve METRIC adds that
metric's curve as --points numbers (default 50).

alag watch waits until the run in folder RUN (such as logs/my-group/my-run)
ends, printing progress every few minutes (default 5, 0 for never). It exits
with 0 finished, 1 failed, 2 stalled, 3 NaN, 4 killed, 5 can't write logs,
6 no status (logged with ALAG before 0.2.0). --exec runs COMMAND when it
ends, with ALAG_RUN, ALAG_ID, ALAG_STATE, ALAG_DETAIL, ALAG_STEP and
ALAG_CODE set.

alag check tests that RUN logged each of KINDS, separated by commas:
metrics, images, samples, events, checkpoints, record, finished,
metric:NAME and sample:KIND. It exits with 1 if any is missing.

alag archive hides runs from the viewer, alag status and exports without
moving them. PATH is a run, a group (all its runs) or a pattern such as
logs/sweep/lr-*. Runs still going are skipped unless --include-live.
--older-than 7d only archives runs quiet for that long (s, m, h or d).";

/// A reply of this type holds a path, and the file there is sent in pieces, so
/// a big one isn't read into memory whole.
const DOWNLOAD: &str = "application/octet-stream";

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
    live: Arc<live::Live>,
}

enum Command {
    Serve { root: PathBuf, port: Option<u16>, host: Option<IpAddr>, cache_mb: usize },
    Export { root: PathBuf, output: PathBuf, archived: bool, full: bool },
    Watch { run: PathBuf, every: f64, exec: Option<String> },
    Check { run: PathBuf, expect: Vec<String> },
    Status { paths: Vec<PathBuf>, json: bool, filter: report::Filter, everywhere: bool, remote: Option<String>, where_text: Option<String> },
    Show { run: String, json: bool, curve: Option<String>, points: usize, remote: Option<String> },
    Archive { paths: Vec<String>, archive: bool, older_than: Option<f64>, dry_run: bool, include_live: bool },
}

fn main() {
    match parse_args(env::args().skip(1).collect()) {
        Command::Export { root, output, archived, full } => export(&root, &output, archived, full),
        Command::Watch { run, every, exec } => process::exit(watch::watch(&run, every, exec.as_deref())),
        Command::Check { run, expect } => process::exit(watch::check(&run, &expect)),
        Command::Serve { root, port, host, cache_mb } => {
            let _ = CACHE.set(series::Cache::new(cache_mb << 20));
            serve(root, port, host)
        }
        Command::Status { paths, json, filter, everywhere, remote, where_text } => status_command(paths, json, filter, everywhere, remote, where_text),
        Command::Show { run, json, curve, points, remote } => show_command(&run, json, curve, points, remote),
        Command::Archive { paths, archive, older_than, dry_run, include_live } => {
            process::exit(archive_command(&paths, archive, older_than, dry_run, include_live))
        }
    }
}

fn status_command(mut paths: Vec<PathBuf>, as_json: bool, filter: report::Filter, everywhere: bool, remote: Option<String>, where_text: Option<String>) {
    let report = match remote {
        Some(link) => {
            let mut query = format!("/api/status?all={}&live={}", u8::from(filter.all), u8::from(filter.live));
            if let Some(text) = &where_text {
                query.push_str(&format!("&where={}", percent_encode(text)));
            }
            match report::fetch(&link, &query).map(|body| json::parse(&body)) {
                Ok(Some(report)) => report,
                Ok(None) => fail_with("the server's reply wasn't JSON"),
                Err(error) => fail_with(&error),
            }
        }
        None => {
            if everywhere {
                paths.extend(report::registered_roots());
            }
            if paths.is_empty() {
                paths.push(PathBuf::from("logs"));
            }
            report::status_json(&paths, &filter, now())
        }
    };
    println!("{}", if as_json { json::write_pretty(&report) } else { report::status_text(&report) });
}

fn show_command(run: &str, as_json: bool, curve: Option<String>, points: usize, remote: Option<String>) {
    let report = match remote {
        Some(link) => {
            let (group, name) = run.trim_matches('/').rsplit_once('/').unwrap_or_else(|| fail("with --remote, name the run as group/run"));
            let group = group.rsplit('/').next().unwrap_or(group);
            let mut query = format!("/api/show?g={}&e={}&points={points}", percent_encode(group), percent_encode(name));
            if let Some(metric) = &curve {
                query.push_str(&format!("&curve={}", percent_encode(metric)));
            }
            match report::fetch(&link, &query).map(|body| json::parse(&body)) {
                Ok(Some(report)) => report,
                Ok(None) => fail_with("the server's reply wasn't JSON"),
                Err(error) => fail_with(&error),
            }
        }
        None => {
            let now = now();
            let Some(found) = runs::read_run(Path::new(run), now) else { fail_with(&format!("{run} isn't an ALAG run")) };
            report::show_json(&found, curve.as_deref().map(|m| (m, points)), now)
        }
    };
    println!("{}", if as_json { json::write_pretty(&report) } else { report::show_text(&report) });
}

/// Marks or unmarks runs as archived in their meta.json, keeping every other field.
fn archive_command(patterns: &[String], archive: bool, older_than: Option<f64>, dry_run: bool, include_live: bool) -> i32 {
    let now = now();
    let mut matched = 0;
    for pattern in patterns {
        let paths = runs::expand(pattern);
        let found: Vec<runs::Run> = paths.iter().flat_map(|p| runs::find(p, now)).collect();
        if found.is_empty() {
            eprintln!("no runs at {pattern}");
            continue;
        }
        for run in found {
            matched += 1;
            if run.archived() == archive {
                continue;
            }
            if archive && run.state.alive && !include_live {
                println!("skipped {} (still running; add --include-live to archive it anyway)", run.id());
                continue;
            }
            if archive && older_than.is_some_and(|limit| (run.age as f64) < limit) {
                continue;
            }
            let verb = if archive { "archive" } else { "unarchive" };
            if dry_run {
                println!("would {verb} {}", run.id());
                continue;
            }
            match set_archived(&run.dir, archive.then_some(now)) {
                Ok(()) => println!("{verb}d {}", run.id()),
                Err(error) => eprintln!("couldn't {verb} {}: {error}", run.id()),
            }
        }
    }
    i32::from(matched == 0)
}

pub(crate) fn set_archived(dir: &Path, when: Option<f64>) -> Result<(), String> {
    let path = dir.join("meta.json");
    let mut meta = match fs::read_to_string(&path) {
        Ok(text) => match json::parse(&text) {
            Some(json::Json::Obj(map)) => map,
            _ => return Err("meta.json isn't valid JSON; fix or remove it first".into()),
        },
        Err(_) => Default::default(),
    };
    match when {
        Some(time) => meta.insert("archived".into(), json::Json::Num(time)),
        None => meta.remove("archived"),
    };
    write_atomic(&path, json::write_pretty(&json::Json::Obj(meta)).as_bytes()).map_err(|e| e.to_string())
}

fn percent_encode(text: &str) -> String {
    text.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

/// "7d", "12h", "30m", "90s", or a number of days.
fn parse_age(text: &str) -> Option<f64> {
    let (number, unit) = match text.char_indices().last()? {
        (i, c) if c.is_ascii_alphabetic() => (&text[..i], c),
        _ => (text, 'd'),
    };
    let scale = match unit {
        's' => 1.0,
        'm' => 60.0,
        'h' => 3600.0,
        'd' => 86400.0,
        _ => return None,
    };
    number.parse::<f64>().ok().filter(|n| *n >= 0.0).map(|n| n * scale)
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
            let mut shown = if address.is_unspecified() { net::addresses(address.is_ipv6()) } else { Vec::new() };
            if shown.is_empty() {
                shown.push((address, String::new()));
            }
            let links: Vec<(String, String)> = shown
                .into_iter()
                .map(|(ip, name)| {
                    let host = match ip {
                        IpAddr::V6(v6) => format!("[{v6}]"),
                        v4 => v4.to_string(),
                    };
                    (format!("http://{host}:{port}/?token={token}"), name)
                })
                .collect();
            let which = if links.len() == 1 { "this link" } else { "one of these links" };
            println!("ALAG is serving {} read-only. Open {which} on another computer:", root.display());
            let width = links.iter().map(|(link, _)| link.len()).max().unwrap_or(0);
            for (link, name) in &links {
                if name.is_empty() {
                    println!("  {link}");
                } else {
                    println!("  {link:<width$}  ({name})");
                }
            }
            println!("Anyone with the link can see your experiments. It's plain HTTP, so use it on a network you trust.");
        }
    }

    let live = Arc::new(live::Live::default());
    live.start(root.clone());
    let server = Arc::new(Server { root, token, live });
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
        Some("watch" | "check" | "status" | "show" | "archive" | "unarchive") => args.next(),
        _ => None,
    };
    let sub = sub.as_deref().unwrap_or("");
    let mut paths: Vec<String> = Vec::new();
    let (mut port, mut output, mut host, mut expect, mut exec, mut curve, mut remote, mut older_than) =
        (None, None, None, None, None, None, None, None);
    let mut where_text = None;
    let mut every = 5.0;
    let mut points = 50;
    let mut cache_mb = DEFAULT_CACHE_MB;
    let (mut as_json, mut live, mut all, mut everywhere, mut dry_run, mut include_live, mut full) =
        (false, false, false, false, false, false, false);
    let allowed = |flag: &str| -> bool {
        let flags: &[&str] = match sub {
            "" => &["--port", "--host", "--export", "--include-archived", "--full", "--cache-mb"],
            "watch" => &["--every", "--exec"],
            "check" => &["--expect"],
            "status" => &["--json", "--live", "--all", "--everywhere", "--remote", "--where"],
            "show" => &["--json", "--curve", "--points", "--remote"],
            "archive" => &["--older-than", "--dry-run", "--include-live"],
            _ => &[],
        };
        flags.contains(&flag)
    };
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().unwrap_or_else(|| fail(&format!("{name} needs a value")));
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("alag {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            flag if flag.starts_with('-') && !allowed(flag) => {
                let place = if sub.is_empty() { String::new() } else { format!(" for alag {sub}") };
                fail(&format!("unknown option {flag}{place}"))
            }
            "--port" => port = Some(value("--port").parse().unwrap_or_else(|_| fail("--port needs a number"))),
            "--host" => {
                let text = value("--host");
                host = Some(text.trim_matches(['[', ']']).parse().unwrap_or_else(|_| fail("--host needs an IP address, such as 0.0.0.0")))
            }
            "--export" => output = Some(PathBuf::from(value("--export"))),
            "--include-archived" | "--all" => all = true,
            "--full" => full = true,
            "--cache-mb" => cache_mb = value("--cache-mb").parse().ok().filter(|&mb| mb > 0).unwrap_or_else(|| fail("--cache-mb needs a number of megabytes")),
            "--every" => match value("--every").parse::<f64>().ok().filter(|m| *m >= 0.0) {
                Some(minutes) => every = if minutes == 0.0 { f64::INFINITY } else { minutes * 60.0 },
                None => fail("--every needs a number of minutes"),
            },
            "--exec" => exec = Some(value("--exec")),
            "--expect" => {
                expect = Some(value("--expect").split(',').map(|k| k.trim().to_string()).filter(|k| !k.is_empty()).collect::<Vec<_>>())
            }
            "--json" => as_json = true,
            "--live" => live = true,
            "--everywhere" => everywhere = true,
            "--where" => where_text = Some(value("--where")),
            "--remote" => remote = Some(value("--remote")),
            "--curve" => curve = Some(value("--curve")),
            "--points" => points = value("--points").parse().ok().filter(|n| *n > 0).unwrap_or_else(|| fail("--points needs a positive number")),
            "--older-than" => older_than = Some(parse_age(&value("--older-than")).unwrap_or_else(|| fail("--older-than needs an age such as 7d, 12h or 30m"))),
            "--dry-run" => dry_run = true,
            "--include-live" => include_live = true,
            _ => paths.push(arg),
        }
    }
    let one = |what: &str| -> PathBuf {
        match paths.as_slice() {
            [path] => PathBuf::from(path),
            [] => fail(&format!("alag {sub} needs {what}")),
            _ => fail(&format!("alag {sub} takes one {what}")),
        }
    };
    match sub {
        "watch" => Command::Watch { run: one("a run folder"), every, exec },
        "check" => Command::Check { run: one("a run folder"), expect: expect.unwrap_or_else(|| fail("alag check needs --expect")) },
        "status" => Command::Status {
            paths: paths.iter().map(PathBuf::from).collect(),
            json: as_json,
            filter: report::Filter {
                all,
                live,
                query: where_text.as_deref().map(|text| search::parse(text).unwrap_or_else(|error| fail(&format!("can't read --where: {error}")))),
            },
            everywhere,
            remote,
            where_text,
        },
        "show" => Command::Show { run: one("a run").to_string_lossy().into_owned(), json: as_json, curve, points, remote },
        "archive" | "unarchive" => {
            if paths.is_empty() {
                fail(&format!("alag {sub} needs at least one run, group or pattern"));
            }
            Command::Archive { paths, archive: sub == "archive", older_than, dry_run, include_live }
        }
        _ => {
            let root = match paths.as_slice() {
                [] => PathBuf::from("logs"),
                [path] => PathBuf::from(path),
                _ => fail("only one folder is allowed"),
            };
            match output {
                Some(_) if port.is_some() || host.is_some() => fail("--export can't be used with --port or --host"),
                Some(output) => Command::Export { root, output, archived: all, full },
                None => Command::Serve { root, port, host, cache_mb },
            }
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("error: {message}\n\nRun alag --help for usage.");
    process::exit(64);
}

/// An error that isn't a usage mistake, such as a run that doesn't exist.
fn fail_with(message: &str) -> ! {
    eprintln!("error: {message}");
    process::exit(1);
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

pub(crate) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn handle(mut stream: TcpStream, server: &Server) -> std::io::Result<()> {
    let root = server.root.as_path();
    let mut reader = BufReader::new(stream.try_clone()?.take(MAX_HEADERS + MAX_BODY as u64));
    let mut request = String::new();
    reader.read_line(&mut request)?;
    let (mut length, mut host, mut marked, mut cookie, mut bearer) = (0, String::new(), false, String::new(), String::new());
    let mut line = String::new();
    while reader.read_line(&mut line)? > 0 && line.trim() != "" {
        if let Some((name, value)) = line.split_once(':') {
            match name.to_ascii_lowercase().as_str() {
                "content-length" => length = value.trim().parse().unwrap_or(usize::MAX),
                "host" => host = value.trim().to_string(),
                "x-alag-write" => marked = true,
                "cookie" => cookie = value.trim().to_string(),
                "authorization" => bearer = value.trim().strip_prefix("Bearer ").unwrap_or("").trim().to_string(),
                _ => {}
            }
        }
        line.clear();
    }

    let mut parts = request.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or("/"));
    let mut set_cookie = None;
    let live = method == "GET" && target.split('?').next() == Some("/api/live");
    let result = match &server.token {
        Some(token) => {
            let query = target.split_once('?').map_or("", |(_, q)| q);
            let from_link = parse_query(query).iter().any(|(k, v)| k == "token" && same(v, token));
            let from_cookie = cookie.split(';').any(|c| c.trim().strip_prefix("alag_token=").is_some_and(|v| same(v, token)));
            // Scripts such as `alag status --remote` send the token as a header.
            let from_header = same(&bearer, token);
            if (!from_link && !from_cookie && !from_header) || method != "GET" {
                Err(403) // the token is needed, and nothing can be changed beyond localhost
            } else if live {
                return server.live.serve(&mut stream);
            } else {
                if from_link {
                    set_cookie = Some(format!("alag_token={token}; HttpOnly; SameSite=Strict; Path=/"));
                }
                route(target, root, true)
            }
        }
        None => match method {
            "GET" if live => return server.live.serve(&mut stream),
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
    if reply.content_type == DOWNLOAD {
        // SAFETY: `file` made these bytes with into_encoded_bytes, unchanged since.
        let path = PathBuf::from(unsafe { std::ffi::OsString::from_encoded_bytes_unchecked(reply.body) });
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: {DOWNLOAD}\r\nContent-Length: {size}\r\n{cookie}\
             Content-Disposition: attachment\r\nX-Content-Type-Options: nosniff\r\n\
             Cache-Control: no-store\r\nConnection: close\r\n\r\n"
        )?;
        return std::io::copy(&mut (&mut file).take(size), &mut stream).map(|_| ());
    }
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

/// Stores notes, tags and flags. These files are the only ones the page can
/// change, and only in folders that already exist. Chart layout isn't here: the
/// page keeps its changes in the browser, and layout.json is the training code's.
fn save(target: &str, root: &Path, body: &[u8]) -> Result<Reply, u16> {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let params = parse_query(query);
    let group = find(&params, "g")?;
    let file = match path {
        "/api/meta" => resolve(root, group, find(&params, "e")?)?.join("meta.json"),
        "/api/flags" if is_plain_name(group) => root.join(group).join("flags.json"),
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
        "/api/status" => {
            let filter = report::Filter {
                all: param("all") == Ok("1"),
                live: param("live") == Ok("1"),
                query: param("where").ok().map(search::parse).transpose().map_err(|_| 400u16)?,
            };
            Ok(json(json::write(&report::status_json(&[root.to_path_buf()], &filter, now()))))
        }
        "/api/show" => {
            let dir = experiment()?;
            let now = now();
            let run = runs::read_run(&dir, now).ok_or(404u16)?;
            let points = param("points").ok().and_then(|p| p.parse().ok()).unwrap_or(50usize).clamp(1, 10_000);
            let curve = param("curve").ok().map(|m| (m, points));
            Ok(json(json::write(&report::show_json(&run, curve, now))))
        }
        // Long runs: each metric thinned to about `points` slices of the range.
        "/api/series" => {
            let dir = experiment()?;
            let reply = cache().with(&dir, |data| match param("m") {
                Err(_) => json::obj([
                    ("rows", json::Json::Num(data.rows as f64)),
                    ("start", data.start.map_or(json::Json::Null, json::Json::Num)),
                    ("metrics", json::Json::List(data.metrics.keys().map(json::text).collect())),
                ]),
                Ok(metric) => match data.metrics.get(metric) {
                    None => json::Json::Null,
                    Some(column) => {
                        let number = |key: &str, default: f64| param(key).ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| !v.is_nan()).unwrap_or(default);
                        let by_time = param("x") == Ok("time");
                        let xs = if by_time { &column.time } else { &column.step };
                        let points = number("points", 2000.0).clamp(10.0, 20_000.0) as usize;
                        let picked = series::thin(xs, &column.value, column.unsorted && !by_time, number("from", f64::NEG_INFINITY), number("to", f64::INFINITY), points);
                        series::points_json(column, &picked)
                    }
                },
            });
            Ok(json(json::write(&reply.map_err(|_| 404u16)?)))
        }
        "/api/glance" => Ok(json(glance(&experiment()?, param("m").unwrap_or(""))?)),
        "/api/search" => Ok(json(search_json(root, param("q")?))),
        "/api/console" => Ok(json(json::write(&console(&experiment()?, CONSOLE_TAIL)))),
        "/api/files" => Ok(json(json::write(&saved_files(&experiment()?)))),
        // Every row of one metric, for exact CSV downloads of long runs.
        "/api/rows" => {
            let dir = experiment()?;
            let metric = param("m")?;
            let body = cache().with(&dir, |data| {
                let mut out = String::from("step,time,value\n");
                if let Some(c) = data.metrics.get(metric) {
                    for i in 0..c.value.len() {
                        out.push_str(&format!("{},{},{}\n", c.step[i], c.time[i], c.value[i]));
                    }
                }
                out
            }).map_err(|_| 404u16)?;
            Ok(Reply { content_type: "text/csv", body: body.into_bytes() })
        }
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

/// What the run list shows for one metric of a run: its lowest, highest and
/// last value and a small curve, with the names of all its metrics. Every
/// metric is worked out in one read and only these few numbers are kept, so
/// a list of many runs doesn't fill the memory with their full curves.
fn glance(dir: &Path, metric: &str) -> Result<String, u16> {
    let metrics = glances(dir)?;
    Ok(json::write(&json::obj([
        ("metrics", json::Json::List(metrics.keys().map(json::text).collect())),
        ("glance", metrics.get(metric).cloned().unwrap_or(json::Json::Null)),
    ])))
}

pub(crate) fn glances(dir: &Path) -> Result<BTreeMap<String, json::Json>, u16> {
    const POINTS: usize = 16;
    const MOST_RUNS: usize = 2000;
    type Glances = HashMap<PathBuf, (u64, BTreeMap<String, json::Json>)>;
    static GLANCES: OnceLock<Mutex<Glances>> = OnceLock::new();
    let kept = GLANCES.get_or_init(Default::default);

    let path = dir.join("metrics.csv");
    let size = fs::metadata(&path).map_err(|_| 404u16)?.len();
    if let Some((at, metrics)) = kept.lock().map_err(|_| 500u16)?.get(dir) {
        if *at == size {
            return Ok(metrics.clone());
        }
    }
    let work = |data: &series::RunData| -> BTreeMap<String, json::Json> {
        data.metrics
            .iter()
            .map(|(name, column)| {
                let s = series::summarize(column);
                let picked = series::thin(&column.step, &column.value, column.unsorted, f64::NEG_INFINITY, f64::INFINITY, POINTS);
                let points = picked
                    .iter()
                    .filter(|&&i| column.value[i].is_finite())
                    .map(|&i| json::Json::List(vec![json::Json::Num(column.step[i]), json::Json::Num(column.value[i])]))
                    .collect();
                let value = |p: Option<series::Point>| p.map_or(json::Json::Null, |p| json::Json::Num(p.value));
                let glance = json::obj([("min", value(s.min)), ("max", value(s.max)), ("last", value(s.last)), ("points", json::Json::List(points))]);
                (name.clone(), glance)
            })
            .collect()
    };
    // A run still being written is kept parsed, so only its new rows are read next time.
    let live = runs::age(&path).is_some_and(|age| age < runs::LIVE_SECONDS);
    let metrics = if live {
        cache().with(dir, work)
    } else {
        series::RunData::load(&path).map(|data| work(&data))
    }
    .map_err(|_| 404u16)?;
    let mut kept = kept.lock().map_err(|_| 500u16)?;
    if kept.len() >= MOST_RUNS {
        kept.clear();
    }
    kept.insert(dir.to_path_buf(), (size, metrics.clone()));
    Ok(metrics)
}

/// The runs a search matches, or what's wrong with it, for the filter box.
fn search_json(root: &Path, text: &str) -> String {
    json::write(&match search::parse(text) {
        Err(error) => json::obj([("error", json::text(error))]),
        Ok(query) => {
            let ids = runs::scan(root, now())
                .iter()
                .flat_map(|group| &group.runs)
                .filter(|run| search::Facts::new(run).match_query(&query))
                .map(|run| json::text(run.id()))
                .collect();
            json::obj([("ids", json::Json::List(ids))])
        }
    })
}

/// The last `most` bytes of a run's console output, from the start of a line.
fn console(dir: &Path, most: u64) -> json::Json {
    let Ok(mut file) = File::open(dir.join("console.log")) else { return json::Json::Null };
    let size = file.metadata().map_or(0, |m| m.len());
    let from = size.saturating_sub(most);
    let mut body = Vec::new();
    if file.seek(SeekFrom::Start(from)).is_err() || file.take(most).read_to_end(&mut body).is_err() {
        return json::Json::Null;
    }
    let start = if from == 0 { 0 } else { body.iter().position(|&b| b == b'\n').map_or(0, |i| i + 1) };
    json::obj([("size", json::Json::Num(size as f64)), ("cut", json::Json::Bool(from > 0)), ("text", json::text(String::from_utf8_lossy(&body[start..])))])
}
const CONSOLE_TAIL: u64 = 64 * 1024;

/// Files saved with `logger.save_file`: name and size.
fn saved_files(dir: &Path) -> json::Json {
    fn collect(base: &Path, dir: &Path, found: &mut Vec<(String, u64)>) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if file_name(&path).starts_with('.') {
                continue; // half written
            }
            match entry.metadata() {
                Ok(meta) if meta.is_dir() => collect(base, &path, found),
                Ok(meta) if meta.is_file() => found.push((slashes(path.strip_prefix(base).unwrap_or(&path)), meta.len())),
                _ => {}
            }
        }
    }
    let base = dir.join("files");
    let mut found = Vec::new();
    collect(&base, &base, &mut found);
    found.sort();
    json::Json::List(found.into_iter().map(|(name, size)| json::obj([("name", json::text(name)), ("size", json::Json::Num(size as f64))])).collect())
}

fn tree(root: &Path, label: &str) -> String {
    tree_of(root, label, true)
}

/// The groups and runs, for the page's left panel. An export can leave out
/// archived runs, which the live page hides itself.
fn tree_of(root: &Path, label: &str, archived: bool) -> String {
    let now = now();
    let groups: Vec<String> = runs::scan(root, now)
        .into_iter()
        .filter_map(|group| {
            let experiments: Vec<String> = group
                .runs
                .iter()
                .filter(|run| archived || !run.archived())
                .map(|run| {
                    format!(
                        r#"{{"name":{},"size":{},"age":{},"meta":{},"state":{}}}"#,
                        quote(&run.name),
                        run.size,
                        run.age,
                        quote(&run.meta_text),
                        status::to_json(&run.state)
                    )
                })
                .collect();
            if experiments.is_empty() {
                return None;
            }
            Some(format!(
                r#"{{"name":{},"flags":{},"layout":{},"experiments":[{}]}}"#,
                quote(&group.name),
                quote(&read_text(&group.dir.join("flags.json"))),
                quote(&read_text(&group.dir.join("layout.json"))),
                experiments.join(",")
            ))
        })
        .collect();
    format!(r#"{{"root":{},"now":{},"groups":[{}]}}"#, quote(label), now, groups.join(","))
}

/// Notes, flags and layout go to the page as strings for it to parse, so a hand-edited
/// file with a typo can't break the whole experiment list.
fn read_text(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_default()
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
    if relative.starts_with("files/") {
        // Always a download and never shown as a page: a saved .html must not
        // run as part of the viewer.
        let real = path.canonicalize().map_err(|_| 404u16)?;
        let folder = dir.join("files").canonicalize().map_err(|_| 404u16)?;
        if !real.starts_with(folder) || !real.is_file() {
            return Err(404);
        }
        return Ok(Reply { content_type: DOWNLOAD, body: real.into_os_string().into_encoded_bytes() });
    }
    let is_diff = !relative.contains('/') && relative.starts_with("git-") && relative.ends_with(".diff");
    let content_type = if is_diff || relative == "console.log" { Some("text/plain; charset=utf-8") } else { content_type(&path) }.ok_or(404u16)?;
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
fn export(root: &Path, output: &Path, archived: bool, full: bool) {
    let options = ExportOptions { archived, full };
    let Some((html, thinned)) = export_html(root, &options) else {
        eprintln!("error: no experiments in {}", root.display());
        process::exit(1);
    };
    if let Err(error) = write_atomic(output, html.as_bytes()) {
        eprintln!("error: couldn't write {}: {error}", output.display());
        process::exit(1);
    }
    let size = html.len() as f64 / 1e6;
    println!("Exported {} to {} ({size:.1} MB)", root.display(), output.display());
    if !thinned.is_empty() {
        println!(
            "Runs over {} MB keep {} points per metric: {}. Add --full to keep every row.",
            BIG_RUN / 1_000_000,
            EXPORT_POINTS,
            thinned.join(", ")
        );
    }
}

struct ExportOptions {
    archived: bool,
    full: bool,
}

/// Runs bigger than this are drawn from the server's buckets, and exported thinned.
pub(crate) const BIG_RUN: u64 = 16_000_000;
const EXPORT_POINTS: usize = 20_000;

fn export_html(root: &Path, options: &ExportOptions) -> Option<(String, Vec<String>)> {
    let now = now();
    let mut experiments = Vec::new();
    let mut thinned = Vec::new();
    for group in runs::scan(root, now) {
        for run in group.runs.iter().filter(|run| options.archived || !run.archived()) {
            let thin = !options.full && run.size > BIG_RUN;
            if thin {
                thinned.push(run.id());
            }
            if let Some(entry) = exported_experiment(root, &group.dir, &run.dir, thin) {
                experiments.push(entry);
            }
        }
    }
    if experiments.is_empty() {
        return None;
    }
    let exported = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // The name only, so a shared file doesn't show where it came from on this machine.
    let label = root.canonicalize().map_or_else(|_| "logs".to_string(), |p| file_name(&p));
    let data = format!(
        r#"{{"exported":{exported},"tree":{},"experiments":{{{}}}}}"#,
        tree_of(root, &label, options.archived),
        experiments.join(",")
    );
    // Every < is inside a string here. Escaping them stops a metric or note
    // containing </script> from ending the script early.
    let data = data.replace('<', "\\u003c");
    let script = format!("<script>window.ALAG_EXPORT = {data};</script>\n<script>");
    Some((PAGE.replacen("<script>", &script, 1), thinned))
}

/// metrics.csv with at most about `points` rows per metric: the lowest and
/// highest value of each stretch of steps, so spikes stay in the curve.
fn thinned_metrics(path: &Path, points: usize) -> String {
    let Ok(data) = series::RunData::load(path) else { return String::new() };
    let start = data.start.unwrap_or(0.0);
    let mut out = String::from("step,time,metric,value\n");
    for (name, column) in &data.metrics {
        let metric = if name.contains([',', '"', '\n']) { format!("\"{}\"", name.replace('"', "\"\"")) } else { name.clone() };
        let (lo, hi) = column.step.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        // Each stretch keeps its first, last, lowest and highest rows, so spikes and gaps stay.
        let mut keep = series::thin(&column.step, &column.value, column.unsorted, lo, hi, (points / 4).max(1));
        keep.dedup();
        for i in keep {
            out.push_str(&format!("{},{:.3},{metric},{}\n", json::number(column.step[i]), start + column.time[i], json::number(column.value[i]).to_lowercase().replace("infinity", "inf")));
        }
    }
    out
}

fn exported_experiment(root: &Path, group: &Path, dir: &Path, thin: bool) -> Option<String> {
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
        r#"{}:{{"metrics":{},"samples":{},"events":{},"histograms":{},"config":{},"run":{},"meta":{},"console":{},"files":{},"diffs":{{{}}},"images":[{}]}}"#,
        quote(&format!("{}/{}", file_name(group), file_name(dir))),
        quote(&if thin { thinned_metrics(&dir.join("metrics.csv"), EXPORT_POINTS) } else { complete_lines(&dir.join("metrics.csv")) }),
        quote(&complete_lines(&dir.join("samples.jsonl"))),
        quote(&complete_lines(&dir.join("events.jsonl"))),
        quote(&complete_lines(&dir.join("histograms.jsonl"))),
        quote(&read_text(&dir.join("config.json"))),
        quote(&read_text(&dir.join("run.json"))),
        quote(&read_text(&dir.join("meta.json"))),
        json::write(&console(dir, CONSOLE_TAIL)),
        json::write(&saved_files(dir)),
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

        let html = export_html(&root, &ExportOptions { archived: false, full: false }).unwrap().0;
        let data_end = html.find("</script>").unwrap();
        assert!(html[..data_end].contains("window.ALAG_EXPORT"));
        assert!(html[..data_end].contains(r"1,2,\u003c/script>,3\n"));
        assert!(html[..data_end].contains("data:image/png;base64,Zm9v"));
        assert!(!html[..data_end].contains("half-writ"));
        assert!(html[data_end..].contains("use strict"));

        fs::remove_dir_all(&root).unwrap();
        assert!(export_html(&root, &ExportOptions { archived: false, full: false }).is_none());
    }

    #[test]
    fn page_can_save_flags_but_not_layout_or_other_files() {
        let root = env::temp_dir().join(format!("alag-save-{}", process::id()));
        fs::create_dir_all(root.join("g")).unwrap();
        assert!(save("/api/flags?g=g", &root, b"[]").is_ok());
        assert!(root.join("g/flags.json").is_file());
        assert!(save("/api/flags?g=..", &root, b"[]").is_err());
        assert!(save("/api/flags?g=missing", &root, b"[]").is_err());
        assert!(save("/api/layout?g=g", &root, b"{}").is_err());
        assert!(!root.join("g/layout.json").exists());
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
        let server = Arc::new(Server { root, token: token.map(str::to_string), live: Arc::default() });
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
    fn sends_console_output_and_saved_files() {
        let root = env::temp_dir().join(format!("alag-files-{}", process::id()));
        let dir = root.join("g/e");
        fs::create_dir_all(dir.join("files/plots")).unwrap();
        fs::write(dir.join("console.log"), "one\ntwo\nthree\n").unwrap();
        fs::write(dir.join("files/plots/a.html"), "<script>").unwrap();
        fs::write(dir.join("files/.half.tmp"), "x").unwrap();
        fs::write(dir.join("config.json"), "{}").unwrap();
        assert_eq!(console(&dir, 100).get("text").str(), Some("one\ntwo\nthree\n"));
        assert_eq!(console(&dir, 8).get("text").str(), Some("three\n"), "starts at a whole line");
        assert_eq!(console(&root, 8), json::Json::Null);
        assert_eq!(json::write(&saved_files(&dir)), r#"[{"name": "plots/a.html", "size": 8}]"#);
        assert_eq!(file(&root, &dir, "files/plots/a.html").unwrap().content_type, DOWNLOAD);
        assert_eq!(file(&root, &dir, "files/../config.json").err(), Some(400));
        assert_eq!(file(&root, &dir, "files/plots").err(), Some(404));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("config.json"), dir.join("files/link")).unwrap();
            assert_eq!(file(&root, &dir, "files/link").err(), Some(404));
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn glances_at_a_run_and_notices_new_rows() {
        let dir = env::temp_dir().join(format!("alag-glance-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metrics.csv");
        fs::write(&path, "step,time,metric,value\n1,1,loss,3\n2,2,loss,nan\n3,3,loss,1\n3,3,acc,0.5\n").unwrap();
        let read = |metric: &str| json::parse(&glance(&dir, metric).unwrap()).unwrap();
        let reply = read("loss");
        assert_eq!(reply.get("metrics").list().len(), 2);
        let loss = reply.get("glance");
        assert_eq!((loss.get("min").num(), loss.get("max").num(), loss.get("last").num()), (Some(1.0), Some(3.0), Some(1.0)));
        assert_eq!(loss.get("points").list().len(), 2, "the NaN row has no point");
        assert_eq!(*read("missing").get("glance"), json::Json::Null);
        File::options().append(true).open(&path).unwrap().write_all(b"4,4,loss,7\n").unwrap();
        assert_eq!(read("loss").get("glance").get("last").num(), Some(7.0));
        assert!(glance(&dir.join("nothing"), "loss").is_err());
        fs::remove_dir_all(&dir).unwrap();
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
        let status = get("/api/status", "Authorization: Bearer abc123\r\n");
        assert!(status.starts_with("HTTP/1.1 200") && status.contains(r#""id": "g/e""#), "{status}");
        assert!(get("/api/status", "Authorization: Bearer nope\r\n").starts_with("HTTP/1.1 403"));
        let link = format!("http://127.0.0.1:{port}/?token=abc123");
        let remote = json::parse(&report::fetch(&link, "/api/show?g=g&e=e&curve=loss&points=5").unwrap()).unwrap();
        assert_eq!(remote.get("curve").get("value").list().len(), 1);
        assert!(report::fetch(&format!("http://127.0.0.1:{port}/?token=bad"), "/api/status").is_err());
        fs::remove_dir_all(&server.root).unwrap();
    }

    #[test]
    fn archives_without_losing_other_fields() {
        let root = env::temp_dir().join(format!("alag-archive-{}", process::id()));
        for name in ["a", "b"] {
            fs::create_dir_all(root.join("g").join(name)).unwrap();
            fs::write(root.join("g").join(name).join("metrics.csv"), "step,time,metric,value\n").unwrap();
        }
        fs::write(root.join("g/a/meta.json"), r#"{"tags": ["x"], "note": "keep me"}"#).unwrap();
        let pattern = root.join("g").join("*").to_string_lossy().into_owned();
        // Both runs look live (their metrics were just written, no status file), so they're skipped.
        assert_eq!(archive_command(&[pattern.clone()], true, None, false, false), 0);
        assert!(!root.join("g/b/meta.json").exists());
        assert_eq!(archive_command(&[pattern.clone()], true, None, true, true), 0);
        assert!(!root.join("g/b/meta.json").exists(), "--dry-run changes nothing");
        assert_eq!(archive_command(&[pattern.clone()], true, Some(3600.0), false, true), 0);
        assert!(!root.join("g/b/meta.json").exists(), "too recent for --older-than");
        assert_eq!(archive_command(&[pattern.clone()], true, None, false, true), 0);
        let meta = json::parse(&fs::read_to_string(root.join("g/a/meta.json")).unwrap()).unwrap();
        assert_eq!((meta.get("note").str(), meta.get("tags").list().len()), (Some("keep me"), 1));
        assert!(meta.get("archived").num().is_some());
        assert!(!tree_of(&root, "logs", false).contains(r#""name":"a""#));
        assert!(tree_of(&root, "logs", true).contains(r#""name":"a""#));
        assert_eq!(archive_command(&[root.join("g/a").to_string_lossy().into_owned()], false, None, false, false), 0);
        assert!(json::parse(&fs::read_to_string(root.join("g/a/meta.json")).unwrap()).unwrap().get("archived").is_null());
        assert_eq!(archive_command(&[root.join("nothing").to_string_lossy().into_owned()], true, None, false, false), 1);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn export_thins_big_runs_but_keeps_spikes() {
        let path = env::temp_dir().join(format!("alag-thin-{}.csv", process::id()));
        let mut text = String::from("step,time,metric,value\n");
        for step in 0..10_000 {
            let value = if step == 4321 { 1000.0 } else { (step % 13) as f64 };
            text.push_str(&format!("{step},{},\"a,b\",{value}\n", 100 + step));
        }
        fs::write(&path, &text).unwrap();
        let thin = thinned_metrics(&path, 200);
        let rows: Vec<_> = thin.lines().skip(1).collect();
        assert!(rows.len() <= 200 && rows.len() > 100, "{}", rows.len());
        assert!(rows.contains(&"4321,4421.000,\"a,b\",1000"), "the spike is kept");
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn parses_subcommands() {
        let args = |s: &str| s.split(' ').map(str::to_string).collect::<Vec<_>>();
        assert!(matches!(parse_args(args("watch logs/g/e --every 0")), Command::Watch { every, .. } if every.is_infinite()));
        assert!(matches!(parse_args(args("check logs/g/e --expect metrics,sample:trace")),
            Command::Check { expect, .. } if expect == ["metrics", "sample:trace"]));
        assert!(matches!(parse_args(args("logs --host 0.0.0.0")), Command::Serve { host: Some(_), .. }));
        assert!(matches!(parse_args(args("logs --export r.html")), Command::Export { archived: false, full: false, .. }));
        assert!(matches!(parse_args(args("logs --export r.html --include-archived --full")), Command::Export { archived: true, full: true, .. }));
        assert!(matches!(parse_args(args("status logs other --json --live")), Command::Status { json: true, ref paths, .. } if paths.len() == 2));
        assert!(matches!(parse_args(args("show logs/g/e --curve loss --points 9")), Command::Show { points: 9, .. }));
        assert!(matches!(parse_args(args("archive logs/g --older-than 2h --dry-run")),
            Command::Archive { archive: true, dry_run: true, older_than: Some(t), .. } if t == 7200.0));
        assert!(matches!(parse_args(args("unarchive logs/g/e")), Command::Archive { archive: false, .. }));
        assert!(matches!(parse_args(args("watch logs/g/e --exec true")), Command::Watch { exec: Some(_), .. }));
        assert_eq!(parse_age("90s"), Some(90.0));
        assert_eq!(parse_age("3"), Some(3.0 * 86400.0));
        assert_eq!(parse_age("x"), None);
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
        assert_eq!(watch::watch(&run, f64::INFINITY, None), watch::FINISHED);
        if cfg!(unix) {
            let out = root.join("hook.txt");
            let hook = format!("echo \"$ALAG_ID $ALAG_STATE $ALAG_STEP $ALAG_CODE\" > {}; exit 7", out.display());
            assert_eq!(watch::watch(&run, f64::INFINITY, Some(&hook)), watch::FINISHED, "the hook's exit code doesn't matter");
            assert_eq!(fs::read_to_string(&out).unwrap().trim(), "g/e finished 5 0");
        }
        write(r#"{"state": "failed", "heartbeat": 1, "error": "x\nValueError: bad"}"#);
        assert_eq!(watch::watch(&run, f64::INFINITY, None), watch::FAILED);
        write(r#"{"state": "running", "heartbeat": 1}"#);
        assert_eq!(watch::watch(&run, f64::INFINITY, None), watch::KILLED);
        write(&format!(r#"{{"state": "running", "heartbeat": {fresh}, "started": 1, "last_log": 1}}"#));
        assert_eq!(watch::watch(&run, f64::INFINITY, None), watch::STALLED);
        write(&format!(r#"{{"state": "running", "heartbeat": {fresh}, "last_log": {fresh}, "nan": {{"metric": "loss", "step": 3, "value": "nan"}}}}"#));
        assert_eq!(watch::watch(&run, f64::INFINITY, None), watch::NAN);
        fs::remove_file(run.join("status.json")).unwrap();
        assert_eq!(watch::watch(&run, f64::INFINITY, None), watch::NO_STATUS);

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
