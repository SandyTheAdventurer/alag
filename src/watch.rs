//! `alag watch` waits for a run to end, and `alag check` tests that a run
//! logged what it should have.

use std::fs;
use std::path::Path;
use std::thread;
use std::time::Duration;

use crate::status::{self, State};

const POLL: Duration = Duration::from_secs(5);

/// Exit codes, so a script can tell what happened.
pub const FINISHED: i32 = 0;
pub const FAILED: i32 = 1;
pub const STALLED: i32 = 2;
pub const NAN: i32 = 3;
pub const KILLED: i32 = 4;
pub const LOG_ERROR: i32 = 5;
pub const NO_STATUS: i32 = 6;

/// Blocks until the run finishes, fails, stalls, hits NaN or stops, printing a
/// progress line every `every` seconds, then runs `exec` if given. Returns the
/// exit code, which says how the run ended whatever `exec` does.
pub fn watch(run: &Path, every: f64, exec: Option<&str>) -> i32 {
    let (code, state) = wait(run, every);
    if let Some(command) = exec {
        run_hook(command, run, &state, code);
    }
    code
}

fn wait(run: &Path, every: f64) -> (i32, State) {
    let mut waited = false;
    while !run.join("metrics.csv").is_file() {
        if !waited {
            println!("{}  waiting for {} to start", stamp(), run.display());
            waited = true;
        }
        thread::sleep(POLL);
    }
    let mut last_print = f64::NEG_INFINITY;
    let mut last_name = "";
    loop {
        let now = crate::now();
        let state = status::read(run, now);
        if state.name == "unknown" {
            println!("{}  {}", stamp(), state.detail);
            return (NO_STATUS, state);
        }
        let code = match state.name {
            "finished" => Some(FINISHED),
            "failed" => Some(FAILED),
            "stalled" => Some(STALLED),
            "nan" => Some(NAN),
            "killed" => Some(KILLED),
            "error" => Some(LOG_ERROR),
            _ => None,
        };
        if code.is_some() || state.name != last_name || now - last_print >= every {
            println!("{}  {}", stamp(), line(run, &state, now));
            last_print = now;
            last_name = state.name;
        }
        if let Some(code) = code {
            return (code, state);
        }
        thread::sleep(POLL);
    }
}

/// Runs the `--exec` command through the shell, with the outcome in its environment.
fn run_hook(command: &str, run: &Path, state: &State, code: i32) {
    let mut shell = if cfg!(windows) {
        let mut c = std::process::Command::new("cmd");
        c.arg("/C").arg(command);
        c
    } else {
        let mut c = std::process::Command::new("sh");
        c.arg("-c").arg(command);
        c
    };
    let id = {
        let name = |p: Option<&Path>| p.and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        format!("{}/{}", name(run.parent()), name(Some(run)))
    };
    shell
        .env("ALAG_RUN", run)
        .env("ALAG_ID", id)
        .env("ALAG_STATE", state.name)
        .env("ALAG_DETAIL", &state.detail)
        .env("ALAG_STEP", state.step.map_or(String::new(), |s| format!("{}", s as u64)))
        .env("ALAG_CODE", code.to_string());
    if let Err(error) = shell.status() {
        eprintln!("error: couldn't run --exec command: {error}");
    }
}

fn stamp() -> String {
    let now = crate::now();
    status::clock(now, now)
}

/// One line such as "running · step 4,200 of 10,000 · loss 0.41 · ETA 3:42 pm".
pub fn line(run: &Path, state: &State, now: f64) -> String {
    let headline = match state.name {
        "running" | "finished" => state.name.to_string(),
        name => format!("{}: {}", name.to_uppercase(), state.detail),
    };
    let mut parts = vec![headline];
    if let Some(step) = state.step {
        parts.push(match state.total {
            Some(total) => format!("step {} of {}", thousands(step), thousands(total)),
            None => format!("step {}", thousands(step)),
        });
    }
    parts.extend(latest_values(run));
    if let Some(eta) = state.eta {
        parts.push(format!("ETA {}", status::clock(eta, now)));
    }
    parts.join(" · ")
}

pub(crate) fn thousands(n: f64) -> String {
    let digits = format!("{}", n.max(0.0) as u64);
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The latest value of up to three metrics, losses and accuracies first.
fn latest_values(run: &Path) -> Vec<String> {
    let Ok(text) = read_tail(&run.join("metrics.csv"), 64 * 1024) else { return vec![] };
    let mut latest: Vec<(String, String)> = Vec::new();
    for line in text.lines().rev() {
        let fields: Vec<&str> = line.rsplitn(2, ',').collect();
        let (Some(value), Some(rest)) = (fields.first(), fields.get(1)) else { continue };
        let Some((_, metric)) = rest.split_once(',').and_then(|(_, r)| r.split_once(',')) else { continue };
        let metric = metric.trim_matches('"');
        if metric.starts_with("system/") || metric == "metric" || latest.iter().any(|(m, _)| m == metric) {
            continue;
        }
        latest.push((metric.to_string(), value.to_string()));
    }
    let rank = |m: &str| if m.contains("loss") { 0 } else if m.contains("acc") { 1 } else { 2 };
    latest.sort_by_key(|(m, _)| rank(m));
    latest
        .into_iter()
        .take(3)
        .map(|(m, v)| format!("{m} {}", v.parse::<f64>().map_or(v.clone(), short)))
        .collect()
}

pub(crate) fn short(v: f64) -> String {
    if v != 0.0 && (v.abs() >= 1e6 || v.abs() < 1e-3) {
        format!("{v:.2e}")
    } else {
        let text = format!("{:.4}", v);
        let text = text.trim_end_matches('0').trim_end_matches('.');
        text.to_string()
    }
}

pub(crate) fn read_tail(path: &Path, bytes: u64) -> std::io::Result<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path)?;
    let size = file.seek(SeekFrom::End(0))?;
    file.seek(SeekFrom::Start(size.saturating_sub(bytes)))?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    // Drop a possibly cut first line and an unfinished last one.
    let start = if size > bytes { text.find('\n').map_or(0, |i| i + 1) } else { 0 };
    let end = text.rfind('\n').map_or(start, |i| i + 1).max(start);
    Ok(text[start..end].to_string())
}

/// Checks that a run logged each kind of record in `expect`, such as after a
/// short smoke run. Returns the exit code: 0 if all were there, 1 if not.
pub fn check(run: &Path, expect: &[String]) -> i32 {
    if !run.join("metrics.csv").is_file() {
        println!("✗ {} isn't an ALAG run", run.display());
        return 1;
    }
    let events = fs::read_to_string(run.join("events.jsonl")).unwrap_or_default();
    let kinds: Vec<String> = events
        .lines()
        .filter_map(crate::json::parse)
        .filter_map(|e| e.get("kind").str().map(str::to_string))
        .collect();
    // metrics.csv always has its header line; the other files start empty.
    let lines_in = |name: &str| fs::read_to_string(run.join(name)).map_or(0, |t| t.lines().count());
    let has_lines = |name: &str| lines_in(name) > usize::from(name == "metrics.csv");
    let mut missing = 0;
    for item in expect {
        let (found, what) = match item.as_str() {
            "metrics" => (has_lines("metrics.csv"), "scalar values".to_string()),
            "images" => (!crate::image_list(run).is_empty(), "images".into()),
            "samples" => (has_lines("samples.jsonl"), "text samples".into()),
            "events" => (kinds.iter().any(|k| k == "event" || k == "text"), "events".into()),
            "checkpoints" => (kinds.iter().any(|k| k == "checkpoint"), "checkpoints".into()),
            "record" => (run.join("run.json").is_file(), "a run record".into()),
            "finished" => {
                let state = status::read(run, crate::now());
                (state.name == "finished", format!("finished (it's {})", state.name))
            }
            metric if metric.starts_with("metric:") => {
                let name = &metric["metric:".len()..];
                let text = fs::read_to_string(run.join("metrics.csv")).unwrap_or_default();
                (text.lines().any(|l| l.split(',').nth(2).is_some_and(|m| m.trim_matches('"') == name)), format!("metric {name}"))
            }
            sample if sample.starts_with("sample:") => {
                let kind = &sample["sample:".len()..];
                let text = fs::read_to_string(run.join("samples.jsonl")).unwrap_or_default();
                (text.lines().filter_map(crate::json::parse).any(|s| s.get("kind").str() == Some(kind)), format!("samples of kind {kind}"))
            }
            other => {
                println!("? unknown check {other:?}");
                missing += 1;
                continue;
            }
        };
        println!("{} {what}", if found { "✓" } else { "✗" });
        missing += usize::from(!found);
    }
    i32::from(missing > 0)
}
