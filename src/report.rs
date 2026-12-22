//! `alag status` and `alag show`: what runs are doing, for people and for
//! scripts. The JSON here is also what `/api/status` and `/api/show` return.
//!
//! Schema 1: fields may be added, but are never renamed or removed.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};

use crate::json::{self, num, obj, text, Json};
use crate::runs::{self, Run};
use crate::series::{self, RunData};
use crate::status;
use crate::watch::{read_tail, short, thousands};

pub const SCHEMA: f64 = 1.0;
/// How much of the end of metrics.csv `alag status` reads for latest values.
const TAIL: u64 = 256 * 1024;

fn header(now: f64) -> Vec<(String, Json)> {
    vec![
        ("schema".into(), Json::Num(SCHEMA)),
        ("alag".into(), text(env!("CARGO_PKG_VERSION"))),
        ("now".into(), Json::Num(now)),
    ]
}

fn read_json(path: &Path) -> Json {
    fs::read_to_string(path).ok().and_then(|t| json::parse(&t)).unwrap_or(Json::Null)
}

/// The last value of each metric in the end of metrics.csv.
fn latest(dir: &Path) -> BTreeMap<String, series::Point> {
    let mut found = BTreeMap::new();
    if let Ok(tail) = read_tail(&dir.join("metrics.csv"), TAIL) {
        for line in tail.lines() {
            if let Some((step, _, metric, value)) = series::parse_row(line) {
                found.insert(metric, series::Point { step, value });
            }
        }
    }
    found
}

/// One run's status, as `alag status --json` lists it.
pub fn entry(run: &Run, now: f64) -> Json {
    let raw = read_json(&run.dir.join("status.json"));
    let state = &run.state;
    let progress = match (state.step, state.total) {
        (Some(step), Some(total)) if total > 0.0 => Some((step / total).min(1.0)),
        _ => None,
    };
    let latest = latest(&run.dir)
        .into_iter()
        .map(|(metric, p)| (metric, series::point_json(Some(p))))
        .collect();
    let field = |key: &str| raw.get(key).clone();
    let tags = run.meta.get("tags").clone();
    let mut map: BTreeMap<String, Json> = BTreeMap::new();
    for (key, value) in [
        ("id", text(run.id())),
        ("group", text(&run.group)),
        ("experiment", text(&run.name)),
        ("path", text(run.dir.to_string_lossy())),
        ("state", text(state.name)),
        ("detail", text(&state.detail)),
        ("alive", Json::Bool(state.alive)),
        ("step", num(state.step)),
        ("total_steps", num(state.total)),
        ("progress", num(progress)),
        ("eta", num(state.eta)),
        ("eta_text", state.eta.map_or(Json::Null, |eta| text(status::clock(eta, now)))),
        ("steps_per_second", field("steps_per_second")),
        ("started", field("started")),
        ("last_log", field("last_log")),
        ("heartbeat", field("heartbeat")),
        ("ended", field("ended")),
        ("last_active", Json::Num(run.last_active(now))),
        ("host", field("host")),
        ("pid", field("pid")),
        ("nan", field("nan")),
        ("error", field("error")),
        ("peak_ram_gb", field("peak_ram_gb")),
        ("ram_total_gb", field("ram_total_gb")),
        ("tags", if tags.is_null() { Json::List(vec![]) } else { tags }),
        ("archived", Json::Bool(run.archived())),
        ("latest", Json::Obj(latest)),
    ] {
        map.insert(key.to_string(), value);
    }
    Json::Obj(map)
}

pub struct Filter {
    pub all: bool,
    pub live: bool,
    pub query: Option<crate::search::Query>,
}

pub fn status_json(roots: &[PathBuf], filter: &Filter, now: f64) -> Json {
    let mut found: Vec<Run> = roots.iter().flat_map(|root| runs::find(root, now)).collect();
    found.retain(|run| (filter.all || !run.archived()) && (!filter.live || run.state.alive));
    if let Some(query) = &filter.query {
        found.retain(|run| crate::search::Facts::new(run).match_query(query));
    }
    found.sort_by(|a, b| a.age.cmp(&b.age).then_with(|| a.id().cmp(&b.id())));
    let mut out = header(now);
    out.push(("roots".into(), Json::List(roots.iter().map(|r| text(r.to_string_lossy())).collect())));
    out.push(("runs".into(), Json::List(found.iter().map(|run| entry(run, now)).collect())));
    strict(Json::Obj(out.into_iter().collect()))
}

/// Lines such as "ratio/run-3  running  step 4,200 of 10,000 (42%) · ETA 3:42 pm · loss 0.41".
pub fn status_text(report: &Json) -> String {
    let now = report.get("now").num().unwrap_or_else(crate::now);
    let runs = report.get("runs").list();
    if runs.is_empty() {
        return "No runs found.".into();
    }
    let width = runs.iter().filter_map(|r| r.get("id").str()).map(|id| id.chars().count()).max().unwrap_or(0);
    runs.iter()
        .map(|run| {
            let id = run.get("id").str().unwrap_or("?");
            let pad = " ".repeat(width.saturating_sub(id.chars().count()));
            format!("{id}{pad}  {}", describe(run, now))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn describe(run: &Json, now: f64) -> String {
    let name = run.get("state").str().unwrap_or("unknown");
    let detail = run.get("detail").str().unwrap_or("");
    let label = match name {
        "running" | "finished" | "unknown" => name.to_string(),
        other => other.to_uppercase(),
    };
    let mut parts = Vec::new();
    match name {
        "running" | "finished" => {}
        "unknown" => parts.push("no status: logged before ALAG 0.2.0".into()),
        _ => parts.push(detail.to_string()),
    }
    if let Some(step) = run.get("step").num() {
        parts.push(match run.get("total_steps").num() {
            Some(total) if name == "running" => {
                format!("step {} of {} ({:.0}%)", thousands(step), thousands(total), 100.0 * step / total.max(1.0))
            }
            Some(total) => format!("step {} of {}", thousands(step), thousands(total)),
            None => format!("step {}", thousands(step)),
        });
    }
    if !run.get("alive").truthy() {
        let ended = run.get("ended").num().or_else(|| run.get("last_active").num()).unwrap_or(now);
        parts.push(format!("{} ago", status::duration(now - ended)));
    }
    if let Some(eta) = run.get("eta_text").str() {
        parts.push(format!("ETA {eta}"));
    }
    let mut values: Vec<(&String, &Json)> = run
        .get("latest")
        .obj()
        .map(|m| m.iter().filter(|(k, _)| !k.starts_with("system/")).collect())
        .unwrap_or_default();
    let rank = |m: &str| if m.contains("loss") { 0 } else if m.contains("acc") { 1 } else { 2 };
    values.sort_by_key(|(m, _)| rank(m));
    for (metric, point) in values.into_iter().take(3) {
        // A null value was NaN or infinite: the strict JSON can't say which.
        let value = point.get("value").num().map_or_else(|| "NaN".to_string(), short);
        parts.push(format!("{metric} {value}"));
    }
    let width = 9;
    format!("{label:<width$} {}", parts.join(" · ")).trim_end().to_string()
}

/// Everything about one run, for `alag show`.
pub fn show_json(run: &Run, curve: Option<(&str, usize)>, now: f64) -> Json {
    let dir = &run.dir;
    let layout = read_json(&dir.parent().unwrap_or(dir).join("layout.json"));
    let data = RunData::load(&dir.join("metrics.csv")).unwrap_or_default();

    let mut metrics = BTreeMap::new();
    for (name, column) in &data.metrics {
        let s = series::summarize(column);
        let goal = layout.get("goals").get(name).str().filter(|g| *g == "min" || *g == "max").or_else(|| series::guess_goal(name));
        let best = match goal {
            Some("min") => s.min,
            Some("max") => s.max,
            _ => None,
        };
        metrics.insert(
            name.clone(),
            obj([
                ("count", Json::Num(s.count as f64)),
                ("goal", goal.map_or(Json::Null, text)),
                ("first", series::point_json(s.first)),
                ("last", series::point_json(s.last)),
                ("min", series::point_json(s.min)),
                ("max", series::point_json(s.max)),
                ("best", series::point_json(best)),
                ("trend", num(s.trend)),
            ]),
        );
    }

    let events: Vec<Json> = fs::read_to_string(dir.join("events.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(json::parse)
        .collect();
    let last = |items: Vec<Json>, n: usize| Json::List(items[items.len().saturating_sub(n)..].to_vec());
    let checkpoints: Vec<Json> = events.iter().filter(|e| e.get("kind").str() == Some("checkpoint")).cloned().collect();

    let mut counts: BTreeMap<String, Json> = BTreeMap::new();
    let mut wrong: BTreeMap<String, Json> = BTreeMap::new();
    for sample in fs::read_to_string(dir.join("samples.jsonl")).unwrap_or_default().lines().filter_map(json::parse) {
        let kind = sample.get("kind").str().unwrap_or("").to_string();
        let bump = |map: &mut BTreeMap<String, Json>| {
            let n = map.get(&kind).and_then(Json::num).unwrap_or(0.0);
            map.insert(kind.clone(), Json::Num(n + 1.0));
        };
        bump(&mut counts);
        if !sample.get("wrong").list().is_empty() {
            bump(&mut wrong);
        }
    }

    let images = crate::image_list(dir);
    let mut names: Vec<String> = images.iter().map(|i| i.name.clone()).collect();
    names.dedup();

    let record = read_json(&dir.join("run.json"));
    let sessions = record.get("sessions").list();
    let record = match sessions.last() {
        Some(last) => {
            let mut map = last.obj().cloned().unwrap_or_default();
            map.remove("packages");
            map.insert("sessions".into(), Json::Num(sessions.len() as f64));
            map.insert("packages".into(), last.get("packages").clone());
            Json::Obj(map)
        }
        None => Json::Null,
    };

    let files: BTreeMap<String, Json> = ["metrics.csv", "events.jsonl", "samples.jsonl", "histograms.jsonl", "run.json", "config.json", "meta.json", "status.json"]
        .iter()
        .filter_map(|name| fs::metadata(dir.join(name)).ok().map(|m| (name.to_string(), Json::Num(m.len() as f64))))
        .collect();

    let mut out = header(now);
    out.extend([
        ("id".into(), text(run.id())),
        ("path".into(), text(dir.to_string_lossy())),
        ("status".into(), entry(run, now)),
        ("config".into(), read_json(&dir.join("config.json"))),
        ("meta".into(), obj([
            ("tags", run.meta.get("tags").clone()),
            ("note", run.meta.get("note").clone()),
            ("archived", Json::Bool(run.archived())),
        ])),
        ("record".into(), record),
        ("metrics".into(), Json::Obj(metrics)),
        ("events".into(), last(events.clone(), 20)),
        ("checkpoints".into(), last(checkpoints, 5)),
        ("samples".into(), obj([("counts", Json::Obj(counts)), ("wrong", Json::Obj(wrong))])),
        ("images".into(), obj([("count", Json::Num(images.len() as f64)), ("names", Json::List(names.into_iter().map(text).collect()))])),
        ("files".into(), Json::Obj(files)),
    ]);
    if let Some((metric, points)) = curve {
        let value = match data.metrics.get(metric) {
            Some(c) if !c.step.is_empty() => {
                let (steps, values) = averaged(c, points.max(1));
                obj([
                    ("metric", text(metric)),
                    ("step", Json::List(steps.into_iter().map(Json::Num).collect())),
                    ("value", Json::List(values.into_iter().map(series::finite_or_null).collect())),
                ])
            }
            _ => obj([("metric", text(metric)), ("error", text("no such metric"))]),
        };
        out.push(("curve".into(), value));
    }
    strict(Json::Obj(out.into_iter().collect()))
}

/// The curve in `points` equal stretches of steps: each stretch's last step
/// and the mean of its finite values. Short curves come back whole.
fn averaged(c: &series::Column, points: usize) -> (Vec<f64>, Vec<f64>) {
    let mut order: Vec<usize> = (0..c.step.len()).collect();
    if c.unsorted {
        order.sort_by(|&a, &b| c.step[a].total_cmp(&c.step[b]));
    }
    if order.len() <= points {
        return (order.iter().map(|&i| c.step[i]).collect(), order.iter().map(|&i| c.value[i]).collect());
    }
    let (lo, hi) = (c.step[order[0]], c.step[order[order.len() - 1]]);
    let width = (hi - lo) / points as f64;
    let (mut steps, mut values) = (Vec::new(), Vec::new());
    let (mut slot, mut sum, mut n, mut last) = (usize::MAX, 0.0, 0usize, 0.0);
    let flush = |sum: f64, n: usize, last: f64, steps: &mut Vec<f64>, values: &mut Vec<f64>| {
        steps.push(last);
        values.push(if n > 0 { sum / n as f64 } else { f64::NAN });
    };
    for i in order {
        let here = if width > 0.0 { (((c.step[i] - lo) / width) as usize).min(points - 1) } else { 0 };
        if here != slot && slot != usize::MAX {
            flush(sum, n, last, &mut steps, &mut values);
            (sum, n) = (0.0, 0);
        }
        slot = here;
        last = c.step[i];
        if c.value[i].is_finite() {
            sum += c.value[i];
            n += 1;
        }
    }
    flush(sum, n, last, &mut steps, &mut values);
    (steps, values)
}

/// Scripts and agents read this with any JSON parser, and most reject NaN
/// and Infinity, so those become null.
fn strict(value: Json) -> Json {
    match value {
        Json::Num(n) if !n.is_finite() => Json::Null,
        Json::List(items) => Json::List(items.into_iter().map(strict).collect()),
        Json::Obj(map) => Json::Obj(map.into_iter().map(|(k, v)| (k, strict(v))).collect()),
        other => other,
    }
}

pub fn show_text(report: &Json) -> String {
    let now = report.get("now").num().unwrap_or_else(crate::now);
    let status = report.get("status");
    let mut out = vec![format!("{}  {}", report.get("id").str().unwrap_or("?"), describe(status, now))];
    let record = report.get("record");
    if let Some(command) = record.get("command").list().iter().map(|w| w.str().map(str::to_string)).collect::<Option<Vec<_>>>() {
        if !command.is_empty() {
            out.push(format!("command  {}", command.join(" ")));
        }
    }
    if let Some(commit) = record.get("git").get("commit").str() {
        let dirty = if record.get("git").get("dirty").truthy() { " + uncommitted changes" } else { "" };
        out.push(format!("git      {}{dirty}", &commit[..commit.len().min(12)]));
    }
    if let Some(host) = record.get("host").str() {
        out.push(format!("host     {host}"));
    }
    if let Some(tags) = report.get("meta").get("tags").list().iter().map(Json::str).collect::<Option<Vec<_>>>() {
        if !tags.is_empty() {
            out.push(format!("tags     {}", tags.join(", ")));
        }
    }
    if let Some(metrics) = report.get("metrics").obj() {
        out.push(String::new());
        let width = metrics.keys().map(|k| k.chars().count()).max().unwrap_or(0);
        for (name, m) in metrics {
            let pad = " ".repeat(width - name.chars().count());
            let point = |key: &str| {
                let p = m.get(key);
                p.get("value").num().map(|v| format!("{} @ {}", short(v), thousands(p.get("step").num().unwrap_or(0.0))))
            };
            let mut parts = vec![format!("last {}", point("last").unwrap_or_else(|| "–".into()))];
            if let Some(best) = point("best") {
                parts.push(format!("best {best}"));
            }
            if let Some(trend) = m.get("trend").num() {
                parts.push(format!("trend {:+.1}%", trend * 100.0));
            }
            out.push(format!("  {name}{pad}  {}", parts.join(" · ")));
        }
    }
    let events = report.get("events").list();
    if !events.is_empty() {
        out.push(String::new());
        for e in events.iter().rev().take(5).rev() {
            out.push(format!(
                "  {}  step {}  {} {}",
                e.get("time").num().map_or("?".into(), |t| status::clock(t, now)),
                thousands(e.get("step").num().unwrap_or(0.0)),
                e.get("kind").str().unwrap_or(""),
                e.get("name").str().unwrap_or("")
            ));
        }
    }
    if let Some(curve) = report.get("curve").obj() {
        out.push(String::new());
        let steps = curve.get("step").map(Json::list).unwrap_or(&[]);
        let values = curve.get("value").map(Json::list).unwrap_or(&[]);
        out.push(format!("  {}:", curve.get("metric").and_then(Json::str).unwrap_or("?")));
        for (s, v) in steps.iter().zip(values) {
            out.push(format!("    {:>12}  {}", thousands(s.num().unwrap_or(0.0)), v.num().map_or("–".into(), short)));
        }
    }
    out.join("\n")
}

/// The file listing every logs folder the logger has written to on this machine.
pub fn registry_file() -> Option<PathBuf> {
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("alag").join("roots"));
    }
    if let Some(data) = std::env::var_os("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(data).join("alag").join("roots"));
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share/alag/roots"))
}

pub fn registered_roots() -> Vec<PathBuf> {
    let text = registry_file().and_then(|f| fs::read_to_string(f).ok()).unwrap_or_default();
    let mut roots: Vec<PathBuf> = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(PathBuf::from).filter(|p| p.is_dir()).collect();
    roots.dedup();
    roots
}

/// Fetches `path` from another machine's `alag --host` server, using the link it printed.
pub fn fetch(link: &str, path: &str) -> Result<String, String> {
    let rest = link.strip_prefix("http://").ok_or("the link must start with http://")?;
    let (address, tail) = rest.split_once('/').unwrap_or((rest, ""));
    let token = tail
        .split_once('?')
        .map_or("", |(_, q)| q)
        .split('&')
        .find_map(|pair| pair.strip_prefix("token="))
        .unwrap_or("");
    let address = if address.contains(':') && !address.ends_with(']') { address.to_string() } else { format!("{address}:6100") };
    let mut stream = TcpStream::connect(&address).map_err(|e| format!("couldn't connect to {address}: {e}"))?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(30))).ok();
    let request = format!("GET {path} HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).map_err(|e| e.to_string())?;
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply).map_err(|e| e.to_string())?;
    let reply = String::from_utf8_lossy(&reply);
    let (head, body) = reply.split_once("\r\n\r\n").ok_or("the server sent no reply")?;
    let status = head.lines().next().unwrap_or("");
    if !status.contains(" 200 ") {
        return Err(format!("{address} answered {}: {}", status.split_once(' ').map_or(status, |(_, s)| s), body.trim()));
    }
    Ok(body.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describes_runs_in_one_line() {
        let now = 10_000.0;
        let running = json::parse(r#"{"id": "g/a", "state": "running", "alive": true, "step": 4200, "total_steps": 10000,
            "eta_text": "3:42 pm", "latest": {"acc": {"step": 1, "value": 0.9}, "loss": {"step": 1, "value": 0.41}, "system/cpu_percent": {"step": 1, "value": 5}}}"#).unwrap();
        assert_eq!(describe(&running, now), "running   step 4,200 of 10,000 (42%) · ETA 3:42 pm · loss 0.41 · acc 0.9");
        let killed = json::parse(r#"{"id": "g/b", "state": "killed", "alive": false, "detail": "no heartbeat for 3m", "step": 7, "last_active": 9000, "latest": {}}"#).unwrap();
        assert_eq!(describe(&killed, now), "KILLED    no heartbeat for 3m · step 7 · 16m 40s ago");
    }

    #[test]
    fn reports_status_and_show() {
        let root = std::env::temp_dir().join(format!("alag-report-{}", std::process::id()));
        let dir = root.join("g/a");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("metrics.csv"), "step,time,metric,value\n0,100,val/loss,2\n1,101,val/loss,1\n2,102,val/loss,1.5\n").unwrap();
        fs::write(dir.join("status.json"), r#"{"state": "finished", "heartbeat": 1, "step": 2, "ended": 102}"#).unwrap();
        fs::write(dir.join("events.jsonl"), "{\"kind\": \"checkpoint\", \"name\": \"c.pt\", \"step\": 1, \"time\": 101}\n").unwrap();
        fs::write(dir.join("samples.jsonl"), "{\"kind\": \"trace\", \"wrong\": [{\"line\": 2}]}\n{\"kind\": \"trace\", \"wrong\": []}\n").unwrap();
        fs::create_dir_all(root.join("g/old")).unwrap();
        fs::write(root.join("g/old/metrics.csv"), "step,time,metric,value\n").unwrap();
        fs::write(root.join("g/old/meta.json"), r#"{"archived": 5}"#).unwrap();
        let now = crate::now();

        let report = status_json(&[root.clone()], &Filter { all: false, live: false, query: None }, now);
        assert_eq!(report.get("schema").num(), Some(1.0));
        let list = report.get("runs").list();
        assert_eq!(list.len(), 1, "archived runs are left out");
        assert_eq!(list[0].get("latest").get("val/loss").get("value").num(), Some(1.5));
        assert_eq!(status_json(&[root.clone()], &Filter { all: true, live: false, query: None }, now).get("runs").list().len(), 2);
        assert!(status_json(&[root.clone()], &Filter { all: false, live: true, query: None }, now).get("runs").list().is_empty());

        let run = runs::read_run(&dir, now).unwrap();
        let shown = show_json(&run, Some(("val/loss", 2)), now);
        let m = shown.get("metrics").get("val/loss");
        assert_eq!((m.get("goal").str(), m.get("best").get("step").num()), (Some("min"), Some(1.0)));
        assert_eq!(shown.get("checkpoints").list().len(), 1);
        assert_eq!(shown.get("samples").get("wrong").get("trace").num(), Some(1.0));
        assert_eq!(shown.get("curve").get("value").list().len(), 2);
        assert!(show_text(&shown).contains("val/loss  last 1.5 @ 2 · best 1 @ 1"));
        fs::remove_dir_all(&root).unwrap();
    }
}
