//! Reads a run's `status.json` and decides what state the run is in.
//!
//! The logger only records facts: when the process last showed a heartbeat,
//! when the training code last called `log()`, the first NaN. Whether that adds
//! up to "stalled" or "killed" is decided here, so the viewer, the export and
//! `alag watch` all agree.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// The logger writes a heartbeat every 5 seconds. Six missed ones means the
/// process is gone: killed, out of memory, or the machine went down.
pub const KILLED_AFTER: f64 = 30.0;
/// Without `stall_after`, a run is stalled after 10 minutes without `log()`,
/// or 20 of its usual gaps between calls if that's longer.
const STALL_MIN: f64 = 600.0;
const STALL_GAPS: f64 = 20.0;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    List(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    pub fn get(&self, key: &str) -> &Json {
        static NULL: Json = Json::Null;
        match self {
            Json::Obj(map) => map.get(key).unwrap_or(&NULL),
            _ => &NULL,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }
}

/// A small JSON parser, enough for the files the logger writes.
pub fn parse(text: &str) -> Option<Json> {
    let mut parser = Parser { bytes: text.as_bytes(), at: 0 };
    let value = parser.value()?;
    parser.space();
    (parser.at == parser.bytes.len()).then_some(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.bytes.get(self.at).is_some_and(|b| b.is_ascii_whitespace()) {
            self.at += 1;
        }
    }
    fn eat(&mut self, word: &str) -> bool {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Option<Json> {
        self.space();
        match *self.bytes.get(self.at)? {
            b'{' => {
                self.at += 1;
                let mut map = BTreeMap::new();
                self.space();
                if self.eat("}") {
                    return Some(Json::Obj(map));
                }
                loop {
                    self.space();
                    let Json::Str(key) = self.string()? else { return None };
                    self.space();
                    if !self.eat(":") {
                        return None;
                    }
                    map.insert(key, self.value()?);
                    self.space();
                    if self.eat("}") {
                        return Some(Json::Obj(map));
                    }
                    if !self.eat(",") {
                        return None;
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut list = Vec::new();
                self.space();
                if self.eat("]") {
                    return Some(Json::List(list));
                }
                loop {
                    list.push(self.value()?);
                    self.space();
                    if self.eat("]") {
                        return Some(Json::List(list));
                    }
                    if !self.eat(",") {
                        return None;
                    }
                }
            }
            b'"' => self.string(),
            b't' if self.eat("true") => Some(Json::Bool(true)),
            b'f' if self.eat("false") => Some(Json::Bool(false)),
            b'n' if self.eat("null") => Some(Json::Null),
            // Python writes these for float("nan") and float("inf").
            b'N' if self.eat("NaN") => Some(Json::Num(f64::NAN)),
            b'I' if self.eat("Infinity") => Some(Json::Num(f64::INFINITY)),
            _ => {
                let start = self.at;
                if self.eat("-Infinity") {
                    return Some(Json::Num(f64::NEG_INFINITY));
                }
                while self
                    .bytes
                    .get(self.at)
                    .is_some_and(|b| b.is_ascii_digit() || b"+-.eE".contains(b))
                {
                    self.at += 1;
                }
                std::str::from_utf8(&self.bytes[start..self.at]).ok()?.parse().ok().map(Json::Num)
            }
        }
    }
    fn string(&mut self) -> Option<Json> {
        if !self.eat("\"") {
            return None;
        }
        let mut out = String::new();
        loop {
            let start = self.at;
            while self.bytes.get(self.at).is_some_and(|&b| b != b'"' && b != b'\\') {
                self.at += 1;
            }
            out.push_str(std::str::from_utf8(&self.bytes[start..self.at]).ok()?);
            match *self.bytes.get(self.at)? {
                b'"' => {
                    self.at += 1;
                    return Some(Json::Str(out));
                }
                _ => {
                    self.at += 1;
                    let escape = *self.bytes.get(self.at)?;
                    self.at += 1;
                    match escape {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xd800..0xdc00).contains(&code) && self.eat("\\u") {
                                let low = self.hex4()?;
                                code = 0x10000 + ((code - 0xd800) << 10) + (low.wrapping_sub(0xdc00) & 0x3ff);
                            }
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        other => out.push(other as char),
                    }
                }
            }
        }
    }
    fn hex4(&mut self) -> Option<u32> {
        let digits = std::str::from_utf8(self.bytes.get(self.at..self.at + 4)?).ok()?;
        self.at += 4;
        u32::from_str_radix(digits, 16).ok()
    }
}

/// What a run is doing, as far as its files can tell.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// running, stalled, nan, error, killed, failed, finished, or unknown
    /// for a run logged before ALAG had status files.
    pub name: &'static str,
    pub detail: String,
    /// The step the run is at, and the step it will end at, if it said.
    pub step: Option<f64>,
    pub total: Option<f64>,
    /// When the run should finish, as Unix time.
    pub eta: Option<f64>,
    /// Whether the process was still showing signs of life.
    pub alive: bool,
}

pub fn read(dir: &Path, now: f64) -> State {
    match fs::read_to_string(dir.join("status.json")).ok().and_then(|t| parse(&t)) {
        Some(status) => decide(&status, now),
        None => State {
            name: "unknown",
            detail: "no status.json: logged with ALAG older than 0.2.0".into(),
            step: None,
            total: None,
            eta: None,
            alive: false,
        },
    }
}

pub fn decide(status: &Json, now: f64) -> State {
    let step = status.get("step").num();
    let total = status.get("total_steps").num();
    let heartbeat = status.get("heartbeat").num().unwrap_or(0.0);
    let started = status.get("started").num().unwrap_or(heartbeat);
    let nan = status.get("nan");
    let nan_text = (!nan.is_null()).then(|| {
        format!(
            "{} was {} at step {}",
            nan.get("metric").str().unwrap_or("a metric"),
            nan.get("value").str().unwrap_or("NaN"),
            nan.get("step").num().map_or("?".into(), |s| format!("{s}"))
        )
    });
    let mut state = State { name: "running", detail: String::new(), step, total, eta: None, alive: false };

    match status.get("state").str() {
        Some("finished") => {
            state.name = if nan_text.is_some() { "nan" } else { "finished" };
            state.detail = nan_text.map_or("finished".into(), |t| format!("finished, but {t}"));
            return state;
        }
        Some("failed") => {
            state.name = "failed";
            let error = status.get("error").str().unwrap_or("");
            state.detail = error.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("failed").trim().into();
            return state;
        }
        _ => {}
    }

    let silent = now - heartbeat;
    if silent > KILLED_AFTER {
        state.name = "killed";
        state.detail = format!("no heartbeat for {}: killed, or the machine stopped", duration(silent));
        return state;
    }
    state.alive = true;
    if let (Some(total), Some(step), Some(speed)) = (total, step, status.get("steps_per_second").num()) {
        if speed > 0.0 && total > step {
            state.eta = Some(heartbeat + (total - step) / speed);
        }
    }
    if let Some(text) = nan_text {
        state.name = "nan";
        state.detail = text;
        return state;
    }
    if let Some(error) = status.get("log_error").str() {
        state.name = "error";
        state.detail = format!("can't write logs: {error}");
        return state;
    }
    let limit = status.get("stall_after").num().unwrap_or_else(|| {
        status.get("log_interval").num().map_or(STALL_MIN, |gap| (gap * STALL_GAPS).max(STALL_MIN))
    });
    let quiet = now - status.get("last_log").num().unwrap_or(started);
    if quiet > limit {
        state.name = "stalled";
        state.detail = format!("no log() for {}, still alive", duration(quiet));
    } else {
        state.detail = "running".into();
    }
    state
}

/// The state as a JSON object, for the viewer.
pub fn to_json(state: &State) -> String {
    let num = |v: Option<f64>| v.filter(|n| n.is_finite()).map_or("null".to_string(), |n| format!("{n}"));
    format!(
        r#"{{"name":"{}","detail":{},"step":{},"total":{},"eta":{},"alive":{}}}"#,
        state.name,
        crate::quote(&state.detail),
        num(state.step),
        num(state.total),
        num(state.eta),
        state.alive
    )
}

pub fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m {:02}s", s / 60, s % 60),
        _ => format!("{}h {:02}m", s / 3600, s % 3600 / 60),
    }
}

#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    rest: [u64; 4], // glibc and macOS add a zone offset and name
}

#[cfg(unix)]
fn local(t: i64) -> Option<Tm> {
    extern "C" {
        fn localtime_r(t: *const i64, out: *mut Tm) -> *mut Tm;
    }
    let mut out = Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0, rest: [0; 4] };
    // SAFETY: both pointers are valid for the call, and `out` has room for every field.
    let ok = unsafe { !localtime_r(&t, &mut out).is_null() };
    ok.then_some(out)
}

#[cfg(windows)]
fn local(t: i64) -> Option<Tm> {
    extern "C" {
        fn _localtime64(t: *const i64) -> *const [i32; 9];
    }
    // SAFETY: the result points to the C runtime's static struct tm, whose first
    // nine fields are ints; they are copied out at once.
    let f = unsafe { _localtime64(&t).as_ref()? };
    Some(Tm { sec: f[0], min: f[1], hour: f[2], mday: f[3], mon: f[4], year: f[5], wday: f[6], yday: f[7], isdst: f[8], rest: [0; 4] })
}

#[cfg(not(any(unix, windows)))]
fn local(_: i64) -> Option<Tm> {
    None
}

/// A local clock time such as "3:42 pm", with the day added when it isn't today.
pub fn clock(at: f64, now: f64) -> String {
    let (Some(time), Some(today)) = (local(at as i64), local(now as i64)) else {
        return format!("in {}", duration(at - now));
    };
    let hour = match time.hour % 12 {
        0 => 12,
        h => h,
    };
    let half = if time.hour < 12 { "am" } else { "pm" };
    let text = format!("{hour}:{:02} {half}", time.min);
    if (time.year, time.yday) == (today.year, today.yday) {
        return text;
    }
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    if (at - now).abs() < 6.0 * 86400.0 {
        format!("{} {text}", DAYS[time.wday.rem_euclid(7) as usize])
    } else {
        format!("{} {} {text}", MONTHS[time.mon.rem_euclid(12) as usize], time.mday)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(text: &str) -> Json {
        parse(text).unwrap()
    }

    #[test]
    fn parses_what_python_writes() {
        let value = status(r#"{"a": [1, -2.5e3, true, null], "b": "x\"é\n", "c": NaN, "d": {}}"#);
        assert_eq!(value.get("a"), &Json::List(vec![Json::Num(1.0), Json::Num(-2500.0), Json::Bool(true), Json::Null]));
        assert_eq!(value.get("b").str(), Some("x\"é\n"));
        assert!(value.get("c").num().unwrap().is_nan());
        assert!(parse("{\"a\": 1,}").is_none());
        assert!(parse("[1] x").is_none());
    }

    #[test]
    fn decides_the_state() {
        let now = 10_000.0;
        let running = r#"{"state": "running", "started": 9000, "heartbeat": 9998, "last_log": 9990, "step": 50,
            "total_steps": 150, "steps_per_second": 2, "log_interval": 0.5, "nan": null, "log_error": null, "stall_after": null}"#;
        let state = decide(&status(running), now);
        assert_eq!((state.name, state.alive, state.eta), ("running", true, Some(9998.0 + 50.0)));

        let stalled = running.replace("\"last_log\": 9990", "\"last_log\": 9000");
        assert_eq!(decide(&status(&stalled), now).name, "stalled");
        let patient = stalled.replace("\"stall_after\": null", "\"stall_after\": 5000");
        assert_eq!(decide(&status(&patient), now).name, "running");

        let killed = running.replace("\"heartbeat\": 9998", "\"heartbeat\": 9900");
        let state = decide(&status(&killed), now);
        assert_eq!((state.name, state.alive), ("killed", false));

        let nan = running.replace("\"nan\": null", r#""nan": {"metric": "loss", "step": 40, "value": "nan"}"#);
        assert_eq!(decide(&status(&nan), now).detail, "loss was nan at step 40");
        let error = running.replace("\"log_error\": null", r#""log_error": "OSError: disk full""#);
        assert_eq!(decide(&status(&error), now).name, "error");

        let failed = r#"{"state": "failed", "heartbeat": 1, "error": "Traceback...\nValueError: bad batch\n"}"#;
        let state = decide(&status(failed), now);
        assert_eq!((state.name, state.detail.as_str()), ("failed", "ValueError: bad batch"));
        assert_eq!(decide(&status(r#"{"state": "finished", "heartbeat": 1}"#), now).name, "finished");
    }

    #[test]
    fn formats_durations_and_clock_times() {
        assert_eq!(duration(42.0), "42s");
        assert_eq!(duration(125.0), "2m 05s");
        assert_eq!(duration(3_725.0), "1h 02m");
        let now = 1_765_000_000.0;
        let text = clock(now + 60.0, now);
        assert!(text.ends_with(" am") || text.ends_with(" pm"), "{text}");
        assert!(clock(now + 30.0 * 86400.0, now).split(' ').count() == 4);
    }
}
