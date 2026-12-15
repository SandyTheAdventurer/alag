//! A run's metrics as columns: summaries for `alag show` and the results table,
//! and buckets for drawing long runs without sending every row.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::json::{self, Json};

#[derive(Default, Clone)]
pub struct Column {
    pub step: Vec<f64>,
    /// Seconds since the run's first row.
    pub time: Vec<f64>,
    pub value: Vec<f64>,
    /// False once a step arrives that's lower than the one before, such as
    /// test scores added later with `attach`.
    pub unsorted: bool,
}

#[derive(Default)]
pub struct RunData {
    pub metrics: BTreeMap<String, Column>,
    /// Bytes of metrics.csv read so far, always at the end of a line.
    pub offset: u64,
    pub start: Option<f64>,
    pub rows: u64,
}

impl RunData {
    pub fn load(path: &Path) -> std::io::Result<RunData> {
        let mut data = RunData::default();
        data.update(path)?;
        Ok(data)
    }

    /// Reads the rows added since the last call. The logger may be partway
    /// through a line, so anything after the last newline waits.
    pub fn update(&mut self, path: &Path) -> std::io::Result<bool> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        if size < self.offset {
            *self = RunData::default(); // the file was replaced
        }
        if size == self.offset {
            return Ok(false);
        }
        file.seek(SeekFrom::Start(self.offset))?;
        let mut bytes = Vec::with_capacity((size - self.offset) as usize);
        file.take(size - self.offset).read_to_end(&mut bytes)?;
        let complete = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        self.offset += complete as u64;
        for line in String::from_utf8_lossy(&bytes[..complete]).lines() {
            if let Some((step, time, metric, value)) = parse_row(line) {
                let start = *self.start.get_or_insert(time);
                let column = self.metrics.entry(metric).or_default();
                if column.step.last().is_some_and(|&last| step < last) {
                    column.unsorted = true;
                }
                column.step.push(step);
                column.time.push(time - start);
                column.value.push(value);
                self.rows += 1;
            }
        }
        Ok(complete > 0)
    }

    /// Bytes held, for the server's cache limit.
    pub fn bytes(&self) -> usize {
        self.metrics.iter().map(|(name, c)| name.len() + c.step.len() * 24).sum()
    }
}

/// Parsed runs kept by the server, so a chart of a long run reads only the
/// rows added since the last request. The least recently used runs are
/// dropped once the total passes the limit.
pub struct Cache {
    limit: usize,
    /// Runs used this recently stay even over the limit. Two runs bigger than
    /// the cache, compared side by side, would otherwise push each other out
    /// and be read again from disk for every chart.
    recent: Duration,
    /// A use counter, and each run with the count and time it was last used.
    runs: Mutex<(u64, Runs)>,
}

type Runs = HashMap<PathBuf, (RunData, u64, Instant)>;

impl Cache {
    pub fn new(limit_bytes: usize) -> Cache {
        Cache { limit: limit_bytes, recent: Duration::from_secs(60), runs: Mutex::new((0, HashMap::new())) }
    }

    pub fn with<R>(&self, dir: &Path, use_data: impl FnOnce(&RunData) -> R) -> std::io::Result<R> {
        let mut guard = self.runs.lock().map_err(|_| std::io::Error::other("cache lock"))?;
        let (clock, runs) = &mut *guard;
        *clock += 1;
        let path = dir.join("metrics.csv");
        let now = Instant::now();
        match runs.get_mut(dir) {
            Some((data, used, at)) => {
                data.update(&path)?;
                *used = *clock;
                *at = now;
            }
            None => {
                runs.insert(dir.to_path_buf(), (RunData::load(&path)?, *clock, now));
            }
        }
        let mut total: usize = runs.values().map(|(d, _, _)| d.bytes()).sum();
        while total > self.limit && runs.len() > 1 {
            let oldest = runs
                .iter()
                .filter(|(k, (_, _, at))| k.as_path() != dir && now.duration_since(*at) >= self.recent)
                .min_by_key(|(_, (_, used, _))| *used)
                .map(|(k, _)| k.clone());
            let Some(oldest) = oldest else { break };
            if let Some((data, _, _)) = runs.remove(&oldest) {
                total -= data.bytes();
            }
        }
        Ok(use_data(&runs[dir].0))
    }
}

/// One row of metrics.csv: step, time, metric, value. The metric is the only
/// field that can contain commas or quotes, so it's whatever lies between the
/// second comma and the last one.
pub fn parse_row(line: &str) -> Option<(f64, f64, String, f64)> {
    let (step, rest) = line.split_once(',')?;
    let (time, rest) = rest.split_once(',')?;
    let (metric, value) = rest.rsplit_once(',')?;
    let step = step.parse().ok()?; // also skips the header
    let time = time.parse().ok()?;
    let value = value.trim().parse().unwrap_or(f64::NAN);
    let metric = match metric.strip_prefix('"').and_then(|m| m.strip_suffix('"')) {
        Some(inner) => inner.replace("\"\"", "\""),
        None => metric.to_string(),
    };
    Some((step, time, metric, value))
}

#[derive(Clone, Copy)]
pub struct Point {
    pub step: f64,
    pub value: f64,
}

pub struct Summary {
    pub count: usize,
    pub first: Option<Point>,
    pub last: Option<Point>,
    pub min: Option<Point>,
    pub max: Option<Point>,
    /// Relative change from the mean of the previous tenth of the points to
    /// the mean of the last tenth: below 0 means still going down.
    pub trend: Option<f64>,
}

pub fn summarize(column: &Column) -> Summary {
    let order = sorted_order(&column.step, column.unsorted);
    let finite: Vec<Point> = order
        .iter()
        .map(|&i| Point { step: column.step[i], value: column.value[i] })
        .filter(|p| p.value.is_finite())
        .collect();
    let pick = |better: fn(f64, f64) -> bool| {
        finite.iter().copied().fold(None, |best: Option<Point>, p| match best {
            Some(b) if !better(p.value, b.value) => Some(b),
            _ => Some(p),
        })
    };
    let k = finite.len() / 10;
    let trend = (k >= 1).then(|| {
        let mean = |part: &[Point]| part.iter().map(|p| p.value).sum::<f64>() / part.len() as f64;
        let n = finite.len();
        let (prev, last) = (mean(&finite[n - 2 * k..n - k]), mean(&finite[n - k..]));
        (last - prev) / prev.abs().max(1e-12)
    });
    Summary {
        count: column.value.len(),
        first: finite.first().copied(),
        last: finite.last().copied(),
        min: pick(|a, b| a < b),
        max: pick(|a, b| a > b),
        trend,
    }
}

fn sorted_order(xs: &[f64], unsorted: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    if unsorted {
        order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]).then(a.cmp(&b)));
    }
    order
}

/// Which points to send for a chart of `[from, to]` about `count` pixels
/// wide. Each of `count` equal slices of x keeps its first, last, lowest and
/// highest point, and one non-finite point if it has any, so lines keep their
/// shape, spikes and gaps. With few enough points it keeps them all, which is
/// exact. Returns indices in x order.
pub fn thin(xs: &[f64], ys: &[f64], unsorted: bool, from: f64, to: f64, count: usize) -> Vec<usize> {
    let count = count.max(1);
    let inside: Vec<usize> = sorted_order(xs, unsorted).into_iter().filter(|&i| xs[i] >= from && xs[i] <= to).collect();
    if inside.len() <= count * 4 {
        return inside;
    }
    // An open range means "all of it": slice what's really there.
    let from = from.max(xs[inside[0]]);
    let to = to.min(xs[inside[inside.len() - 1]]);
    if to <= from {
        return inside;
    }
    let width = (to - from) / count as f64;
    let mut out = Vec::with_capacity(count * 4);
    let mut keep = |slice: &[usize]| {
        let (mut low, mut high, mut gap) = (None::<usize>, None::<usize>, None::<usize>);
        for &i in slice {
            let y = ys[i];
            if !y.is_finite() {
                gap.get_or_insert(i);
            } else {
                if !matches!(low, Some(l) if y >= ys[l]) {
                    low = Some(i);
                }
                if !matches!(high, Some(h) if y <= ys[h]) {
                    high = Some(i);
                }
            }
        }
        let mut picked = vec![slice[0], slice[slice.len() - 1]];
        picked.extend([low, high, gap].into_iter().flatten());
        // Back in the slice's own order, so lines are drawn left to right.
        let rank = |i: usize| slice.iter().position(|&j| j == i).unwrap_or(0);
        picked.sort_by_key(|&i| rank(i));
        picked.dedup();
        out.extend(picked);
    };
    let mut start = 0;
    while start < inside.len() {
        let slot = (((xs[inside[start]] - from) / width) as usize).min(count - 1);
        let mut end = start + 1;
        while end < inside.len() && (((xs[inside[end]] - from) / width) as usize).min(count - 1) == slot {
            end += 1;
        }
        keep(&inside[start..end]);
        start = end;
    }
    out
}

/// The chosen points as JSON columns, the shape the page keeps for every metric.
pub fn points_json(column: &Column, picked: &[usize]) -> Json {
    let col = |values: &[f64]| Json::List(picked.iter().map(|&i| finite_or_null(values[i])).collect());
    json::obj([
        ("count", Json::Num(column.value.len() as f64)),
        ("step", col(&column.step)),
        ("time", col(&column.time)),
        ("value", col(&column.value)),
    ])
}

pub fn finite_or_null(v: f64) -> Json {
    if v.is_finite() { Json::Num(v) } else { Json::Null }
}

pub fn point_json(p: Option<Point>) -> Json {
    p.map_or(Json::Null, |p| json::obj([("step", Json::Num(p.step)), ("value", Json::Num(p.value))]))
}

/// Whether lower or higher is better, guessed from the name like the viewer's
/// results table does. A test keeps these lists the same as the page's.
pub const LOWER: [&str; 20] = [
    "loss", "err", "error", "errors", "perplexity", "ppl", "wer", "cer", "mse", "mae", "rmse", "nll", "cost",
    "regret", "wrong", "fail", "failures", "latency", "time", "seconds",
];
pub const HIGHER: [&str; 20] = [
    "acc", "accuracy", "f1", "bleu", "rouge", "auc", "precision", "recall", "score", "reward", "return", "map",
    "iou", "dice", "em", "exact", "correct", "pass", "win", "success",
];

pub fn guess_goal(metric: &str) -> Option<&'static str> {
    let last = metric.rsplit('/').next().unwrap_or(metric).to_lowercase();
    let words: Vec<&str> = last.split(|c: char| !c.is_ascii_alphanumeric()).collect();
    if words.iter().any(|w| LOWER.contains(w)) {
        Some("min")
    } else if words.iter().any(|w| HIGHER.contains(w) || w.starts_with("acc")) {
        Some("max")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_rows_including_quoted_metrics() {
        assert!(parse_row("step,time,metric,value").is_none());
        let (step, _, metric, value) = parse_row("5,1.5,\"val,loss \"\"x\"\"\",0.25").unwrap();
        assert_eq!((step, metric.as_str(), value), (5.0, "val,loss \"x\"", 0.25));
        assert!(parse_row("1,2,loss,nan").unwrap().3.is_nan());
        assert_eq!(parse_row("1,2,loss,-inf").unwrap().3, f64::NEG_INFINITY);
    }

    #[test]
    fn updates_from_where_it_stopped() {
        let path = std::env::temp_dir().join(format!("alag-series-{}.csv", std::process::id()));
        std::fs::write(&path, "step,time,metric,value\n0,100,loss,2\n1,101,loss,1\n2,10").unwrap();
        let mut data = RunData::load(&path).unwrap();
        assert_eq!(data.metrics["loss"].value, vec![2.0, 1.0]);
        std::fs::write(&path, "step,time,metric,value\n0,100,loss,2\n1,101,loss,1\n2,102,loss,0.5\n").unwrap();
        assert!(data.update(&path).unwrap());
        assert_eq!(data.metrics["loss"].value, vec![2.0, 1.0, 0.5]);
        assert_eq!(data.metrics["loss"].time, vec![0.0, 1.0, 2.0]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn summarizes_with_steps() {
        let column = Column {
            step: (0..20).map(f64::from).collect(),
            time: vec![0.0; 20],
            value: (0..20).map(|i| if i == 7 { f64::NAN } else { 20.0 - f64::from(i) }).collect(),
            unsorted: false,
        };
        let s = summarize(&column);
        assert_eq!(s.count, 20);
        assert_eq!((s.min.unwrap().step, s.min.unwrap().value), (19.0, 1.0));
        assert_eq!(s.max.unwrap().value, 20.0);
        assert!(s.trend.unwrap() < 0.0);
    }

    #[test]
    fn cache_reads_appends_and_drops_old_runs() {
        let base = std::env::temp_dir().join(format!("alag-cache-{}", std::process::id()));
        let (a, b) = (base.join("a"), base.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("metrics.csv"), "step,time,metric,value\n0,1,loss,2\n").unwrap();
        std::fs::write(b.join("metrics.csv"), "step,time,metric,value\n0,1,loss,2\n").unwrap();
        let mut cache = Cache::new(1);
        cache.with(&a, |_| ()).unwrap();
        cache.with(&b, |_| ()).unwrap();
        assert_eq!(cache.runs.lock().unwrap().1.len(), 2, "runs in use stay, even over the limit");
        cache.recent = Duration::ZERO;
        assert_eq!(cache.with(&a, |d| d.rows).unwrap(), 1);
        std::fs::write(a.join("metrics.csv"), "step,time,metric,value\n0,1,loss,2\n1,2,loss,1\n").unwrap();
        assert_eq!(cache.with(&a, |d| d.metrics["loss"].value.clone()).unwrap(), vec![2.0, 1.0]);
        cache.with(&b, |_| ()).unwrap();
        assert_eq!(cache.runs.lock().unwrap().1.len(), 1, "over the limit, the older run is dropped");
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn thinning_keeps_extremes_gaps_and_raw_data() {
        let xs: Vec<f64> = (0..10_000).map(f64::from).collect();
        let ys: Vec<f64> = xs.iter().map(|x| match *x as i64 {
            5003 => 99.0,
            7000 => f64::NAN,
            n => (n % 7) as f64,
        }).collect();
        let picked = thin(&xs, &ys, false, 0.0, 9999.0, 100);
        assert!(picked.len() <= 500, "{}", picked.len());
        assert!(picked.contains(&5003), "the spike survives");
        assert!(picked.contains(&7000), "the gap survives");
        assert!(picked.windows(2).all(|w| xs[w[0]] < xs[w[1]]), "in x order");
        assert_eq!((picked[0], *picked.last().unwrap()), (0, 9999));
        let open = thin(&xs, &ys, false, f64::NEG_INFINITY, f64::INFINITY, 100);
        assert!(open.len() > 300 && open.contains(&5003), "an open range uses the data's own range");
        let low = picked.iter().map(|&i| ys[i]).filter(|y| y.is_finite()).fold(f64::INFINITY, f64::min);
        assert_eq!(low, 0.0);
        // Few points in range: all of them, so a zoomed chart is exact.
        assert_eq!(thin(&xs, &ys, false, 10.0, 19.0, 50), (10..20).collect::<Vec<_>>());
        // Steps out of order, as after attach, come back sorted.
        assert_eq!(thin(&[3.0, 1.0, 2.0], &[30.0, 10.0, 20.0], true, 0.0, 5.0, 10), vec![1, 2, 0]);
    }

    #[test]
    fn goal_word_lists_match_the_page() {
        let page = include_str!("index.html");
        let list = |name: &str| -> Vec<String> {
            let start = page.find(&format!("const {name} = new Set([")).expect("list in the page");
            let rest = &page[start..];
            let inner = &rest[rest.find('[').unwrap() + 1..rest.find(']').unwrap()];
            inner.split(',').map(|w| w.trim().trim_matches('"').to_string()).collect()
        };
        let lower: Vec<String> = LOWER.iter().map(|s| s.to_string()).collect();
        assert_eq!(list("LOWER"), lower);
        assert_eq!(list("HIGHER"), HIGHER.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(guess_goal("val/loss"), Some("min"));
        assert_eq!(guess_goal("train/accuracy_top1"), Some("max"));
        assert_eq!(guess_goal("lr"), None);
    }
}
