//! Searches such as `val/acc > 0.9 and lr < 1e-3`, for the viewer's filter
//! box, `alag status --where` and `alag.find`.
//!
//! A name is looked up as one of the run's own fields (state, step, name,
//! group, tag, note), then a setting, then a metric. A metric counts as its
//! best value, or its latest when neither direction is known to be better;
//! `best:`, `last:`, `min:` and `max:` in front choose one.

use std::collections::BTreeMap;
use std::path::Path;

use crate::json::{self, Json};
use crate::runs::Run;
use crate::series;

#[derive(Debug, PartialEq)]
pub enum Query {
    Or(Vec<Query>),
    And(Vec<Query>),
    Not(Box<Query>),
    Test { name: String, op: Op, value: String },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    Less,
    AtMost,
    More,
    AtLeast,
    Is,
    IsNot,
    Contains,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Word(String),
    /// In quotes, so never `and`, `or` or `not`.
    Quoted(String),
    Op(Op),
    Open,
    Close,
}

fn tokens(text: &str) -> Result<Vec<Token>, String> {
    let mut out = Vec::new();
    let mut chars = text.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
        } else if c == '(' || c == ')' {
            chars.next();
            out.push(if c == '(' { Token::Open } else { Token::Close });
        } else if "<>=!~".contains(c) {
            chars.next();
            let equals = c != '~' && chars.next_if_eq(&'=').is_some();
            out.push(Token::Op(match (c, equals) {
                ('<', false) => Op::Less,
                ('<', true) => Op::AtMost,
                ('>', false) => Op::More,
                ('>', true) => Op::AtLeast,
                ('=', _) => Op::Is,
                ('!', true) => Op::IsNot,
                ('~', _) => Op::Contains,
                _ => return Err("use != for \"is not\"".into()),
            }));
        } else if c == '"' || c == '\'' {
            chars.next();
            let mut word = String::new();
            loop {
                match chars.next() {
                    Some(end) if end == c => break,
                    Some(other) => word.push(other),
                    None => return Err(format!("a {c} isn't closed")),
                }
            }
            out.push(Token::Quoted(word));
        } else {
            let mut word = String::new();
            while let Some(c) = chars.next_if(|c| !c.is_whitespace() && !"()<>=!~\"'".contains(*c)) {
                word.push(c);
            }
            out.push(Token::Word(word));
        }
    }
    Ok(out)
}

pub fn parse(text: &str) -> Result<Query, String> {
    let tokens = tokens(text)?;
    if tokens.is_empty() {
        return Err("the search is empty".into());
    }
    let mut parser = Parser { tokens, at: 0, depth: 0 };
    let query = parser.any()?;
    match parser.peek() {
        None => Ok(query),
        Some(Token::Close) => Err("there's a ) without a (".into()),
        Some(_) => Err("put \"and\" or \"or\" between conditions".into()),
    }
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at)
    }
    fn next(&mut self) -> Option<Token> {
        self.at += 1;
        self.tokens.get(self.at - 1).cloned()
    }
    fn take(&mut self, word: &str) -> bool {
        let found = matches!(self.peek(), Some(Token::Word(w)) if w.eq_ignore_ascii_case(word));
        self.at += usize::from(found);
        found
    }
    fn any(&mut self) -> Result<Query, String> {
        let mut parts = vec![self.all()?];
        while self.take("or") {
            parts.push(self.all()?);
        }
        Ok(if parts.len() == 1 { parts.remove(0) } else { Query::Or(parts) })
    }
    fn all(&mut self) -> Result<Query, String> {
        let mut parts = vec![self.one()?];
        while self.take("and") {
            parts.push(self.one()?);
        }
        Ok(if parts.len() == 1 { parts.remove(0) } else { Query::And(parts) })
    }
    fn one(&mut self) -> Result<Query, String> {
        // Each level is a call, so a very deep query must stop before the stack does.
        self.depth += 1;
        if self.depth > 50 {
            return Err("the search is nested too deeply".into());
        }
        let query = if self.take("not") {
            Query::Not(Box::new(self.one()?))
        } else if self.peek() == Some(&Token::Open) {
            self.at += 1;
            let inner = self.any()?;
            if self.next() != Some(Token::Close) {
                return Err("a ( isn't closed".into());
            }
            inner
        } else {
            self.test()?
        };
        self.depth -= 1;
        Ok(query)
    }
    fn test(&mut self) -> Result<Query, String> {
        let name = match self.next() {
            Some(Token::Word(w) | Token::Quoted(w)) => w,
            Some(Token::Op(_)) => return Err("a name is missing before the comparison".into()),
            _ => return Err("a condition is missing, such as val/loss < 0.5".into()),
        };
        let Some(Token::Op(op)) = self.next() else {
            return Err(format!("compare {name} with something, such as {name} > 0.5"));
        };
        match self.next() {
            Some(Token::Word(value) | Token::Quoted(value)) => Ok(Query::Test { name, op, value }),
            _ => Err(format!("a value is missing after {name}")),
        }
    }
}

/// What a search can ask about a run. Metrics are read only when a condition
/// gets that far, since that means reading the whole file.
pub struct Facts<'a> {
    run: &'a Run,
    config: BTreeMap<String, Json>,
    goals: Json,
    metrics: Option<BTreeMap<String, Json>>,
}

impl<'a> Facts<'a> {
    pub fn new(run: &'a Run) -> Facts<'a> {
        let read = |path: &Path| std::fs::read_to_string(path).ok().and_then(|t| json::parse(&t)).unwrap_or(Json::Null);
        let mut config = BTreeMap::new();
        flatten(&read(&run.dir.join("config.json")), String::new(), &mut config);
        let layout = read(&run.dir.parent().unwrap_or(&run.dir).join("layout.json"));
        Facts { run, config, goals: layout.get("goals").clone(), metrics: None }
    }

    pub fn match_query(&mut self, query: &Query) -> bool {
        match query {
            Query::Or(parts) => parts.iter().any(|q| self.match_query(q)),
            Query::And(parts) => parts.iter().all(|q| self.match_query(q)),
            Query::Not(inner) => !self.match_query(inner),
            Query::Test { name, op, value } => self.test(name, *op, value),
        }
    }

    fn test(&mut self, name: &str, op: Op, wanted: &str) -> bool {
        match name {
            "state" => {
                // The viewer's badges say live and done.
                let wanted = match wanted.to_lowercase().as_str() {
                    "live" => "running".to_string(),
                    "done" => "finished".to_string(),
                    other => other.to_string(),
                };
                return compare(self.run.state.name, op, &wanted);
            }
            "step" => return self.run.state.step.is_some_and(|step| compare_number(step, op, wanted)),
            "name" => return compare(&self.run.name, op, wanted),
            "group" => return compare(&self.run.group, op, wanted),
            "note" => return compare(self.run.meta.get("note").str().unwrap_or(""), op, wanted),
            "tag" => {
                let tags = self.run.meta.get("tags").list();
                let any = |op| tags.iter().filter_map(Json::str).any(|tag| compare(tag, op, wanted));
                return if op == Op::IsNot { !any(Op::Is) } else { any(op) };
            }
            _ => {}
        }
        if let Some(value) = self.setting(name) {
            return match value {
                Json::Num(n) => compare_number(*n, op, wanted),
                Json::Str(s) => compare(s, op, wanted),
                other => compare(&json::write(other), op, wanted),
            };
        }
        self.metric(name).is_some_and(|value| compare_number(value, op, wanted))
    }

    /// A setting by its full name, or by its last part when only one has it:
    /// `lr` finds `optimizer.lr`.
    fn setting(&self, name: &str) -> Option<&Json> {
        if let Some(value) = self.config.get(name).or_else(|| self.config.get(&name.replace('/', "."))) {
            return Some(value);
        }
        let mut ends = self.config.iter().filter(|(key, _)| key.rsplit('.').next() == Some(name));
        match (ends.next(), ends.next()) {
            (Some((_, value)), None) => Some(value),
            _ => None,
        }
    }

    fn metric(&mut self, name: &str) -> Option<f64> {
        let run = self.run;
        let metrics = self.metrics.get_or_insert_with(|| crate::glances(&run.dir).unwrap_or_default());
        let (part, metric) = match name.split_once(':') {
            Some((part @ ("best" | "last" | "min" | "max"), rest)) if !metrics.contains_key(name) => (part, rest),
            _ => ("best", name),
        };
        let part = if part == "best" {
            self.goals.get(metric).str().filter(|g| *g == "min" || *g == "max").or_else(|| series::guess_goal(metric)).unwrap_or("last")
        } else {
            part
        };
        metrics.get(metric)?.get(part).num()
    }
}

fn flatten(value: &Json, prefix: String, out: &mut BTreeMap<String, Json>) {
    match value.obj() {
        Some(map) => {
            for (key, inner) in map {
                flatten(inner, if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") }, out);
            }
        }
        None if !prefix.is_empty() => {
            out.insert(prefix, value.clone());
        }
        None => {}
    }
}

fn compare_number(value: f64, op: Op, wanted: &str) -> bool {
    let Ok(number) = wanted.trim().parse::<f64>() else {
        return match op {
            Op::Contains => json::number(value).contains(wanted),
            Op::IsNot => true,
            _ => false,
        };
    };
    // 3e-4 and 0.0003 may differ in the last bit after arithmetic in the script.
    let same = value == number || (value - number).abs() <= 1e-9 * value.abs().max(number.abs());
    match op {
        Op::Less => value < number && !same,
        Op::AtMost => value < number || same,
        Op::More => value > number && !same,
        Op::AtLeast => value > number || same,
        Op::Is => same,
        Op::IsNot => !same,
        Op::Contains => json::number(value).contains(wanted),
    }
}

fn compare(value: &str, op: Op, wanted: &str) -> bool {
    if let (Ok(number), Ok(_)) = (value.trim().parse::<f64>(), wanted.trim().parse::<f64>()) {
        return compare_number(number, op, wanted);
    }
    let (a, b) = (value.to_lowercase(), wanted.to_lowercase());
    match op {
        Op::Is => a == b,
        Op::IsNot => a != b,
        Op::Contains => a.contains(&b),
        _ => false, // words have no order worth guessing at
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn says_what_is_wrong_with_a_search() {
        for (text, part) in [
            ("", "empty"),
            ("lr >", "value is missing after lr"),
            ("lr", "compare lr"),
            ("(lr > 1", "isn't closed"),
            ("lr > 1)", "without a ("),
            ("lr > 1 seed = 2", "between conditions"),
            ("> 1", "name is missing"),
            ("lr ! 1", "!="),
            ("name = \"a", "isn't closed"),
        ] {
            let error = parse(text).unwrap_err();
            assert!(error.contains(part), "{text}: {error}");
        }
        assert!(parse(&"(".repeat(10_000)).is_err());
        assert!(parse(&"not ".repeat(10_000)).is_err());
    }

    #[test]
    fn matches_runs() {
        let root = std::env::temp_dir().join(format!("alag-search-{}", std::process::id()));
        let dir = root.join("g/lr=0.1-a");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("metrics.csv"), "step,time,metric,value\n1,1,val/acc,0.95\n2,2,val/acc,0.9\n1,1,speed,5\n2,2,speed,7\n").unwrap();
        fs::write(dir.join("config.json"), r#"{"optim": {"lr": 0.0003, "name": "AdamW"}, "amp": true}"#).unwrap();
        fs::write(dir.join("meta.json"), r#"{"tags": ["baseline", "v2"], "note": "warmup run"}"#).unwrap();
        fs::write(dir.join("status.json"), r#"{"state": "finished", "step": 2}"#).unwrap();
        let run = crate::runs::read_run(&dir, crate::now()).unwrap();
        let check = |text: &str| Facts::new(&run).match_query(&parse(text).unwrap());
        for yes in [
            "val/acc > 0.94", "last:val/acc <= 0.9", "min:val/acc = 0.9", "speed = 7", "best:speed = 7", "max:speed >= 7",
            "lr < 1e-3", "optim.lr = 3e-4", "optim/lr=3e-4", "optim.name = adamw", "amp = true", "tag = baseline and tag = v2",
            "tag != old", "note ~ warm", "state = done", "step >= 2", "name ~ lr=0.1 or lr > 1", "name ~ 'lr=0.1'",
            "lr > 1 or lr < 1 and val/acc > 0.9", "not (lr > 1 or tag = old)", "NOT lr > 1 AND group = g",
        ] {
            // A bare = inside a value needs quotes, so that one is an error on purpose.
            if yes.starts_with("name ~ lr=") {
                assert!(parse(yes).is_err());
                continue;
            }
            assert!(check(yes), "{yes}");
        }
        for no in ["val/acc > 0.95", "missing > 0", "missing != 0", "lr = 3e-3", "tag = base", "tag != v2", "optim.name > a", "state = live"] {
            assert!(!check(no), "{no}");
        }
        fs::remove_dir_all(&root).unwrap();
    }
}
