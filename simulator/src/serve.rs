//! `ttsim serve` (stage 7): the simulator in the browser. A small HTTP server on the standard
//! library alone, on 127.0.0.1, hands out the page in viewer/app (the hall and the players in
//! 3D, their poses solved in the browser, the controls) and answers it:
//!
//! - `GET /api/players`: the player types with every number the page lets one change;
//! - `POST /api/match`: one match between two players as the page set them up: its score and
//!   every point as a 3D replay (replay.rs);
//! - `POST /api/series`: a series of matches in the background, `{"job": n}`;
//! - `GET /api/jobs/n`: how far it has got, and its report once it is done;
//!   `POST /api/jobs/n/stop` stops it.
//!
//! A player from the page is a type, a hand, maybe a name, and the numbers changed from the
//! type's (`Player::set`): `{"id": "forehand", "left": false, "set": {"precision.loop.fh": 0.8}}`.
use crate::archetypes;
use crate::json::Json;
use crate::player::{Player, Timing};
use crate::rally::Point;
use crate::replay;
use crate::report::{self, jstr};
use crate::series::{self, Config, Progress};
use crate::stats::Totals;
use crate::strokes::{KINDS, Wing};
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

/// The most matches one series may ask for.
pub const MAX_MATCHES: usize = 100_000;

/// What the server answers.
#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub kind: &'static str,
    pub body: Vec<u8>,
}

impl Reply {
    fn json(body: String) -> Reply {
        Reply {
            status: 200,
            kind: "application/json; charset=utf-8",
            body: body.into_bytes(),
        }
    }

    fn error(status: u16, what: &str) -> Reply {
        Reply {
            status,
            kind: "application/json; charset=utf-8",
            body: format!("{{\"error\":{}}}", jstr(what)).into_bytes(),
        }
    }
}

/// A series played in the background.
struct Job {
    total: usize,
    progress: Progress,
    started: Instant,
    /// The report as JSON, once the series is over.
    result: Mutex<Option<String>>,
}

pub struct Server {
    dir: PathBuf,
    jobs: Mutex<Vec<Arc<Job>>>,
}

impl Server {
    pub fn new(dir: &Path) -> Server {
        Server {
            dir: dir.to_path_buf(),
            jobs: Mutex::new(Vec::new()),
        }
    }

    /// Answers a call to the API, or None when `path` is not one.
    pub fn api(&self, method: &str, path: &str, body: &[u8]) -> Option<Reply> {
        let path = path.split('?').next().unwrap_or("");
        let rest = path.strip_prefix("/api/")?;
        let text = String::from_utf8_lossy(body);
        let out = match (method, rest) {
            ("GET", "players") => Ok(players_json()),
            ("POST", "match") => match_json(&text),
            ("POST", "series") => self.start_series(&text),
            ("GET", r) if r.starts_with("jobs/") => self.job_json(&r[5..]),
            ("POST", r) if r.starts_with("jobs/") && r.ends_with("/stop") => {
                self.stop_job(&r[5..r.len() - 5])
            }
            _ => return Some(Reply::error(404, "нет такого вызова")),
        };
        Some(match out {
            Ok(s) => Reply::json(s),
            Err(e) => Reply::error(400, &e),
        })
    }

    fn start_series(&self, text: &str) -> Result<String, String> {
        let (a, b, cfg) = series_from(text)?;
        let job = Arc::new(Job {
            total: cfg.matches,
            progress: Progress::default(),
            started: Instant::now(),
            result: Mutex::new(None),
        });
        let total = cfg.matches;
        let id = {
            let mut jobs = self.jobs.lock().unwrap();
            jobs.push(job.clone());
            jobs.len() - 1
        };
        std::thread::spawn(move || {
            let tot = series::run_with(&a, &b, &cfg, None, Some(&job.progress));
            let seconds = job.started.elapsed().as_secs_f64();
            let out = series_result(&tot, &a, &b, &cfg, cfg.threads, seconds);
            *job.result.lock().unwrap() = Some(out);
        });
        Ok(format!("{{\"job\":{id},\"total\":{total}}}"))
    }

    fn job(&self, id: &str) -> Result<Arc<Job>, String> {
        let i: usize = id.parse().map_err(|_| "нет такой серии".to_string())?;
        self.jobs
            .lock()
            .unwrap()
            .get(i)
            .cloned()
            .ok_or_else(|| "нет такой серии".to_string())
    }

    fn job_json(&self, id: &str) -> Result<String, String> {
        let job = self.job(id)?;
        let result = job.result.lock().unwrap().clone();
        Ok(format!(
            "{{\"done\":{},\"total\":{},\"seconds\":{:.2},\"finished\":{},\"stopped\":{},\"result\":{}}}",
            job.progress.done.load(Ordering::Relaxed),
            job.total,
            job.started.elapsed().as_secs_f64(),
            result.is_some(),
            job.progress.stop.load(Ordering::Relaxed),
            result.unwrap_or_else(|| "null".into())
        ))
    }

    fn stop_job(&self, id: &str) -> Result<String, String> {
        self.job(id)?.progress.stop.store(true, Ordering::Relaxed);
        Ok("{\"ok\":true}".into())
    }

    /// A file of the page: `path` under the page's folder, never above it.
    fn file(&self, path: &str, etag_seen: Option<&str>) -> (Reply, Option<String>) {
        let path = path.split(['?', '#']).next().unwrap_or("/");
        let path = if path == "/" { "/index.html" } else { path };
        let rel = percent_decode(path.trim_start_matches('/'));
        if rel.split('/').any(|seg| seg == ".." || seg.is_empty()) || rel.contains('\\') {
            return (Reply::error(404, "нет такого файла"), None);
        }
        let full = self.dir.join(&rel);
        let Ok(meta) = std::fs::metadata(&full) else {
            return (Reply::error(404, "нет такого файла"), None);
        };
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let etag = format!("\"{:x}-{:x}\"", meta.len(), mtime);
        if etag_seen == Some(etag.as_str()) {
            let r = Reply {
                status: 304,
                kind: kind_of(&rel),
                body: Vec::new(),
            };
            return (r, Some(etag));
        }
        match std::fs::read(&full) {
            Ok(body) => (
                Reply {
                    status: 200,
                    kind: kind_of(&rel),
                    body,
                },
                Some(etag),
            ),
            Err(_) => (Reply::error(404, "нет такого файла"), None),
        }
    }
}

/// Serves the page from `dir` at http://localhost:port until the process is stopped.
pub fn run(port: u16, dir: &Path) -> Result<(), String> {
    if !dir.join("index.html").is_file() {
        return Err(format!("нет страницы: {}/index.html", dir.display()));
    }
    let listener =
        TcpListener::bind(("127.0.0.1", port)).map_err(|e| format!("порт {port}: {e}"))?;
    let server = Arc::new(Server::new(dir));
    println!(
        "Симулятор в браузере: http://localhost:{port}\n(страница из {}; остановить — Ctrl+C)",
        dir.display()
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let server = server.clone();
        std::thread::spawn(move || {
            let _ = connection(stream, &server);
        });
    }
    Ok(())
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

fn connection(mut s: TcpStream, server: &Server) -> io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut buf = Vec::new();
    while let Some(req) = read_request(&mut s, &mut buf)? {
        let keep = !req
            .header("connection")
            .is_some_and(|c| c.eq_ignore_ascii_case("close"));
        let (reply, etag) = match server.api(&req.method, &req.path, &req.body) {
            Some(r) => (r, None),
            None if req.method == "GET" => server.file(&req.path, req.header("if-none-match")),
            None => (Reply::error(405, "только GET"), None),
        };
        let reason = match reply.status {
            200 => "OK",
            304 => "Not Modified",
            400 => "Bad Request",
            404 => "Not Found",
            _ => "Method Not Allowed",
        };
        let mut head = format!(
            "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: {}\r\n",
            reply.status,
            reply.kind,
            reply.body.len(),
            if keep { "keep-alive" } else { "close" }
        );
        if let Some(e) = etag {
            let _ = write!(head, "ETag: {e}\r\n");
        }
        head.push_str("\r\n");
        s.write_all(head.as_bytes())?;
        s.write_all(&reply.body)?;
        if !keep {
            break;
        }
    }
    Ok(())
}

fn read_request(s: &mut TcpStream, buf: &mut Vec<u8>) -> io::Result<Option<Request>> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_string());
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = std::str::from_utf8(&buf[..end]).map_err(|_| bad("head"))?;
            let mut lines = head.split("\r\n");
            let mut first = lines.next().unwrap_or("").split(' ');
            let method = first.next().unwrap_or("").to_string();
            let path = first.next().unwrap_or("/").to_string();
            let headers: Vec<(String, String)> = lines
                .filter_map(|l| l.split_once(':'))
                .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
                .collect();
            let len: usize = headers
                .iter()
                .find(|(k, _)| k == "content-length")
                .and_then(|(_, v)| v.parse().ok())
                .unwrap_or(0);
            if len > 1 << 20 {
                return Err(bad("too big"));
            }
            let need = end + 4 + len;
            while buf.len() < need {
                let mut chunk = [0u8; 16384];
                let k = s.read(&mut chunk)?;
                if k == 0 {
                    return Ok(None);
                }
                buf.extend_from_slice(&chunk[..k]);
            }
            let body = buf[end + 4..need].to_vec();
            buf.drain(..need);
            return Ok(Some(Request {
                method,
                path,
                headers,
                body,
            }));
        }
        if buf.len() > 1 << 16 {
            return Err(bad("head too long"));
        }
        let mut chunk = [0u8; 16384];
        let k = match s.read(&mut chunk) {
            Ok(k) => k,
            Err(e) if buf.is_empty() && matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if k == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..k]);
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Some(v) = std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok())
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn kind_of(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "glb" => "model/gltf-binary",
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

// ----------------------------------------------------------------------------- the API

/// The numbers of a player the page shows (Player::set takes each by this name).
pub const NUMBERS: [&str; 19] = [
    "distance",
    "home_x",
    "reaction",
    "move_speed",
    "accel",
    "fh_bias",
    "bh_attack",
    "pivot",
    "aggression",
    "risk",
    "consistency",
    "anticipation",
    "spin_reading",
    "disguise",
    "tactics",
    "coping.speed",
    "coping.spin",
    "coping.reach",
    "coping.distance",
];

fn number(p: &Player, field: &str) -> f64 {
    match field {
        "distance" => p.distance,
        "home_x" => p.home_x,
        "reaction" => p.reaction,
        "move_speed" => p.move_speed,
        "accel" => p.accel,
        "fh_bias" => p.fh_bias,
        "bh_attack" => p.bh_attack,
        "pivot" => p.pivot,
        "aggression" => p.aggression,
        "risk" => p.risk,
        "consistency" => p.consistency,
        "anticipation" => p.anticipation,
        "spin_reading" => p.spin_reading,
        "disguise" => p.disguise,
        "tactics" => p.tactics,
        "coping.speed" => p.coping.speed,
        "coping.spin" => p.coping.spin,
        "coping.reach" => p.coping.reach,
        "coping.distance" => p.coping.distance,
        _ => f64::NAN,
    }
}

fn jnum(x: f64) -> String {
    if x.is_finite() {
        let s = format!("{x:.4}");
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s == "-0" { "0".into() } else { s.to_string() }
    } else {
        "null".into()
    }
}

/// Every player type with its numbers, each stroke's power, spin and precision on each wing,
/// and when it takes the ball.
pub fn players_json() -> String {
    let mut o = String::from("{\"kinds\":[");
    for (i, k) in KINDS.iter().enumerate() {
        let _ = write!(
            o,
            "{}{{\"id\":{},\"ru\":{}}}",
            if i > 0 { "," } else { "" },
            jstr(k.id()),
            jstr(k.ru())
        );
    }
    o.push_str("],\"players\":[");
    for (n, p) in archetypes::all().iter().enumerate() {
        let _ = write!(
            o,
            "{}{{\"id\":{},\"name\":{},\"style\":{},\"left\":{},\"long_pips\":{},\"numbers\":{{",
            if n > 0 { "," } else { "" },
            jstr(&p.id),
            jstr(&p.name),
            jstr(&p.style),
            p.left_handed,
            !p.rubbers[1].grips()
        );
        for (i, f) in NUMBERS.iter().enumerate() {
            let _ = write!(o, "{}{}:{}", if i > 0 { "," } else { "" }, jstr(f), jnum(number(p, f)));
        }
        o.push_str("},\"skills\":{");
        for (i, k) in KINDS.iter().enumerate() {
            let _ = write!(o, "{}{}:{{", if i > 0 { "," } else { "" }, jstr(k.id()));
            for (j, w) in [Wing::Fh, Wing::Bh].iter().enumerate() {
                let s = p.skill(*k, *w);
                let _ = write!(
                    o,
                    "{}{}:{{\"power\":{},\"spin\":{},\"precision\":{}}}",
                    if j > 0 { "," } else { "" },
                    jstr(w.id()),
                    jnum(s.power),
                    jnum(s.spin),
                    jnum(s.precision)
                );
            }
            o.push('}');
        }
        o.push_str("},\"timing\":{");
        for (i, k) in KINDS.iter().enumerate() {
            let t = match p.timing[k.index()] {
                Timing::Early => 0.0,
                Timing::Peak => -1.0,
                Timing::Late(d) => d,
            };
            let _ = write!(o, "{}{}:{}", if i > 0 { "," } else { "" }, jstr(k.id()), jnum(t));
        }
        o.push_str("}}");
    }
    o.push_str("]}");
    o
}

/// A player from the page: a type, a hand, a name, and the numbers changed from the type's.
pub fn player_from(j: Option<&Json>) -> Result<Player, String> {
    let j = j.ok_or("нет игрока")?;
    let id = j.get("id").and_then(Json::as_str).ok_or("у игрока нет id")?;
    let mut p = archetypes::by_id(id).ok_or_else(|| format!("нет игрока «{id}»"))?;
    if let Some(l) = j.get("left").and_then(Json::as_bool) {
        p.left_handed = l;
    }
    if let Some(n) = j.get("name").and_then(Json::as_str) {
        let n: String = n.trim().chars().take(40).collect();
        if !n.is_empty() {
            p.name = n;
        }
    }
    if let Some(set) = j.get("set").and_then(Json::as_obj) {
        for (k, v) in set {
            let x = v
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("«{k}»: нужно число"))?;
            p.set(k, x)?;
        }
    }
    Ok(p)
}

fn whole(j: &Json, key: &str, default: u64, lo: u64, hi: u64) -> Result<u64, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.fract() == 0.0 && *x >= lo as f64 && *x <= hi as f64)
            .map(|x| x as u64)
            .ok_or_else(|| format!("«{key}»: целое от {lo} до {hi}")),
    }
}

fn config_from(j: &Json, matches: usize) -> Result<Config, String> {
    let mut c = Config {
        matches: whole(j, "matches", matches as u64, 1, MAX_MATCHES as u64)? as usize,
        seed: whole(j, "seed", 1, 0, u64::from(u32::MAX))?,
        best_of: whole(j, "best_of", 5, 1, 7)? as u32,
        ..Default::default()
    };
    if ![1, 3, 5, 7].contains(&c.best_of) {
        return Err("«best_of»: 1, 3, 5 или 7".into());
    }
    if let Some(t) = j.get("tune").and_then(Json::as_str)
        && !t.trim().is_empty()
    {
        c.tuning.apply(t)?;
    }
    Ok(c)
}

/// The players and the setup of a series as the page asked for it.
pub fn series_from(text: &str) -> Result<(Player, Player, Config), String> {
    let j = Json::parse(text)?;
    let a = player_from(j.get("a"))?;
    let b = player_from(j.get("b"))?;
    let cfg = config_from(&j, 1000)?;
    Ok((a, b, cfg))
}

/// A series' report for the page, `{"report": ..., "text": ...}`, from its totals; `threads`
/// played it in `seconds`.
pub fn series_result(
    tot: &Totals,
    a: &Player,
    b: &Player,
    cfg: &Config,
    threads: usize,
    seconds: f64,
) -> String {
    if tot.matches == 0 {
        return "{\"report\":null,\"text\":\"Серия остановлена до первого матча.\"}".to_string();
    }
    let meta = report::Meta {
        a,
        b,
        best_of: cfg.best_of,
        seed: cfg.seed,
        threads,
        seconds,
    };
    format!(
        "{{\"report\":{},\"text\":{}}}",
        report::json(tot, &meta),
        jstr(&report::text(tot, &meta))
    )
}

/// One match as the page set it up: its score, and every point to replay in 3D.
pub fn match_json(text: &str) -> Result<String, String> {
    let j = Json::parse(text)?;
    let a = player_from(j.get("a"))?;
    let b = player_from(j.get("b"))?;
    let mut cfg = config_from(&j, 1)?;
    cfg.record = true;
    let m = whole(&j, "match", 1, 1, MAX_MATCHES as u64)? as usize;
    let names = [report::name(&a), report::name(&b)];
    let mut log: Vec<(usize, Point)> = Vec::new();
    let rec = series::one_match(&a, &b, &cfg, m - 1, &mut |g, p| log.push((g, p.clone())));
    let all: Vec<usize> = (0..log.len()).collect();
    let clips = replay::match_clips(&log, &all, m, &names);
    let data = replay::json([&a, &b], &names, cfg.best_of, &clips);
    let sc = rec.score();
    let games: Vec<String> = rec
        .games
        .iter()
        .map(|g| format!("[{},{}]", g[0], g[1]))
        .collect();
    Ok(format!(
        "{{\"match\":{m},\"seed\":{},\"best_of\":{},\"score\":[{},{}],\"winner\":{},\"games\":[{}],\"replay\":{data}}}",
        cfg.seed,
        cfg.best_of,
        sc[0],
        sc[1],
        rec.winner,
        games.join(",")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_player_takes_the_numbers_the_page_changed() {
        let j = Json::parse(
            r#"{"id": "forehand", "left": true, "name": " Я ", "set": {"reaction": 0.25, "precision.loop.fh": 0.5, "timing.loop": 0}}"#,
        )
        .unwrap();
        let p = player_from(Some(&j)).unwrap();
        assert!(p.left_handed);
        assert_eq!(p.name, "Я");
        assert_eq!(p.reaction, 0.25);
        assert_eq!(p.skill(crate::strokes::Kind::Loop, Wing::Fh).precision, 0.5);
        assert_eq!(p.timing[crate::strokes::Kind::Loop.index()], Timing::Early);
        let bad = Json::parse(r#"{"id": "forehand", "set": {"speed": 1}}"#).unwrap();
        assert!(player_from(Some(&bad)).is_err());
        let bad = Json::parse(r#"{"id": "nobody"}"#).unwrap();
        assert!(player_from(Some(&bad)).is_err());
    }

    #[test]
    fn the_players_list_is_json_with_every_type() {
        let j = Json::parse(&players_json()).unwrap();
        let Some(Json::Arr(ps)) = j.get("players") else {
            panic!("no players")
        };
        assert_eq!(ps.len(), archetypes::all().len());
        let chopper = ps
            .iter()
            .find(|p| p.get("id").and_then(Json::as_str) == Some("chopper"))
            .unwrap();
        assert_eq!(chopper.get("long_pips").and_then(Json::as_bool), Some(true));
        let numbers = chopper.get("numbers").unwrap();
        for f in NUMBERS {
            assert!(numbers.get(f).and_then(Json::as_f64).is_some(), "{f}");
        }
        let loop_fh = chopper.get("skills").unwrap().get("loop").unwrap().get("fh").unwrap();
        assert!(loop_fh.get("precision").and_then(Json::as_f64).is_some());
    }

    #[test]
    fn a_match_comes_with_its_score_and_every_point() {
        let s = Server::new(Path::new("."));
        let body = br#"{"a": {"id": "allround"}, "b": {"id": "amateur"}, "seed": 3, "best_of": 3}"#;
        let r = s.api("POST", "/api/match", body).unwrap();
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        let j = Json::parse(std::str::from_utf8(&r.body).unwrap()).unwrap();
        let score = match j.get("score") {
            Some(Json::Arr(v)) => [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()],
            _ => panic!("no score"),
        };
        assert_eq!(score[0].max(score[1]), 2.0);
        let Some(Json::Arr(points)) = j.get("replay").and_then(|r| r.get("points")) else {
            panic!("no points")
        };
        let Some(Json::Arr(games)) = j.get("games") else {
            panic!("no games")
        };
        let total: f64 = games
            .iter()
            .map(|g| match g {
                Json::Arr(v) => v[0].as_f64().unwrap() + v[1].as_f64().unwrap(),
                _ => 0.0,
            })
            .sum();
        assert_eq!(points.len() as f64, total);
        let bad = s.api("POST", "/api/match", br#"{"a": {"id": "allround"}}"#).unwrap();
        assert_eq!(bad.status, 400);
    }

    #[test]
    fn a_series_runs_in_the_background_and_reports() {
        let s = Server::new(Path::new("."));
        let body = br#"{"a": {"id": "allround"}, "b": {"id": "amateur"}, "matches": 20, "seed": 5}"#;
        let r = s.api("POST", "/api/series", body).unwrap();
        assert_eq!(r.status, 200);
        let j = Json::parse(std::str::from_utf8(&r.body).unwrap()).unwrap();
        let id = j.get("job").and_then(Json::as_f64).unwrap() as usize;
        let t0 = Instant::now();
        loop {
            let r = s.api("GET", &format!("/api/jobs/{id}"), b"").unwrap();
            let j = Json::parse(std::str::from_utf8(&r.body).unwrap()).unwrap();
            if j.get("finished").and_then(Json::as_bool) == Some(true) {
                assert_eq!(j.get("done").and_then(Json::as_f64), Some(20.0));
                let report = j.get("result").unwrap().get("report").unwrap();
                assert_eq!(report.get("matches").and_then(Json::as_f64), Some(20.0));
                break;
            }
            assert!(t0.elapsed().as_secs() < 60, "series did not finish");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn files_stay_inside_the_page() {
        let s = Server::new(Path::new(env!("CARGO_MANIFEST_DIR")));
        assert_eq!(s.file("/Cargo.toml", None).0.status, 200);
        assert_eq!(s.file("/../Cargo.toml", None).0.status, 404);
        assert_eq!(s.file("/src/%2e%2e/Cargo.toml", None).0.status, 404);
        assert_eq!(s.file("/nothing.js", None).0.status, 404);
        let (r, etag) = s.file("/Cargo.toml", None);
        assert_eq!(r.kind, "application/octet-stream");
        assert_eq!(s.file("/Cargo.toml", etag.as_deref()).0.status, 304);
    }
}
