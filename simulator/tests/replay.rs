//! Replays (replay.rs): what a page plays is JSON with every point of the match, the ball
//! comes to each contact where the rally had it, and recording the bodies changes no match.
use ttsim::archetypes;
use ttsim::player::Player;
use ttsim::rally::Point;
use ttsim::replay::{self, Clip};
use ttsim::report::{self, describe};
use ttsim::series::{self, Config};

/// A JSON value, as far as the checks need it.
#[derive(Debug)]
enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    fn get(&self, key: &str) -> &J {
        match self {
            J::Obj(kv) => {
                &kv.iter()
                    .find(|(k, _)| k == key)
                    .unwrap_or_else(|| panic!("no «{key}»"))
                    .1
            }
            _ => panic!("«{key}» of a non-object"),
        }
    }
    fn arr(&self) -> &[J] {
        match self {
            J::Arr(v) => v,
            _ => panic!("not an array: {self:?}"),
        }
    }
    fn num(&self) -> f64 {
        match self {
            J::Num(x) => *x,
            _ => panic!("not a number: {self:?}"),
        }
    }
    fn bool(&self) -> bool {
        match self {
            J::Bool(b) => *b,
            _ => panic!("not a boolean: {self:?}"),
        }
    }
    fn str(&self) -> &str {
        match self {
            J::Str(s) => s,
            _ => panic!("not a string: {self:?}"),
        }
    }
    fn nums(&self) -> Vec<f64> {
        self.arr().iter().map(J::num).collect()
    }
}

/// A strict JSON reader (RFC 8259): it refuses what a browser's JSON.parse refuses.
struct Reader<'a> {
    s: &'a [u8],
    i: usize,
}

impl Reader<'_> {
    fn read(text: &str) -> Result<J, String> {
        let mut r = Reader {
            s: text.as_bytes(),
            i: 0,
        };
        let v = r.value()?;
        r.ws();
        if r.i != r.s.len() {
            return Err(format!("text after the value at {}", r.i));
        }
        Ok(v)
    }
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn eat(&mut self, c: u8) -> bool {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn value(&mut self) -> Result<J, String> {
        self.ws();
        let at = self.i;
        match self.s.get(self.i).copied() {
            Some(b'{') => {
                self.i += 1;
                let mut kv = Vec::new();
                if self.eat(b'}') {
                    return Ok(J::Obj(kv));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    if !self.eat(b':') {
                        return Err(format!("no «:» at {}", self.i));
                    }
                    kv.push((k, self.value()?));
                    if self.eat(b'}') {
                        return Ok(J::Obj(kv));
                    }
                    if !self.eat(b',') {
                        return Err(format!("no «,» or «}}» at {}", self.i));
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut v = Vec::new();
                if self.eat(b']') {
                    return Ok(J::Arr(v));
                }
                loop {
                    v.push(self.value()?);
                    if self.eat(b']') {
                        return Ok(J::Arr(v));
                    }
                    if !self.eat(b',') {
                        return Err(format!("no «,» or «]» at {}", self.i));
                    }
                }
            }
            Some(b'"') => self.string().map(J::Str),
            Some(b't') => self.word("true", J::Bool(true)),
            Some(b'f') => self.word("false", J::Bool(false)),
            Some(b'n') => self.word("null", J::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(format!("no value at {at}")),
        }
    }
    fn word(&mut self, w: &str, v: J) -> Result<J, String> {
        if self.s[self.i..].starts_with(w.as_bytes()) {
            self.i += w.len();
            Ok(v)
        } else {
            Err(format!("bad word at {}", self.i))
        }
    }
    fn digits(&mut self) -> usize {
        let from = self.i;
        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
            self.i += 1;
        }
        self.i - from
    }
    fn number(&mut self) -> Result<J, String> {
        let from = self.i;
        if self.s[self.i] == b'-' {
            self.i += 1;
        }
        let n = self.digits();
        if n == 0 || (n > 1 && self.s[self.i - n] == b'0') {
            return Err(format!("bad number at {from}"));
        }
        if self.s.get(self.i) == Some(&b'.') {
            self.i += 1;
            if self.digits() == 0 {
                return Err(format!("bad fraction at {from}"));
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if self.digits() == 0 {
                return Err(format!("bad exponent at {from}"));
            }
        }
        let text = std::str::from_utf8(&self.s[from..self.i]).unwrap();
        text.parse().map(J::Num).map_err(|e| format!("{text}: {e}"))
    }
    fn string(&mut self) -> Result<String, String> {
        if self.s.get(self.i) != Some(&b'"') {
            return Err(format!("no string at {}", self.i));
        }
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = *self.s.get(self.i).ok_or("the string never ends")?;
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|e| e.to_string()),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or("the string never ends")?;
                    self.i += 1;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(
                                self.s.get(self.i..self.i + 4).ok_or("short \\u")?,
                            )
                            .map_err(|e| e.to_string())?;
                            let code = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                            self.i += 4;
                            let ch = char::from_u32(code).ok_or("a lone surrogate")?;
                            out.extend_from_slice(ch.to_string().as_bytes());
                        }
                        _ => return Err(format!("bad escape at {}", self.i)),
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("a control character in a string at {}", self.i));
                }
                c => out.push(c),
            }
        }
    }
}

fn player(id: &str) -> Player {
    archetypes::by_id(id).unwrap()
}

/// Every point of match `i`, recorded or not.
fn points(a: &Player, b: &Player, seed: u64, i: usize, record: bool) -> Vec<(usize, Point)> {
    let cfg = Config {
        matches: i + 1,
        seed,
        record,
        threads: 1,
        ..Default::default()
    };
    let mut log = Vec::new();
    series::one_match(a, b, &cfg, i, &mut |g, p| log.push((g, p.clone())));
    log
}

fn clips<'a>(log: &'a [(usize, Point)], names: &[String; 2]) -> Vec<Clip<'a>> {
    log.iter()
        .enumerate()
        .map(|(k, (g, p))| Clip {
            point: p,
            label: format!("очко {}", k + 1),
            match_no: 1,
            game_no: g + 1,
            score: [0, 0],
            games: [0, 0],
            captions: p.shots.iter().map(|s| describe(s, names)).collect(),
            result: format!("выиграл {}", names[p.winner]),
        })
        .collect()
}

#[test]
fn a_replay_is_json_with_every_point_and_the_ball_at_each_contact() {
    let mut b = player("chopper");
    b.left_handed = true;
    let a = player("allround");
    let names = [report::name(&a), report::name(&b)];
    let log = points(&a, &b, 5, 0, true);
    let text = replay::json([&a, &b], &names, 5, &clips(&log, &names));
    let j = Reader::read(&text).unwrap_or_else(|e| panic!("not JSON: {e}"));
    assert_eq!(j.get("format").str(), "ttsim-replay");
    assert_eq!(j.get("players").arr()[1].get("name").str(), names[1]);
    assert!(!j.get("players").arr()[0].get("left").bool());
    assert!(j.get("players").arr()[1].get("left").bool());
    let pts = j.get("points").arr();
    assert_eq!(pts.len(), log.len());
    let mut contacts = 0;
    for (pj, (_, p)) in pts.iter().zip(&log) {
        let (start, end) = (pj.get("start").num(), pj.get("end").num());
        let strokes = pj.get("strokes").arr();
        assert_eq!(strokes.len(), p.shots.len());
        assert_eq!(pj.get("winner").num() as usize, p.winner);
        // the ball: time, x, y, z, in time order, from the start to the end
        let ball = pj.get("ball").nums();
        assert_eq!(ball.len() % 4, 0);
        let times: Vec<f64> = ball.iter().step_by(4).copied().collect();
        assert!(
            times.windows(2).all(|w| w[1] >= w[0]),
            "the ball goes back in time"
        );
        assert!(times[0] <= start + 1e-9 && *times.last().unwrap() <= end + 1e-9);
        // each body is sampled over the whole point
        let bodies = pj.get("bodies").arr();
        let step = pj.get("body_step").num();
        for body in bodies {
            let (n, span) = (body.nums().len() / 2, (end - start) / step);
            assert!(
                n as f64 >= span + 0.99 && n as f64 <= span + 2.01,
                "{n} samples for {span} steps"
            );
        }
        // where a stroke met the ball, the ball is there at its time
        for (sj, s) in strokes.iter().zip(&p.shots) {
            let J::Arr(at) = sj.get("at") else { continue };
            let at: Vec<f64> = at.iter().map(J::num).collect();
            let t = sj.get("t").num();
            assert!(t >= start && t <= end);
            let k = times
                .iter()
                .position(|x| (x - t).abs() < 1e-9)
                .expect("a sample at the contact");
            let q = &ball[4 * k + 1..4 * k + 4];
            let off =
                ((q[0] - at[0]).powi(2) + (q[1] - at[1]).powi(2) + (q[2] - at[2]).powi(2)).sqrt();
            assert!(
                off < 2e-3,
                "stroke {}: the ball is {off} m from the contact",
                s.n
            );
            contacts += 1;
        }
    }
    assert!(contacts > 100, "{contacts}");
}

#[test]
fn the_page_carries_the_replay_and_no_name_closes_its_script() {
    let (a, b) = (player("server"), player("closer"));
    let names = ["A</script><b>".to_string(), "B \"Б\"\n".to_string()];
    let log = points(&a, &b, 2, 3, true);
    let data = replay::json([&a, &b], &names, 5, &clips(&log[..4], &names));
    let page = replay::page(&data);
    let viewer = include_str!("../viewer/replay.html");
    assert!(!page.contains("/*REPLAY*/null"));
    assert_eq!(
        page.matches("</script>").count(),
        viewer.matches("</script>").count()
    );
    // what the page holds is the same data
    let held = page
        .split("const REPLAY = ")
        .nth(1)
        .unwrap()
        .split(";\n</script>")
        .next()
        .unwrap();
    let j = Reader::read(held).unwrap_or_else(|e| panic!("not JSON: {e}"));
    assert_eq!(j.get("points").arr().len(), 4);
    assert_eq!(j.get("players").arr()[0].get("name").str(), names[0]);
}

#[test]
fn recording_the_bodies_changes_no_match() {
    for (x, y, seed) in [("forehand", "chopper", 1), ("amateur", "controller", 7)] {
        let (a, b) = (player(x), player(y));
        for i in 0..3 {
            let plain = points(&a, &b, seed, i, false);
            let kept = points(&a, &b, seed, i, true);
            assert_eq!(plain.len(), kept.len());
            for ((g0, p0), (g1, p1)) in plain.iter().zip(&kept) {
                assert_eq!(
                    (g0, p0.server, p0.winner, p0.lets),
                    (g1, p1.server, p1.winner, p1.lets)
                );
                assert_eq!(p0.travel, p1.travel);
                assert_eq!(p0.shots.len(), p1.shots.len());
                for (s0, s1) in p0.shots.iter().zip(&p1.shots) {
                    assert_eq!((s0.t, s0.kind, s0.outcome), (s1.t, s1.kind, s1.outcome));
                    assert_eq!(s0.ball_out.map(|b| b.p), s1.ball_out.map(|b| b.p));
                }
                assert!(p0.ways.is_none() && p1.ways.is_some());
            }
        }
    }
}
