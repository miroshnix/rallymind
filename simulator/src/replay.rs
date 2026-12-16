//! Replays (stage 6): points as the browser plays them in 3D. The ball's whole flight is flown
//! again from each stroke's ball, as the rally flew it (bounces, the net's cord, the floor
//! after the point), with the toss before the serve; the bodies follow the way the rally
//! recorded for them (body.rs `Way`); the strokes come with their contact, timing and words.
//! It is written as JSON, or as a page that plays it (viewer/replay.html with the data in it),
//! which needs nothing but a browser.
use crate::body::stroke_time;
use crate::flight::{DT, End, fly, step};
use crate::physics::*;
use crate::player::Player;
use crate::rally::Point;
use crate::report::jstr;
use crate::vec3::Vec3;
use std::fmt::Write;

/// How long a replay shows before the serve's contact (s): the server stands still with the
/// ball on the palm for most of a second first.
pub const BEFORE: f64 = 1.5;
/// How high over the playing surface the ball rests on the server's open palm before the toss
/// (its centre, m): about the table's height, as the rules have it above the surface and
/// behind the end line.
pub const PALM_UP: f64 = 0.05;
/// How long the hand lifts the ball before it lets it go (s).
pub const LIFT: f64 = 0.09;
/// How far the toss rises at least over the hand that lets it go (m; the rules ask for 16 cm),
/// and how far its top is at least over where the ball is met.
pub const TOSS_MIN: f64 = 0.20;
const TOP_OVER: f64 = 0.07;
/// How long the ball is followed after it comes down to the floor (s).
pub const AFTER: f64 = 1.0;
/// A ball on the table coming up off it slower than this (m/s, a hop of about a millimetre)
/// rolls on it instead.
const ROLL_VZ: f64 = 0.15;
/// How fast a ball rolling on the table slows down (m/s², the cloth and the air).
const ROLL_SLOW: f64 = 0.3;
/// The longest a replay goes on after the last contact (s).
pub const TAIL: f64 = 2.5;
/// How often the bodies are sampled (s).
pub const BODY_STEP: f64 = 0.02;

/// What happened to the ball on the way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Came down on the table.
    Bounce,
    /// Touched the net's top cord.
    Cord,
    /// Went into the net.
    Net,
    /// Touched the table's edge.
    Edge,
    /// Came down on the floor.
    Floor,
}

impl Event {
    pub fn id(self) -> &'static str {
        match self {
            Event::Bounce => "bounce",
            Event::Cord => "cord",
            Event::Net => "net",
            Event::Edge => "edge",
            Event::Floor => "floor",
        }
    }
}

/// The ball's way through a point: its centre at times (world frame, in time order), and what
/// happened to it.
#[derive(Clone, Debug, Default)]
pub struct BallPath {
    pub samples: Vec<(f64, Vec3)>,
    pub events: Vec<(f64, Event, Vec3)>,
    /// When the server's hand let the ball go for the toss, and when it began to lift it.
    pub toss: Option<f64>,
    pub lift: Option<f64>,
}

impl BallPath {
    fn push(&mut self, t: f64, p: Vec3) {
        match self.samples.last_mut() {
            Some(last) if (last.0 - t).abs() < 1e-9 => *last = (t, p),
            _ => self.samples.push((t, p)),
        }
    }

    /// Where the ball was at time t (between samples, on the straight line).
    pub fn at(&self, t: f64) -> Option<Vec3> {
        let s = &self.samples;
        let (first, last) = (s.first()?, s.last()?);
        if t <= first.0 {
            return Some(first.1);
        }
        if t >= last.0 {
            return Some(last.1);
        }
        let i = s.partition_point(|(ti, _)| *ti <= t);
        let ((t0, p0), (t1, p1)) = (s[i - 1], s[i]);
        let u = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
        Some(p0 + (p1 - p0) * u)
    }
}

/// The ball through point `p`.
pub fn ball_path(p: &Point) -> BallPath {
    let mut path = BallPath::default();
    let shots = &p.shots;
    if let Some(b) = shots.first().and_then(|s| s.ball_out) {
        toss(&mut path, b.p);
    }
    for (i, s) in shots.iter().enumerate() {
        let Some(b) = s.ball_out else { continue };
        // the next stroke that met the ball ends this flight; else it flies on to the floor
        let next = shots
            .get(i + 1)
            .filter(|n| n.ball_in.is_some() && n.ball_out.is_some());
        fly_from(&mut path, b, s.t, next.map(|n| n.t));
        if let Some((n, b_in)) = next.and_then(|n| n.ball_in.map(|b| (n, b))) {
            path.push(n.t, b_in.p);
        }
    }
    path
}

/// The toss: the ball rests still on the open palm about the table's height, right under where
/// it will be met; the hand lifts it for LIFT and lets it go straight up, at least TOSS_MIN and
/// over the contact, and it is met on the way down at time 0.
fn toss(path: &mut BallPath, contact: Vec3) {
    let rest = Vec3::new(contact.x, contact.y, TABLE_Z + PALM_UP);
    // the speed it leaves the hand at: up TOSS_MIN, or higher when it is met higher (the hand
    // lets it go half of LIFT times that speed over where it rested)
    let over = contact.z + TOP_OVER - rest.z;
    let v_min = (2.0 * GRAVITY * TOSS_MIN).sqrt();
    let v_top = GRAVITY * (-0.5 * LIFT + (0.25 * LIFT * LIFT + 2.0 * over / GRAVITY).sqrt());
    let v0 = v_min.max(v_top);
    let release = rest.z + 0.5 * v0 * LIFT;
    let down = (v0 * v0 - 2.0 * GRAVITY * (contact.z - release)).max(0.0).sqrt();
    let t_off = -(v0 + down) / GRAVITY;
    let t_lift = t_off - LIFT;
    path.toss = Some(t_off);
    path.lift = Some(t_lift);
    path.push(-BEFORE.max(-t_lift + 0.3), rest);
    path.push(t_lift, rest);
    // the hand speeds it up evenly, then lets it go
    let mut t = t_lift;
    while t < t_off - 1e-9 {
        t = (t + DT).min(t_off);
        let u = t - t_lift;
        path.push(t, Vec3::new(rest.x, rest.y, rest.z + 0.5 * v0 / LIFT * u * u));
    }
    while t < -1e-9 {
        t = (t + DT).min(0.0);
        let s = t - t_off;
        path.push(t, Vec3::new(rest.x, rest.y, release + v0 * s - 0.5 * GRAVITY * s * s));
    }
    path.push(0.0, contact);
}

/// Flies the ball from `start` at t0 until the time `until`, or else until it has come down
/// to the floor and AFTER more, bouncing on the table, off the net and the edge as it goes.
fn fly_from(path: &mut BallPath, start: Ball, t0: f64, until: Option<f64>) {
    let end = until.unwrap_or(t0 + 3.0);
    let (mut a, mut t) = (start, t0);
    let mut cord = false;
    path.push(t, a.p);
    while t < end - 1e-9 {
        // with too little speed left to hop off the table (its hops died out, or the net let it
        // drop onto it), it rolls on it: a flight would take it on down through the table
        if over_table(a.p) && a.p.z <= TABLE_C + 1e-6 && a.v.z < ROLL_VZ {
            (a, t) = roll(path, a, t, end);
            continue;
        }
        let f = fly(a, t, DT.min(end - t));
        if f.cord && !cord {
            cord = true;
            path.events.push((f.t, Event::Cord, f.ball.p));
        }
        a = f.ball;
        t = f.t;
        path.push(t, a.p);
        match f.end {
            End::Timeout => {}
            End::Table => {
                path.events.push((t, Event::Bounce, a.p));
                let (v, w) = table_bounce(a.v, a.w);
                a = Ball::new(a.p, v, w);
                cord = false;
            }
            End::Edge => {
                // it glances off downwards, away from the table
                path.events.push((t, Event::Edge, a.p));
                let mut p = a.p;
                if p.y.abs() > HALF_L - 0.01 {
                    p.y += 0.015 * p.y.signum();
                } else {
                    p.x += 0.015 * p.x.signum();
                }
                let v = Vec3::new(0.9 * a.v.x, 0.9 * a.v.y, -0.5 * a.v.z.abs() - 1.0);
                a = Ball::new(p, v, a.w * 0.5);
            }
            End::NetMesh => {
                // the mesh gives under it, stops it and lets it drop on the hitter's side
                (a, t) = net_catch(path, a, t);
            }
            End::Floor => {
                if until.is_none() {
                    settle(path, a, t);
                }
                return;
            }
        }
    }
}

/// The net is soft: its mesh gives under the ball, takes it a few centimetres in (about 4 at
/// 10 m/s), stops it and lets it drop back on the hitter's side with little speed and spin left
/// (a fifth of its speed), as a real net does. Across the net a spring with a damper, along it
/// the mesh's grip. The flight finds the net when the ball's centre reaches its plane, so the
/// catch starts back where the ball's front met it (which is where the net is told touched; a
/// ball that came down along the net after the cord can be taken back only to the sample
/// before, and the mesh gives from where it is then); a sample every millisecond.
fn net_catch(path: &mut BallPath, start: Ball, t_centre: f64) -> (Ball, f64) {
    const K: f64 = 60.0; // N/m
    const DAMP: f64 = 0.45; // N s/m across the net
    const GRIP: f64 = 0.25; // N s/m along it
    const H: f64 = 0.0005;
    let dir = if start.v.y >= 0.0 { 1.0 } else { -1.0 };
    // back to where its front met the net (on a straight line: it is a centimetre or two), but
    // not back past the sample before
    let before = path.samples.iter().rev().map(|s| s.0).find(|&t| t < t_centre - 1e-9);
    let back = (R_BALL / start.v.y.abs().max(0.5)).min(t_centre - before.unwrap_or(t_centre - 0.02) - 1e-6).max(0.0);
    let t0 = t_centre - back;
    while path.samples.last().is_some_and(|s| s.0 > t0 + 1e-9) {
        path.samples.pop();
    }
    let (mut p, mut v, mut t) = (start.p - start.v * back, start.v, t0);
    path.push(t0, p);
    // a touch of the cord on the way in is told where the net took the ball
    for e in path.events.iter_mut().filter(|e| e.0 > t0) {
        *e = (t0, e.1, p);
    }
    path.events.push((t0, Event::Net, p));
    let mut sampled = t0;
    let y_in = p.y;
    for _ in 0..600 {
        let depth = (p.y - y_in) * dir;
        if depth <= 0.0 && v.y * dir <= 0.0 {
            break;
        }
        let f = if depth > 0.0 {
            Vec3::new(-GRIP * v.x, -dir * K * depth - DAMP * v.y, -GRIP * v.z)
        } else {
            Vec3::ZERO
        };
        v = v + (f * (1.0 / M_BALL) + Vec3::new(0.0, 0.0, -GRAVITY)) * H;
        p = p + v * H;
        if p.z < TABLE_C && p.x.abs() < HALF_W {
            // on the table under the net
            p.z = TABLE_C;
            v.z = v.z.max(0.0);
        }
        t += H;
        if t - sampled >= 0.001 - 1e-9 {
            path.push(t, p);
            sampled = t;
        }
    }
    path.push(t, p);
    (Ball::new(p, v, start.w * 0.2), t)
}

/// A ball on the table that can no longer hop rolls on it, slowing a little, and off the net
/// back with a fifth of its speed, until its centre passes an edge (the flight takes it on from
/// there, down to the floor) or the time `end`.
fn roll(path: &mut BallPath, start: Ball, t0: f64, end: f64) -> (Ball, f64) {
    let mut p = Vec3::new(start.p.x, start.p.y, TABLE_C);
    let mut v = Vec3::new(start.v.x, start.v.y, 0.0);
    let mut t = t0;
    path.push(t, p);
    while t < end - 1e-9 {
        let h = DT.min(end - t);
        let s = v.length();
        v = if s > ROLL_SLOW * h { v * (1.0 - ROLL_SLOW * h / s) } else { Vec3::ZERO };
        let mut q = p + v * h;
        if q.y.abs() < R_BALL || q.y * p.y < 0.0 {
            // against the net
            q.y = R_BALL * p.y.signum();
            v.y *= -0.2;
        }
        p = q;
        t += h;
        path.push(t, p);
        if !over_table(p) {
            break;
        }
    }
    (Ball::new(p, v, start.w), t)
}

/// From the floor (or wherever it left the area) on: the ball bounces on the floor, each
/// bounce lower, for AFTER seconds.
fn settle(path: &mut BallPath, start: Ball, t0: f64) {
    let (mut a, mut t) = (start, t0);
    let mut first = true;
    while t < t0 + AFTER {
        if a.p.z <= R_BALL && a.v.z <= 0.0 {
            if first {
                path.events
                    .push((t, Event::Floor, Vec3::new(a.p.x, a.p.y, R_BALL)));
                first = false;
            }
            let v = Vec3::new(0.8 * a.v.x, 0.8 * a.v.y, -0.6 * a.v.z);
            a = Ball::new(Vec3::new(a.p.x, a.p.y, R_BALL), v, a.w * 0.5);
        }
        a = step(&a, DT);
        if a.p.z < R_BALL && a.v.z.abs() < 0.3 {
            // it rolls
            a = Ball::new(
                Vec3::new(a.p.x, a.p.y, R_BALL),
                Vec3::new(a.v.x, a.v.y, 0.0) * 0.97,
                a.w,
            );
        }
        t += DT;
        path.push(t, Vec3::new(a.p.x, a.p.y, a.p.z.max(R_BALL)));
    }
}

/// A point to replay and how to show it.
pub struct Clip<'a> {
    pub point: &'a Point,
    /// What the point is, for the list of points.
    pub label: String,
    /// The match of the series (from 1), the game (from 1), the points and the games each
    /// player had before it.
    pub match_no: usize,
    pub game_no: usize,
    pub score: [u32; 2],
    pub games: [u32; 2],
    /// Each stroke in words.
    pub captions: Vec<String>,
    /// How the point ended, in words.
    pub result: String,
}

/// The points and the games each player had before point `k` of a match's log (the game
/// of each point with the point).
pub fn score_before(log: &[(usize, Point)], k: usize) -> ([u32; 2], [u32; 2]) {
    let g = log[k].0;
    let mut score = [0u32; 2];
    for (_, q) in log[..k].iter().filter(|(x, _)| *x == g) {
        score[q.winner] += 1;
    }
    let mut games = [0u32; 2];
    let mut last = [0u32; 2];
    let mut game = 0;
    for (x, q) in &log[..k] {
        if *x != game {
            games[if last[0] > last[1] { 0 } else { 1 }] += 1;
            last = [0, 0];
            game = *x;
        }
        last[q.winner] += 1;
    }
    (score, games)
}

/// The clips of points `which` of a match's log (the game of each point with the point), as
/// `ttsim replay` and the page of `ttsim serve` show them: each labelled with its number, game,
/// score, server and length.
pub fn match_clips<'a>(
    log: &'a [(usize, Point)],
    which: &[usize],
    match_no: usize,
    names: &[String; 2],
) -> Vec<Clip<'a>> {
    which
        .iter()
        .map(|&k| {
            let (g, p) = &log[k];
            let (score, games) = score_before(log, k);
            let strokes = crate::stats::strokes_played(p);
            let label = format!(
                "Очко {}: партия {}, {}:{}, подаёт {} · {} {}",
                k + 1,
                g + 1,
                score[0],
                score[1],
                names[p.server],
                strokes,
                crate::report::plural(strokes as u64, "удар", "удара", "ударов")
            );
            clip(p, label, match_no, g + 1, score, games, names)
        })
        .collect()
}

/// A point to replay, with its strokes and its end in words.
pub fn clip<'a>(
    p: &'a Point,
    label: String,
    match_no: usize,
    game_no: usize,
    score: [u32; 2],
    games: [u32; 2],
    names: &[String; 2],
) -> Clip<'a> {
    let strokes = crate::stats::strokes_played(p);
    Clip {
        point: p,
        label,
        match_no,
        game_no,
        score,
        games,
        captions: p.shots.iter().map(|s| crate::report::describe(s, names)).collect(),
        result: format!(
            "Очко выиграл {}, {} {}",
            names[p.winner],
            strokes,
            crate::report::plural(strokes as u64, "удар", "удара", "ударов")
        ),
    }
}

/// A number with millimetre (or millisecond) precision and no trailing zeros.
fn n3(x: f64) -> String {
    let s = format!("{:.3}", x);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.to_string() }
}

fn v3(p: Vec3) -> String {
    format!("[{},{},{}]", n3(p.x), n3(p.y), n3(p.z))
}

/// The replay of `clips` as JSON (its shape: viewer/replay.html reads it, and README).
pub fn json(players: [&Player; 2], names: &[String; 2], best_of: u32, clips: &[Clip]) -> String {
    let mut o = String::new();
    let _ = write!(
        o,
        "{{\"format\":\"ttsim-replay\",\"version\":1,\"title\":{},\"best_of\":{},",
        jstr(&format!("{} — {}", names[0], names[1])),
        best_of
    );
    let _ = write!(
        o,
        "\"players\":[{{\"id\":{},\"name\":{},\"left\":{}}},{{\"id\":{},\"name\":{},\"left\":{}}}],",
        jstr(&players[0].id),
        jstr(&names[0]),
        players[0].left_handed,
        jstr(&players[1].id),
        jstr(&names[1]),
        players[1].left_handed
    );
    let _ = write!(
        o,
        "\"table\":{{\"half_w\":{},\"half_l\":{},\"height\":{},\"net_height\":{},\"net_half_w\":{},\"ball_r\":{}}},",
        n3(HALF_W),
        n3(HALF_L),
        n3(TABLE_Z),
        n3(NET_H),
        n3(NET_HALF_W),
        n3(R_BALL)
    );
    o.push_str("\"points\":[");
    for (k, c) in clips.iter().enumerate() {
        if k > 0 {
            o.push(',');
        }
        point_json(&mut o, c);
    }
    o.push_str("]}");
    o
}

fn point_json(o: &mut String, c: &Clip) {
    let p = c.point;
    let ball = ball_path(p);
    let last_contact = p
        .shots
        .iter()
        .filter(|s| s.ball_out.is_some())
        .map(|s| s.t)
        .fold(0.0, f64::max);
    let start = -BEFORE;
    let end = ball
        .samples
        .last()
        .map_or(0.0, |s| s.0)
        .clamp(last_contact + 0.5, last_contact + TAIL);
    let _ = write!(
        o,
        "{{\"label\":{},\"match\":{},\"game\":{},\"score\":[{},{}],\"games\":[{},{}],\"server\":{},\"winner\":{},\"lets\":{},\"start\":{},\"end\":{},\"toss\":{},\"lift\":{},\"result\":{},",
        jstr(&c.label),
        c.match_no,
        c.game_no,
        c.score[0],
        c.score[1],
        c.games[0],
        c.games[1],
        p.server,
        p.winner,
        p.lets,
        n3(start),
        n3(end),
        ball.toss.map_or("null".into(), n3),
        ball.lift.map_or("null".into(), n3),
        jstr(&c.result)
    );
    // the ball: t, x, y, z one after another, up to the end
    o.push_str("\"ball\":[");
    let mut first = true;
    for (t, q) in ball.samples.iter().filter(|(t, _)| *t <= end + 1e-9) {
        if !first {
            o.push(',');
        }
        first = false;
        let _ = write!(o, "{},{},{},{}", n3(*t), n3(q.x), n3(q.y), n3(q.z));
    }
    o.push_str("],\"events\":[");
    for (k, (t, e, q)) in ball.events.iter().filter(|(t, ..)| *t <= end).enumerate() {
        if k > 0 {
            o.push(',');
        }
        let _ = write!(
            o,
            "[{},\"{}\",{},{},{}]",
            n3(*t),
            e.id(),
            n3(q.x),
            n3(q.y),
            n3(q.z)
        );
    }
    // the bodies: the hips' x, y every BODY_STEP from the start
    let _ = write!(o, "],\"body_step\":{},\"bodies\":[", n3(BODY_STEP));
    let n = ((end - start) / BODY_STEP).ceil() as usize + 1;
    for i in 0..2 {
        if i > 0 {
            o.push(',');
        }
        o.push('[');
        if let Some(w) = p.ways.as_ref().map(|w| &w[i]) {
            for k in 0..n {
                let q = w.at(start + k as f64 * BODY_STEP).unwrap_or(Vec3::ZERO);
                if k > 0 {
                    o.push(',');
                }
                let _ = write!(o, "{},{}", n3(q.x), n3(q.y));
            }
        }
        o.push(']');
    }
    o.push_str("],\"strokes\":[");
    for (k, s) in p.shots.iter().enumerate() {
        if k > 0 {
            o.push(',');
        }
        // where the racket met the ball: the serve's from its ball, a stroke's from the ball it met
        let at = if s.n == 1 {
            s.ball_out
        } else {
            s.ball_in.filter(|_| s.ball_out.is_some())
        };
        let st = stroke_time(s.kind);
        let (speed, top, side) = s.ball_out.map_or((0.0, 0.0, 0.0), |b| {
            let (top, side) = spin_parts(b.v, b.w);
            (b.v.length(), top, side)
        });
        let _ = write!(
            o,
            "{{\"n\":{},\"by\":{},\"t\":{},\"kind\":\"{}\",\"wing\":\"{}\",\"serve\":{},\"tech\":{},\"outcome\":\"{}\",\"at\":{},\"out\":{},\"body\":{},\"prep\":{},\"free\":{},\"speed\":{},\"top\":{},\"side\":{},\"late\":{},\"stretch\":{},\"text\":{}}}",
            s.n,
            s.by,
            n3(s.t),
            s.kind.id(),
            s.wing.id(),
            s.serve.map_or("null".into(), |k| format!("\"{}\"", k.id())),
            s.tech.map_or("null".into(), |k| format!("\"{}\"", k.id())),
            s.outcome.id(),
            at.map_or("null".into(), |b| v3(b.p)),
            s.ball_out
                .filter(|_| at.is_some())
                .map_or("null".into(), |b| v3(b.v)),
            s.body.map_or("null".into(), v3),
            n3(st.prep),
            n3(st.free),
            n3(speed),
            n3(top),
            n3(side),
            n3(s.late),
            n3(s.stretch),
            jstr(c.captions.get(k).map_or("", |x| x.as_str()))
        );
    }
    o.push_str("]}");
}

/// The page that plays the replay: the viewer with the data put in.
pub fn page(json: &str) -> String {
    const VIEWER: &str = include_str!("../viewer/replay.html");
    const SLOT: &str = "/*REPLAY*/null";
    // a string in a script must not close the script
    let data = json.replace("</", "<\\/");
    VIEWER.replacen(SLOT, &data, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_keep_millimetres_and_drop_trailing_zeros() {
        assert_eq!(n3(0.5), "0.5");
        assert_eq!(n3(-0.0001), "0");
        assert_eq!(n3(1.23456), "1.235");
        assert_eq!(n3(2.0), "2");
    }

    /// Points between two types, with the bodies recorded.
    fn points(a: &str, b: &str, n: usize, seed: u64) -> Vec<Point> {
        let (pa, pb) = (
            crate::archetypes::by_id(a).unwrap(),
            crate::archetypes::by_id(b).unwrap(),
        );
        let tun = crate::rally::Tuning::default();
        let mut sides = crate::rally::sides(&pa, &pb, &tun);
        for s in &mut sides {
            s.record();
        }
        let mut rng = crate::rng::Rng::new(seed);
        (0..n)
            .map(|k| {
                crate::rally::play_point(
                    &mut sides,
                    k / 2 % 2,
                    &tun,
                    &mut rng,
                    crate::luck::Layout::Seq,
                )
            })
            .collect()
    }

    #[test]
    fn the_ball_flown_again_comes_to_each_next_contact_as_the_rally_had_it() {
        let mut worst: f64 = 0.0;
        let mut checked = 0;
        for p in points("allround", "chopper", 40, 3)
            .iter()
            .chain(&points("forehand", "server", 40, 4))
        {
            for w in p.shots.windows(2) {
                let (s, n) = (&w[0], &w[1]);
                let (Some(out), Some(b_in), Some(_)) = (s.ball_out, n.ball_in, n.ball_out) else {
                    continue;
                };
                let mut path = BallPath::default();
                fly_from(&mut path, out, s.t, Some(n.t));
                let (t, q) = *path.samples.last().unwrap();
                assert!((t - n.t).abs() < 1e-9);
                worst = worst.max((q - b_in.p).length());
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked}");
        assert!(worst < 1e-3, "{worst} m off");
    }

    #[test]
    fn the_bodies_recorded_are_where_the_rally_had_the_hitters_at_contact() {
        let mut worst: f64 = 0.0;
        let mut checked = 0;
        for p in points("allround", "forehand", 40, 5) {
            let ways = p.ways.as_ref().expect("recorded");
            for s in p.shots.iter().filter(|s| s.n > 1 && s.ball_out.is_some()) {
                let body = s.body.unwrap();
                let at = ways[s.by].at(s.t).unwrap();
                worst = worst.max(Vec3::new(at.x - body.x, at.y - body.y, 0.0).length());
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked}");
        assert!(worst < 1e-6, "{worst} m off");
    }

    #[test]
    fn recording_changes_nothing_in_the_play() {
        let (pa, pb) = (
            crate::archetypes::by_id("controller").unwrap(),
            crate::archetypes::by_id("chopper").unwrap(),
        );
        let tun = crate::rally::Tuning::default();
        let play = |record: bool| {
            let mut sides = crate::rally::sides(&pa, &pb, &tun);
            if record {
                for s in &mut sides {
                    s.record();
                }
            }
            let mut rng = crate::rng::Rng::new(9);
            (0..30)
                .map(|k| {
                    let p = crate::rally::play_point(
                        &mut sides,
                        k % 2,
                        &tun,
                        &mut rng,
                        crate::luck::Layout::Seq,
                    );
                    (
                        p.winner,
                        p.shots.len(),
                        p.shots.last().map(|s| s.t),
                        p.travel,
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(play(false), play(true));
    }

    #[test]
    fn the_toss_goes_up_and_comes_down_to_the_contact() {
        for z in [0.90, 1.0, 1.12] {
            let mut path = BallPath::default();
            let c = Vec3::new(0.3, -1.6, z);
            toss(&mut path, c);
            let (t_off, t_lift) = (path.toss.unwrap(), path.lift.unwrap());
            // still on the palm about the table's height, behind the end line, until the lift
            let rest = path.samples[0].1;
            assert!((rest.z - (TABLE_Z + PALM_UP)).abs() < 1e-9 && rest.y < -HALF_L);
            assert_eq!(path.at(t_lift).unwrap(), rest);
            // up at least 16 cm from the hand that let it go, the top over the contact
            let release = path.at(t_off).unwrap().z;
            let top = path.samples.iter().map(|s| s.1.z).fold(0.0, f64::max);
            assert!(top - release >= 0.16 && top >= c.z + 0.05, "{z}: {release} {top}");
            // straight up and down, and met on the way down
            assert!(path.samples.iter().all(|s| s.1.x == c.x && s.1.y == c.y));
            assert_eq!(path.samples.last().unwrap().1, c);
            assert!(path.at(-0.01).unwrap().z > c.z);
            assert!(t_off < -0.3 && t_off > -0.8 && (t_off - t_lift - LIFT).abs() < 1e-9);
            assert!(path.samples.windows(2).all(|w| w[1].0 > w[0].0));
        }
    }
}
