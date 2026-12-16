//! What-if runs (stage 5): the same matches played again with one thing changed, to see what
//! it is worth in this matchup.
//!
//! An experiment plays the base series again on the same seeds with one player changed: one
//! of their abilities set back to the norm's (archetypes::norm, the professional all-round
//! attacker every type is built from), their tactics taken away, or the changes the user
//! gives. The base and the experiments draw their luck in roles (luck.rs), so a match of an
//! experiment differs from the same match of the base only where the change matters, and the
//! two are compared match by match: the spread of the difference is the change's own, not
//! that of two independent samples, and the same precision takes several times fewer matches
//! (common random numbers, a variance reduction of simulation studies).
//!
//! What an ability gives a player is the share of points and of matches they would lose with
//! the norm's instead: a plus for a strength, a minus for a weakness. The values do not add
//! up: abilities work together, and each is measured with all the others as they are.
use crate::archetypes;
use crate::chain::match_per_point;
use crate::luck::Layout;
use crate::physics::Rubber;
use crate::player::{Player, Skill};
use crate::rally::{Point, Tuning};
use crate::report::{jf, jstr, name, num, plural, rpad};
use crate::series::{Config, one_match};
use crate::strokes::{Kind, Wing};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// z of a two-sided 95% interval.
const Z95: f64 = 1.96;

/// One match as the comparison sees it, from A's side: points won and played on A's serve
/// and on B's, and whether A won.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub serve: [u32; 2],
    pub receive: [u32; 2],
    pub win: bool,
}

impl Tally {
    pub fn add(&mut self, p: &Point) {
        let s = if p.server == 0 {
            &mut self.serve
        } else {
            &mut self.receive
        };
        s[0] += (p.winner == 0) as u32;
        s[1] += 1;
    }

    pub fn won(&self) -> u32 {
        self.serve[0] + self.receive[0]
    }

    pub fn points(&self) -> u32 {
        self.serve[1] + self.receive[1]
    }
}

/// A family of strokes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// Drives, topspins, flicks and smashes.
    Attack,
    /// Pushes, blocks, chops and lobs.
    Control,
}

impl Family {
    pub fn kinds(self) -> [Kind; 4] {
        match self {
            Family::Attack => [Kind::Drive, Kind::Loop, Kind::Flick, Kind::Smash],
            Family::Control => [Kind::Push, Kind::Block, Kind::Chop, Kind::Lob],
        }
    }
}

/// What of a player can be set back to the norm's. The manner of play (the distance to the
/// table, the choices, the margins, the serves chosen) is no ability and stays: a defender
/// with an attacker's choices would be another player, not a weaker one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ability {
    /// Speed and acceleration along the end line, and the errors when late or reaching.
    Legs,
    Reaction,
    Anticipation,
    SpinReading,
    Disguise,
    /// The skills of a family of strokes on one wing, or on both.
    Strokes(Family, Option<Wing>),
    Serve,
    Consistency,
    /// The errors against fast balls and heavy spin, and far from their own distance.
    Coping,
    Rubbers,
    Tactics,
}

fn wings(w: Option<Wing>) -> Vec<Wing> {
    match w {
        None => vec![Wing::Fh, Wing::Bh],
        Some(w) => vec![w],
    }
}

/// A number as short as it can be written: 3, 3,5, 0,85.
fn short(x: f64) -> String {
    let s = format!("{x:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    s.replace('.', ",")
}

/// «скорость 3,5 м/с вместо 3» when the player's x differs from the norm's.
fn instead(v: &mut Vec<String>, label: &str, x: f64, norm: f64, unit: &str) {
    if x != norm {
        let sp = if label.is_empty() { "" } else { " " };
        v.push(format!(
            "{label}{sp}{}{unit} вместо {}",
            short(x),
            short(norm)
        ));
    }
}

/// «ошибки ×0,88» for a multiplier the norm has at 1, with the norm's when it has not.
fn times(v: &mut Vec<String>, label: &str, x: f64, norm: f64) {
    if x != norm {
        let n = if norm == 1.0 {
            String::new()
        } else {
            format!(" вместо ×{}", short(norm))
        };
        v.push(format!("{label} ×{}{n}", short(x)));
    }
}

fn skill_words(s: Skill, norm: Skill) -> Vec<String> {
    let mut v = Vec::new();
    times(&mut v, "сила", s.power, norm.power);
    times(&mut v, "вращение", s.spin, norm.spin);
    times(&mut v, "ошибки", s.precision, norm.precision);
    v
}

/// A rubber in words, and after «вместо».
fn rubber_words(r: &Rubber) -> (&'static str, &'static str) {
    if r.grips() {
        ("гладкая накладка", "гладкой накладки")
    } else {
        ("длинные шипы", "длинных шипов")
    }
}

impl Ability {
    pub fn id(self) -> String {
        let s = match self {
            Ability::Legs => "legs",
            Ability::Reaction => "reaction",
            Ability::Anticipation => "anticipation",
            Ability::SpinReading => "spin_reading",
            Ability::Disguise => "disguise",
            Ability::Strokes(f, w) => {
                let f = match f {
                    Family::Attack => "attack",
                    Family::Control => "control",
                };
                return match w {
                    None => f.to_string(),
                    Some(w) => format!("{f}_{}", w.id()),
                };
            }
            Ability::Serve => "serve",
            Ability::Consistency => "consistency",
            Ability::Coping => "coping",
            Ability::Rubbers => "rubbers",
            Ability::Tactics => "tactics",
        };
        s.to_string()
    }

    /// The ability in words.
    pub fn ru(self) -> String {
        let s = match self {
            Ability::Legs => "ноги",
            Ability::Reaction => "реакция",
            Ability::Anticipation => "чтение замаха",
            Ability::SpinReading => "чтение вращения",
            Ability::Disguise => "маскировка",
            Ability::Strokes(f, w) => {
                let f = match f {
                    Family::Attack => "атакующие удары",
                    Family::Control => "защита и контроль",
                };
                return match w {
                    None => f.to_string(),
                    Some(w) => format!("{f} {}", w.ru()),
                };
            }
            Ability::Serve => "подача",
            Ability::Consistency => "надёжность",
            Ability::Coping => "трудные мячи",
            Ability::Rubbers => "накладки",
            Ability::Tactics => "тактика",
        };
        s.to_string()
    }

    /// Sets the ability of `p` to the norm's.
    pub fn reset(self, p: &mut Player, norm: &Player) {
        match self {
            Ability::Legs => {
                p.move_speed = norm.move_speed;
                p.accel = norm.accel;
                p.coping.reach = norm.coping.reach;
            }
            Ability::Reaction => p.reaction = norm.reaction,
            Ability::Anticipation => p.anticipation = norm.anticipation,
            Ability::SpinReading => p.spin_reading = norm.spin_reading,
            Ability::Disguise => p.disguise = norm.disguise,
            Ability::Strokes(f, w) => {
                for k in f.kinds() {
                    for w in wings(w) {
                        p.skills[k.index()][w.index()] = norm.skills[k.index()][w.index()];
                    }
                }
            }
            Ability::Serve => p.skills[Kind::Serve.index()] = norm.skills[Kind::Serve.index()],
            Ability::Consistency => p.consistency = norm.consistency,
            Ability::Coping => {
                p.coping.speed = norm.coping.speed;
                p.coping.spin = norm.coping.spin;
                p.coping.distance = norm.coping.distance;
            }
            Ability::Rubbers => p.rubbers = norm.rubbers,
            Ability::Tactics => p.tactics = norm.tactics,
        }
    }

    /// How `p` differs from the norm in this ability, in words; empty when it does not.
    pub fn changes(self, p: &Player, norm: &Player) -> String {
        let mut v = Vec::new();
        match self {
            Ability::Legs => {
                instead(&mut v, "скорость", p.move_speed, norm.move_speed, " м/с");
                instead(&mut v, "разгон", p.accel, norm.accel, " м/с²");
                times(&mut v, "ошибки на бегу", p.coping.reach, norm.coping.reach);
            }
            Ability::Reaction => instead(&mut v, "", p.reaction, norm.reaction, " с"),
            Ability::Anticipation => instead(&mut v, "", p.anticipation, norm.anticipation, ""),
            Ability::SpinReading => instead(&mut v, "", p.spin_reading, norm.spin_reading, ""),
            Ability::Disguise => instead(&mut v, "", p.disguise, norm.disguise, ""),
            Ability::Strokes(f, w) => {
                // the strokes changed alike together: «срезка, подрезка: ошибки ×0,75»
                let wing = w.unwrap_or(Wing::Fh);
                let mut alike: Vec<(Vec<&str>, Skill, Skill)> = Vec::new();
                for k in f.kinds() {
                    let (s, n) = (p.skill(k, wing), norm.skill(k, wing));
                    if s == n {
                        continue;
                    }
                    match alike.iter_mut().find(|(_, x, y)| *x == s && *y == n) {
                        Some((ks, _, _)) => ks.push(k.ru()),
                        None => alike.push((vec![k.ru()], s, n)),
                    }
                }
                let groups: Vec<String> = alike
                    .into_iter()
                    .map(|(ks, s, n)| {
                        format!("{}: {}", ks.join(", "), skill_words(s, n).join(", "))
                    })
                    .collect();
                return groups.join("; ");
            }
            Ability::Serve => {
                let k = Kind::Serve;
                if let Some(w) = [Wing::Fh, Wing::Bh]
                    .into_iter()
                    .find(|w| p.skill(k, *w) != norm.skill(k, *w))
                {
                    v = skill_words(p.skill(k, w), norm.skill(k, w));
                }
            }
            Ability::Consistency => times(&mut v, "ошибки", p.consistency, norm.consistency),
            Ability::Coping => {
                let (c, n) = (&p.coping, &norm.coping);
                times(&mut v, "против быстрого мяча", c.speed, n.speed);
                times(&mut v, "против сильного вращения", c.spin, n.spin);
                times(&mut v, "вдали от своей дистанции", c.distance, n.distance);
                if let Some(first) = v.first_mut() {
                    *first = format!("ошибки {first}");
                }
            }
            Ability::Rubbers => {
                for w in [Wing::Fh, Wing::Bh] {
                    let (r, n) = (p.rubber(w), norm.rubber(w));
                    if r != n {
                        let (rw, nw) = (rubber_words(r), rubber_words(n));
                        if rw.0 == nw.0 {
                            v.push(format!("{} другая накладка", w.ru()));
                        } else {
                            v.push(format!("{} {} вместо {}", w.ru(), rw.0, nw.1));
                        }
                    }
                }
            }
            Ability::Tactics => instead(&mut v, "", p.tactics, norm.tactics, ""),
        }
        v.join(", ")
    }
}

/// The abilities in which `p` differs from the norm, in the order of the report.
pub fn abilities(p: &Player, norm: &Player) -> Vec<Ability> {
    use Ability::*;
    let mut v = vec![Legs, Reaction, Anticipation, SpinReading, Disguise];
    for f in [Family::Attack, Family::Control] {
        // a family split by wing where the player's wings differ in it, as a forehand
        // player's do
        let split = f.kinds().iter().any(|k| {
            let i = k.index();
            p.skills[i][0] != p.skills[i][1] || norm.skills[i][0] != norm.skills[i][1]
        });
        if split {
            v.extend([Strokes(f, Some(Wing::Fh)), Strokes(f, Some(Wing::Bh))]);
        } else {
            v.push(Strokes(f, None));
        }
    }
    v.extend([Serve, Consistency, Coping, Rubbers, Tactics]);
    v.retain(|a| !a.changes(p, norm).is_empty());
    v
}

/// What an experiment changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// One of the owner's abilities set back to the norm's.
    Norm(Ability),
    /// The owner's tactics taken away: no plan against the opponent, nothing learnt in the
    /// match, no habits of the opponent noticed.
    NoTactics,
    /// The changes the user gave.
    Given,
}

impl What {
    pub fn id(self) -> String {
        match self {
            What::Norm(a) => a.id(),
            What::NoTactics => "no_tactics".into(),
            What::Given => "given".into(),
        }
    }

    pub fn ru(self) -> String {
        match self {
            What::Norm(a) => a.ru(),
            What::NoTactics => "без тактики".into(),
            What::Given => "свои изменения".into(),
        }
    }
}

/// The base series played again with something changed.
#[derive(Clone, Debug)]
pub struct Experiment {
    /// The player changed, or None when both are or the model is.
    pub owner: Option<usize>,
    pub what: What,
    /// What changed, in words (for `Given` as the user wrote it).
    pub changes: String,
    pub players: [Player; 2],
    pub tuning: Tuning,
}

/// For each player, each ability in which they differ from the norm set back to the norm's,
/// and their tactics taken away.
pub fn experiments(a: &Player, b: &Player, tun: &Tuning) -> Vec<Experiment> {
    let norm = archetypes::norm();
    let mut v = Vec::new();
    for (i, p) in [a, b].into_iter().enumerate() {
        for ab in abilities(p, &norm) {
            let mut players = [a.clone(), b.clone()];
            ab.reset(&mut players[i], &norm);
            v.push(Experiment {
                owner: Some(i),
                what: What::Norm(ab),
                changes: ab.changes(p, &norm),
                players,
                tuning: tun.clone(),
            });
        }
        if p.tactics > 0.0 {
            let mut players = [a.clone(), b.clone()];
            players[i].tactics = 0.0;
            v.push(Experiment {
                owner: Some(i),
                what: What::NoTactics,
                changes: format!(
                    "тактика {} → 0: ни плана на соперника, ни выводов по ходу матча, ни его привычек",
                    short(p.tactics)
                ),
                players,
                tuning: tun.clone(),
            });
        }
    }
    v
}

/// The experiments the user gives: `;` between experiments and `,` between the changes of
/// one, each `a.<field>=v` or `b.<field>=v` for a player (Player::set) or `<setting>=v`, with
/// or without `t.`, for the model (Tuning::set).
pub fn given(a: &Player, b: &Player, tun: &Tuning, spec: &str) -> Result<Vec<Experiment>, String> {
    let mut v = Vec::new();
    for exp in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let mut players = [a.clone(), b.clone()];
        let mut tuning = tun.clone();
        // a, b, the model
        let mut touched = [false; 3];
        for item in exp.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, x) = item
                .split_once('=')
                .ok_or_else(|| format!("«{item}»: нужно имя=значение"))?;
            let x: f64 = x
                .trim()
                .parse()
                .map_err(|_| format!("«{item}»: не число"))?;
            let k = k.trim();
            if let Some(f) = k.strip_prefix("a.") {
                players[0].set(f, x)?;
                touched[0] = true;
            } else if let Some(f) = k.strip_prefix("b.") {
                players[1].set(f, x)?;
                touched[1] = true;
            } else {
                tuning.set(k.strip_prefix("t.").unwrap_or(k), x)?;
                touched[2] = true;
            }
        }
        let owner = match touched {
            [true, false, false] => Some(0),
            [false, true, false] => Some(1),
            _ => None,
        };
        v.push(Experiment {
            owner,
            what: What::Given,
            changes: exp.to_string(),
            players,
            tuning,
        });
    }
    if v.is_empty() {
        return Err("нет ни одного изменения".into());
    }
    Ok(v)
}

/// Plays the base and every experiment on the same matches, with the luck in roles, on all
/// threads: the base's tally of each match first, then each experiment's. `progress` sees
/// the matches played of all.
pub fn run(
    a: &Player,
    b: &Player,
    cfg: &Config,
    exps: &[Experiment],
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Vec<Vec<Tally>> {
    let n = cfg.matches;
    let mut base = cfg.clone();
    base.layout = Layout::Roles;
    let mut plays: Vec<([&Player; 2], Config)> = vec![([a, b], base.clone())];
    for e in exps {
        let mut c = base.clone();
        c.tuning = e.tuning.clone();
        plays.push(([&e.players[0], &e.players[1]], c));
    }
    let jobs = plays.len() * n;
    let out = Mutex::new(vec![vec![Tally::default(); n]; plays.len()]);
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let threads = cfg.threads.max(1).min(jobs.max(1));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= jobs {
                        break;
                    }
                    let (k, i) = (j / n, j % n);
                    let ([pa, pb], c) = &plays[k];
                    let mut t = Tally::default();
                    let m = one_match(pa, pb, c, i, &mut |_, p| t.add(p));
                    t.win = m.winner == 0;
                    out.lock().unwrap()[k][i] = t;
                    progress(done.fetch_add(1, Ordering::Relaxed) + 1, jobs);
                }
            });
        }
    });
    out.into_inner().unwrap()
}

/// A's share of points and of matches in a run.
pub fn shares(t: &[Tally]) -> (f64, f64) {
    let (w, p) = t.iter().fold((0u64, 0u64), |(w, p), x| {
        (w + x.won() as u64, p + x.points() as u64)
    });
    let m = t.iter().filter(|x| x.win).count();
    (w as f64 / p.max(1) as f64, m as f64 / t.len().max(1) as f64)
}

/// A's share of the points on their own serve and on B's in a run.
pub fn serve_receive(t: &[Tally]) -> (f64, f64) {
    let sum = |f: fn(&Tally) -> [u32; 2]| {
        let (w, n) = t.iter().fold((0u64, 0u64), |(w, n), x| {
            let v = f(x);
            (w + v[0] as u64, n + v[1] as u64)
        });
        w as f64 / n.max(1) as f64
    };
    (sum(|x| x.serve), sum(|x| x.receive))
}

/// How an experiment changed A's shares, measured on the pairs of matches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effect {
    /// A's share of points in the base and in the experiment.
    pub points: [f64; 2],
    /// A's share of matches in the base and in the experiment.
    pub matches: [f64; 2],
    /// Half-widths of the 95% intervals of the two changes, measured on the pairs.
    pub points_ci: f64,
    pub matches_ci: f64,
    /// The same for two independent series of the same size, to show what the pairs gain.
    pub points_ci_apart: f64,
    pub matches_ci_apart: f64,
    /// The share of matches with the same winner in both runs.
    pub same_winner: f64,
}

impl Effect {
    /// The change of player `who`'s share of points from the base to the experiment, in
    /// percentage points.
    pub fn points_change(&self, who: usize) -> f64 {
        let d = 100.0 * (self.points[1] - self.points[0]);
        if who == 0 { d } else { -d }
    }

    /// The same for the share of matches.
    pub fn matches_change(&self, who: usize) -> f64 {
        let d = 100.0 * (self.matches[1] - self.matches[0]);
        if who == 0 { d } else { -d }
    }

    /// Whether the change of points is told apart from none.
    pub fn clear(&self) -> bool {
        (self.points[1] - self.points[0]).abs() > self.points_ci
    }
}

/// Compares two runs of the same matches. The share of points is a ratio of sums, so each
/// match enters its interval by its part in it (won − share · played, over the mean played):
/// the delta method, on the differences of the pairs.
pub fn effect(base: &[Tally], var: &[Tally]) -> Effect {
    assert_eq!(base.len(), var.len(), "the runs must play the same matches");
    assert!(base.len() >= 2, "a comparison needs two matches at least");
    let n = base.len() as f64;
    let (p0, m0) = shares(base);
    let (p1, m1) = shares(var);
    let per = |t: &[Tally]| t.iter().map(|x| x.points() as f64).sum::<f64>() / n;
    let (k0, k1) = (per(base), per(var));
    let (mut dd, mut aa, mut bb, mut wd, mut same) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (x, y) in base.iter().zip(var) {
        let a = (x.won() as f64 - p0 * x.points() as f64) / k0;
        let b = (y.won() as f64 - p1 * y.points() as f64) / k1;
        dd += (b - a) * (b - a);
        aa += a * a;
        bb += b * b;
        let d = (y.win as u8 as f64 - x.win as u8 as f64) - (m1 - m0);
        wd += d * d;
        same += (x.win == y.win) as u8 as f64;
    }
    let f = n * (n - 1.0);
    Effect {
        points: [p0, p1],
        matches: [m0, m1],
        points_ci: Z95 * (dd / f).sqrt(),
        matches_ci: Z95 * (wd / f).sqrt(),
        points_ci_apart: Z95 * ((aa + bb) / f).sqrt(),
        matches_ci_apart: Z95 * ((m0 * (1.0 - m0) + m1 * (1.0 - m1)) / (n - 1.0)).sqrt(),
        same_winner: same / n,
    }
}

/// A study: the players, the series, the experiments and the runs `run` gave for them.
pub struct Study<'a> {
    pub a: &'a Player,
    pub b: &'a Player,
    pub cfg: &'a Config,
    pub exps: &'a [Experiment],
    pub runs: &'a [Vec<Tally>],
    pub seconds: f64,
}

impl Study<'_> {
    fn effects(&self) -> Vec<Effect> {
        self.runs[1..]
            .iter()
            .map(|r| effect(&self.runs[0], r))
            .collect()
    }
}

/// A change in percentage points with its sign: +3,1, −0,6.
fn pp(x: f64) -> String {
    if x.abs() < 0.05 {
        "0,0".into()
    } else if x > 0.0 {
        format!("+{}", num(x, 1))
    } else {
        format!("−{}", num(-x, 1))
    }
}

/// The text report.
pub fn text(s: &Study) -> String {
    let mut o = String::new();
    let names = [name(s.a), name(s.b)];
    let n = s.cfg.matches;
    let effects = s.effects();
    let (p0, m0) = shares(&s.runs[0]);
    let _ = writeln!(o, "Что если: {} — {}", names[0], names[1]);
    let _ = writeln!(
        o,
        "{} {} до {} побед в партиях на одних и тех же сидах · {} {} · сид {} · {} с",
        n,
        plural(n as u64, "матч", "матча", "матчей"),
        s.cfg.best_of / 2 + 1,
        s.runs.len(),
        plural(s.runs.len() as u64, "серия", "серии", "серий"),
        s.cfg.seed,
        num(s.seconds, 0)
    );
    let _ = writeln!(o, "\nОснова");
    let (q, r) = serve_receive(&s.runs[0]);
    let _ = writeln!(
        o,
        "  {} выигрывает {}% очков и {}% матчей. При таком перевесе 1 пп очков стоит около {} пп матчей (по правилам счёта, если очки независимы).",
        names[0],
        num(100.0 * p0, 1),
        num(100.0 * m0, 1),
        num(match_per_point(q, r, s.cfg.best_of), 1)
    );

    // the norm's abilities and no tactics: what each gives its owner
    let mut auto: Vec<(usize, usize)> = s
        .exps
        .iter()
        .enumerate()
        .filter(|(_, e)| e.what != What::Given)
        .filter_map(|(k, e)| e.owner.map(|w| (k, w)))
        .collect();
    // what it gives = minus the change when it is taken away
    let gives = |k: usize, w: usize| -effects[k].points_change(w);
    auto.sort_by(|x, y| gives(y.0, y.1).abs().total_cmp(&gives(x.0, x.1).abs()));
    if !auto.is_empty() {
        let _ = writeln!(o, "\nЧто даёт игроку каждое его отличие от эталона");
        let _ = writeln!(
            o,
            "  Эталон — профессионал-универсал, от которого построены все типажи (множитель ×1 — у него). Число — на сколько процентных пунктов упали бы доли очков и матчей игрока, будь это у него как у эталона: плюс — сильная сторона, минус — слабая; ± — 95% интервал."
        );
        let cells = |k: usize, w: usize| {
            let e = &effects[k];
            (
                format!(
                    "{} ± {}",
                    pp(-e.points_change(w)),
                    num(100.0 * e.points_ci, 1)
                ),
                format!(
                    "{} ± {}",
                    pp(-e.matches_change(w)),
                    num(100.0 * e.matches_ci, 1)
                ),
            )
        };
        let clear: Vec<_> = auto.iter().filter(|(k, _)| effects[*k].clear()).collect();
        let w1 = auto
            .iter()
            .map(|&(k, w)| cells(k, w).0.chars().count())
            .max()
            .unwrap_or(0)
            .max(8);
        let w2 = auto
            .iter()
            .map(|&(k, w)| cells(k, w).1.chars().count())
            .max()
            .unwrap_or(0)
            .max(9);
        if !clear.is_empty() {
            let _ = writeln!(o, "  {}   {}", rpad("очки, пп", w1), rpad("матчи, пп", w2));
            for &&(k, w) in &clear {
                let (c1, c2) = cells(k, w);
                let e = &s.exps[k];
                let _ = writeln!(
                    o,
                    "  {}   {}   {} — {} ({})",
                    rpad(&c1, w1),
                    rpad(&c2, w2),
                    names[w],
                    e.what.ru(),
                    e.changes
                );
            }
        }
        let faint: Vec<String> = auto
            .iter()
            .filter(|(k, _)| !effects[*k].clear())
            .map(|&(k, w)| {
                format!(
                    "{} — {} ({} ± {})",
                    names[w],
                    s.exps[k].what.ru(),
                    pp(-effects[k].points_change(w)),
                    num(100.0 * effects[k].points_ci, 1)
                )
            })
            .collect();
        if !faint.is_empty() {
            let _ = writeln!(
                o,
                "  Неотличимы от нуля на {} {} (очки, пп): {}.",
                n,
                plural(n as u64, "матче", "матчах", "матчах"),
                faint.join("; ")
            );
        }

        // the summary: the strengths and weaknesses that decide the most
        let line = |k: usize, w: usize| {
            format!(
                "{} — {} ({} пп очков, {} пп матчей)",
                names[w],
                s.exps[k].what.ru(),
                pp(gives(k, w)),
                pp(-effects[k].matches_change(w))
            )
        };
        // only what weighs at least a fifth of the weightiest
        let top = clear
            .iter()
            .map(|(k, w)| gives(*k, *w).abs())
            .fold(0.0, f64::max);
        let big = |k: usize, w: usize| gives(k, w).abs() >= 0.2 * top;
        let mut strong: Vec<_> = clear
            .iter()
            .filter(|(k, w)| gives(*k, *w) > 0.0 && big(*k, *w))
            .collect();
        strong.sort_by(|x, y| gives(y.0, y.1).total_cmp(&gives(x.0, x.1)));
        let mut weak: Vec<_> = clear
            .iter()
            .filter(|(k, w)| gives(*k, *w) < 0.0 && big(*k, *w))
            .collect();
        weak.sort_by(|x, y| gives(x.0, x.1).total_cmp(&gives(y.0, y.1)));
        if !strong.is_empty() || !weak.is_empty() {
            let _ = writeln!(o, "\nГлавное");
        }
        if !strong.is_empty() {
            let v: Vec<String> = strong.iter().take(3).map(|&&&(k, w)| line(k, w)).collect();
            let _ = writeln!(o, "  • Больше всего игрокам дают: {}.", v.join(", "));
        }
        if !weak.is_empty() {
            let v: Vec<String> = weak.iter().take(2).map(|&&&(k, w)| line(k, w)).collect();
            let _ = writeln!(o, "  • Больше всего мешает: {}.", v.join(", "));
        }
    }

    // the user's own changes
    let own: Vec<usize> = (0..s.exps.len())
        .filter(|&k| s.exps[k].what == What::Given)
        .collect();
    if !own.is_empty() {
        let _ = writeln!(o, "\nЧто если");
        for k in own {
            let (e, x) = (&effects[k], &s.exps[k]);
            let w = x.owner.unwrap_or(0);
            let share = |v: [f64; 2]| if w == 0 { v } else { [1.0 - v[0], 1.0 - v[1]] };
            let (p, m) = (share(e.points), share(e.matches));
            let _ = writeln!(
                o,
                "  {}: {} — очки {}% → {}% ({} ± {} пп), матчи {}% → {}% ({} ± {} пп)",
                x.changes,
                names[w],
                num(100.0 * p[0], 1),
                num(100.0 * p[1], 1),
                pp(e.points_change(w)),
                num(100.0 * e.points_ci, 1),
                num(100.0 * m[0], 1),
                num(100.0 * m[1], 1),
                pp(e.matches_change(w)),
                num(100.0 * e.matches_ci, 1)
            );
            if s.runs[k + 1] == s.runs[0] {
                let _ = writeln!(
                    o,
                    "    Все матчи вышли с теми же очками, что в основе: похоже, на игру это не влияет (так, forced и winner_d только делят очки в отчёте)."
                );
            }
        }
    }

    // how it is counted
    let mut gain: Vec<f64> = effects
        .iter()
        .filter(|e| e.points_ci > 0.0)
        .map(|e| e.points_ci_apart / e.points_ci)
        .collect();
    gain.sort_by(f64::total_cmp);
    let _ = writeln!(o, "\nКак считается");
    let _ = writeln!(
        o,
        "  • Каждая серия играет те же матчи, что и основа: у каждого очка и каждого удара свои случайные числа по ролям (реакция, чтение замаха, ошибки ракетки…), поэтому изменение меняет только то, на что действует, а разница меряется по парам матчей."
    );
    if let Some(g) = gain.get(gain.len() / 2) {
        let _ = writeln!(
            o,
            "  • Интервалы по очкам от этого в {} раза уже, чем у двух независимых серий такого же размера (медиана по сериям).",
            num(*g, 1)
        );
    }
    let _ = writeln!(
        o,
        "  • Удача здесь разложена иначе, чем в `ttsim series`, поэтому основа немного отличается от его отчёта с тем же сидом: это другая выборка тех же матчей."
    );
    if !auto.is_empty() {
        let _ = writeln!(
            o,
            "  • Отличия не складываются: умения работают вместе, и каждое меряется при остальных как есть. Манера игры (дистанция, выбор ударов, риск, подачи) — не умение, её не трогаем; любое число можно поменять через --change."
        );
    }
    o
}

/// The report as JSON. Shares are A's, as fractions; the intervals are 95% half-widths.
pub fn json(s: &Study) -> String {
    let id = |p: &Player| {
        jstr(&format!(
            "{}{}",
            p.id,
            if p.left_handed { ":left" } else { "" }
        ))
    };
    let (p0, m0) = shares(&s.runs[0]);
    let effects = s.effects();
    let exps: Vec<String> = s
        .exps
        .iter()
        .zip(&effects)
        .map(|(x, e)| {
            format!(
                "{{\"owner\": {}, \"kind\": {}, \"label\": {}, \"changes\": {}, \"points\": [{}, {}], \"matches\": [{}, {}], \"points_ci\": {}, \"matches_ci\": {}, \"points_ci_unpaired\": {}, \"matches_ci_unpaired\": {}, \"same_winner\": {}}}",
                match x.owner {
                    Some(0) => "\"a\"",
                    Some(_) => "\"b\"",
                    None => "null",
                },
                jstr(&x.what.id()),
                jstr(&x.what.ru()),
                jstr(&x.changes),
                jf(e.points[0]),
                jf(e.points[1]),
                jf(e.matches[0]),
                jf(e.matches[1]),
                jf(e.points_ci),
                jf(e.matches_ci),
                jf(e.points_ci_apart),
                jf(e.matches_ci_apart),
                jf(e.same_winner)
            )
        })
        .collect();
    format!(
        "{{\"a\": {}, \"b\": {}, \"matches\": {}, \"best_of\": {}, \"seed\": {}, \"seconds\": {}, \"luck\": \"roles\", \"base\": {{\"points\": {}, \"matches\": {}, \"matches_per_point\": {}}}, \"experiments\": [{}]}}",
        id(s.a),
        id(s.b),
        s.cfg.matches,
        s.cfg.best_of,
        s.cfg.seed,
        jf(s.seconds),
        jf(p0),
        jf(m0),
        jf({
            let (q, r) = serve_receive(&s.runs[0]);
            match_per_point(q, r, s.cfg.best_of)
        }),
        exps.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tally(won: u32, points: u32, win: bool) -> Tally {
        Tally {
            serve: [won / 2, points / 2],
            receive: [won - won / 2, points - points / 2],
            win,
        }
    }

    #[test]
    fn the_same_runs_differ_by_nothing() {
        let t: Vec<Tally> = (0..50).map(|i| tally(40 + i % 7, 80, i % 3 == 0)).collect();
        let e = effect(&t, &t);
        assert_eq!(e.points_change(0), 0.0);
        assert_eq!(e.points_ci, 0.0);
        assert_eq!(e.matches_ci, 0.0);
        assert!(e.points_ci_apart > 0.0);
        assert_eq!(e.same_winner, 1.0);
    }

    #[test]
    fn pairs_measure_a_shift_more_tightly_than_two_samples() {
        // every match of the experiment is its base match with one point more for A
        let base: Vec<Tally> = (0..200)
            .map(|i| tally(30 + (i * 7919 % 21), 72, i % 2 == 0))
            .collect();
        let var: Vec<Tally> = base
            .iter()
            .map(|t| tally(t.won() + 1, t.points(), t.win))
            .collect();
        let e = effect(&base, &var);
        assert!((e.points_change(0) - 100.0 / 72.0).abs() < 1e-9);
        assert!((e.points_change(1) + 100.0 / 72.0).abs() < 1e-9);
        assert!(e.points_ci < 0.1 * e.points_ci_apart, "{e:?}");
    }

    #[test]
    fn each_type_differs_from_the_norm_in_what_makes_it() {
        let norm = archetypes::norm();
        assert!(abilities(&norm, &norm).is_empty());
        let f = abilities(&archetypes::forehand(), &norm);
        assert!(f.contains(&Ability::Legs));
        assert!(f.contains(&Ability::Strokes(Family::Attack, Some(Wing::Fh))));
        assert!(f.contains(&Ability::Strokes(Family::Attack, Some(Wing::Bh))));
        let c = abilities(&archetypes::chopper(), &norm);
        assert!(c.contains(&Ability::Rubbers));
        assert!(c.contains(&Ability::Strokes(Family::Control, None)));
        assert!(!c.contains(&Ability::Legs));
        // set back, an ability is the norm's
        let mut p = archetypes::amateur();
        for a in abilities(&p.clone(), &norm) {
            a.reset(&mut p, &norm);
        }
        assert!(abilities(&p, &norm).is_empty());
    }

    #[test]
    fn the_words_name_what_differs() {
        let norm = archetypes::norm();
        let ch = archetypes::chopper();
        assert_eq!(
            Ability::Rubbers.changes(&ch, &norm),
            "слева длинные шипы вместо гладкой накладки"
        );
        assert_eq!(
            Ability::Strokes(Family::Control, None).changes(&ch, &norm),
            "подрезка, срезка: ошибки ×0,75"
        );
        assert_eq!(
            Ability::Legs.changes(&archetypes::forehand(), &norm),
            "скорость 3,5 м/с вместо 3, разгон 12 м/с² вместо 10, ошибки на бегу ×0,85"
        );
    }

    #[test]
    fn given_changes_name_their_owner() {
        let (a, b) = (archetypes::allround(), archetypes::chopper());
        let t = Tuning::default();
        let v = given(
            &a,
            &b,
            &t,
            "b.reaction=0.2;a.tactics=0,a.precision.loop.fh=0.9;k_learn=0",
        )
        .unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].owner, Some(1));
        assert_eq!(v[0].players[1].reaction, 0.2);
        assert_eq!(v[1].owner, Some(0));
        assert_eq!(v[1].players[0].skill(Kind::Loop, Wing::Fh).precision, 0.9);
        assert_eq!(v[1].players[0].skill(Kind::Loop, Wing::Bh).precision, 1.0);
        assert_eq!(v[2].owner, None);
        assert_eq!(v[2].tuning.k_learn, 0.0);
        assert!(given(&a, &b, &t, "a.nothing=1").is_err());
        assert!(given(&a, &b, &t, "a.reaction").is_err());
    }
}
