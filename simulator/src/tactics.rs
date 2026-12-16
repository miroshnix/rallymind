//! Tactics (stage 4): what a player chooses against this opponent, and how that changes in
//! the match.
//!
//! Every choice a player makes is a draw from weights (a `Decision` among its arms): which
//! serve and where to, how to answer a short ball, which stroke for each kind of long ball,
//! where to send a rally ball and how much to risk on it. The weights start from the player's
//! style, changed by a plan against the opponent. Coaches agree on how to play a defender far
//! from the table: drop the ball short to bring them in and attack the next ball, play to the
//! middle, keep looping patiently rather than going for a winner too soon; and attackers
//! serve and receive long against defenders far more than against other attackers
//! (Nikolakakis, Bebetsos and Chatzopoulos 2025, 42 matches at the top). A player who thinks
//! about the game (`Player::tactics`) comes in with more of that plan.
//!
//! In the match they learn. After each point every choice they made in it is credited with its
//! result, the last stroke fully and each earlier one `LAMBDA` times less, and a choice that has
//! won more than the others made in the same spot is chosen more often, one that has lost more
//! less often. What they know is shrunk towards "no different from the rest" by `SHRINK`
//! points' worth, so a few lucky points do not turn their game round, and how much it changes
//! their choices is their tactical sense (`Player::tactics` times `Tuning::k_learn`).
//!
//! The opponent learns too (`Habits`): a serve they have returned many times they read better,
//! and a player who drops the ball short a lot or keeps playing to one side finds the opponent
//! waiting for it. What works is worth less the more it is repeated, as in real matches.
use crate::luck::{Dice, Role};
use crate::player::{Player, Situation};
use crate::rally::{Point, Shot};
use crate::rng::pick_by;
use crate::strokes::{KINDS, Kind, N_KINDS, N_SERVES, SERVES, ServeKind};

/// The choices a player makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Decision {
    /// Which serve (`strokes::SERVES`).
    Serve,
    /// Where to serve: the receiver's forehand, their elbow (the middle), their backhand.
    ServeTo,
    /// Against a short ball: push short, push long, flick.
    Short,
    /// The stroke against a long backspin ball (an arm for each `Kind`, and the drop shot
    /// `DROP`), a slow topspin ball, a fast one, a high one.
    LongBack,
    TopSlow,
    TopFast,
    High,
    /// Where to send a ball after the serve: the opponent's forehand, their elbow, their
    /// backhand.
    Place,
    /// How much to risk on a stroke after the serve (`TEMPO`): safer, as usual, harder.
    Tempo,
}

pub const N_DECISIONS: usize = 9;
pub const DECISIONS: [Decision; N_DECISIONS] = [
    Decision::Serve,
    Decision::ServeTo,
    Decision::Short,
    Decision::LongBack,
    Decision::TopSlow,
    Decision::TopFast,
    Decision::High,
    Decision::Place,
    Decision::Tempo,
];

/// The most arms a decision has: a stroke of each kind, and the drop shot.
pub const ARMS: usize = N_KINDS + 1;

/// The drop shot among the strokes against a long backspin ball: a push played short, so
/// that a defender far from the table has to come in for it.
pub const DROP: usize = N_KINDS;

/// What each tempo changes: the effort put into the stroke and the risk taken (the margins
/// left over the net and inside the lines), safer, as usual, harder.
pub const TEMPO: [(f64, f64); 3] = [(-0.15, -0.2), (0.0, 0.0), (0.12, 0.15)];

/// The share of their strokes a player with full tactical sense plays safer and harder than
/// usual, each, to find out what works against this opponent.
pub const TEMPO_VARY: f64 = 0.15;

/// How much of what they have learnt a player trusts: what an arm brought is shrunk towards
/// the average of its decision by this many points' worth.
pub const SHRINK: f64 = 6.0;

/// The credit of each earlier stroke of a point, relative to the next one.
pub const LAMBDA: f64 = 0.5;

/// The most learning multiplies or divides an arm's weight by.
pub const CAP: f64 = 4.0;

/// The share of drop shots against long backspin balls in the plan against a defender.
pub const DROP_SHARE: f64 = 0.25;

/// A drop shot is played against a ball whose bounce peaks no farther than this behind the
/// end line (m): one the player can meet near the table, so that it drops short.
pub const DROP_REACH: f64 = 0.4;

/// The height over the net a drop shot is played at, from a safe one (effort 0) to an all-out
/// one (m): a soft, higher arc than a push, so that the ball dies on the table.
pub const DROP_CLEAR: (f64, f64) = (0.20, 0.12);

impl Decision {
    pub fn index(self) -> usize {
        self as usize
    }

    /// The decision for a ball of a kind.
    pub fn of(sit: Situation) -> Decision {
        match sit {
            Situation::Short => Decision::Short,
            Situation::LongBack => Decision::LongBack,
            Situation::TopSlow => Decision::TopSlow,
            Situation::TopFast => Decision::TopFast,
            Situation::High => Decision::High,
        }
    }

    pub fn arms(self) -> usize {
        match self {
            Decision::Serve => N_SERVES,
            Decision::ServeTo | Decision::Short | Decision::Place | Decision::Tempo => 3,
            _ => ARMS,
        }
    }

    /// The decision in words, to go before an arm: «против длинного нижнего: топспин».
    pub fn ru(self) -> &'static str {
        match self {
            Decision::Serve => "подача",
            Decision::ServeTo => "куда подаёт",
            Decision::Short => "против короткого мяча",
            Decision::LongBack => "против длинного нижнего",
            Decision::TopSlow => "против верхнего",
            Decision::TopFast => "против быстрого верхнего",
            Decision::High => "против высокого",
            Decision::Place => "куда играет",
            Decision::Tempo => "риск",
        }
    }

    /// An arm in words.
    pub fn arm_ru(self, a: usize) -> &'static str {
        const TO: [&str; 3] = ["под форхенд", "в середину", "под бэкхенд"];
        match self {
            Decision::Serve => SERVES[a].ru(),
            Decision::ServeTo | Decision::Place => TO[a],
            Decision::Short => ["короткая подрезка", "длинная подрезка", "флик"][a],
            Decision::Tempo => ["осторожнее", "как обычно", "рискованнее"][a],
            _ if a == DROP => "укороченный",
            _ => KINDS[a].ru(),
        }
    }

    /// An arm as an id, for CSV and JSON.
    pub fn arm_id(self, a: usize) -> &'static str {
        const TO: [&str; 3] = ["forehand", "middle", "backhand"];
        match self {
            Decision::Serve => SERVES[a].id(),
            Decision::ServeTo | Decision::Place => TO[a],
            Decision::Short => ["push_short", "push_long", "flick"][a],
            Decision::Tempo => ["safer", "usual", "harder"][a],
            _ if a == DROP => "drop",
            _ => KINDS[a].id(),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Decision::Serve => "serve",
            Decision::ServeTo => "serve_to",
            Decision::Short => "short",
            Decision::LongBack => "long_back",
            Decision::TopSlow => "top_slow",
            Decision::TopFast => "top_fast",
            Decision::High => "high",
            Decision::Place => "place",
            Decision::Tempo => "tempo",
        }
    }
}

/// Weights or sums for every arm of every decision.
pub type Table = [[f64; ARMS]; N_DECISIONS];

/// How much of a defender the opponent is: 0 for one who plays 1.2 m behind the end line or
/// nearer, 1 from 1.8 m.
pub fn defender(opp: &Player) -> f64 {
    ((opp.distance - 1.2) / 0.6).clamp(0.0, 1.0)
}

/// Multiplies a row's weights by `g`, as far as `w` (0: not at all, 1: fully).
fn scale(row: &mut [f64; ARMS], g: &[f64], w: f64) {
    for (x, g) in row.iter_mut().zip(g) {
        *x *= 1.0 + w * (g - 1.0);
    }
}

/// The weights a player starts a match with: their style, and their plan against this
/// opponent as far as they think about the game (`k_plan` times their `tactics`).
pub fn plan(me: &Player, opp: &Player, k_plan: f64) -> Table {
    use Decision as D;
    let mut t = [[0.0; ARMS]; N_DECISIONS];
    t[D::Serve.index()][..N_SERVES].copy_from_slice(&me.serves);
    t[D::ServeTo.index()][..3].copy_from_slice(&me.placement);
    t[D::Short.index()][..3].copy_from_slice(&me.short_receive);
    for sit in [
        Situation::LongBack,
        Situation::TopSlow,
        Situation::TopFast,
        Situation::High,
    ] {
        t[D::of(sit).index()][..N_KINDS].copy_from_slice(&me.weights(sit));
    }
    t[D::Place.index()][..3].copy_from_slice(&me.placement);
    let v = TEMPO_VARY * (k_plan * me.tactics).min(1.0);
    t[D::Tempo.index()][..3].copy_from_slice(&[v, 1.0 - 2.0 * v, v]);
    let w = (k_plan * me.tactics).min(1.0) * defender(opp);
    if w > 0.0 {
        // against a defender: serve long, to the backhand, and push the short serves long;
        // the three short serves first, then the half-long and the two long ones
        let long = |k: ServeKind| {
            if k.spec().long || k == ServeKind::HalfLong {
                2.0
            } else {
                0.75
            }
        };
        let g: Vec<f64> = SERVES.iter().map(|&k| long(k)).collect();
        scale(&mut t[D::Serve.index()], &g, w);
        scale(&mut t[D::ServeTo.index()], &[0.6, 1.0, 1.6], w);
        scale(&mut t[D::Short.index()], &[0.7, 1.5, 1.0], w);
        // drop shots against their long chops and pushes, to bring them in
        let lb = &mut t[D::LongBack.index()];
        lb[DROP] = DROP_SHARE * w * lb.iter().sum::<f64>();
        // the middle, where the defender has to decide between forehand and backhand
        scale(&mut t[D::Place.index()], &[0.75, 1.8, 0.75], w);
        // patience: loop safely and wait for the ball to kill
        let tempo = &mut t[D::Tempo.index()];
        for (x, p) in tempo.iter_mut().zip([0.45, 0.45, 0.10]) {
            *x = (1.0 - w) * *x + w * p;
        }
    }
    t
}

/// The choices a stroke came from: (decision, arm).
pub fn choices(s: &Shot) -> Vec<(Decision, usize)> {
    let mut out = Vec::with_capacity(3);
    if let Some(k) = s.serve {
        out.push((Decision::Serve, k.index()));
        if let Some(p) = s.place {
            out.push((Decision::ServeTo, p as usize));
        }
        return out;
    }
    if let (Some(sit), Some(a)) = (s.situation, s.arm) {
        out.push((Decision::of(sit), a as usize));
    }
    if let Some(p) = s.place {
        out.push((Decision::Place, p as usize));
    }
    if let Some(t) = s.tempo {
        out.push((Decision::Tempo, t as usize));
    }
    out
}

/// What a player has in mind in a match: the weights they started with and what each choice
/// has brought them since.
#[derive(Clone, Debug)]
pub struct Tactics {
    /// The weights they start the match with (`plan`).
    pub plan: Table,
    /// What each arm has brought: the sum of its credits times its results (+1 for a point
    /// won, -1 for one lost), and the sum of its credits.
    sum: Table,
    credit: Table,
    /// How much what they learn changes their choices (0: not at all).
    beta: f64,
}

impl Tactics {
    pub fn new(me: &Player, opp: &Player, k_plan: f64, k_learn: f64) -> Tactics {
        Tactics {
            plan: plan(me, opp, k_plan),
            sum: [[0.0; ARMS]; N_DECISIONS],
            credit: [[0.0; ARMS]; N_DECISIONS],
            beta: k_learn * me.tactics,
        }
    }

    /// The weights of a decision's arms now: the plan, each arm multiplied by what it has
    /// brought against the average of the decision.
    pub fn weights(&self, d: Decision) -> [f64; ARMS] {
        let i = d.index();
        let mut w = self.plan[i];
        let total: f64 = self.credit[i].iter().sum();
        if self.beta == 0.0 || total == 0.0 {
            return w;
        }
        let mean = self.sum[i].iter().sum::<f64>() / total;
        for (a, x) in w.iter_mut().enumerate() {
            if *x > 0.0 {
                let v = (self.sum[i][a] + SHRINK * mean) / (self.credit[i][a] + SHRINK);
                *x *= (self.beta * (v - mean)).clamp(-CAP.ln(), CAP.ln()).exp();
            }
        }
        w
    }

    /// Draws an arm of a decision with the number of role `role` (`draw`).
    pub fn pick(&self, d: Decision, dice: &mut Dice, role: Role) -> usize {
        draw(&self.weights(d), dice, role)
    }

    /// After a point: credits each choice player `me` made in it with its result, the last
    /// stroke fully and each earlier one `LAMBDA` times less.
    pub fn learn(&mut self, p: &Point, me: usize) {
        if self.beta == 0.0 {
            return;
        }
        let result = if p.winner == me { 1.0 } else { -1.0 };
        let mut c = 1.0;
        for s in p.shots.iter().rev().filter(|s| s.by == me) {
            for (d, a) in choices(s) {
                self.sum[d.index()][a] += c * result;
                self.credit[d.index()][a] += c;
            }
            c *= LAMBDA;
        }
    }
}

/// Draws an arm by its weight with the number of role `role`. A decision with a single arm
/// left is no draw, nor one with none (the first arm, as `Rng::pick`).
pub fn draw(w: &[f64; ARMS], dice: &mut Dice, role: Role) -> usize {
    let mut open = w.iter().enumerate().filter(|(_, x)| **x > 0.0);
    match (open.next(), open.next()) {
        (Some((a, _)), None) => a,
        (None, _) => 0,
        _ => pick_by(w, dice.uniform(role)),
    }
}

/// How many returns of a serve make a receiver half used to it.
pub const USED_N0: f64 = 4.0;

/// What a player has noticed of the opponent's play in the match.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Habits {
    /// The opponent's serves of each kind that came into play.
    pub serves: [u32; N_SERVES],
    /// The opponent's strokes against a long ball after the serve, and how many of them were
    /// drop shots.
    pub answers: u32,
    pub drops: u32,
    /// Where the opponent sent their balls after the serve: to the player's forehand corner,
    /// their elbow, their backhand corner.
    pub places: [u32; 3],
}

impl Habits {
    /// How used a receiver is to a serve they have returned n times, 0..1.
    pub fn used_to(&self, k: ServeKind) -> f64 {
        let n = self.serves[k.index()] as f64;
        n / (n + USED_N0)
    }

    /// The share of their strokes against a long ball the opponent is expected to drop short:
    /// none until they have seen a drop shot, about the share seen once they have seen many.
    pub fn drop_share(&self) -> f64 {
        self.drops as f64 / (self.answers as f64 + 5.0)
    }

    /// How much more often the opponent's balls are expected in the player's forehand corner
    /// than in their backhand corner, -1..1: 0 until they have seen a few.
    pub fn forehand_lean(&self) -> f64 {
        let n = self.places.iter().sum::<u32>() as f64 + 6.0;
        (self.places[0] as f64 - self.places[2] as f64) / n
    }

    /// After a point: what player `me` saw the opponent do in it.
    pub fn watch(&mut self, p: &Point, me: usize) {
        use crate::rally::Outcome;
        for s in p
            .shots
            .iter()
            .filter(|s| s.by != me && s.outcome == Outcome::In)
        {
            if let Some(k) = s.serve {
                self.serves[k.index()] += 1;
                continue;
            }
            if s.situation.is_some_and(|x| x != Situation::Short) {
                self.answers += 1;
                self.drops += (s.arm == Some(DROP as u8)) as u32;
            }
            if let Some(to) = s.place {
                self.places[to as usize] += 1;
            }
        }
    }
}

/// The stroke for a ball of a kind, from the arm chosen: the kind, and whether a push is to
/// go short.
pub fn stroke_of(sit: Situation, arm: usize) -> (Kind, bool) {
    match (sit, arm) {
        (Situation::Short, 0) => (Kind::Push, true),
        (Situation::Short, 1) => (Kind::Push, false),
        (Situation::Short, _) => (Kind::Flick, false),
        (_, DROP) => (Kind::Push, true),
        (_, a) => (KINDS[a], false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archetypes;
    use crate::rally::{Outcome, Shot};
    use crate::strokes::Wing;

    fn shot(n: u16, by: usize, sit: Situation, arm: usize, place: u8) -> Shot {
        let mut s = Shot::new(n, by, Kind::Loop, Wing::Fh);
        s.situation = Some(sit);
        s.arm = Some(arm as u8);
        s.place = Some(place);
        s.tempo = Some(1);
        s.outcome = Outcome::In;
        s
    }

    fn point(winner: usize, shots: Vec<Shot>) -> Point {
        Point {
            server: 0,
            winner,
            lets: 0,
            shots,
            travel: [0.0; 2],
            ways: None,
        }
    }

    #[test]
    fn the_plan_against_a_defender_drops_short_and_plays_the_middle() {
        let (fh, chopper, closer) = (
            archetypes::forehand(),
            archetypes::chopper(),
            archetypes::closer(),
        );
        let lb = Decision::LongBack.index();
        let place = Decision::Place.index();
        let vs_def = plan(&fh, &chopper, 1.0);
        let vs_att = plan(&fh, &closer, 1.0);
        assert!(vs_def[lb][DROP] > 0.05);
        assert_eq!(vs_att[lb][DROP], 0.0);
        let mid = |t: &Table| t[place][1] / t[place].iter().sum::<f64>();
        assert!(mid(&vs_def) > mid(&vs_att) + 0.1);
        // without a plan: the style, exactly, and no other tempo than the usual one
        let none = plan(&fh, &chopper, 0.0);
        assert_eq!(none[lb][..N_KINDS], fh.weights(Situation::LongBack));
        assert_eq!(none[Decision::Tempo.index()][..3], [0.0, 1.0, 0.0]);
        assert_eq!(none[Decision::Serve.index()][..N_SERVES], fh.serves);
    }

    #[test]
    fn a_choice_that_wins_is_chosen_more_and_one_that_loses_less() {
        let (a, b) = (archetypes::allround(), archetypes::allround());
        let mut t = Tactics::new(&a, &b, 0.0, 5.0);
        let lb = Decision::LongBack;
        let loop_ = Kind::Loop.index();
        let push = Kind::Push.index();
        let before = t.weights(lb);
        for i in 0..40 {
            // pushes win three points in four, loops one in two
            let arm = if i % 4 == 0 { push } else { loop_ };
            let won = if arm == push { i % 16 != 0 } else { i % 2 == 0 };
            let p = point(
                if won { 0 } else { 1 },
                vec![shot(2, 0, Situation::LongBack, arm, 1)],
            );
            t.learn(&p, 0);
        }
        let after = t.weights(lb);
        let share = |w: &[f64; ARMS]| w[push] / (w[push] + w[loop_]);
        assert!(share(&after) > share(&before) + 0.03);
        // what is learnt is bounded
        assert!(after[push] <= before[push] * CAP * 1.0001);
        // no tactical sense, no learning
        let mut dull = Tactics::new(&a, &b, 0.0, 0.0);
        dull.learn(&point(0, vec![shot(2, 0, Situation::LongBack, push, 1)]), 0);
        assert_eq!(dull.weights(lb), before);
    }

    #[test]
    fn the_last_stroke_of_a_point_gets_the_most_credit() {
        let (a, b) = (archetypes::allround(), archetypes::allround());
        let mut t = Tactics::new(&a, &b, 0.0, 5.0);
        let p = point(
            0,
            vec![
                shot(2, 0, Situation::TopSlow, Kind::Drive.index(), 0),
                shot(3, 1, Situation::TopSlow, Kind::Loop.index(), 0),
                shot(4, 0, Situation::TopFast, Kind::Block.index(), 2),
            ],
        );
        t.learn(&p, 0);
        let ts = Decision::TopSlow.index();
        let tf = Decision::TopFast.index();
        assert_eq!(t.credit[tf][Kind::Block.index()], 1.0);
        assert_eq!(t.credit[ts][Kind::Drive.index()], LAMBDA);
        // the opponent's strokes are not theirs to learn from
        assert_eq!(t.credit[ts][Kind::Loop.index()], 0.0);
    }

    #[test]
    fn a_decision_with_one_arm_left_takes_no_draw() {
        let (a, b) = (archetypes::allround(), archetypes::allround());
        let t = Tactics::new(&a, &b, 0.0, 0.0);
        let mut r1 = crate::rng::Rng::new(5);
        let mut r2 = crate::rng::Rng::new(5);
        assert_eq!(
            t.pick(Decision::Tempo, &mut Dice::Seq(&mut r1), Role::Tempo),
            1
        );
        assert_eq!(r1.uniform(), r2.uniform());
    }

    #[test]
    fn habits_are_noticed_and_expected() {
        let mut h = Habits::default();
        assert_eq!(h.drop_share(), 0.0);
        assert_eq!(h.forehand_lean(), 0.0);
        let shots = (0..10u16)
            .map(|n| {
                shot(
                    n + 2,
                    1,
                    Situation::LongBack,
                    if n < 4 { DROP } else { 3 },
                    0,
                )
            })
            .collect();
        h.watch(&point(1, shots), 0);
        assert_eq!((h.answers, h.drops), (10, 4));
        assert!(h.drop_share() > 0.25);
        assert!(h.forehand_lean() > 0.6);
        // their own strokes tell them nothing about the opponent
        h.watch(&point(0, vec![shot(2, 0, Situation::LongBack, DROP, 2)]), 0);
        assert_eq!((h.answers, h.drops, h.places), (10, 4, [10, 0, 0]));
        assert!(h.used_to(ServeKind::ShortBack) == 0.0);
    }

    #[test]
    fn every_arm_has_a_name() {
        for d in DECISIONS {
            for a in 0..d.arms() {
                assert!(!d.arm_ru(a).is_empty() && !d.arm_id(a).is_empty());
            }
        }
        assert_eq!(stroke_of(Situation::LongBack, DROP), (Kind::Push, true));
        assert_eq!(stroke_of(Situation::Short, 2), (Kind::Flick, false));
    }
}
