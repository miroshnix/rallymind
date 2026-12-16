//! The point as a chain of strokes (stage 5). At each stroke the player wins the point (a
//! ball the opponent does not return, or fails to return under very high difficulty), errs,
//! or the ball goes on to the opponent: a Markov chain over the number of the stroke, as the
//! performance analyses of table tennis model a point (Pfeiffer, Zhang & Hohmann 2010;
//! Wenninger & Lames 2016). Strokes 1 to 6 are states of their own; from the seventh on, the
//! server's strokes (7, 9, …) are one state and the receiver's (8, 10, …) another, passing
//! the ball to each other until the point ends.
//!
//! Counted over a series (stats.rs), the chain gives each player's chances to win and to err
//! at each stroke, the chance the server wins the point from each, and through the rules
//! (rules.rs) the chance to win a game and a match if the points were independent. Its
//! derivatives say what a match turns on: how much a player's share of matches would change
//! if they erred, or won outright, one percentage point more often at a stroke, the other
//! outcomes of that stroke making room in proportion (Lames' compensation), and if they
//! played riskier, a point more of both at every stroke.
use crate::rally::{Outcome, Point, Shot};
use crate::rules::Game;

/// The states of the chain: strokes 1 to 6, then the server's and the receiver's rally
/// strokes.
pub const N_CHAIN: usize = 8;

/// The state of stroke `n` (the serve is 1).
pub fn class(n: usize) -> usize {
    match n {
        0 => panic!("strokes are counted from 1"),
        1..=6 => n - 1,
        _ if n % 2 == 1 => 6,
        _ => 7,
    }
}

/// Whether a state is the server's: strokes 1, 3, 5, and 7, 9, ….
pub fn server_state(c: usize) -> bool {
    c.is_multiple_of(2)
}

/// What a stroke did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Won the point.
    Won,
    /// Lost it by an error.
    Erred,
    /// Went on to the opponent.
    On,
}

/// Walks the strokes of a point: `f` sees each stroke's player, state and step. A ball the
/// opponent could not reach, or failed under difficulty `winner_d` or more, is the previous
/// stroke's winner and no stroke of theirs (as the series report counts winners); a rally
/// stopped by the cap on strokes ends with its last stroke won or lost by who got the point.
pub fn walk(p: &Point, winner_d: f64, mut f: impl FnMut(usize, usize, Step)) {
    let beaten = |x: &Shot| {
        x.outcome == Outcome::Missed || (x.outcome.is_error() && x.difficulty >= winner_d)
    };
    for (i, s) in p.shots.iter().enumerate() {
        if s.outcome == Outcome::Missed {
            return;
        }
        let c = class(s.n as usize);
        if s.outcome.is_error() {
            return f(s.by, c, Step::Erred);
        }
        let next = p.shots.get(i + 1);
        if s.outcome == Outcome::Edge || next.is_some_and(beaten) {
            return f(s.by, c, Step::Won);
        }
        if next.is_none() {
            let step = if p.winner == s.by {
                Step::Won
            } else {
                Step::Erred
            };
            return f(s.by, c, step);
        }
        f(s.by, c, Step::On);
    }
}

/// The chances at a state: the player wins the point with `w`, errs with `e`, and the ball
/// goes on with the rest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rates {
    pub w: f64,
    pub e: f64,
}

impl Rates {
    pub fn on(&self) -> f64 {
        1.0 - self.w - self.e
    }

    /// From the counts of a state: reached, won, erred.
    pub fn of(c: [u64; 3]) -> Rates {
        if c[0] == 0 {
            return Rates::default();
        }
        let n = c[0] as f64;
        Rates {
            w: c[1] as f64 / n,
            e: c[2] as f64 / n,
        }
    }

    fn valid(&self) -> bool {
        self.w >= 0.0 && self.e >= 0.0 && self.on() >= -1e-12
    }
}

/// The chain of the points one player serves: the server's rates at the even states, the
/// receiver's at the odd.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Chain {
    pub states: [Rates; N_CHAIN],
}

impl Chain {
    /// The chance the server wins the point from each state reached.
    pub fn values(&self) -> [f64; N_CHAIN] {
        let s = &self.states;
        let mut v = [0.0; N_CHAIN];
        // the rally loop: the server's state 6 and the receiver's 7 pass the ball on
        let (a, b) = (s[6], s[7]);
        let den = 1.0 - a.on() * b.on();
        v[6] = if den > 1e-12 {
            (a.w + a.on() * b.e) / den
        } else {
            0.5
        };
        v[7] = b.e + b.on() * v[6];
        for c in (0..6).rev() {
            let r = s[c];
            let win = if server_state(c) { r.w } else { r.e };
            v[c] = win + r.on() * v[c + 1];
        }
        v
    }

    /// The chance the server wins a point.
    pub fn server_wins(&self) -> f64 {
        self.values()[0]
    }

    /// How often a point reaches each state, the rally's states once per visit.
    pub fn visits(&self) -> [f64; N_CHAIN] {
        let s = &self.states;
        let mut v = [0.0; N_CHAIN];
        v[0] = 1.0;
        for c in 1..6 {
            v[c] = v[c - 1] * s[c - 1].on();
        }
        let den = 1.0 - s[6].on() * s[7].on();
        v[6] = if den > 1e-12 {
            v[5] * s[5].on() / den
        } else {
            0.0
        };
        v[7] = v[6] * s[6].on();
        v
    }
}

/// The chance A wins a game in which they win a point with `q` on their own serve and with
/// `r` on B's, serving first or not: two serves each, one each from 10–10.
pub fn game_win(q: f64, r: f64, a_first: bool) -> f64 {
    let first = if a_first { 0 } else { 1 };
    // from 10–10 each serves one of the next two points, until someone wins both
    let (two, none) = (q * r, (1.0 - q) * (1.0 - r));
    let deuce = if two + none > 0.0 {
        two / (two + none)
    } else {
        0.5
    };
    let mut p = [[0.0f64; 12]; 12];
    for a in (0..12).rev() {
        for b in (0..12).rev() {
            p[a][b] = match (a, b) {
                (11, b) if b <= 9 => 1.0,
                (a, 11) if a <= 9 => 0.0,
                (10, 10) => deuce,
                (a, b) if a <= 10 && b <= 10 => {
                    let g = Game {
                        points: [a as u32, b as u32],
                        first_server: first,
                    };
                    let x = if g.server() == 0 { q } else { r };
                    x * p[a + 1][b] + (1.0 - x) * p[a][b + 1]
                }
                _ => 0.0,
            };
        }
    }
    p[0][0]
}

/// The chance A wins a match of `best_of` games, the first server of each game changing from
/// game to game and that of the match drawn by lot.
pub fn match_win(q: f64, r: f64, best_of: u32) -> f64 {
    let k = (best_of / 2 + 1) as usize;
    let (ga, gb) = (game_win(q, r, true), game_win(q, r, false));
    let from = |a_first: bool| {
        let mut m = vec![vec![0.0f64; k + 1]; k + 1];
        for i in (0..=k).rev() {
            for j in (0..=k).rev() {
                m[i][j] = if i == k {
                    1.0
                } else if j == k {
                    0.0
                } else {
                    let g = if ((i + j) % 2 == 0) == a_first {
                        ga
                    } else {
                        gb
                    };
                    g * m[i + 1][j] + (1.0 - g) * m[i][j + 1]
                };
            }
        }
        m[0][0]
    };
    0.5 * (from(true) + from(false))
}

/// How many percentage points of matches a percentage point of points is worth to A, who
/// wins a point with `q` on their own serve and with `r` on B's: the slope of `match_win`
/// with both moved alike.
pub fn match_per_point(q: f64, r: f64, best_of: u32) -> f64 {
    const H: f64 = 1e-4;
    let (lo, hi) = (q.min(r), q.max(r));
    let h = H.min(lo).min(1.0 - hi);
    if h <= 0.0 {
        return 0.0;
    }
    (match_win(q + h, r + h, best_of) - match_win(q - h, r - h, best_of)) / (2.0 * h)
}

/// A change of a player's rates at a state, the other outcomes making room in proportion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lever {
    /// More winners.
    Winners,
    /// More errors.
    Errors,
    /// More of both, fewer balls going on.
    Risk,
}

impl Lever {
    fn applied(self, r: Rates, h: f64) -> Rates {
        match self {
            Lever::Errors => {
                let rest = 1.0 - r.e;
                let k = if rest > 0.0 { (rest - h) / rest } else { 0.0 };
                Rates {
                    w: r.w * k,
                    e: r.e + h,
                }
            }
            Lever::Winners => {
                let rest = 1.0 - r.w;
                let k = if rest > 0.0 { (rest - h) / rest } else { 0.0 };
                Rates {
                    w: r.w + h,
                    e: r.e * k,
                }
            }
            Lever::Risk => Rates {
                w: r.w + h,
                e: r.e + h,
            },
        }
    }
}

/// The two chains of a series, A serving and B serving, and the length of its matches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub chains: [Chain; 2],
    pub best_of: u32,
}

impl Model {
    /// From each player's counts at each state (reached, won, erred).
    pub fn of(counts: &[[[u64; 3]; N_CHAIN]; 2], best_of: u32) -> Model {
        let mut chains = [Chain::default(); 2];
        for (server, chain) in chains.iter_mut().enumerate() {
            for (c, state) in chain.states.iter_mut().enumerate() {
                let who = if server_state(c) { server } else { 1 - server };
                *state = Rates::of(counts[who][c]);
            }
        }
        Model { chains, best_of }
    }

    /// The chance A wins a point on their own serve and on B's.
    pub fn serve_receive(&self) -> (f64, f64) {
        (
            self.chains[0].server_wins(),
            1.0 - self.chains[1].server_wins(),
        )
    }

    /// A's share of points, with as many served by each.
    pub fn points(&self) -> f64 {
        let (q, r) = self.serve_receive();
        0.5 * (q + r)
    }

    /// The chance A wins a match.
    pub fn matches(&self) -> f64 {
        let (q, r) = self.serve_receive();
        match_win(q, r, self.best_of)
    }

    /// The chain and state where player `who` plays state `c`.
    fn slot(who: usize, c: usize) -> usize {
        if server_state(c) { who } else { 1 - who }
    }

    /// The model with player `who`'s rates at the states `states` moved by `lever` by `h`, if
    /// they stay chances.
    fn moved(&self, who: usize, states: &[usize], lever: Lever, h: f64) -> Option<Model> {
        let mut m = *self;
        for &c in states {
            let r = &mut m.chains[Model::slot(who, c)].states[c];
            *r = lever.applied(*r, h);
            if !r.valid() {
                return None;
            }
        }
        Some(m)
    }

    /// How much player `who`'s share of matches changes per unit of `lever` at the states
    /// `states`: percentage points of matches per percentage point of the rate.
    pub fn slope(&self, who: usize, states: &[usize], lever: Lever) -> f64 {
        const H: f64 = 1e-4;
        let f = |h: f64| self.moved(who, states, lever, h).map(|m| m.matches());
        let d = match (f(H), f(-H)) {
            (Some(p), Some(m)) => (p - m) / (2.0 * H),
            (Some(p), None) => (p - self.matches()) / H,
            (None, Some(m)) => (self.matches() - m) / H,
            (None, None) => 0.0,
        };
        if who == 0 { d } else { -d }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strokes_fall_into_their_states() {
        let c: Vec<usize> = (1..=11).map(class).collect();
        assert_eq!(c, [0, 1, 2, 3, 4, 5, 6, 7, 6, 7, 6]);
        assert!(server_state(class(9)) && !server_state(class(10)));
    }

    #[test]
    fn even_points_make_even_games_and_matches() {
        for a_first in [true, false] {
            assert!((game_win(0.5, 0.5, a_first) - 0.5).abs() < 1e-12);
        }
        for best_of in [1, 3, 5, 7] {
            assert!((match_win(0.5, 0.5, best_of) - 0.5).abs() < 1e-12);
            // the serve's edge is shared fairly when the first server is drawn by lot
            assert!((match_win(0.6, 0.4, best_of) - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn a_game_follows_the_rules_of_the_serve() {
        // a player who wins every point on their own serve and none on the other's: from
        // 0–0 the first server takes 2, the other 2, … so the game reaches 10–10, where each
        // wins their serve and it never ends; the deuce formula takes the even chance
        assert!((game_win(1.0, 0.0, true) - 0.5).abs() < 1e-12);
        // a better player wins more games, and the longer the match the surer
        let (q, r) = (0.55, 0.50);
        let g = game_win(q, r, true);
        assert!(g > 0.55 && g < 0.75, "{g}");
        let m: Vec<f64> = [1, 3, 5, 7].iter().map(|&b| match_win(q, r, b)).collect();
        assert!(m.windows(2).all(|x| x[1] > x[0]), "{m:?}");
    }

    #[test]
    fn a_game_is_its_points_played_out_by_the_rules() {
        use std::collections::HashMap;
        for (q, r, a_first) in [(0.6, 0.45, true), (0.55, 0.5, false), (0.3, 0.8, true)] {
            // the chance of every score, point by point, with the server and the end of the
            // game as rules.rs has them; equal scores from 10–10 on are one state
            let first = if a_first { 0 } else { 1 };
            let mut mass: HashMap<(u32, u32), f64> = HashMap::from([((0, 0), 1.0)]);
            let mut won = 0.0;
            for _ in 0..300 {
                let mut next = HashMap::new();
                for ((a, b), m) in mass {
                    let g = Game {
                        points: [a, b],
                        first_server: first,
                    };
                    match g.winner() {
                        Some(0) => won += m,
                        Some(_) => {}
                        None => {
                            let x = if g.server() == 0 { q } else { r };
                            let (a, b) = if a == b && a >= 10 { (10, 10) } else { (a, b) };
                            *next.entry((a + 1, b)).or_insert(0.0) += m * x;
                            *next.entry((a, b + 1)).or_insert(0.0) += m * (1.0 - x);
                        }
                    }
                }
                mass = next;
            }
            assert!((won - game_win(q, r, a_first)).abs() < 1e-9, "{q} {r}");
        }
    }

    #[test]
    fn the_chain_values_the_server_by_its_rates() {
        // a server who wins outright with every serve
        let mut c = Chain::default();
        c.states[0] = Rates { w: 1.0, e: 0.0 };
        assert_eq!(c.server_wins(), 1.0);
        // nobody wins or errs before the rally, where each side errs half the time
        let mut c = Chain::default();
        c.states[6] = Rates { w: 0.0, e: 0.5 };
        c.states[7] = Rates { w: 0.0, e: 0.5 };
        // the server errs first at 7: wins with 0.5 · 0.5 + 0.25 · 0.5 + … = 1/3
        assert!((c.server_wins() - 1.0 / 3.0).abs() < 1e-12);
        let v = c.visits();
        assert!((v[6] - 1.0 / 0.75).abs() < 1e-12 && (v[7] - 0.5 / 0.75).abs() < 1e-12);
    }

    #[test]
    fn fewer_errors_and_more_winners_help_their_player() {
        let r = |w, e| Rates { w, e };
        let chain = Chain {
            states: [
                r(0.01, 0.02),
                r(0.03, 0.08),
                r(0.10, 0.12),
                r(0.06, 0.10),
                r(0.08, 0.12),
                r(0.06, 0.12),
                r(0.07, 0.12),
                r(0.06, 0.12),
            ],
        };
        let m = Model {
            chains: [chain; 2],
            best_of: 5,
        };
        assert!((m.matches() - 0.5).abs() < 1e-9);
        for who in 0..2 {
            for c in 0..N_CHAIN {
                assert!(m.slope(who, &[c], Lever::Errors) < 0.0);
                assert!(m.slope(who, &[c], Lever::Winners) > 0.0);
            }
        }
        // one percentage point fewer errors on every stroke of the rally is worth more than at
        // the sixth stroke alone
        let all = m.slope(0, &[6], Lever::Errors);
        let sixth = m.slope(0, &[5], Lever::Errors);
        assert!(all < sixth, "{all} {sixth}");
    }
}
