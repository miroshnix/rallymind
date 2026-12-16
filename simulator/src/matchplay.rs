//! A whole match: games of points under the ITTF rules.
use crate::luck::Layout;
use crate::player::Player;
use crate::rally::{Point, Tuning, play_point, sides};
use crate::rng::Rng;
use crate::rules::{Game, Match};

#[derive(Clone, Debug)]
pub struct MatchRecord {
    pub winner: usize,
    /// Points of each game, in order.
    pub games: Vec<[u32; 2]>,
    /// Who served first in the match.
    pub first_server: usize,
}

impl MatchRecord {
    /// Games won by each player.
    pub fn score(&self) -> [u32; 2] {
        let mut s = [0, 0];
        for g in &self.games {
            s[if g[0] > g[1] { 0 } else { 1 }] += 1;
        }
        s
    }
}

/// Plays a match between `a` (at the near end) and `b`, its luck drawn from `rng` in the
/// layout `layout` (luck.rs); `on_point` sees every point with the index of its game, and
/// with `record` the way both bodies went in it (`Point::ways`, for replays).
#[allow(clippy::too_many_arguments)]
pub fn play_match(
    a: &Player,
    b: &Player,
    best_of: u32,
    tun: &Tuning,
    rng: &mut Rng,
    layout: Layout,
    record: bool,
    on_point: &mut dyn FnMut(usize, &Point),
) -> MatchRecord {
    // both come in with their plan against the other, and learn as the match goes on
    let mut sides = sides(a, b, tun);
    if record {
        for s in &mut sides {
            s.record();
        }
    }
    let first_server = if rng.chance(0.5) { 0 } else { 1 };
    // in the role layout each point draws from a stream of its own, found by its game and
    // its number in the game, whatever the points before it were
    let key = match layout {
        Layout::Seq => 0,
        Layout::Roles => rng.next_u64(),
    };
    let mut m = Match::new(best_of);
    let mut games = Vec::new();
    while m.winner().is_none() {
        let mut g = Game::new(m.first_server(first_server));
        while g.winner().is_none() {
            let p = match layout {
                Layout::Seq => play_point(&mut sides, g.server(), tun, rng, layout),
                Layout::Roles => {
                    let game = (games.len() as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let mut own = Rng::stream(key ^ game, (g.points[0] + g.points[1]) as u64);
                    play_point(&mut sides, g.server(), tun, &mut own, layout)
                }
            };
            on_point(games.len(), &p);
            g.add(p.winner);
        }
        m.games[g.winner().unwrap()] += 1;
        games.push(g.points);
    }
    MatchRecord {
        winner: m.winner().unwrap(),
        games,
        first_server,
    }
}
