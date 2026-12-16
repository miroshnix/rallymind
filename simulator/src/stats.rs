//! Counting what happens in a series of matches. Integer counters only, so the totals do not
//! depend on which thread played which match.
use crate::chain::{self, N_CHAIN, Step};
use crate::matchplay::MatchRecord;
use crate::rally::{Outcome, Point, Shot, Tuning};
use crate::strokes::{Kind, N_KINDS, N_SERVES};
use crate::tactics::{self, ARMS, N_DECISIONS};

/// Longest rally counted on its own; longer ones share the last bin.
pub const RALLY_BINS: usize = 31;

/// Bins of the ending stroke: 0 a serve fault, 1..=6 that stroke, 7 the seventh or later.
pub const ENDING_BINS: usize = 8;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StrokeStats {
    pub played: u64,
    pub errors: u64,
    pub net: u64,
    pub long: u64,
    pub wide: u64,
    /// Errors under high difficulty: forced by the opponent.
    pub forced: u64,
    /// Winning strokes: an edge ball, a ball the opponent could not reach, or one so
    /// difficult that they failed it (`Tuning::winner_d`).
    pub winners: u64,
    /// Landed, and the opponent failed on the next stroke.
    pub won_next: u64,
}

impl StrokeStats {
    pub fn add(&mut self, o: &StrokeStats) {
        self.played += o.played;
        self.errors += o.errors;
        self.net += o.net;
        self.long += o.long;
        self.wide += o.wide;
        self.forced += o.forced;
        self.winners += o.winners;
        self.won_next += o.won_next;
    }
}

/// How a point was won, from the winner's side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Won {
    /// The opponent missed their serve.
    ServeFault,
    /// The opponent erred on a ball that was not difficult.
    Unforced,
    /// The opponent erred on a difficult ball.
    Forced,
    /// A winning stroke: an edge ball, a ball the opponent could not reach, or one so
    /// difficult that they failed it.
    Winner,
}

pub const N_WON: usize = 4;

/// The phases of a point by its number of strokes: serve and receive (1-2), the third and
/// fourth ball (3-4), the rally (5 and more).
pub const N_PHASES: usize = 3;

pub fn phase(strokes: usize) -> usize {
    match strokes {
        0..=2 => 0,
        3..=4 => 1,
        _ => 2,
    }
}

/// The strokes really played in a point (a ball nobody could reach is not a stroke).
pub fn strokes_played(p: &Point) -> usize {
    p.shots
        .iter()
        .filter(|s| s.outcome != Outcome::Missed)
        .count()
}

/// The point winner's last good stroke (the serve is 1; 0 for a serve fault), the way the
/// match analyses count it.
pub fn ending_stroke(p: &Point) -> usize {
    let n = strokes_played(p);
    let last = p.shots.iter().rev().find(|s| s.outcome != Outcome::Missed);
    match last {
        Some(s) if s.outcome.is_error() => n - 1,
        _ => n,
    }
}

/// A stroke the body got to later than this (s) counts as late.
pub const LATE: f64 = 0.05;
/// A stroke met farther than this beyond the comfortable zone (m) counts as stretched.
pub const STRETCH: f64 = 0.05;

/// What a player's legs did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Footwork {
    /// Distance run over all points, mm.
    pub travel_mm: u64,
    /// Strokes after the serve, and the distance run to each from where the player was when
    /// they reacted, mm.
    pub strokes: u64,
    pub moved_mm: u64,
    /// Strokes the body got to late (`LATE`) and strokes met stretched (`STRETCH`).
    pub late: u64,
    pub stretched: u64,
    /// Strokes either late or stretched, and their errors; the errors of the others.
    pub troubled: u64,
    pub troubled_errors: u64,
    pub clean_errors: u64,
    /// Attacks that lateness or stretch turned into defensive strokes.
    pub forced: u64,
    /// Forehands played by stepping round the backhand corner.
    pub pivots: u64,
    /// Balls they could not get to at all.
    pub missed: u64,
}

impl Footwork {
    fn add(&mut self, o: &Footwork) {
        self.travel_mm += o.travel_mm;
        self.strokes += o.strokes;
        self.moved_mm += o.moved_mm;
        self.late += o.late;
        self.stretched += o.stretched;
        self.troubled += o.troubled;
        self.troubled_errors += o.troubled_errors;
        self.clean_errors += o.clean_errors;
        self.forced += o.forced;
        self.pivots += o.pivots;
        self.missed += o.missed;
    }

    fn add_shot(&mut self, s: &Shot) {
        if s.outcome == Outcome::Missed {
            self.missed += 1;
            return;
        }
        self.strokes += 1;
        self.moved_mm += (s.moved * 1000.0).round() as u64;
        let (late, stretched) = (s.late > LATE, s.stretch > STRETCH);
        self.late += late as u64;
        self.stretched += stretched as u64;
        let err = s.outcome.is_error() as u64;
        if late || stretched {
            self.troubled += 1;
            self.troubled_errors += err;
        } else {
            self.clean_errors += err;
        }
        self.forced += s.forced as u64;
        self.pivots += s.pivot as u64;
    }

    /// The errors of the late or stretched strokes beyond what the same strokes would have
    /// cost at the error rate of the others: what the legs cost.
    pub fn extra_errors(&self) -> f64 {
        let clean = self.strokes.saturating_sub(self.troubled);
        if clean == 0 {
            return 0.0;
        }
        let rate = self.clean_errors as f64 / clean as f64;
        self.troubled_errors as f64 - rate * self.troubled as f64
    }
}

/// A spin read off by more than this (rev/s) counts as misread.
pub const MISREAD: f64 = 8.0;

/// What a player made of the opponent's strokes (stage 3).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    /// Strokes after the serve (not the balls they could not reach), and their errors.
    pub strokes: u64,
    pub errors: u64,
    /// Reading the opponent's swing took them towards where they had to be, or away from it.
    pub toward: u64,
    pub away: u64,
    /// The swing fooled them: showed the other wing. Their errors on those balls.
    pub fooled: u64,
    pub fooled_errors: u64,
    /// The time reading the swing gained them, summed (ms; negative when it cost time).
    pub head_milli: i64,
    /// When they knew where the ball was going, after the opponent's contact, summed (ms).
    pub know_milli: u64,
    /// How far off they read the incoming spin, summed (0.1 rev/s); the strokes off by more
    /// than `MISREAD`, and their errors.
    pub misread_deci: u64,
    pub misread: u64,
    pub misread_errors: u64,
    /// Chops and pushes they floated.
    pub floats: u64,
}

impl Reading {
    fn add(&mut self, o: &Reading) {
        self.strokes += o.strokes;
        self.errors += o.errors;
        self.toward += o.toward;
        self.away += o.away;
        self.fooled += o.fooled;
        self.fooled_errors += o.fooled_errors;
        self.head_milli += o.head_milli;
        self.know_milli += o.know_milli;
        self.misread_deci += o.misread_deci;
        self.misread += o.misread;
        self.misread_errors += o.misread_errors;
        self.floats += o.floats;
    }

    fn add_shot(&mut self, s: &Shot) {
        if s.outcome == Outcome::Missed {
            return;
        }
        let err = s.outcome.is_error() as u64;
        self.strokes += 1;
        self.errors += err;
        self.toward += (s.lean > 0) as u64;
        self.away += (s.lean < 0) as u64;
        if s.fooled {
            self.fooled += 1;
            self.fooled_errors += err;
        }
        self.head_milli += (s.head * 1000.0).round() as i64;
        self.know_milli += (s.know.max(0.0) * 1000.0).round() as u64;
        self.misread_deci += (s.misread.abs() * 10.0).round() as u64;
        if s.misread.abs() > MISREAD {
            self.misread += 1;
            self.misread_errors += err;
        }
        self.floats += s.float as u64;
    }

    /// Errors on `k` strokes with `k_err` errors beyond what the same strokes would have cost
    /// at the error rate of the rest.
    fn extra(&self, k: u64, k_err: u64) -> f64 {
        let rest = self.strokes.saturating_sub(k);
        if rest == 0 {
            return 0.0;
        }
        let rate = self.errors.saturating_sub(k_err) as f64 / rest as f64;
        k_err as f64 - rate * k as f64
    }

    /// What being fooled by the swing cost: the extra errors on those balls.
    pub fn fooled_cost(&self) -> f64 {
        self.extra(self.fooled, self.fooled_errors)
    }

    /// What misreading the spin cost: the extra errors on the balls misread.
    pub fn misread_cost(&self) -> f64 {
        self.extra(self.misread, self.misread_errors)
    }

    /// The mean time reading the swing gained them per stroke (s).
    pub fn mean_head(&self) -> f64 {
        self.head_milli as f64 / 1000.0 / self.strokes.max(1) as f64
    }

    /// The mean time after the opponent's contact when they knew where the ball was going (s).
    pub fn mean_know(&self) -> f64 {
        self.know_milli as f64 / 1000.0 / self.strokes.max(1) as f64
    }

    /// The mean size of their misreading of the spin (rev/s).
    pub fn mean_misread(&self) -> f64 {
        self.misread_deci as f64 / 10.0 / self.strokes.max(1) as f64
    }
}

/// Games of a match counted on their own; later ones share the last.
pub const GAMES: usize = 7;

/// The first of the late games the report compares the first game with: the second (index 1)
/// in a match of up to three games, the third (index 2) in a longer one. Both are counted.
pub const LATE_FROM: [usize; 2] = [1, 2];

/// What a player chose in the series and what it brought them (stage 4).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Choices {
    /// How often each arm of each decision was chosen, by game: [decision][arm][game].
    pub used: [[[u64; GAMES]; ARMS]; N_DECISIONS],
    /// Of those, the ones in points they won, and the strokes that failed themselves (a ball
    /// out of reach not counted), [decision][arm].
    pub won: [[u64; ARMS]; N_DECISIONS],
    pub errors: [[u64; ARMS]; N_DECISIONS],
    /// Points they played in each game of the match, and won.
    pub game_points: [u64; GAMES],
    pub game_won: [u64; GAMES],
    /// Serves they returned in each game, and how far off they read their spin, summed
    /// (0.1 rev/s).
    pub returns: [u64; GAMES],
    pub return_misread_deci: [u64; GAMES],
    /// How each arm's share of its decision moved in each match from the first game to the
    /// late ones (from either game of `LATE_FROM`): the matches in which the decision came up
    /// in both, and the sums of the moves and of their squares, in millionths. Choices in one
    /// match hang together, so a change is told from chance by how much it varies from match
    /// to match, not by how many choices there were.
    pub moved_matches: [[u64; 2]; N_DECISIONS],
    pub moved: [[[i64; 2]; ARMS]; N_DECISIONS],
    pub moved_sq: [[[u64; 2]; ARMS]; N_DECISIONS],
    /// The choices of the match being played, by game; emptied when it ends.
    this_match: [[[u32; GAMES]; ARMS]; N_DECISIONS],
}

impl Choices {
    fn add(&mut self, o: &Choices) {
        for d in 0..N_DECISIONS {
            for a in 0..ARMS {
                for g in 0..GAMES {
                    self.used[d][a][g] += o.used[d][a][g];
                }
                self.won[d][a] += o.won[d][a];
                self.errors[d][a] += o.errors[d][a];
                for l in 0..2 {
                    self.moved[d][a][l] += o.moved[d][a][l];
                    self.moved_sq[d][a][l] += o.moved_sq[d][a][l];
                }
            }
            for l in 0..2 {
                self.moved_matches[d][l] += o.moved_matches[d][l];
            }
        }
        for g in 0..GAMES {
            self.game_points[g] += o.game_points[g];
            self.game_won[g] += o.game_won[g];
            self.returns[g] += o.returns[g];
            self.return_misread_deci[g] += o.return_misread_deci[g];
        }
    }

    /// How often an arm was chosen in all games.
    pub fn total(&self, d: usize, a: usize) -> u64 {
        self.used[d][a].iter().sum()
    }

    /// How often an arm was chosen in game g, and how often its decision was.
    pub fn in_game(&self, d: usize, a: usize, g: usize) -> (u64, u64) {
        (
            self.used[d][a][g],
            self.used[d].iter().map(|arm| arm[g]).sum(),
        )
    }

    /// Ends a match: how each arm's share of its decision moved from its first game to the
    /// late ones.
    fn end_match(&mut self) {
        for (d, arms) in self.this_match.iter().enumerate() {
            let first: Vec<u32> = arms.iter().map(|games| games[0]).collect();
            let n_first: u32 = first.iter().sum();
            for (l, &from) in LATE_FROM.iter().enumerate() {
                let late: Vec<u32> = arms
                    .iter()
                    .map(|games| games[from..].iter().sum())
                    .collect();
                let n_late: u32 = late.iter().sum();
                if n_first == 0 || n_late == 0 {
                    continue;
                }
                self.moved_matches[d][l] += 1;
                for (a, (&k_first, &k_late)) in first.iter().zip(&late).enumerate() {
                    let moved = k_late as f64 / n_late as f64 - k_first as f64 / n_first as f64;
                    let micro = (moved * 1e6).round() as i64;
                    self.moved[d][a][l] += micro;
                    self.moved_sq[d][a][l] += (micro * micro) as u64;
                }
            }
        }
        self.this_match = Default::default();
    }

    /// How far an arm's share of its decision moved from the first game to the late ones
    /// (from game index `from`, one of `LATE_FROM`), on average over the matches, and the
    /// standard error of that mean.
    pub fn moved_from(&self, d: usize, a: usize, from: usize) -> (f64, f64) {
        let l = LATE_FROM
            .iter()
            .position(|&x| x == from)
            .expect("late games start at the second or the third");
        let n = self.moved_matches[d][l] as f64;
        if n < 2.0 {
            return (0.0, f64::INFINITY);
        }
        let mean = self.moved[d][a][l] as f64 / 1e6 / n;
        let var = (self.moved_sq[d][a][l] as f64 / 1e12 - n * mean * mean) / (n - 1.0);
        (mean, (var.max(0.0) / n).sqrt())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerStats {
    pub matches_won: u64,
    pub games_won: u64,
    pub points_won: u64,
    pub serve_points: u64,
    pub serve_won: u64,
    pub recv_points: u64,
    pub recv_won: u64,
    pub strokes: [[StrokeStats; 2]; N_KINDS],
    pub serves: [StrokeStats; N_SERVES],
    /// Points served with each serve, and won.
    pub serve_kind_points: [u64; N_SERVES],
    pub serve_kind_won: [u64; N_SERVES],
    pub lets: u64,
    pub won_how: [u64; N_WON],
    /// Points won and lost, [0 they served / 1 they received][phase].
    pub phase_won: [[u64; N_PHASES]; 2],
    pub phase_lost: [[u64; N_PHASES]; 2],
    /// Sum of the difficulty of the strokes they played, in thousandths.
    pub difficulty_milli: u64,
    pub difficulty_n: u64,
    pub feet: Footwork,
    pub reading: Reading,
    pub choices: Choices,
    /// The chain of strokes (chain.rs): at each of its states, the strokes they played there,
    /// the points those won, and the errors.
    pub chain: [[u64; 3]; N_CHAIN],
}

impl PlayerStats {
    fn add(&mut self, o: &PlayerStats) {
        self.matches_won += o.matches_won;
        self.games_won += o.games_won;
        self.points_won += o.points_won;
        self.serve_points += o.serve_points;
        self.serve_won += o.serve_won;
        self.recv_points += o.recv_points;
        self.recv_won += o.recv_won;
        for k in 0..N_KINDS {
            for w in 0..2 {
                self.strokes[k][w].add(&o.strokes[k][w]);
            }
        }
        for s in 0..N_SERVES {
            self.serves[s].add(&o.serves[s]);
            self.serve_kind_points[s] += o.serve_kind_points[s];
            self.serve_kind_won[s] += o.serve_kind_won[s];
        }
        self.lets += o.lets;
        for i in 0..N_WON {
            self.won_how[i] += o.won_how[i];
        }
        for s in 0..2 {
            for i in 0..N_PHASES {
                self.phase_won[s][i] += o.phase_won[s][i];
                self.phase_lost[s][i] += o.phase_lost[s][i];
            }
        }
        self.difficulty_milli += o.difficulty_milli;
        self.difficulty_n += o.difficulty_n;
        self.feet.add(&o.feet);
        self.reading.add(&o.reading);
        self.choices.add(&o.choices);
        for c in 0..N_CHAIN {
            for k in 0..3 {
                self.chain[c][k] += o.chain[c][k];
            }
        }
    }

    /// All the strokes of a kind, both wings.
    pub fn kind(&self, k: Kind) -> StrokeStats {
        let mut s = self.strokes[k.index()][0].clone();
        s.add(&self.strokes[k.index()][1]);
        s
    }

    /// Strokes played after the serve.
    pub fn rally_strokes(&self) -> u64 {
        crate::strokes::KINDS
            .iter()
            .filter(|k| **k != Kind::Serve)
            .map(|k| self.kind(*k).played)
            .sum()
    }

    pub fn mean_difficulty(&self) -> f64 {
        self.difficulty_milli as f64 / 1000.0 / self.difficulty_n.max(1) as f64
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Totals {
    pub matches: u64,
    pub games: u64,
    pub points: u64,
    /// Strokes played, the serves included.
    pub strokes: u64,
    /// Points by their number of strokes (the serve is stroke 1).
    pub rally: [u64; RALLY_BINS],
    /// Points by the winner's last good stroke (`ending_stroke`).
    pub ending: [u64; ENDING_BINS],
    /// Points where the receive failed.
    pub receive_errors: u64,
    /// Time from the opponent's contact to one's own, summed over the strokes after the
    /// serve, in milliseconds.
    pub gap_milli: u64,
    pub gap_n: u64,
    /// Matches by their score in games, [player 0's games][player 1's games].
    pub scores: [[u64; 5]; 5],
    /// Matches won by whoever won the first game.
    pub first_game_kept: u64,
    pub players: [PlayerStats; 2],
}

impl Totals {
    pub fn add(&mut self, o: &Totals) {
        self.matches += o.matches;
        self.games += o.games;
        self.points += o.points;
        self.strokes += o.strokes;
        for i in 0..RALLY_BINS {
            self.rally[i] += o.rally[i];
        }
        for i in 0..ENDING_BINS {
            self.ending[i] += o.ending[i];
        }
        self.receive_errors += o.receive_errors;
        self.gap_milli += o.gap_milli;
        self.gap_n += o.gap_n;
        for i in 0..5 {
            for j in 0..5 {
                self.scores[i][j] += o.scores[i][j];
            }
        }
        self.first_game_kept += o.first_game_kept;
        for p in 0..2 {
            self.players[p].add(&o.players[p]);
        }
    }

    /// Counts a point of the game with index `game` (from 0) of its match.
    pub fn add_point(&mut self, game: usize, p: &Point, tun: &Tuning) {
        let n = strokes_played(p);
        self.points += 1;
        self.strokes += n as u64;
        self.rally[n.min(RALLY_BINS - 1)] += 1;
        self.ending[ending_stroke(p).min(ENDING_BINS - 1)] += 1;
        if p.shots.len() == 2
            && p.shots[1].outcome.is_error()
            && p.shots[1].outcome != Outcome::Missed
        {
            self.receive_errors += 1;
        }
        let (w, l) = (p.winner, 1 - p.winner);
        let server = p.server;
        self.players[w].points_won += 1;
        self.players[server].serve_points += 1;
        self.players[1 - server].recv_points += 1;
        if w == server {
            self.players[server].serve_won += 1;
        } else {
            self.players[1 - server].recv_won += 1;
        }
        self.players[server].lets += p.lets as u64;
        if let Some(k) = p.shots.first().and_then(|s| s.serve) {
            self.players[server].serve_kind_points[k.index()] += 1;
            if w == server {
                self.players[server].serve_kind_won[k.index()] += 1;
            }
        }
        let ph = phase(n);
        let winner_served = if w == server { 0 } else { 1 };
        self.players[w].phase_won[winner_served][ph] += 1;
        self.players[l].phase_lost[1 - winner_served][ph] += 1;
        let last = p.shots.last().expect("a point has a stroke");
        let how = match last.outcome {
            Outcome::Edge | Outcome::Missed => Won::Winner,
            _ if last.n == 1 => Won::ServeFault,
            _ if last.difficulty >= tun.winner_d => Won::Winner,
            _ if last.difficulty >= tun.forced => Won::Forced,
            _ => Won::Unforced,
        };
        self.players[w].won_how[how as usize] += 1;
        for (i, s) in p.shots.iter().enumerate() {
            self.add_shot(s, p.shots.get(i + 1), tun);
        }
        chain::walk(p, tun.winner_d, |by, c, step| {
            let k = &mut self.players[by].chain[c];
            k[0] += 1;
            match step {
                Step::Won => k[1] += 1,
                Step::Erred => k[2] += 1,
                Step::On => {}
            }
        });
        for (pl, travel) in self.players.iter_mut().zip(p.travel) {
            pl.feet.travel_mm += (travel * 1000.0).round() as u64;
        }
        for s in p.shots.iter().filter(|s| s.n > 1) {
            self.players[s.by].feet.add_shot(s);
            self.players[s.by].reading.add_shot(s);
        }
        self.add_choices(game.min(GAMES - 1), p);
    }

    /// The tactics of a point: the choices behind each stroke, and the game it was in.
    fn add_choices(&mut self, g: usize, p: &Point) {
        for (i, pl) in self.players.iter_mut().enumerate() {
            pl.choices.game_points[g] += 1;
            pl.choices.game_won[g] += (p.winner == i) as u64;
        }
        for s in &p.shots {
            let c = &mut self.players[s.by].choices;
            for (d, a) in tactics::choices(s) {
                c.used[d.index()][a][g] += 1;
                c.this_match[d.index()][a][g] += 1;
                c.won[d.index()][a] += (p.winner == s.by) as u64;
                c.errors[d.index()][a] +=
                    (s.outcome.is_error() && s.outcome != Outcome::Missed) as u64;
            }
            if s.n == 2 && s.outcome != Outcome::Missed {
                c.returns[g] += 1;
                c.return_misread_deci[g] += (s.misread.abs() * 10.0).round() as u64;
            }
        }
    }

    fn add_shot(&mut self, s: &Shot, next: Option<&Shot>, tun: &Tuning) {
        if s.outcome == Outcome::Missed {
            return; // not a stroke: the ball could not be reached
        }
        if s.n > 1 {
            self.gap_milli += (s.time * 1000.0).round() as u64;
            self.gap_n += 1;
        }
        let pl = &mut self.players[s.by];
        if s.n > 1 {
            pl.difficulty_milli += (s.difficulty * 1000.0).round() as u64;
            pl.difficulty_n += 1;
        }
        let mut one = StrokeStats {
            played: 1,
            ..Default::default()
        };
        if s.outcome.is_error() {
            one.errors = 1;
            match s.outcome {
                // the ball did not get over the net: into it, back onto the hitter's own
                // half, no stroke, or the racket went past it
                Outcome::Net | Outcome::OwnHalf | Outcome::NoShot | Outcome::Whiff => one.net = 1,
                Outcome::Long => one.long = 1,
                Outcome::Wide => one.wide = 1,
                _ => {}
            }
            if s.difficulty >= tun.forced && s.n > 1 {
                one.forced = 1;
            }
        } else if s.outcome == Outcome::Edge
            || next.is_some_and(|x| {
                x.outcome == Outcome::Missed
                    || (x.outcome.is_error() && x.difficulty >= tun.winner_d)
            })
        {
            one.winners = 1;
        } else if next.is_some_and(|x| x.outcome.is_error()) {
            one.won_next = 1;
        }
        pl.strokes[s.kind.index()][s.wing.index()].add(&one);
        if let Some(k) = s.serve {
            pl.serves[k.index()].add(&one);
        }
    }

    pub fn add_match(&mut self, m: &MatchRecord) {
        self.matches += 1;
        self.games += m.games.len() as u64;
        let sc = m.score();
        self.players[m.winner].matches_won += 1;
        self.players[0].games_won += sc[0] as u64;
        self.players[1].games_won += sc[1] as u64;
        self.scores[sc[0].min(4) as usize][sc[1].min(4) as usize] += 1;
        if let Some(g) = m.games.first() {
            self.first_game_kept += ((if g[0] > g[1] { 0 } else { 1 }) == m.winner) as u64;
        }
        for p in &mut self.players {
            p.choices.end_match();
        }
    }

    pub fn mean_rally(&self) -> f64 {
        self.strokes as f64 / self.points.max(1) as f64
    }

    /// Mean time between one player's contact and the other's, s.
    pub fn mean_gap(&self) -> f64 {
        self.gap_milli as f64 / 1000.0 / self.gap_n.max(1) as f64
    }

    /// Points won by whoever served, of all points.
    pub fn server_won(&self) -> (u64, u64) {
        (
            self.players[0].serve_won + self.players[1].serve_won,
            self.points,
        )
    }
}

/// Wilson 95% interval for a share of k in n.
pub fn wilson(k: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let (k, n) = (k as f64, n as f64);
    let z = 1.959_964;
    let p = k / n;
    let d = 1.0 + z * z / n;
    let c = (p + z * z / (2.0 * n)) / d;
    let h = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / d;
    (c - h, c + h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_brackets_the_share() {
        let (lo, hi) = wilson(560, 1000);
        assert!(lo < 0.56 && hi > 0.56);
        assert!((hi - lo - 0.0615).abs() < 0.002, "width {}", hi - lo);
    }
}
