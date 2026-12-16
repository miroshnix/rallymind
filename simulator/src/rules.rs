//! ITTF scoring for singles: a game goes to 11 and must be won by two points; each player
//! serves two points in turn, and one each from 10-10; the first server alternates from
//! game to game; a match is the best of 5 (or 7) games.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Game {
    pub points: [u32; 2],
    pub first_server: usize,
}

impl Game {
    pub fn new(first_server: usize) -> Game {
        Game {
            points: [0, 0],
            first_server,
        }
    }

    /// Who serves the next point.
    pub fn server(&self) -> usize {
        let n = self.points[0] + self.points[1];
        let turn = if n < 20 { n / 2 } else { n - 10 };
        if turn % 2 == 0 {
            self.first_server
        } else {
            1 - self.first_server
        }
    }

    pub fn winner(&self) -> Option<usize> {
        let [a, b] = self.points;
        if a >= 11 && a >= b + 2 {
            Some(0)
        } else if b >= 11 && b >= a + 2 {
            Some(1)
        } else {
            None
        }
    }

    pub fn add(&mut self, winner: usize) {
        self.points[winner] += 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    pub games: [u32; 2],
    pub best_of: u32,
}

impl Match {
    pub fn new(best_of: u32) -> Match {
        assert!(
            best_of % 2 == 1,
            "a match is the best of an odd number of games"
        );
        Match {
            games: [0, 0],
            best_of,
        }
    }

    pub fn to_win(&self) -> u32 {
        self.best_of / 2 + 1
    }

    pub fn winner(&self) -> Option<usize> {
        (0..2).find(|&i| self.games[i] >= self.to_win())
    }

    /// Who serves first in the next game, given who served first in the match.
    pub fn first_server(&self, match_first: usize) -> usize {
        let played = self.games[0] + self.games[1];
        if played.is_multiple_of(2) {
            match_first
        } else {
            1 - match_first
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_serves_each_then_one_each_from_deuce() {
        let mut g = Game::new(1);
        let mut order = Vec::new();
        // 10-10 reached by alternating points
        for i in 0..20 {
            order.push(g.server());
            g.add(i % 2);
        }
        assert_eq!(&order[..6], &[1, 1, 0, 0, 1, 1]);
        assert_eq!(g.points, [10, 10]);
        assert_eq!(
            g.server(),
            1,
            "the player due to serve next under the normal order serves at 10-10"
        );
        g.add(0);
        assert_eq!(g.server(), 0);
        g.add(0);
        assert_eq!(g.winner(), Some(0));
    }

    #[test]
    fn a_game_needs_eleven_and_two_clear() {
        let mut g = Game::new(0);
        g.points = [11, 10];
        assert_eq!(g.winner(), None);
        g.points = [12, 10];
        assert_eq!(g.winner(), Some(0));
        g.points = [7, 11];
        assert_eq!(g.winner(), Some(1));
    }

    #[test]
    fn best_of_five_is_won_with_three_games() {
        let mut m = Match::new(5);
        m.games = [2, 2];
        assert_eq!(m.winner(), None);
        assert_eq!(m.first_server(1), 1);
        m.games = [3, 2];
        assert_eq!(m.winner(), Some(0));
        m.games = [1, 0];
        assert_eq!(m.first_server(1), 0);
    }
}
