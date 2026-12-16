//! Typical lost points (stage 5): every point a player lost, by the way it was lost, the ways
//! they lose most often, and a point of each way to replay. A way is their own error with a
//! stroke on a kind of ball, a serve that went out, or the opponent's winning stroke; for each
//! the report counts what went wrong (late, reaching, fooled by the swing, the spin misread, a
//! forced stroke), where in the point, and how often the opponent loses the same way. The
//! point shown is the most typical of its way: the one nearest the middle of the way's rally
//! lengths and difficulties.
use crate::player::Situation;
use crate::rally::{Outcome, Point, Shot};
use crate::stats::{LATE, MISREAD, STRETCH, strokes_played};
use crate::strokes::{Kind, ServeKind, Wing};
use crate::tactics::DROP;

/// How the opponent's stroke won the point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Beaten {
    /// The ball hit the edge of the table.
    Edge,
    /// The loser could not get to it.
    Unreached,
    /// The loser got to it and failed under very high difficulty (`Tuning::winner_d`).
    TooHard,
}

/// How a point was lost, from the loser's side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loss {
    /// Their serve went out.
    ServeFault(ServeKind),
    /// Their stroke on a ball of this kind failed (a drop shot is a short push of a long
    /// ball).
    Error {
        kind: Kind,
        wing: Wing,
        drop: bool,
        ball: Option<Situation>,
    },
    /// The opponent's stroke won it.
    Beaten {
        kind: Kind,
        wing: Wing,
        serve: Option<ServeKind>,
        drop: bool,
        how: Beaten,
    },
    /// Anything else: a rally stopped by the cap on strokes, or by twenty lets.
    Other,
}

/// A stroke in words: «топспин слева», «укороченный справа», «подача короткая нижняя».
pub fn stroke_words(kind: Kind, wing: Wing, serve: Option<ServeKind>, drop: bool) -> String {
    match serve {
        Some(k) => format!("подача {}", k.ru()),
        None if drop => format!("укороченный {}", wing.ru()),
        None => format!("{} {}", kind.ru(), wing.ru()),
    }
}

impl Loss {
    /// The way in words.
    pub fn ru(&self) -> String {
        match *self {
            Loss::ServeFault(k) => format!("ошибка на подаче ({})", k.ru()),
            Loss::Error {
                kind,
                wing,
                drop,
                ball,
            } => match ball {
                Some(b) => format!(
                    "ошибка: {} на {} мяч",
                    stroke_words(kind, wing, None, drop),
                    b.ru()
                ),
                None => format!("ошибка: {}", stroke_words(kind, wing, None, drop)),
            },
            Loss::Beaten {
                kind,
                wing,
                serve,
                drop,
                how,
            } => {
                let how = match how {
                    Beaten::Edge => "мяч в край",
                    Beaten::Unreached => "не дотянуться",
                    Beaten::TooHard => "слишком трудный мяч",
                };
                format!(
                    "выигрышный удар соперника — {}: {how}",
                    stroke_words(kind, wing, serve, drop)
                )
            }
            Loss::Other => "прочее: розыгрыш до 200 ударов или 20 переподач".into(),
        }
    }

    /// Whether the loser played the last stroke and it is theirs to blame or explain.
    pub fn own_stroke(&self) -> bool {
        matches!(
            self,
            Loss::Error { .. }
                | Loss::Beaten {
                    how: Beaten::TooHard,
                    ..
                }
        )
    }
}

/// What made the loser's last stroke hard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cause {
    pub late: bool,
    pub stretched: bool,
    pub fooled: bool,
    pub misread: bool,
    pub forced: bool,
}

impl Cause {
    fn of(s: &Shot) -> Cause {
        Cause {
            late: s.late > LATE,
            stretched: s.stretch > STRETCH,
            fooled: s.fooled,
            misread: s.misread.abs() >= MISREAD,
            forced: s.forced,
        }
    }
}

/// One lost point as the report keeps it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lost {
    pub loser: usize,
    pub loss: Loss,
    /// Strokes played in the point, the serve included.
    pub strokes: usize,
    /// Whether the loser served it.
    pub served: bool,
    /// The difficulty of the loser's last stroke; for a ball they could not reach, the
    /// distance they lacked (m). Compared within a way only.
    pub difficulty: f64,
    pub cause: Cause,
}

fn is_drop(s: &Shot) -> bool {
    s.situation.is_some_and(|x| x != Situation::Short)
        && s.arm == Some(DROP as u8)
        && s.kind == Kind::Push
}

/// How point `p` was lost.
pub fn classify(p: &Point, winner_d: f64) -> Lost {
    let shots = &p.shots;
    let last = shots.last().expect("a point has a stroke");
    let before = shots.len().checked_sub(2).map(|i| &shots[i]);
    let beaten = |s: &Shot, how| Loss::Beaten {
        kind: s.kind,
        wing: s.wing,
        serve: s.serve,
        drop: is_drop(s),
        how,
    };
    let (loss, mine) = match (last.outcome, before) {
        (Outcome::Missed, Some(b)) => (beaten(b, Beaten::Unreached), Some(last)),
        (Outcome::Edge, _) => (beaten(last, Beaten::Edge), None),
        (o, _) if o.is_error() && last.n == 1 => (
            Loss::ServeFault(last.serve.unwrap_or(ServeKind::ShortBack)),
            Some(last),
        ),
        (o, Some(b)) if o.is_error() && last.difficulty >= winner_d => {
            (beaten(b, Beaten::TooHard), Some(last))
        }
        (o, _) if o.is_error() => (
            Loss::Error {
                kind: last.kind,
                wing: last.wing,
                drop: is_drop(last),
                ball: last.situation,
            },
            Some(last),
        ),
        _ => (Loss::Other, None),
    };
    Lost {
        loser: 1 - p.winner,
        loss,
        strokes: strokes_played(p),
        served: p.server == 1 - p.winner,
        difficulty: mine.map_or(0.0, |s| {
            if s.outcome == Outcome::Missed {
                (s.stretch - crate::body::REACH).max(0.0)
            } else {
                s.difficulty
            }
        }),
        cause: mine.map_or(Cause::default(), Cause::of),
    }
}

/// A lost point and where to find it again: its match and its number in the match.
pub type Kept = (usize, usize, Lost);

/// The points a player lost one way.
#[derive(Clone, Debug)]
pub struct Way {
    pub loss: Loss,
    pub points: Vec<Kept>,
}

/// Player `who`'s lost points by way, the most frequent first (ties in the order they first
/// came, so the same series gives the same list).
pub fn ways(lost: &[Kept], who: usize) -> Vec<Way> {
    let mut v: Vec<Way> = Vec::new();
    for k in lost.iter().filter(|k| k.2.loser == who) {
        match v.iter_mut().find(|w| w.loss == k.2.loss) {
            Some(w) => w.points.push(*k),
            None => v.push(Way {
                loss: k.2.loss,
                points: vec![*k],
            }),
        }
    }
    v.sort_by_key(|w| std::cmp::Reverse(w.points.len()));
    v
}

/// The middle of some numbers, and their median distance from it.
fn middle(mut x: Vec<f64>) -> (f64, f64) {
    x.sort_by(f64::total_cmp);
    let med = x[x.len() / 2];
    let mut d: Vec<f64> = x.iter().map(|v| (v - med).abs()).collect();
    d.sort_by(f64::total_cmp);
    (med, d[d.len() / 2])
}

impl Way {
    /// The share of the way's points where `f` holds.
    pub fn share(&self, f: impl Fn(&Lost) -> bool) -> f64 {
        self.points.iter().filter(|k| f(&k.2)).count() as f64 / self.points.len().max(1) as f64
    }

    /// The most typical point of the way: on the side of the serve where it is lost more often
    /// (who served fixes which strokes are the loser's, so a point's length is odd on one side
    /// and even on the other, and one middle length for both would always pick one side), and
    /// there nearest the middle of the rally lengths and the difficulties, each measured by its
    /// own spread; the earliest of equals.
    pub fn typical(&self) -> Kept {
        let served = self.share(|l| l.served) >= 0.5;
        let side: Vec<&Kept> = self
            .points
            .iter()
            .filter(|k| k.2.served == served)
            .collect();
        let (n_mid, n_spread) = middle(side.iter().map(|k| k.2.strokes as f64).collect());
        let (d_mid, d_spread) = middle(side.iter().map(|k| k.2.difficulty).collect());
        let off = |k: &Kept| {
            (k.2.strokes as f64 - n_mid).abs() / n_spread.max(1.0)
                + (k.2.difficulty - d_mid).abs() / d_spread.max(0.05)
        };
        **side
            .iter()
            .min_by(|x, y| off(x).total_cmp(&off(y)).then((x.0, x.1).cmp(&(y.0, y.1))))
            .expect("a way has a point")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lost(loser: usize, loss: Loss, strokes: usize, difficulty: f64) -> Lost {
        Lost {
            loser,
            loss,
            strokes,
            served: false,
            difficulty,
            cause: Cause::default(),
        }
    }

    #[test]
    fn ways_count_each_lost_point_once_most_frequent_first() {
        let fault = Loss::ServeFault(ServeKind::ShortBack);
        let err = Loss::Error {
            kind: Kind::Loop,
            wing: Wing::Bh,
            drop: false,
            ball: Some(Situation::LongBack),
        };
        let kept: Vec<Kept> = vec![
            (0, 0, lost(0, fault, 1, 0.0)),
            (0, 1, lost(0, err, 5, 2.0)),
            (1, 3, lost(0, err, 7, 2.5)),
            (1, 4, lost(1, err, 7, 2.5)),
            (2, 0, lost(0, err, 30, 4.0)),
        ];
        let w = ways(&kept, 0);
        assert_eq!(w.len(), 2);
        assert_eq!(w[0].loss, err);
        assert_eq!(w[0].points.len(), 3);
        assert_eq!(w.iter().map(|x| x.points.len()).sum::<usize>(), 4);
        // the typical point is the middle one, not the 30-stroke rally
        assert_eq!((w[0].typical().0, w[0].typical().1), (1, 3));
        assert_eq!(err.ru(), "ошибка: топспин слева на длинный нижний мяч");
    }
}
