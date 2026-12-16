//! The body on the floor (stage 2): where a player stands, how fast they get somewhere,
//! where the ball has to be for each stroke, and how long a stroke takes.
//!
//! Positions are the hips over the floor in the player's own frame (frame.rs): x across,
//! + towards their forehand, y along the table, the player behind y = -HALF_L.
//!
//! A move is time-optimal along each axis: the player speeds up at their acceleration up
//! to their top speed and brakes to a stop where they want to be, starting from the speed
//! they have. One still recovering the other way first has to stop: that is being
//! wrong-footed. Moving in and out is slower than moving along the end line.
use crate::frame::Frame;
use crate::physics::HALF_L;
use crate::strokes::{Kind, Wing};
use crate::vec3::Vec3;

/// How fast a player moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Legs {
    /// Top speed along the end line, m/s.
    pub speed: f64,
    /// Acceleration and braking along the end line, m/s².
    pub accel: f64,
    /// In and out, this share of both.
    pub depth: f64,
}

/// One axis of a move: from x0 at speed v0 to a stop at x1, as fast as the limits allow.
/// Seen along `s`, the direction of the final approach, the speed goes from `u` up to `w`
/// by t1, stays there until t2 and comes down to zero at t3.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Axis {
    x0: f64,
    x1: f64,
    s: f64,
    u: f64,
    w: f64,
    a: f64,
    t1: f64,
    t2: f64,
    t3: f64,
}

impl Axis {
    fn new(x0: f64, v0: f64, x1: f64, a: f64, vmax: f64) -> Axis {
        let v0 = v0.clamp(-vmax, vmax);
        let still = Axis {
            x0,
            x1,
            s: 0.0,
            u: 0.0,
            w: 0.0,
            a,
            t1: 0.0,
            t2: 0.0,
            t3: 0.0,
        };
        let d = x1 - x0;
        // where braking right away would stop it, relative to x0
        let stop = v0 * v0.abs() / (2.0 * a);
        let left = d - stop;
        if left.abs() < 1e-9 {
            if v0.abs() < 1e-9 {
                return still;
            }
            // braking alone stops it there
            let w = v0.abs();
            return Axis {
                s: v0.signum(),
                u: w,
                w,
                t3: w / a,
                ..still
            };
        }
        let s = left.signum();
        let u = s * v0;
        let dd = s * d;
        // the top speed of a move that speeds up and then brakes, with no limit
        let w = (a * dd + 0.5 * u * u).sqrt();
        if w <= vmax {
            let t1 = (w - u) / a;
            Axis {
                s,
                u,
                w,
                t1,
                t2: t1,
                t3: t1 + w / a,
                ..still
            }
        } else {
            let t1 = (vmax - u) / a;
            let d1 = (vmax * vmax - u * u) / (2.0 * a);
            let d3 = vmax * vmax / (2.0 * a);
            let t2 = t1 + (dd - d1 - d3) / vmax;
            Axis {
                s,
                u,
                w: vmax,
                t1,
                t2,
                t3: t2 + vmax / a,
                ..still
            }
        }
    }

    /// Position and speed t seconds after the start.
    fn at(&self, t: f64) -> (f64, f64) {
        if t >= self.t3 {
            return (self.x1, 0.0);
        }
        let t = t.max(0.0);
        let q1 = self.u * self.t1 + 0.5 * self.a * self.t1 * self.t1;
        let (q, v) = if t <= self.t1 {
            (self.u * t + 0.5 * self.a * t * t, self.u + self.a * t)
        } else if t <= self.t2 {
            (q1 + self.w * (t - self.t1), self.w)
        } else {
            let q2 = q1 + self.w * (self.t2 - self.t1);
            let r = t - self.t2;
            (q2 + self.w * r - 0.5 * self.a * r * r, self.w - self.a * r)
        };
        (self.x0 + self.s * q, self.s * v)
    }
}

/// A move on the floor, begun at time t0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    pub t0: f64,
    x: Axis,
    y: Axis,
}

impl Move {
    /// Standing still at p.
    pub fn rest(t0: f64, p: Vec3) -> Move {
        let legs = Legs {
            speed: 1.0,
            accel: 1.0,
            depth: 1.0,
        };
        Move::new(t0, p, Vec3::ZERO, p, &legs)
    }

    /// From p moving at v at time t0, to a stop at `to`.
    pub fn new(t0: f64, p: Vec3, v: Vec3, to: Vec3, legs: &Legs) -> Move {
        let (a, vmax) = (legs.accel, legs.speed);
        Move {
            t0,
            x: Axis::new(p.x, v.x, to.x, a, vmax),
            y: Axis::new(p.y, v.y, to.y, a * legs.depth, vmax * legs.depth),
        }
    }

    /// Where it is heading.
    pub fn to(&self) -> Vec3 {
        Vec3::new(self.x.x1, self.y.x1, 0.0)
    }

    /// When it gets there and stops (s, absolute).
    pub fn arrival(&self) -> f64 {
        self.t0 + self.x.t3.max(self.y.t3)
    }

    /// When it is done moving across, along the end line (s, absolute).
    pub fn across(&self) -> f64 {
        self.t0 + self.x.t3
    }

    /// Position and velocity at time t (absolute; before t0 it is where it began).
    pub fn at(&self, t: f64) -> (Vec3, Vec3) {
        let (x, vx) = self.x.at(t - self.t0);
        let (y, vy) = self.y.at(t - self.t0);
        (Vec3::new(x, y, 0.0), Vec3::new(vx, vy, 0.0))
    }

    /// The length of the way covered between two times.
    pub fn path(&self, t1: f64, t2: f64) -> f64 {
        let t1 = t1.max(self.t0);
        let t2 = t2.min(self.arrival());
        if t2 <= t1 {
            return 0.0;
        }
        let n = ((t2 - t1) / 0.02).ceil().max(1.0) as usize;
        let mut prev = self.at(t1).0;
        let mut s = 0.0;
        for k in 1..=n {
            let p = self.at(t1 + (t2 - t1) * k as f64 / n as f64).0;
            s += (p - prev).length();
            prev = p;
        }
        s
    }
}

/// A piece of the way a body went (own frame), from the time it began: standing, on a move,
/// or in a follow-through that brings it from p to a stop at q.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Leg {
    Stand(Vec3),
    Move(Move),
    Follow { p: Vec3, q: Vec3, dur: f64 },
}

/// The way a body went in a point, leg by leg (for replays: it changes nothing in the play),
/// and the frame it is in.
#[derive(Clone, Debug, PartialEq)]
pub struct Way {
    pub frame: Frame,
    /// (when it began, the leg), in time order.
    pub legs: Vec<(f64, Leg)>,
}

impl Way {
    pub fn new(frame: Frame) -> Way {
        Way {
            frame,
            legs: Vec::new(),
        }
    }

    /// From time t on, the body is on `leg`: whatever was to come after t is off.
    pub fn go(&mut self, t: f64, leg: Leg) {
        while self.legs.last().is_some_and(|(t0, _)| *t0 >= t) {
            self.legs.pop();
        }
        self.legs.push((t, leg));
    }

    /// Where the hips were at time t (world frame); None before the first leg.
    pub fn at(&self, t: f64) -> Option<Vec3> {
        let i = self.legs.iter().rposition(|(t0, _)| *t0 <= t)?;
        let (t0, leg) = self.legs[i];
        let p = match leg {
            Leg::Stand(p) => p,
            Leg::Move(m) => m.at(t).0,
            Leg::Follow { p, q, dur } => {
                // slowing down evenly from the speed it had to a stop at q
                let u = ((t - t0) / dur).clamp(0.0, 1.0);
                p + (q - p) * (2.0 * u - u * u)
            }
        };
        Some(self.frame.vec(p))
    }
}

/// Where the racket meets the ball for a stroke, relative to the hips: across (+ towards
/// the forehand) and in front, m. From the player model of the animations: the forehand
/// topspin meets the ball 0.82 m to the side and 0.40 m in front, the backhand topspin
/// 0.12 m to the other side and 0.45 m in front. The rest are set around those: closer to
/// the body the shorter the swing, a long reach forward over the table, chops beside the body.
pub fn sweet_spot(kind: Kind, wing: Wing) -> (f64, f64) {
    use Kind::*;
    match (kind, wing) {
        (Loop, Wing::Fh) => (0.80, 0.40),
        (Loop, Wing::Bh) => (-0.12, 0.45),
        (Drive, Wing::Fh) | (Serve, Wing::Fh) => (0.60, 0.40),
        (Drive, Wing::Bh) | (Serve, Wing::Bh) => (-0.10, 0.45),
        (Smash, Wing::Fh) => (0.65, 0.40),
        (Smash, Wing::Bh) => (-0.10, 0.45),
        (Block, Wing::Fh) => (0.50, 0.45),
        (Block, Wing::Bh) => (-0.08, 0.50),
        (Push, Wing::Fh) => (0.40, 0.75),
        (Push, Wing::Bh) => (-0.05, 0.75),
        (Flick, Wing::Fh) => (0.45, 0.75),
        (Flick, Wing::Bh) => (-0.05, 0.75),
        (Chop, Wing::Fh) => (0.60, 0.20),
        (Chop, Wing::Bh) => (-0.50, 0.20),
        (Lob, Wing::Fh) => (0.70, 0.25),
        (Lob, Wing::Bh) => (-0.35, 0.25),
    }
}

/// How far off its sweet spot the arm takes the ball without trouble: across, in front.
pub const COMFORT: (f64, f64) = (0.15, 0.20);
/// How much farther than that a player can still get the racket to the ball, stretching.
pub const REACH: f64 = 0.50;
/// The hips come no closer to the end line than this, even lunging in under the table.
pub const CLOSEST: f64 = 0.10;

/// How long a stroke takes: the body should be set this long before contact (the forward
/// swing), it can move again this long after (the follow-through), and the whole stroke
/// from the start of its backswing to contact takes `prep`, s. The topspin's are the
/// animation's: a forward swing of 0.15 s and a follow-through of 0.18 s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokeTime {
    pub set: f64,
    pub free: f64,
    pub prep: f64,
}

pub fn stroke_time(kind: Kind) -> StrokeTime {
    let t = |set, free, prep| StrokeTime { set, free, prep };
    match kind {
        Kind::Serve => t(0.0, 0.25, 0.0),
        Kind::Push => t(0.05, 0.12, 0.30),
        Kind::Drive => t(0.06, 0.14, 0.35),
        Kind::Loop => t(0.08, 0.18, 0.45),
        Kind::Flick => t(0.05, 0.14, 0.35),
        Kind::Block => t(0.03, 0.08, 0.20),
        Kind::Chop => t(0.08, 0.16, 0.40),
        Kind::Smash => t(0.08, 0.20, 0.45),
        Kind::Lob => t(0.06, 0.16, 0.40),
    }
}

/// How a stroke at one point of the ball's path works out for the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    /// The move to the stroke.
    pub mv: Move,
    /// Past the moment the body should be set, how late it gets there (s).
    pub late: f64,
    /// How far the ball is beyond the comfortable zone at contact (m).
    pub stretch: f64,
}

impl Reach {
    /// The ball is too far to get the racket to.
    pub fn out(&self) -> bool {
        self.stretch > REACH
    }
}

/// A player's feet when they react to the ball: the move they were on, when they react, and
/// how fast they move.
#[derive(Clone, Copy, Debug)]
pub struct Feet {
    pub before: Move,
    pub t_react: f64,
    pub legs: Legs,
}

impl Feet {
    /// The body's move to play `kind` with `wing` at the ball `b` (player frame) at time t_c,
    /// and how late and how stretched it is. They go only as far as it takes to have the
    /// ball within the comfortable zone of the stroke's sweet spot.
    pub fn reach(&self, kind: Kind, wing: Wing, b: Vec3, t_c: f64) -> Reach {
        let (side, front) = sweet_spot(kind, wing);
        let ideal = Vec3::new(b.x - side, b.y - front, 0.0);
        let set = stroke_time(kind).set;
        // (a micrometre's grace, for rounding at the edge of the zone)
        let stretch_at = |p: Vec3| {
            let ox = ((p.x - ideal.x).abs() - COMFORT.0 - 1e-6).max(0.0);
            let oy = ((p.y - ideal.y).abs() - COMFORT.1 - 1e-6).max(0.0);
            (ox * ox + oy * oy).sqrt()
        };
        if t_c <= self.t_react {
            // the ball is there before they can do anything about it
            let p = self.before.at(t_c).0;
            return Reach {
                mv: self.before,
                late: self.t_react - (t_c - set),
                stretch: stretch_at(p),
            };
        }
        let (p, v) = self.before.at(self.t_react);
        let mut to = Vec3::new(
            ideal.x + (p.x - ideal.x).clamp(-COMFORT.0, COMFORT.0),
            ideal.y + (p.y - ideal.y).clamp(-COMFORT.1, COMFORT.1),
            0.0,
        );
        to.y = to.y.min(-HALF_L - CLOSEST);
        let mv = Move::new(self.t_react, p, v, to, &self.legs);
        Reach {
            mv,
            late: (mv.arrival() - (t_c - set)).max(0.0),
            stretch: stretch_at(mv.at(t_c).0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEGS: Legs = Legs {
        speed: 3.0,
        accel: 8.0,
        depth: 0.85,
    };

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn a_move_from_rest_speeds_up_then_brakes() {
        // 0.5 m from rest: half the way speeding up, half braking, 2 sqrt(d / a)
        let m = Move::new(0.0, Vec3::ZERO, Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0), &LEGS);
        let t = 2.0 * (0.5f64 / 8.0).sqrt();
        assert!(close(m.arrival(), t, 1e-9), "{}", m.arrival());
        let (p, v) = m.at(t / 2.0);
        assert!(close(p.x, 0.25, 1e-9) && close(v.x, 8.0 * t / 2.0, 1e-9));
        assert!(close(m.at(t).0.x, 0.5, 1e-9) && m.at(t + 1.0).1.x == 0.0);
        // a long way reaches the top speed and keeps it
        let m = Move::new(0.0, Vec3::ZERO, Vec3::ZERO, Vec3::new(3.0, 0.0, 0.0), &LEGS);
        assert!(close(m.arrival(), 3.0 / 3.0 + 3.0 / 8.0, 1e-9));
        assert!(close(m.at(0.6).1.x, 3.0, 1e-9));
    }

    #[test]
    fn a_player_running_the_wrong_way_first_stops() {
        // running right at 2 m/s, the ball goes left: brake (0.25 s), then 0.75 m back
        let to = Vec3::new(-0.5, 0.0, 0.0);
        let m = Move::new(0.0, Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), to, &LEGS);
        let back = 2.0 * (0.75f64 / 8.0).sqrt();
        assert!(close(m.arrival(), 0.25 + back, 1e-9), "{}", m.arrival());
        assert!(close(m.at(0.25).0.x, 0.25, 1e-9) && close(m.at(0.25).1.x, 0.0, 1e-9));
        let fresh = Move::new(0.0, Vec3::ZERO, Vec3::ZERO, to, &LEGS);
        assert!(fresh.arrival() < m.arrival() - 0.3);
        // the way covered counts the overshoot: 0.25 out and 0.75 back
        assert!(close(m.path(0.0, 2.0), 1.0, 0.01), "{}", m.path(0.0, 2.0));
    }

    #[test]
    fn moves_end_where_they_head_with_the_speed_continuous() {
        let legs = LEGS;
        for &(x0, v0, x1) in &[
            (0.0, 0.0, 1.2),
            (0.3, -1.5, 0.9),
            (0.0, 2.9, 0.1),
            (-0.4, 1.0, -0.4),
            (0.2, 0.0, 0.2),
        ] {
            let p = Vec3::new(x0, -2.0, 0.0);
            let v = Vec3::new(v0, 0.5, 0.0);
            let to = Vec3::new(x1, -2.4, 0.0);
            let m = Move::new(1.0, p, v, to, &legs);
            let end = m.arrival();
            assert!((m.at(end).0 - to).length() < 1e-9);
            assert!(m.at(1.0).0 == p && m.at(1.0).1 == v);
            // no jumps in speed: the step change over 1 ms stays within the acceleration
            let mut t = 1.0;
            while t < end {
                let dv = (m.at(t + 1e-3).1 - m.at(t).1).length();
                assert!(dv <= legs.accel * 1e-3 * 1.5 + 1e-9, "jump {dv} at {t}");
                assert!(m.at(t).1.x.abs() <= legs.speed + 1e-9);
                t += 1e-3;
            }
        }
    }

    #[test]
    fn a_ball_far_from_the_body_is_late_stretched_or_out_of_reach() {
        let home = Vec3::new(-0.1, -HALF_L - 1.4, 0.0);
        let feet = Feet {
            before: Move::rest(0.0, home),
            t_react: 0.2,
            legs: LEGS,
        };
        // a ball at the sweet spot needs no move
        let (s, f) = sweet_spot(Kind::Loop, Wing::Fh);
        let at = Vec3::new(home.x + s, home.y + f, 1.0);
        let r = feet.reach(Kind::Loop, Wing::Fh, at, 0.75);
        assert!(r.late == 0.0 && r.stretch == 0.0 && r.mv.arrival() <= 0.2 + 1e-9);
        // half a metre further out, with time: on time
        let r = feet.reach(Kind::Loop, Wing::Fh, at + Vec3::new(0.5, 0.0, 0.0), 0.9);
        assert!(r.late == 0.0 && r.stretch == 0.0, "{r:?}");
        // the same with little time: late, not yet there at contact
        let r = feet.reach(Kind::Loop, Wing::Fh, at + Vec3::new(0.5, 0.0, 0.0), 0.5);
        assert!(r.late > 0.1 && r.stretch > 0.0 && !r.out(), "{r:?}");
        // two metres away at once: out of reach
        let r = feet.reach(Kind::Loop, Wing::Fh, at + Vec3::new(2.0, 0.0, 0.0), 0.4);
        assert!(r.out(), "{r:?}");
        // the hips stop short of the table: a ball close to the net is a stretch
        let r = feet.reach(Kind::Push, Wing::Bh, Vec3::new(0.0, -0.15, 0.9), 2.0);
        assert!(
            r.mv.to().y <= -HALF_L - CLOSEST + 1e-12 && r.stretch > 0.2,
            "{r:?}"
        );
    }
}
