//! Integrating the flight: RK4 on gravity, drag and Magnus lift, with the table, the net
//! and the floor as events found inside the step.
use crate::physics::*;
use crate::vec3::Vec3;

/// Integration step. The flight is smooth enough that RK4 at 100 Hz is within a thousandth
/// of a millimetre of RK4 at 4000 Hz over half a second, and matches the animation's own
/// integration (tests/golden.rs). Events inside a step are found on its cubic Hermite.
pub const DT: f64 = 1.0 / 100.0;

/// Leaving this far from the table's centre ends a flight.
const AWAY: f64 = 8.0;

/// How much of the spin is left after half a step of h and after the whole step. A flight
/// steps by DT but at its events, so for DT the two are worked out once: the very numbers
/// `exp` gives, so nothing changes but the time (it took an eighth of a match's).
#[inline]
fn decay(h: f64) -> (f64, f64) {
    if h == DT {
        static AT_DT: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
        *AT_DT.get_or_init(|| ((-SPIN_DECAY * 0.5 * DT).exp(), (-SPIN_DECAY * DT).exp()))
    } else {
        ((-SPIN_DECAY * 0.5 * h).exp(), (-SPIN_DECAY * h).exp())
    }
}

/// One RK4 step; the spin decays exponentially and enters each stage at its time.
#[inline]
pub fn step(b: &Ball, h: f64) -> Ball {
    let w0 = b.w;
    let (half, whole) = decay(h);
    let wm = w0 * half;
    let w1 = w0 * whole;
    let a1 = accel(b.v, w0);
    let v2 = b.v + a1 * (0.5 * h);
    let a2 = accel(v2, wm);
    let v3 = b.v + a2 * (0.5 * h);
    let a3 = accel(v3, wm);
    let v4 = b.v + a3 * h;
    let a4 = accel(v4, w1);
    Ball {
        p: b.p + (b.v + (v2 + v3) * 2.0 + v4) * (h / 6.0),
        v: b.v + (a1 + (a2 + a3) * 2.0 + a4) * (h / 6.0),
        w: w1,
    }
}

/// Position at fraction s of the step from a to b, which took h (cubic Hermite).
#[inline]
pub fn hermite(a: &Ball, b: &Ball, h: f64, s: f64) -> Vec3 {
    let s2 = s * s;
    let s3 = s2 * s;
    a.p * (2.0 * s3 - 3.0 * s2 + 1.0)
        + a.v * (h * (s3 - 2.0 * s2 + s))
        + b.p * (-2.0 * s3 + 3.0 * s2)
        + b.v * (h * (s3 - s2))
}

/// Fraction of the step at which f(position) changes sign (it does between a and b).
fn root(a: &Ball, b: &Ball, h: f64, f: impl Fn(Vec3) -> f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    let positive = f(a.p) > 0.0;
    for _ in 0..26 {
        let mid = 0.5 * (lo + hi);
        if (f(hermite(a, b, h, mid)) > 0.0) == positive {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// How far the ball's surface is from the net's top cord (negative: touching it).
fn cord_gap(p: Vec3) -> f64 {
    (p.y * p.y + (p.z - NET_TOP) * (p.z - NET_TOP)).sqrt() - R_BALL
}

/// Fraction of the step (a to b, taking h) at which the ball first touches the top cord.
fn cord_contact(a: &Ball, b: &Ball, h: f64) -> Option<f64> {
    let crosses = (a.p.y < 0.0) != (b.p.y < 0.0);
    if !crosses && a.p.y.abs().min(b.p.y.abs()) > R_BALL + 1e-3 {
        return None;
    }
    if a.p.z.min(b.p.z) > NET_TOP + R_BALL + 0.01
        || a.p.x.abs().min(b.p.x.abs()) > NET_HALF_W + R_BALL
    {
        return None;
    }
    if cord_gap(a.p) <= 0.0 {
        return None; // just bounced off it: let it leave
    }
    const N: usize = 32;
    let mut prev = 0.0;
    for k in 1..=N {
        let s = k as f64 / N as f64;
        let p = hermite(a, b, h, s);
        if cord_gap(p) < 0.0 && p.x.abs() <= NET_HALF_W {
            let (mut lo, mut hi) = (prev, s);
            for _ in 0..26 {
                let mid = 0.5 * (lo + hi);
                if cord_gap(hermite(a, b, h, mid)) < 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return Some(lo);
        }
        prev = s;
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// Came down on the table's surface.
    Table,
    /// Touched the table's edge: a good ball that cannot be played.
    Edge,
    /// Went into the net below its top.
    NetMesh,
    /// Reached the floor or left the area without touching the table.
    Floor,
    Timeout,
}

/// Where the ball's centre crossed the net's plane.
#[derive(Clone, Copy, Debug)]
pub struct NetCross {
    pub t: f64,
    pub x: f64,
    pub z: f64,
}

impl NetCross {
    /// Height of the ball's underside over the net's top.
    pub fn clearance(&self) -> f64 {
        self.z - R_BALL - NET_TOP
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Flight {
    pub end: End,
    pub t: f64,
    /// The ball at the end event (its velocity before any bounce).
    pub ball: Ball,
    /// The first crossing of the net's plane.
    pub net: Option<NetCross>,
    /// Touched the net's top cord on the way.
    pub cord: bool,
}

/// Flies the ball from `start` at time t0 until it touches the table, goes into the net or
/// reaches the floor; the top cord deflects it on the way. After t_max it stops (Timeout)
/// with the ball exactly at t0 + t_max.
pub fn fly(start: Ball, t0: f64, t_max: f64) -> Flight {
    let t_end = t0 + t_max;
    let mut a = start;
    let mut t = t0;
    let mut net: Option<NetCross> = None;
    let mut cord = false;
    'steps: loop {
        let h = DT.min(t_end - t);
        if h <= 1e-12 {
            return Flight {
                end: End::Timeout,
                t,
                ball: a,
                net,
                cord,
            };
        }
        let b = step(&a, h);
        let s_cross = if (a.p.y < 0.0) != (b.p.y < 0.0) {
            Some(root(&a, &b, h, |p| p.y))
        } else {
            None
        };
        let s_table = if a.p.z > TABLE_C && b.p.z <= TABLE_C {
            Some(root(&a, &b, h, |p| p.z - TABLE_C))
        } else {
            None
        };
        let s_cord = cord_contact(&a, &b, h);
        let s_mesh = s_cross.filter(|&s| {
            let p = hermite(&a, &b, h, s);
            p.x.abs() <= NET_HALF_W && p.z < NET_TOP
        });
        let crossing = |s_upto: f64, net: &mut Option<NetCross>| {
            if let Some(sc) = s_cross
                && net.is_none()
                && sc <= s_upto
            {
                let p = hermite(&a, &b, h, sc);
                *net = Some(NetCross {
                    t: t + sc * h,
                    x: p.x,
                    z: p.z,
                });
            }
        };
        // the step's events, earliest first
        let mut events = [(s_table, 0u8), (s_cord, 1), (s_mesh, 2)];
        events.sort_by(|x, y| x.0.unwrap_or(9.0).total_cmp(&y.0.unwrap_or(9.0)));
        for (s, kind) in events {
            let Some(s) = s else { continue };
            crossing(s, &mut net);
            let c = step(&a, s * h);
            match kind {
                0 => {
                    if over_table(c.p) {
                        return Flight {
                            end: End::Table,
                            t: t + s * h,
                            ball: c,
                            net,
                            cord,
                        };
                    }
                    if touches_edge(c.p, c.v) {
                        return Flight {
                            end: End::Edge,
                            t: t + s * h,
                            ball: c,
                            net,
                            cord,
                        };
                    }
                    // beside the table: it keeps falling
                }
                1 => {
                    let n = Vec3::new(0.0, c.p.y, c.p.z - NET_TOP).normalized();
                    if c.v.dot(n) < 0.0 {
                        let (v, w) = surface_bounce(c.v, c.w, n, E_CORD, MU_CORD);
                        a = Ball::new(c.p, v, w);
                        t += s * h;
                        cord = true;
                        continue 'steps;
                    }
                }
                _ => {
                    return Flight {
                        end: End::NetMesh,
                        t: t + s * h,
                        ball: c,
                        net,
                        cord,
                    };
                }
            }
        }
        crossing(1.0, &mut net);
        if b.p.z <= R_BALL || b.p.y.abs() > AWAY || b.p.x.abs() > AWAY {
            return Flight {
                end: End::Floor,
                t: t + h,
                ball: b,
                net,
                cord,
            };
        }
        a = b;
        t += h;
    }
}

/// The ball's path after it bounced on a player's half, sampled every step, for the player
/// to pick where to hit it.
#[derive(Clone, Debug)]
pub struct Window {
    /// (time, ball); the first sample is the bounce itself, after it.
    pub samples: Vec<(f64, Ball)>,
    /// It came down on the table again before leaving it: a short ball.
    pub second_bounce: bool,
}

/// Samples the ball from just after its bounce until it would bounce again on the table,
/// drops low, comes back over the net or leaves the area.
pub fn window(after: Ball, t0: f64) -> Window {
    let side = if after.p.y < 0.0 { -1.0 } else { 1.0 };
    let mut samples = Vec::with_capacity(320);
    samples.push((t0, after));
    let mut a = after;
    let mut t = t0;
    let mut second_bounce = false;
    while t - t0 < 2.5 {
        let b = step(&a, DT);
        if a.p.z > TABLE_C && b.p.z <= TABLE_C {
            let s = root(&a, &b, DT, |p| p.z - TABLE_C);
            if over_table(step(&a, s * DT).p) {
                second_bounce = true;
                break;
            }
        }
        if b.p.z < 0.10 || b.p.y * side < 0.0 || b.p.y.abs() > AWAY {
            break;
        }
        a = b;
        t += DT;
        samples.push((t, a));
    }
    Window {
        samples,
        second_bounce,
    }
}

/// Where a ball flying with nothing in its way comes down to the table's height.
#[derive(Clone, Copy, Debug)]
pub struct Landing {
    /// The ball (centre at the table's height) and the time it took.
    pub ball: Ball,
    pub t: f64,
    /// Height of the centre where it crossed the net's plane before landing.
    pub net_z: Option<f64>,
}

/// Flies the ball with no table, net or floor in the way, until its centre comes down
/// through the table's height (after having been above it). For aiming.
pub fn shoot(start: Ball) -> Option<Landing> {
    let mut a = start;
    let mut t = 0.0;
    let mut above = a.p.z > TABLE_C;
    let mut net_z = None;
    while t < 3.0 {
        let b = step(&a, DT);
        if net_z.is_none() && (a.p.y < 0.0) != (b.p.y < 0.0) {
            let s = root(&a, &b, DT, |p| p.y);
            net_z = Some(hermite(&a, &b, DT, s).z);
        }
        if above && b.p.z <= TABLE_C {
            let s = root(&a, &b, DT, |p| p.z - TABLE_C);
            return Some(Landing {
                ball: step(&a, s * DT),
                t: t + s * DT,
                net_z,
            });
        }
        if b.p.z > TABLE_C {
            above = true;
        }
        if b.p.z < 0.0 {
            return None;
        }
        a = b;
        t += DT;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(p: (f64, f64, f64), v: (f64, f64, f64), top_rps: f64) -> Ball {
        let v = Vec3::new(v.0, v.1, v.2);
        Ball::new(Vec3::new(p.0, p.1, p.2), v, topspin(v, top_rps))
    }

    #[test]
    fn a_rally_ball_lands_on_the_far_half() {
        let f = fly(ball((0.0, -1.8, 1.0), (0.0, 11.0, 2.0), 60.0), 0.0, 3.0);
        assert_eq!(f.end, End::Table);
        assert!(f.ball.p.y > 0.0 && f.ball.p.y < HALF_L);
        assert!(f.net.unwrap().clearance() > 0.0);
        assert!(!f.cord);
    }

    #[test]
    fn a_low_ball_goes_into_the_net() {
        let f = fly(ball((0.0, -0.5, 0.88), (0.0, 9.0, 0.0), 0.0), 0.0, 3.0);
        assert_eq!(f.end, End::NetMesh);
        assert!(
            f.ball.p.y.abs() < 0.01,
            "stopped at the net, y {}",
            f.ball.p.y
        );
    }

    #[test]
    fn a_ball_grazing_the_cord_is_deflected() {
        // aim the centre 1 cm over the cord: its surface touches it
        let target_z = NET_TOP + 0.01;
        let mut hit = None;
        for k in 0..200 {
            let vz = -1.0 + k as f64 * 0.01;
            let f = fly(
                ball((0.0, -1.0, NET_TOP + 0.1), (0.0, 6.0, vz), 0.0),
                0.0,
                3.0,
            );
            if let Some(n) = f.net
                && ((n.z - target_z).abs() < 0.003 || f.cord)
            {
                hit = Some(f);
                break;
            }
        }
        let f = hit.expect("a grazing ball");
        assert!(f.cord, "the cord deflects it");
    }

    #[test]
    fn the_window_of_a_short_ball_ends_at_its_second_bounce() {
        // a slow ball bouncing just behind the net comes down on the table again
        let f = fly(ball((0.0, 1.6, 0.95), (0.0, -3.2, 0.8), -30.0), 0.0, 3.0);
        assert_eq!(f.end, End::Table);
        let (v, w) = table_bounce(f.ball.v, f.ball.w);
        let win = window(Ball::new(f.ball.p, v, w), f.t);
        assert!(win.second_bounce, "bounce at {:?}", f.ball.p);
    }
}
