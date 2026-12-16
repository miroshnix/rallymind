//! The ball, the table, the net and the racket: constants and collisions. Ported from
//! TableTennisTopspin/scripts/08_ball.py (the Blender animation), so the simulated ball
//! flies, bounces and leaves the racket as the animated one does.
//!
//! Coordinates: the table's centre is the origin, its long axis is y, z is up. Player A
//! stands at the y < 0 end, player B at the y > 0 end. Metres, seconds, radians; spin is
//! an angular velocity vector in rad/s.
use crate::vec3::Vec3;
use std::f64::consts::PI;

pub const TWO_PI: f64 = 2.0 * PI;

// The 40 mm, 2.7 g hollow plastic ball.
pub const R_BALL: f64 = 0.020;
pub const M_BALL: f64 = 0.0027;
pub const I_BALL: f64 = 2.0 / 3.0 * M_BALL * R_BALL * R_BALL;

// Air: quadratic drag (Cd 0.45) and Magnus lift with C_L = 1 / (2 + 1/S), S = r w / v.
pub const RHO: f64 = 1.20;
pub const CD: f64 = 0.45;
pub const AREA: f64 = PI * R_BALL * R_BALL;
pub const KD: f64 = 0.5 * RHO * CD * AREA / M_BALL;
pub const KL: f64 = 0.5 * RHO * AREA / M_BALL;
pub const GRAVITY: f64 = 9.81;
/// Air torque slowly takes the spin away (1/s).
pub const SPIN_DECAY: f64 = 0.15;

// The ITTF table: 2.74 x 1.525 m, 76 cm high; the net 15.25 cm high, its posts 15.25 cm
// outside the side lines.
pub const TABLE_Z: f64 = 0.76;
pub const HALF_W: f64 = 0.7625;
pub const HALF_L: f64 = 1.37;
pub const NET_H: f64 = 0.1525;
pub const NET_TOP: f64 = TABLE_Z + NET_H;
pub const NET_HALF_W: f64 = HALF_W + 0.1525;
/// Height of the ball's centre when it touches the table.
pub const TABLE_C: f64 = TABLE_Z + R_BALL;

// Table: normal restitution 0.89, Coulomb friction 0.25, sliding or rolling.
pub const E_TABLE: f64 = 0.89;
pub const MU_TABLE: f64 = 0.25;
// The net's top cord (a tape over a cord): soft and grippy. Not measured: a plausible guess.
pub const E_CORD: f64 = 0.25;
pub const MU_CORD: f64 = 0.30;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    pub p: Vec3,
    pub v: Vec3,
    pub w: Vec3,
}

impl Ball {
    pub const fn new(p: Vec3, v: Vec3, w: Vec3) -> Ball {
        Ball { p, v, w }
    }
}

/// Gravity, drag and Magnus lift.
#[inline]
pub fn accel(v: Vec3, w: Vec3) -> Vec3 {
    let g = Vec3::new(0.0, 0.0, -GRAVITY);
    let s = v.length();
    if s < 1e-6 {
        return g;
    }
    let mut a = g - v * (KD * s);
    let wl = w.length();
    if wl > 1e-6 {
        let sp = R_BALL * wl / s;
        let cl = 1.0 / (2.0 + 1.0 / sp);
        a += (w / wl).cross(v / s) * (KL * cl * s * s);
    }
    a
}

/// A bounce off a fixed surface whose normal n points towards the ball: restitution e along
/// n and Coulomb friction mu, the ball rolling away when friction can stop its slip (a
/// hollow sphere needs the tangential impulse 0.4 m |slip| for that).
pub fn surface_bounce(v: Vec3, w: Vec3, n: Vec3, e: f64, mu: f64) -> (Vec3, Vec3) {
    let vn = v.dot(n);
    let vt = v - n * vn;
    let mut slip = vt + w.cross(n * -R_BALL);
    slip -= n * slip.dot(n);
    let jn = -(1.0 + e) * M_BALL * vn;
    let sl = slip.length();
    let need = 0.4 * M_BALL * sl;
    let jt = if sl < 1e-9 {
        Vec3::ZERO
    } else if mu * jn >= need {
        slip * (-0.4 * M_BALL)
    } else {
        slip * (-mu * jn / sl)
    };
    let v2 = v + (n * jn + jt) / M_BALL;
    let w2 = w + (n * -R_BALL).cross(jt) / I_BALL;
    (v2, w2)
}

pub fn table_bounce(v: Vec3, w: Vec3) -> (Vec3, Vec3) {
    surface_bounce(v, w, Vec3::Z, E_TABLE, MU_TABLE)
}

/// How a racket covering returns the ball.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rubber {
    /// Normal restitution relative to the moving face.
    pub e_n: f64,
    /// Tangential restitution: how much the gripped contact point springs back.
    pub e_t: f64,
    /// Friction limit on the tangential impulse; infinite for a tacky inverted rubber that
    /// always grips (the animation's model).
    pub mu: f64,
}

impl Rubber {
    /// Tacky offensive inverted rubber on a fast blade (the animation's racket).
    pub const INVERTED: Rubber = Rubber {
        e_n: 0.78,
        e_t: 0.38,
        mu: f64::INFINITY,
    };
    /// Long pimples: soft and slippery, so the ball keeps most of its own spin, which
    /// comes back reversed relative to its new direction. Values are estimates.
    pub const LONG_PIPS: Rubber = Rubber {
        e_n: 0.62,
        e_t: 0.0,
        mu: 0.12,
    };

    pub fn grips(&self) -> bool {
        self.mu.is_infinite()
    }
}

/// Whether the face moving at v_r with normal n (towards the ball) meets a ball moving at v:
/// a face that moves along itself, or away from the ball, passes it without touching it.
pub fn meets(v: Vec3, v_r: Vec3, n: Vec3) -> bool {
    (v - v_r).dot(n) < 0.0
}

/// The ball (velocity v, spin w) meets the face moving at v_r with normal n (towards the
/// ball). Returns the ball's velocity and spin after the impact; a face that does not meet
/// the ball (`meets`) leaves it as it was.
pub fn racket_impact(v: Vec3, w: Vec3, v_r: Vec3, n: Vec3, rubber: &Rubber) -> (Vec3, Vec3) {
    if !meets(v, v_r, n) {
        return (v, w);
    }
    let u = v - v_r;
    let un = u.dot(n);
    let ut = u - n * un;
    let mut slip = ut + w.cross(n * -R_BALL);
    slip -= n * slip.dot(n);
    let mut jt = slip * (-0.4 * M_BALL * (1.0 + rubber.e_t));
    let jn = -(1.0 + rubber.e_n) * M_BALL * un;
    let jtl = jt.length();
    if jtl > rubber.mu * jn {
        jt = jt * (rubber.mu * jn / jtl);
    }
    let u2 = ut + jt / M_BALL + n * (-rubber.e_n * un);
    let w2 = w + (n * -R_BALL).cross(jt) / I_BALL;
    (v_r + u2, w2)
}

/// Topspin of `rps` revolutions per second for a ball moving along v (negative: backspin).
pub fn topspin(v: Vec3, rps: f64) -> Vec3 {
    Vec3::Z.cross(v.flat().normalized()) * (TWO_PI * rps)
}

/// Spin relative to the direction of flight, in rev/s: topspin (+) or backspin (-), and
/// sidespin about the vertical (+ counter-clockwise seen from above).
pub fn spin_parts(v: Vec3, w: Vec3) -> (f64, f64) {
    let h = v.flat().normalized();
    (w.dot(Vec3::Z.cross(h)) / TWO_PI, w.z / TWO_PI)
}

/// Whether a point lies over the table's playing surface (lines included).
pub fn over_table(p: Vec3) -> bool {
    p.x.abs() <= HALF_W && p.y.abs() <= HALF_L
}

/// Horizontal distance from a point to the table's surface (0 over it).
pub fn edge_distance(p: Vec3) -> f64 {
    let dx = (p.x.abs() - HALF_W).max(0.0);
    let dy = (p.y.abs() - HALF_L).max(0.0);
    (dx * dx + dy * dy).sqrt()
}

/// Whether a ball whose centre is at the height of a ball resting on the table (TABLE_C),
/// beside the table, touches the table's top edge on its way down. Its centre's path, nearly
/// straight there, must pass within the ball's radius of the edge: d < R tan(θ/2) for a ball
/// coming down at θ to the horizontal, d its centre's distance beyond the edge. A ball moving
/// back towards the table hits the table's side, which is no good.
pub fn touches_edge(p: Vec3, v: Vec3) -> bool {
    let ox = (p.x.abs() - HALF_W).max(0.0) * p.x.signum();
    let oy = (p.y.abs() - HALF_L).max(0.0) * p.y.signum();
    let d = (ox * ox + oy * oy).sqrt();
    if d >= R_BALL {
        return false;
    }
    if d < 1e-9 {
        return true;
    }
    let out = (v.x * ox + v.y * oy) / d; // outward speed
    let down = -v.z;
    out > 0.0 && down > 0.0 && d * down + out * R_BALL < R_BALL * (out * out + down * down).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ball_touches_the_edge_only_close_to_it() {
        let y = HALF_L + 0.015;
        // straight down 1.5 cm beyond the end line: it brushes the edge
        assert!(touches_edge(
            Vec3::new(0.0, y, TABLE_C),
            Vec3::new(0.0, 0.1, -3.0)
        ));
        // coming down at 20 degrees, it would have to be within R tan(10°) = 3.5 mm
        let v = Vec3::new(
            0.0,
            8.0 * 20f64.to_radians().cos(),
            -8.0 * 20f64.to_radians().sin(),
        );
        assert!(!touches_edge(Vec3::new(0.0, y, TABLE_C), v));
        assert!(touches_edge(Vec3::new(0.0, HALF_L + 0.003, TABLE_C), v));
        // moving back towards the table it hits the side
        assert!(!touches_edge(
            Vec3::new(0.0, HALF_L + 0.003, TABLE_C),
            Vec3::new(0.0, -v.y, v.z)
        ));
        // beside a side line too
        assert!(touches_edge(
            Vec3::new(-HALF_W - 0.002, 0.5, TABLE_C),
            Vec3::new(-1.0, 6.0, -3.0)
        ));
    }

    #[test]
    fn topspin_dips_and_backspin_lifts() {
        let v = Vec3::new(0.0, 10.0, 0.0);
        assert!(accel(v, topspin(v, 50.0)).z < -GRAVITY);
        assert!(accel(v, topspin(v, -50.0)).z > -GRAVITY);
    }

    #[test]
    fn spin_parts_reads_topspin_back() {
        let v = Vec3::new(3.0, -9.0, 1.0);
        let (top, side) = spin_parts(v, topspin(v, 42.0));
        assert!((top - 42.0).abs() < 1e-9 && side.abs() < 1e-9);
    }

    #[test]
    fn a_face_moving_away_does_not_touch_the_ball() {
        let v = Vec3::new(0.0, -5.0, 0.0);
        let away = Vec3::new(0.0, -6.0, 0.0);
        assert!(!meets(v, away, Vec3::Y));
        let (v2, _) = racket_impact(v, Vec3::ZERO, away, Vec3::Y, &Rubber::INVERTED);
        assert_eq!(v2, v);
        // a brush loop against a slow ball: the racket goes up at 75 degrees, 12 m/s, its face
        // closed 10 degrees from vertical, and meets the ball; closed 30 degrees, it moves
        // along itself, away from the ball, and passes it
        let ball = Vec3::new(0.0, -2.3, 0.4);
        let a = 75f64.to_radians();
        let up = Vec3::new(0.0, a.cos(), a.sin()) * 12.0;
        let closed = |deg: f64| {
            let c = deg.to_radians();
            Vec3::new(0.0, c.cos(), -c.sin())
        };
        assert!(meets(ball, up, closed(10.0)));
        assert!(!meets(ball, up, closed(30.0)));
    }
}
