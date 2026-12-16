//! Aiming: the launch velocity that lands the ball where the player wants it, for a given
//! spin. In the hitter's own frame (frame.rs): the hitter is at y < 0, the target at y > 0.
use crate::flight::{DT, Landing, hermite, shoot, step};
use crate::physics::*;
use crate::solve::newton;
use crate::vec3::Vec3;

/// The spin a stroke gives: relative to the direction of flight (topspin + / backspin -, and
/// sidespin about the vertical), or a fixed vector. Rad/s.
#[derive(Clone, Copy, Debug)]
pub enum Spin {
    Rel { top: f64, side: f64 },
    Abs(Vec3),
}

impl Spin {
    pub fn rps(top: f64, side: f64) -> Spin {
        Spin::Rel {
            top: top * TWO_PI,
            side: side * TWO_PI,
        }
    }

    /// The spin vector for a ball launched along v.
    pub fn at(&self, v: Vec3) -> Vec3 {
        match *self {
            Spin::Rel { top, side } => Vec3::Z.cross(v.flat().normalized()) * top + Vec3::Z * side,
            Spin::Abs(w) => w,
        }
    }

    /// Topspin in rad/s (+ topspin), for estimates.
    fn top(&self, v: Vec3) -> f64 {
        Vec3::Z.cross(v.flat().normalized()).dot(self.at(v))
    }
}

pub fn launch(speed: f64, el: f64, az: f64) -> Vec3 {
    let (se, ce) = el.sin_cos();
    let (sa, ca) = az.sin_cos();
    Vec3::new(speed * ce * sa, speed * ce * ca, speed * se)
}

/// A solved shot: launch velocity and spin, where it lands and how it passes the net.
#[derive(Clone, Copy, Debug)]
pub struct Aim {
    pub v: Vec3,
    pub w: Vec3,
    pub land: Vec3,
    pub t: f64,
    pub net_z: Option<f64>,
}

impl Aim {
    /// Height of the ball's underside over the net (negative: into it).
    pub fn clearance(&self) -> f64 {
        self.net_z.map(|z| z - R_BALL - NET_TOP).unwrap_or(-1.0)
    }
}

fn fly_out(p0: Vec3, v: Vec3, spin: &Spin) -> Option<Landing> {
    shoot(Ball::new(p0, v, spin.at(v)))
}

/// Where the ball crosses the plane y = y_end, flying with nothing in the way, and its
/// height where it crossed the net's plane: (x, z at y_end; z at the net). Smooth in the
/// launch, so the solver can use it where the ball would land short or long.
fn cross(start: Ball, y_end: f64) -> Option<(f64, f64, f64)> {
    let mut a = start;
    let mut t = 0.0;
    let mut net_z = if a.p.y >= 0.0 { Some(a.p.z) } else { None };
    while t < 3.0 {
        let b = step(&a, DT);
        if net_z.is_none() && a.p.y < 0.0 && b.p.y >= 0.0 {
            let s = (0.0 - a.p.y) / (b.p.y - a.p.y);
            net_z = Some(hermite(&a, &b, DT, s).z);
        }
        if a.p.y < y_end && b.p.y >= y_end {
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                if hermite(&a, &b, DT, mid).y < y_end {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            let p = hermite(&a, &b, DT, 0.5 * (lo + hi));
            return Some((p.x, p.z, net_z?));
        }
        if b.v.y <= 0.0 || b.p.z < -6.0 {
            return None;
        }
        a = b;
        t += DT;
    }
    None
}

/// Gravity plus the Magnus push of the spin, for the vacuum estimates.
fn effective_g(speed: f64, spin: &Spin, heading: Vec3) -> f64 {
    let top = spin.top(heading * speed);
    if top.abs() < 1e-6 {
        return GRAVITY * 1.1;
    }
    let s = R_BALL * top.abs() / speed;
    let cl = 1.0 / (2.0 + 1.0 / s);
    (GRAVITY + top.signum() * 0.8 * KL * cl * speed * speed) * 1.1
}

/// The low-arc elevation that covers a horizontal distance d with a drop dz in vacuum.
fn vacuum_elevation(s: f64, d: f64, dz: f64, g: f64) -> Option<f64> {
    let s2 = s * s;
    let disc = s2 * s2 - g * (g * d * d + 2.0 * dz * s2);
    if disc < 0.0 || d <= 0.0 {
        return None;
    }
    Some(((s2 - disc.sqrt()) / (g * d)).atan())
}

/// The vacuum parabola through height h_n at distance d_n and height dz at distance d_t
/// (both relative to the start): (speed, elevation).
fn vacuum_through(d_n: f64, h_n: f64, d_t: f64, dz: f64, g: f64) -> Option<(f64, f64)> {
    let det = d_n * d_t * (d_n - d_t);
    if det.abs() < 1e-9 {
        return None;
    }
    let a = (-h_n * d_t * d_t + d_n * d_n * dz) / det;
    let b = (d_n * dz - d_t * h_n) / det;
    if b <= 0.0 {
        return None;
    }
    let el = a.atan();
    let s2 = g / (2.0 * b * el.cos().powi(2));
    Some((s2.sqrt(), el))
}

/// Lands the ball on `target` (x, y on the far half) from p0 at the given launch speed, on
/// the low arc. None when the speed cannot reach it.
pub fn aim_speed(p0: Vec3, spin: Spin, target: (f64, f64), speed: f64) -> Option<Aim> {
    let (tx, ty) = (target.0 - p0.x, target.1 - p0.y);
    let dist = (tx * tx + ty * ty).sqrt();
    let heading = Vec3::new(tx / dist, ty / dist, 0.0);
    let az0 = tx.atan2(ty);
    let g = effective_g(speed, &spin, heading);
    let el0 = vacuum_elevation(speed, dist, TABLE_C - p0.z, g)
        .unwrap_or(0.5)
        .clamp(-0.6, 0.7);
    let f = |x: &[f64; 2]| {
        let v = launch(speed, x[0], x[1]);
        let (cx, cz, _) = cross(Ball::new(p0, v, spin.at(v)), target.1)?;
        Some([cx - target.0, cz - TABLE_C])
    };
    let (x, _) = newton(
        &f,
        [el0, az0],
        [1e-3, 1e-3],
        [-0.8, -1.4],
        [0.8, 1.4],
        1e-3,
        12,
    )?;
    finish(p0, launch(speed, x[0], x[1]), spin, target)
}

/// Lands the ball on `target`, passing `clearance` over the net; the speed follows.
pub fn aim_clearance(
    p0: Vec3,
    spin: Spin,
    target: (f64, f64),
    clearance: f64,
    speed_hint: f64,
) -> Option<Aim> {
    let (tx, ty) = (target.0 - p0.x, target.1 - p0.y);
    let dist = (tx * tx + ty * ty).sqrt();
    let heading = Vec3::new(tx / dist, ty / dist, 0.0);
    let az0 = tx.atan2(ty);
    let net_h = NET_TOP + R_BALL + clearance;
    let frac = (-p0.y / ty).clamp(0.05, 0.95);
    let g = effective_g(speed_hint, &spin, heading);
    let (s0, el0) = vacuum_through(frac * dist, net_h - p0.z, dist, TABLE_C - p0.z, g)
        .unwrap_or((speed_hint, 0.3));
    let f = |x: &[f64; 3]| {
        let v = launch(x[0], x[1], x[2]);
        let (cx, cz, nz) = cross(Ball::new(p0, v, spin.at(v)), target.1)?;
        Some([cx - target.0, cz - TABLE_C, nz - net_h])
    };
    let (x, _) = newton(
        &f,
        [s0.clamp(1.5, 35.0), el0.clamp(-0.6, 1.3), az0],
        [0.01, 1e-3, 1e-3],
        [1.0, -0.8, -1.4],
        [40.0, 1.45, 1.4],
        1e-3,
        14,
    )?;
    finish(p0, launch(x[0], x[1], x[2]), spin, target)
}

/// The solved launch, flown again to where it really lands.
fn finish(p0: Vec3, v: Vec3, spin: Spin, target: (f64, f64)) -> Option<Aim> {
    let l = fly_out(p0, v, &spin)?;
    if (l.ball.p.x - target.0).abs() > 0.01 || (l.ball.p.y - target.1).abs() > 0.01 {
        return None;
    }
    Some(Aim {
        v,
        w: spin.at(v),
        land: l.ball.p,
        t: l.t,
        net_z: l.net_z,
    })
}

/// A solved serve: where it is struck, launch velocity and spin, its bounce on the server's
/// half (b1) and on the receiver's (b2).
#[derive(Clone, Copy, Debug)]
pub struct ServeAim {
    pub p0: Vec3,
    pub v: Vec3,
    pub w: Vec3,
    pub b1: Vec3,
    pub b2: Vec3,
    pub net_z: f64,
    /// The solver's unknowns (speed, elevation, azimuth, contact height over the table), to
    /// start the next solve from.
    pub x: [f64; 4],
}

impl ServeAim {
    pub fn clearance(&self) -> f64 {
        self.net_z - R_BALL - NET_TOP
    }
}

/// A serve's flight with nothing in the way: the first landing must come before the net.
fn serve_out(p0: Vec3, v: Vec3, spin: &Spin) -> Option<(Landing, Landing)> {
    let first = fly_out(p0, v, spin)?;
    if first.net_z.is_some() {
        return None;
    }
    let (v2, w2) = table_bounce(first.ball.v, first.ball.w);
    let second = shoot(Ball::new(first.ball.p, v2, w2))?;
    second.net_z?;
    Some((first, second))
}

/// The serve struck at (x, y) over the floor that bounces at y1 on the server's half, passes
/// `clearance` over the net and lands on `target` on the receiver's half. The height of the
/// contact over the table is solved with the launch, within 6-50 cm. `guess` is a previous
/// solution's unknowns.
pub fn aim_serve(
    at: (f64, f64),
    spin: Spin,
    y1: f64,
    target: (f64, f64),
    clearance: f64,
    guess: Option<[f64; 4]>,
) -> Option<ServeAim> {
    let net_h = NET_TOP + R_BALL + clearance;
    let az0 = (target.0 - at.0).atan2(target.1 - at.1);
    let p_at = |h: f64| Vec3::new(at.0, at.1, TABLE_Z + h);
    let f = |x: &[f64; 4]| {
        let (first, second) = serve_out(p_at(x[3]), launch(x[0], x[1], x[2]), &spin)?;
        Some([
            second.ball.p.x - target.0,
            second.ball.p.y - target.1,
            second.net_z? - net_h,
            first.ball.p.y - y1,
        ])
    };
    let start = match guess {
        Some(g) => [g[0], g[1], az0, g[3]],
        None => {
            // the best of a coarse grid
            let mut best = None;
            for &h in &[0.14, 0.24, 0.36] {
                for &el in &[-0.40, -0.25, -0.12, 0.0, 0.15, 0.30, 0.45] {
                    for &s in &[2.5, 3.5, 4.5, 6.0, 8.0, 10.5, 13.5] {
                        let x = [s, el, az0, h];
                        if let Some(r) = f(&x) {
                            let e = r[0].abs() + r[1].abs() + 3.0 * r[2].abs() + r[3].abs();
                            if best.is_none_or(|(b, _)| e < b) {
                                best = Some((e, x));
                            }
                        }
                    }
                }
            }
            best?.1
        }
    };
    let (x, _) = newton(
        &f,
        start,
        [0.005, 5e-4, 5e-4, 1e-3],
        [1.0, -1.2, -1.4, 0.06],
        [30.0, 0.9, 1.4, 0.50],
        2e-3,
        18,
    )?;
    let p0 = p_at(x[3]);
    let v = launch(x[0], x[1], x[2]);
    let (first, second) = serve_out(p0, v, &spin)?;
    if (second.ball.p.x - target.0).abs() > 0.01
        || (second.ball.p.y - target.1).abs() > 0.01
        || (first.ball.p.y - y1).abs() > 0.02
    {
        return None;
    }
    Some(ServeAim {
        p0,
        v,
        w: spin.at(v),
        b1: first.ball.p,
        b2: second.ball.p,
        net_z: second.net_z?,
        x,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loop_lands_where_aimed() {
        let p0 = Vec3::new(0.4, -2.2, 0.95);
        let a = aim_speed(p0, Spin::rps(90.0, 0.0), (-0.5, 1.05), 15.0).expect("an aim");
        assert!(
            (a.land.x + 0.5).abs() < 0.003 && (a.land.y - 1.05).abs() < 0.003,
            "{:?}",
            a.land
        );
        assert!(
            a.clearance() > 0.0,
            "clears the net by {:.3}",
            a.clearance()
        );
    }

    #[test]
    fn a_push_passes_low_over_the_net() {
        let p0 = Vec3::new(-0.2, -1.1, 0.88);
        let a = aim_clearance(p0, Spin::rps(-40.0, 0.0), (0.3, 0.45), 0.03, 4.0).expect("an aim");
        assert!(
            (a.clearance() - 0.03).abs() < 0.003,
            "clearance {:.3}",
            a.clearance()
        );
        assert!(a.v.length() < 7.0, "speed {:.1}", a.v.length());
    }

    #[test]
    fn a_chop_floats_back_from_far() {
        let p0 = Vec3::new(0.2, -3.6, 0.75);
        let a = aim_clearance(p0, Spin::rps(-90.0, 0.0), (0.0, 1.1), 0.2, 8.0).expect("an aim");
        assert!((a.land.y - 1.1).abs() < 0.003);
        assert!(
            a.v.length() > 5.0 && a.v.length() < 13.0,
            "speed {:.1}",
            a.v.length()
        );
    }

    #[test]
    fn a_short_serve_bounces_twice_in_order() {
        let at = (-0.45, -1.52);
        let s =
            aim_serve(at, Spin::rps(-50.0, 10.0), -0.6, (0.25, 0.35), 0.04, None).expect("a serve");
        assert!((s.b1.y + 0.6).abs() < 0.003, "first bounce {:?}", s.b1);
        assert!((s.b2.x - 0.25).abs() < 0.003 && (s.b2.y - 0.35).abs() < 0.003);
        assert!(
            (s.clearance() - 0.04).abs() < 0.003,
            "clearance {:.3}",
            s.clearance()
        );
        assert!(s.p0.z > TABLE_Z + 0.05 && s.p0.z < TABLE_Z + 0.51);
        let again = aim_serve(
            at,
            Spin::rps(-50.0, 10.0),
            -0.55,
            (0.3, 0.4),
            0.04,
            Some(s.x),
        )
        .expect("from the guess");
        assert!((again.b2.y - 0.4).abs() < 0.003);
    }
}
