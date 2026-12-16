//! How far a stroke's launch can be off before it goes into the net or long: the elevation
//! error (degrees) to each, and the speed error (%) to long.
//! cargo run --release --example margins
use ttsim::aim::{Spin, aim_clearance, aim_speed};
use ttsim::flight::fly;
use ttsim::physics::*;
use ttsim::vec3::Vec3;

fn lands_in(p0: Vec3, v: Vec3, w: Vec3) -> i32 {
    let f = fly(Ball::new(p0, v, w), 0.0, 3.0);
    match f.end {
        ttsim::flight::End::Table if f.ball.p.y > 0.0 && !f.cord => 0,
        _ if f.net.is_none_or(|n| n.z < NET_TOP + R_BALL) || f.ball.p.y < 0.0 => -1,
        _ => 1,
    }
}

fn tilt(v: Vec3, deg: f64) -> Vec3 {
    let h = v.flat().length();
    let el = v.z.atan2(h) + deg.to_radians();
    let s = v.length();
    let d = v.flat().normalized();
    d * (s * el.cos()) + Vec3::Z * (s * el.sin())
}

fn main() {
    face_tilts();
    let cases = [
        (
            "loop 1 m back, 15 m/s 100 rps",
            Vec3::new(0.0, -HALF_L - 1.0, 0.95),
            15.0,
            100.0,
            false,
        ),
        (
            "loop 0.5 m back, 15 m/s 100 rps",
            Vec3::new(0.0, -HALF_L - 0.5, 0.95),
            15.0,
            100.0,
            false,
        ),
        (
            "loop vs backspin, 12 m/s 110",
            Vec3::new(0.0, -HALF_L - 0.3, 0.90),
            12.0,
            110.0,
            false,
        ),
        (
            "counter 2 m back, 17 m/s 90",
            Vec3::new(0.0, -HALF_L - 2.0, 0.95),
            17.0,
            90.0,
            false,
        ),
        (
            "drive 0.4 m back, 12 m/s 40",
            Vec3::new(0.0, -HALF_L - 0.4, 0.98),
            12.0,
            40.0,
            false,
        ),
        (
            "counter low 1.5 m back z 0.70, 15/90",
            Vec3::new(0.0, -HALF_L - 1.5, 0.70),
            15.0,
            90.0,
            false,
        ),
        (
            "counter low 1.0 m back z 0.80, 15/90",
            Vec3::new(0.0, -HALF_L - 1.0, 0.80),
            15.0,
            90.0,
            false,
        ),
        (
            "block at the table, 9 m/s 10",
            Vec3::new(0.0, -HALF_L - 0.1, 1.00),
            9.0,
            10.0,
            false,
        ),
        (
            "push over the table, 5 m/s -40",
            Vec3::new(0.0, -HALF_L + 0.3, 0.86),
            5.0,
            -40.0,
            true,
        ),
    ];
    for depth in [0.15, 0.26, 0.40] {
        println!("target {depth:.2} m from the end line:");
        for (name, p0, speed, top, clear) in cases {
            let target = (0.0, HALF_L - depth);
            let aim = if clear {
                aim_clearance(p0, Spin::rps(top, 0.0), target, 0.06, speed)
            } else {
                aim_speed(p0, Spin::rps(top, 0.0), target, speed)
            };
            let Some(a) = aim else {
                println!("  {name}: no aim");
                continue;
            };
            let mut up = None;
            let mut down = None;
            for i in 1..=400 {
                let d = i as f64 * 0.025;
                if up.is_none() && lands_in(p0, tilt(a.v, d), a.w) != 0 {
                    up = Some(d);
                }
                if down.is_none() && lands_in(p0, tilt(a.v, -d), a.w) != 0 {
                    down = Some(d);
                }
            }
            let mut fast = None;
            for i in 1..=400 {
                let k = 1.0 + i as f64 * 0.0025;
                if lands_in(p0, a.v * k, a.w) != 0 {
                    fast = Some(100.0 * (k - 1.0));
                    break;
                }
            }
            let f = |x: Option<f64>| x.map(|v| format!("{v:.2}")).unwrap_or("-".into());
            println!(
                "  {name:34} clears {:.0} cm  up {:>5}° to long, down {:>5}° to net, {:>5}% faster to long",
                100.0 * a.clearance(),
                f(up),
                f(down),
                f(fast)
            );
        }
    }
}

/// The same for the racket face: a loop against a fast topspin ball, its face tilted
/// open (+) or closed (-) about the horizontal, and its speed changed.
pub fn face_tilts() {
    use ttsim::racket::grip_face;
    let p0 = Vec3::new(0.0, -HALF_L - 1.5, 0.80);
    let v_in = Vec3::new(0.0, -11.0, -1.5);
    let w_in = topspin(v_in, 60.0);
    for depth in [0.26, 0.40] {
        let a = aim_speed(p0, Spin::rps(90.0, 0.0), (0.0, HALF_L - depth), 15.0).expect("aim");
        let (face, _) = grip_face(v_in, w_in, a.v, a.w, &Rubber::INVERTED, 1.40);
        let across = Vec3::Z.cross(a.v.flat().normalized()).normalized();
        println!(
            "loop vs 11 m/s 60 rps topspin, 15 m/s 90 rps to {depth:.2} m short (face {:.1} m/s):",
            face.v.length()
        );
        for deg in [-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0] {
            let n = face.n.rotated(across, f64::to_radians(deg));
            let (v2, w2) = racket_impact(v_in, w_in, face.v, n, &Rubber::INVERTED);
            let el = |v: Vec3| v.z.atan2(v.flat().length()).to_degrees();
            let (top2, _) = spin_parts(v2, w2);
            let r = ["net", "in", "long"][(lands_in(p0, v2, w2) + 1) as usize];
            println!(
                "  face {deg:+.1}°: leaves {:+.2}° higher, {:+.1}% speed, {:.0} rps topspin -> {r}",
                el(v2) - el(a.v),
                100.0 * (v2.length() / a.v.length() - 1.0),
                top2
            );
        }
    }
}
