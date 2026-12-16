//! The physics port against the Blender animation's own ball code (08_ball.py): free
//! flights, flights with bounces, table bounces and racket impacts. The reference runs
//! mathutils in single precision with RK2 at 2400 Hz (38400 Hz for the bounces); we run
//! doubles with RK4 at 100 Hz.
mod golden_data;

use golden_data::*;
use ttsim::flight::{DT, End, fly, step};
use ttsim::physics::{Ball, Rubber, racket_impact, table_bounce};
use ttsim::vec3::Vec3;

fn v(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

/// Relative error, against the larger of the two magnitudes (floored at `floor`).
fn rel(a: Vec3, b: Vec3, floor: f64) -> f64 {
    (a - b).length() / a.length().max(b.length()).max(floor)
}

#[test]
fn free_flights_match_the_animation() {
    let mut worst: f64 = 0.0;
    for (p, vel, w, expected) in FREE {
        let mut b = Ball::new(v(*p), v(*vel), v(*w));
        let per = (0.1 / DT).round() as usize;
        for want in expected {
            for _ in 0..per {
                b = step(&b, DT);
            }
            let err = (b.p - v(*want)).length();
            worst = worst.max(err);
            assert!(
                err < 2e-4,
                "free flight off by {:.3} mm at {:?}",
                err * 1e3,
                want
            );
        }
    }
    println!("free flights: worst {:.4} mm", worst * 1e3);
}

/// Steps the ball to t_end, bouncing it whenever it comes down on the table.
fn advance(mut b: Ball, mut t: f64, t_end: f64) -> Ball {
    use ttsim::physics::{TABLE_C, over_table};
    while t_end - t > 1e-12 {
        let h = DT.min(t_end - t);
        let nb = step(&b, h);
        if b.p.z > TABLE_C && nb.p.z <= TABLE_C {
            let (mut lo, mut hi) = (0.0, h);
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if step(&b, mid).p.z > TABLE_C {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            let c = step(&b, hi);
            if over_table(c.p) {
                let (v2, w2) = table_bounce(c.v, c.w);
                b = Ball::new(c.p, v2, w2);
                t += hi;
                continue;
            }
        }
        b = nb;
        t += h;
    }
    b
}

#[test]
fn bounced_flights_match_the_animation() {
    for (p, vel, w, t_bounce, p_bounce, p_end, v_end, w_end) in BOUNCED {
        let start = Ball::new(v(*p), v(*vel), v(*w));
        let f = fly(start, 0.0, 2.0);
        assert_eq!(f.end, End::Table);
        // the reference finds the bounce at the end of its 1/2400 s step
        assert!(
            (f.t - t_bounce).abs() < 1e-4,
            "bounce at {} vs {}",
            f.t,
            t_bounce
        );
        let dxy = (f.ball.p.flat() - v(*p_bounce).flat()).length();
        assert!(dxy < 5e-4, "bounce point off by {:.2} mm", dxy * 1e3);
        // on to 1.3 s, bouncing on the table as the reference does (it has no net or floor)
        let (bv, bw) = table_bounce(f.ball.v, f.ball.w);
        let b = advance(Ball::new(f.ball.p, bv, bw), f.t, 1.3);
        let dp = (b.p - v(*p_end)).length();
        let dv = (b.v - v(*v_end)).length();
        let dw = (b.w - v(*w_end)).length();
        println!(
            "bounced: end position off {:.2} mm, velocity {:.4} m/s, spin {:.3} rad/s",
            dp * 1e3,
            dv,
            dw
        );
        assert!(dp < 1e-3, "end position off by {:.2} mm", dp * 1e3);
        assert!(dv < 2e-3, "end velocity off by {dv:.4} m/s");
        assert!(dw < 1.0, "end spin off by {dw:.3} rad/s"); // 0.3% of the spin: the reference sums 50 000 single-precision steps
    }
}

#[test]
fn table_bounces_match_the_animation() {
    for (vel, w, v2, w2) in TABLE {
        let (a, b) = table_bounce(v(*vel), v(*w));
        assert!(rel(a, v(*v2), 1.0) < 1e-6, "velocity {a:?} vs {v2:?}");
        assert!(rel(b, v(*w2), 1.0) < 1e-6, "spin {b:?} vs {w2:?}");
    }
}

#[test]
fn racket_impacts_match_the_animation() {
    for (vel, w, vr, n, v2, w2) in RACKET {
        let (a, b) = racket_impact(v(*vel), v(*w), v(*vr), v(*n), &Rubber::INVERTED);
        assert!(rel(a, v(*v2), 1.0) < 1e-6, "velocity {a:?} vs {v2:?}");
        assert!(rel(b, v(*w2), 1.0) < 1e-6, "spin {b:?} vs {w2:?}");
    }
}
