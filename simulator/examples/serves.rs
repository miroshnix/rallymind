//! Experiment: what the serves look like, and whether the short ones really bounce twice.
use std::time::Instant;
use ttsim::aim::{Spin, aim_serve};
use ttsim::flight::{fly, window};
use ttsim::physics::*;
fn main() {
    let t0 = Instant::now();
    let mut n = 0;
    for &(name, top, side, y2) in &[
        ("back", -55.0, 12.0, 0.35),
        ("side", 5.0, 40.0, 0.38),
        ("float", -8.0, 5.0, 0.35),
        ("half", -45.0, 15.0, 0.72),
        ("long", 35.0, 10.0, 1.2),
    ] {
        for &y1 in &[-0.40, -0.55, -0.70, -0.85, -1.0, -1.2] {
            for &clear in &[0.04, 0.07] {
                let spin = Spin::rps(top, side);
                n += 1;
                let Some(s) = aim_serve((-0.4, -HALF_L - 0.15), spin, y1, (0.0, y2), clear, None)
                else {
                    println!("{name:5} y1 {y1:.2} c {clear}: no serve");
                    continue;
                };
                let f1 = fly(Ball::new(s.p0, s.v, s.w), 0.0, 3.0);
                let (v1, w1) = table_bounce(f1.ball.v, f1.ball.w);
                let f2 = fly(Ball::new(f1.ball.p, v1, w1), f1.t, 3.0);
                let (v2, w2) = table_bounce(f2.ball.v, f2.ball.w);
                let win = window(Ball::new(f2.ball.p, v2, w2), f2.t);
                let last = win.samples.last().unwrap().1;
                let peak = win.samples.iter().map(|(_, b)| b.p.z).fold(0.0, f64::max);
                println!(
                    "{name:5} y1 {y1:5.2} c {clear:.2}: h {:.2} v {:.1} el {:5.1}°  at b2 vh {:.2} vz {:5.2}  short {:5} (2nd bounce y {:.2}, peak {:.2})  {:?} {:?}",
                    s.p0.z - TABLE_Z,
                    s.v.length(),
                    s.x[1].to_degrees(),
                    f2.ball.v.flat().length(),
                    f2.ball.v.z,
                    win.second_bounce,
                    last.p.y,
                    peak,
                    f1.end,
                    f2.end
                );
            }
        }
    }
    println!(
        "{n} cold solves in {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
