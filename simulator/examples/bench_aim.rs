//! How long the aiming solvers take.
use std::time::Instant;
use ttsim::aim::*;
use ttsim::vec3::Vec3;
fn main() {
    let n = 5000;
    let t = Instant::now();
    let mut ok = 0;
    for i in 0..n {
        let x = -0.5 + (i % 10) as f64 * 0.1;
        if aim_speed(
            Vec3::new(0.4, -2.2, 0.95),
            Spin::rps(90.0, 0.0),
            (x, 1.05),
            15.0,
        )
        .is_some()
        {
            ok += 1;
        }
    }
    println!(
        "aim_speed (loop): {:.1} us each, {ok}/{n}",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    ok = 0;
    for i in 0..n {
        let x = -0.5 + (i % 10) as f64 * 0.1;
        if aim_clearance(
            Vec3::new(-0.2, -1.1, 0.88),
            Spin::rps(-40.0, 0.0),
            (x, 0.45),
            0.03,
            4.0,
        )
        .is_some()
        {
            ok += 1;
        }
    }
    println!(
        "aim_clearance (push): {:.1} us each, {ok}/{n}",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    ok = 0;
    let at = (-0.45, -1.52);
    let g = aim_serve(at, Spin::rps(-50.0, 10.0), -0.6, (0.25, 0.35), 0.04, None)
        .unwrap()
        .x;
    for i in 0..n {
        let x = -0.3 + (i % 10) as f64 * 0.06;
        let y1 = -0.45 - (i % 7) as f64 * 0.04;
        if aim_serve(at, Spin::rps(-50.0, 10.0), y1, (x, 0.35), 0.04, Some(g)).is_some() {
            ok += 1;
        }
    }
    println!(
        "aim_serve (warm): {:.1} us each, {ok}/{n}",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = Instant::now();
    for _ in 0..500 {
        aim_serve(at, Spin::rps(-50.0, 10.0), -0.6, (0.25, 0.35), 0.04, None);
    }
    println!(
        "aim_serve (cold): {:.1} us each",
        t.elapsed().as_secs_f64() * 1e6 / 500.0
    );
}
