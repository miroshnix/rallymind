//! Plays a few points between two types and prints every stroke.
use ttsim::archetypes::by_id;
use ttsim::physics::{TWO_PI, spin_parts};
use ttsim::rally::{Tuning, play_point, sides};
use ttsim::rng::Rng;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = by_id(args.get(1).map(|s| s.as_str()).unwrap_or("allround")).unwrap();
    let b = by_id(args.get(2).map(|s| s.as_str()).unwrap_or("allround")).unwrap();
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
    let tun = Tuning::default();
    let mut rng = Rng::new(1);
    let mut sides = sides(&a, &b, &tun);
    for k in 0..n {
        let p = play_point(&mut sides, k % 2, &tun, &mut rng, ttsim::luck::Layout::Seq);
        println!(
            "point {k}: server {} winner {} ({} strokes, lets {})",
            p.server,
            p.winner,
            p.shots.len(),
            p.lets
        );
        for s in &p.shots {
            let (vo, top, side) = s
                .ball_out
                .map(|b| {
                    let (t, sd) = spin_parts(b.v, b.w);
                    (b.v.length(), t, sd)
                })
                .unwrap_or((0.0, 0.0, 0.0));
            let vin = s
                .ball_in
                .map(|b| (b.v.length(), b.w.length() / TWO_PI))
                .unwrap_or((0.0, 0.0));
            println!(
                "  #{:2} {} {:9} {:7} {:?} sit {:?} D {:.2} e {:.2} sigma {:.2} t {:.2} in {:.1} m/s {:.0} rps -> out {:.1} m/s top {:.0} side {:.0} face {:.1} m/s clear {:?} -> {:?} {}",
                s.n,
                s.by,
                s.kind.ru(),
                s.wing.ru(),
                s.serve.map(|k| k.ru()),
                s.situation,
                s.difficulty,
                s.effort,
                s.sigma,
                s.time,
                vin.0,
                vin.1,
                vo,
                top,
                side,
                s.face_speed,
                s.clearance.map(|c| (c * 100.0).round() / 100.0),
                s.land
                    .map(|l| ((l.x * 100.0).round() / 100.0, (l.y * 100.0).round() / 100.0)),
                s.outcome.ru()
            );
        }
    }
}
