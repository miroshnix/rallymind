//! Where strokes land against where they were aimed, by stroke and situation: the mean and
//! spread of the depth error (+ longer than aimed), from a series. With sigma_scale=0 and
//! k_read=0 it checks that the aiming itself has no bias.
//! cargo run --release --example aimcheck -- allround allround 20 sigma_scale=0,k_read=0
#![allow(clippy::type_complexity)]
use std::collections::BTreeMap;
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::series::{Config, run};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = by_id(args.get(1).map(|s| s.as_str()).unwrap_or("allround")).unwrap();
    let b = by_id(args.get(2).map(|s| s.as_str()).unwrap_or("allround")).unwrap();
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut cfg = Config {
        matches: n,
        ..Default::default()
    };
    for extra in args.iter().skip(4) {
        cfg.tuning.apply(extra).expect("tuning");
    }
    // (kind, situation) -> [count, sum dy, sum dy^2]
    let acc: Mutex<BTreeMap<(String, String), [f64; 3]>> = Mutex::new(BTreeMap::new());
    run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut loc: BTreeMap<(String, String), [f64; 3]> = BTreeMap::new();
            for (_, p) in pts {
                for s in p.shots.iter().skip(1) {
                    let (Some(t), Some(l)) = (s.target, s.land) else {
                        continue;
                    };
                    if s.outcome != ttsim::rally::Outcome::In {
                        continue;
                    }
                    let sign = if s.by == 0 { 1.0 } else { -1.0 };
                    let dy = sign * (l.y - t.y);
                    let e = loc
                        .entry((
                            s.kind.id().into(),
                            s.situation.map(|x| x.id()).unwrap_or("-").into(),
                        ))
                        .or_default();
                    e[0] += 1.0;
                    e[1] += dy;
                    e[2] += dy * dy;
                }
            }
            let mut g = acc.lock().unwrap();
            for (k, v) in loc {
                let e = g.entry(k).or_default();
                for i in 0..3 {
                    e[i] += v[i];
                }
            }
        }),
    );
    // loops against fast topspin: how the ball left against how it was meant, by outcome
    let el = |v: ttsim::vec3::Vec3| v.z.atan2(v.flat().length()).to_degrees();
    let rows: Mutex<Vec<(String, f64, f64, f64, f64)>> = Mutex::new(Vec::new());
    run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut loc = Vec::new();
            for (_, p) in pts {
                for s in p.shots.iter().skip(1) {
                    if s.kind.id() != "loop" || s.situation.map(|x| x.id()) != Some("top_fast") {
                        continue;
                    }
                    let (Some(am), Some(out)) = (s.aimed, s.ball_out) else {
                        continue;
                    };
                    let (top_a, _) = ttsim::physics::spin_parts(am.v, am.w);
                    let (top_o, _) = ttsim::physics::spin_parts(out.v, out.w);
                    loc.push((
                        s.outcome.id().to_string(),
                        el(out.v) - el(am.v),
                        out.v.length() / am.v.length() - 1.0,
                        top_o - top_a,
                        s.sigma,
                    ));
                }
            }
            rows.lock().unwrap().extend(loc);
        }),
    );
    let rows = rows.into_inner().unwrap();
    for o in ["in", "net", "long", "wide"] {
        let r: Vec<_> = rows.iter().filter(|x| x.0 == o).collect();
        if r.is_empty() {
            continue;
        }
        let m = |f: &dyn Fn(&(String, f64, f64, f64, f64)) -> f64| {
            r.iter().map(|x| f(x)).sum::<f64>() / r.len() as f64
        };
        println!(
            "loop vs top_fast {o:5} {:>6}: elevation {:+.2}°, speed {:+.1}%, topspin {:+.1} rps, sigma {:.2}°",
            r.len(),
            m(&|x| x.1),
            100.0 * m(&|x| x.2),
            m(&|x| x.3),
            m(&|x| x.4)
        );
    }
    let sd = |f: &dyn Fn(&(String, f64, f64, f64, f64)) -> f64| {
        let n = rows.len() as f64;
        let mean = rows.iter().map(f).sum::<f64>() / n;
        (rows.iter().map(|x| (f(x) - mean).powi(2)).sum::<f64>() / n).sqrt()
    };
    println!(
        "all loops vs top_fast: spread of elevation {:.2}°, speed {:.1}%",
        sd(&|x| x.1),
        100.0 * sd(&|x| x.2)
    );
    for ((kind, sit), v) in acc.into_inner().unwrap() {
        if v[0] < 100.0 {
            continue;
        }
        let m = v[1] / v[0];
        let sd = (v[2] / v[0] - m * m).max(0.0).sqrt();
        println!(
            "{kind:6} vs {sit:10} {:>8}  depth off by {:+.3} m (spread {:.3})",
            v[0] as u64, m, sd
        );
    }
}
