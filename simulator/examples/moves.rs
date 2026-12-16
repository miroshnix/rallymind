//! Footwork check: how far players move, how often they are late or stretched, and what that
//! does to their errors.
//! cargo run --release --example moves -- allround allround 200 [name=value,...]
#![allow(clippy::needless_range_loop)]
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::rally::Outcome;
use ttsim::series::{Config, run};

fn pct(k: f64, n: f64) -> f64 {
    100.0 * k / n.max(1.0)
}

/// Per player: [points, travel, strokes, moved, late, stretched, forced, missed, pivots,
/// forehands, |body x| sum, errors]
const F: usize = 12;
/// Error counts by lateness and by stretch: [bin][played, errors].
const BINS: usize = 5;

fn bin_late(x: f64) -> usize {
    match x {
        x if x <= 0.0 => 0,
        x if x < 0.05 => 1,
        x if x < 0.10 => 2,
        x if x < 0.20 => 3,
        _ => 4,
    }
}

fn bin_stretch(x: f64) -> usize {
    match x {
        x if x <= 0.0 => 0,
        x if x < 0.1 => 1,
        x if x < 0.2 => 2,
        x if x < 0.35 => 3,
        _ => 4,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = by_id(args.get(1).map(|s| s.as_str()).unwrap_or("allround")).expect("player a");
    let b = by_id(args.get(2).map(|s| s.as_str()).unwrap_or("allround")).expect("player b");
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let mut cfg = Config {
        matches: n,
        ..Default::default()
    };
    for extra in args.iter().skip(4) {
        cfg.tuning.apply(extra).expect("tuning");
    }
    let acc = Mutex::new(([[0f64; F]; 2], [[0f64; 2]; BINS], [[0f64; 2]; BINS]));
    let tot = run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut pl = [[0f64; F]; 2];
            let mut by_late = [[0f64; 2]; BINS];
            let mut by_str = [[0f64; 2]; BINS];
            for (_, p) in pts {
                for i in 0..2 {
                    pl[i][0] += 1.0;
                    pl[i][1] += p.travel[i];
                }
                for s in p.shots.iter().filter(|s| s.n > 1) {
                    let q = &mut pl[s.by];
                    if s.outcome == Outcome::Missed {
                        q[7] += 1.0;
                        continue;
                    }
                    q[2] += 1.0;
                    q[3] += s.moved;
                    q[4] += (s.late > 0.05) as u8 as f64;
                    q[5] += (s.stretch > 0.05) as u8 as f64;
                    q[6] += s.forced as u8 as f64;
                    q[8] += s.pivot as u8 as f64;
                    q[9] += (s.wing == ttsim::strokes::Wing::Fh) as u8 as f64;
                    q[10] += s.body.map_or(0.0, |b| b.x.abs());
                    let err = s.outcome.is_error() as u8 as f64;
                    q[11] += err;
                    let l = bin_late(s.late);
                    by_late[l][0] += 1.0;
                    by_late[l][1] += err;
                    let k = bin_stretch(s.stretch);
                    by_str[k][0] += 1.0;
                    by_str[k][1] += err;
                }
            }
            let mut g = acc.lock().unwrap();
            for i in 0..2 {
                for j in 0..F {
                    g.0[i][j] += pl[i][j];
                }
            }
            for k in 0..BINS {
                for j in 0..2 {
                    g.1[k][j] += by_late[k][j];
                    g.2[k][j] += by_str[k][j];
                }
            }
        }),
    );
    let (pl, by_late, by_str) = acc.into_inner().unwrap();
    println!(
        "{} vs {}: {} matches, mean {:.2} strokes a point, gap {:.3} s",
        a.id,
        b.id,
        n,
        tot.mean_rally(),
        tot.mean_gap()
    );
    for (i, p) in [&a, &b].iter().enumerate() {
        let q = &pl[i];
        println!(
            "  {:<10} travel {:.2} m/point · {:.2} m/stroke to the ball · late {:.1}% · stretched {:.1}% · forced {:.1}% · missed {:.2}/100 pts · pivots {:.1}% · fh {:.1}% · |body x| {:.2} · errors {:.1}%",
            p.id,
            q[1] / q[0],
            q[3] / q[2],
            pct(q[4], q[2]),
            pct(q[5], q[2]),
            pct(q[6], q[2]),
            pct(q[7], q[0]),
            pct(q[8], q[2]),
            pct(q[9], q[2]),
            q[10] / q[2],
            pct(q[11], q[2])
        );
    }
    let names_l = ["on time", "<0.05 s", "0.05-0.1", "0.1-0.2", ">=0.2 s"];
    let names_s = ["none", "<0.1 m", "0.1-0.2", "0.2-0.35", ">=0.35"];
    println!("  errors by lateness:");
    for k in 0..BINS {
        println!(
            "    {:<9} {:>6.1}% of strokes, errors {:>5.1}%",
            names_l[k],
            pct(by_late[k][0], by_late.iter().map(|x| x[0]).sum()),
            pct(by_late[k][1], by_late[k][0])
        );
    }
    println!("  errors by stretch:");
    for k in 0..BINS {
        println!(
            "    {:<9} {:>6.1}% of strokes, errors {:>5.1}%",
            names_s[k],
            pct(by_str[k][0], by_str.iter().map(|x| x[0]).sum()),
            pct(by_str[k][1], by_str[k][0])
        );
    }
}
