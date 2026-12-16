//! One matchup with players changed on the fly, to see what a trait is worth.
//! cargo run --release --example vs -- allround allround 300 a.distance=0.5 b.reaction=0.2 k_time=1.2
//! Player fields: those of Player::set (distance, reaction, move_speed, coping.spin,
//! precision.loop, precision.loop.bh, timing.chop...). Anything else is a tuning setting.
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::rally::Outcome;
use ttsim::series::{Config, run};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut a = by_id(&args[1]).expect("player a");
    let mut b = by_id(&args[2]).expect("player b");
    let n: usize = args[3].parse().expect("matches");
    let mut cfg = Config {
        matches: n,
        ..Default::default()
    };
    let mut label = Vec::new();
    for item in args.iter().skip(4).flat_map(|s| s.split(',')) {
        let (k, v) = item.split_once('=').expect("name=value");
        if let Some(f) = k.strip_prefix("a.") {
            a.set(f, v.parse().expect("number")).expect("player field");
        } else if let Some(f) = k.strip_prefix("b.") {
            b.set(f, v.parse().expect("number")).expect("player field");
        } else {
            cfg.tuning.apply(item).expect("tuning");
        }
        label.push(item.to_string());
    }
    // per player: points, travel, strokes, late, stretched, errors, missed
    let acc = Mutex::new([[0f64; 7]; 2]);
    let tot = run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut q = [[0f64; 7]; 2];
            for (_, p) in pts {
                for (i, side) in q.iter_mut().enumerate() {
                    side[0] += 1.0;
                    side[1] += p.travel[i];
                }
                for s in p.shots.iter().filter(|s| s.n > 1) {
                    let r = &mut q[s.by];
                    if s.outcome == Outcome::Missed {
                        r[6] += 1.0;
                        continue;
                    }
                    r[2] += 1.0;
                    r[3] += (s.late > 0.05) as u8 as f64;
                    r[4] += (s.stretch > 0.05) as u8 as f64;
                    r[5] += s.outcome.is_error() as u8 as f64;
                }
            }
            let mut g = acc.lock().unwrap();
            for i in 0..2 {
                for j in 0..7 {
                    g[i][j] += q[i][j];
                }
            }
        }),
    );
    let q = acc.into_inner().unwrap();
    let pct = |k: f64, n: f64| 100.0 * k / n.max(1.0);
    let side = |i: usize| {
        format!(
            "{:.1} m, late {:.0}%, str {:.0}%, err {:.1}%, miss {:.1}",
            q[i][1] / q[i][0],
            pct(q[i][3], q[i][2]),
            pct(q[i][4], q[i][2]),
            pct(q[i][5], q[i][2]),
            pct(q[i][6], q[i][0])
        )
    };
    println!(
        "{:<34} {} {:>5.1}% matches {:>5.1}% points, {:.2} strokes | A {} | B {}",
        label.join(","),
        a.id,
        pct(tot.players[0].matches_won as f64, tot.matches as f64),
        pct(tot.players[0].points_won as f64, tot.points as f64),
        tot.mean_rally(),
        side(0),
        side(1)
    );
}
