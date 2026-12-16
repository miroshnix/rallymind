//! Calibration: plays a series and prints what can be compared with elite match analyses.
//! cargo run --release --example calib -- allround allround 200
use std::sync::Mutex;
use std::time::Instant;
use ttsim::archetypes::by_id;
use ttsim::physics::spin_parts;
use ttsim::series::{Config, run};
use ttsim::stats::*;
use ttsim::strokes::*;

fn pct(k: u64, n: u64) -> f64 {
    100.0 * k as f64 / n.max(1) as f64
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
    // any further argument: tuning settings, name=value,...
    for extra in args.iter().skip(4) {
        cfg.tuning.apply(extra).expect("tuning");
    }
    // per stroke kind: count, ball speed, topspin, face speed
    let acc = Mutex::new([[0f64; 4]; N_KINDS]);
    // the difficulty of every stroke that ended a point by failing (not serves)
    let failed = Mutex::new(Vec::<f64>::new());
    let ends = Mutex::new(std::collections::BTreeMap::<&'static str, u64>::new());
    let t0 = Instant::now();
    let tot = run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut loc = [[0f64; 4]; N_KINDS];
            let mut fl = Vec::new();
            let mut en = std::collections::BTreeMap::<&'static str, u64>::new();
            for (_, p) in pts {
                if let Some(last) = p.shots.last()
                    && last.n > 1
                {
                    *en.entry(last.outcome.id()).or_default() += 1;
                }
                if let Some(last) = p.shots.last()
                    && last.n > 1
                    && last.outcome.is_error()
                {
                    fl.push(last.difficulty);
                }
                for s in &p.shots {
                    if let Some(bo) = s.ball_out {
                        let (top, _) = spin_parts(bo.v, bo.w);
                        let k = s.kind.index();
                        loc[k][0] += 1.0;
                        loc[k][1] += bo.v.length();
                        loc[k][2] += top;
                        loc[k][3] += s.face_speed;
                    }
                }
            }
            failed.lock().unwrap().extend(fl);
            let mut e = ends.lock().unwrap();
            for (k, v) in en {
                *e.entry(k).or_default() += v;
            }
            let mut g = acc.lock().unwrap();
            for k in 0..N_KINDS {
                for j in 0..4 {
                    g[k][j] += loc[k][j];
                }
            }
        }),
    );
    let secs = t0.elapsed().as_secs_f64();
    let mut failed = failed.into_inner().unwrap();
    failed.sort_by(f64::total_cmp);
    let p = tot.points;
    println!(
        "{} vs {}: {} matches in {:.1} s ({:.1} ms a match on {} threads)",
        a.id,
        b.id,
        n,
        secs,
        1000.0 * secs * cfg.threads as f64 / n as f64,
        cfg.threads
    );
    println!(
        "  A wins {:.1}%   points/match {:.1}",
        pct(tot.players[0].matches_won, tot.matches),
        p as f64 / n as f64
    );
    println!(
        "  mean strokes a point {:.2}   (elite men 4.4-5.0, women 4.8-5.5)",
        tot.mean_rally()
    );
    let target = [f64::NAN, 11.4, 20.3, 21.9, 15.1, 11.4, 6.4, 13.5];
    print!("  ending stroke:");
    for i in 0..ENDING_BINS {
        print!(
            "  {}:{:.1}",
            if i == 0 {
                "fault".to_string()
            } else if i == ENDING_BINS - 1 {
                format!("{i}+")
            } else {
                i.to_string()
            },
            pct(tot.ending[i], p)
        );
    }
    println!();
    print!("  elite men:    ");
    for (i, t) in target.iter().enumerate().skip(1) {
        print!(
            "  {}:{:.1}",
            if i == ENDING_BINS - 1 {
                format!("{i}+")
            } else {
                i.to_string()
            },
            t
        );
    }
    println!("   (serve faults 1-1.5)");
    // the chance that stroke k fails (or the stroke before it wins), given the point got there
    let target_h = [1.5, 11.4, 22.9, 32.1, 32.5, 36.4, 32.2];
    print!("  hazard by stroke:");
    for k in 1..ENDING_BINS {
        let reached: u64 = tot.ending[k - 1..].iter().sum();
        print!(
            "  {}:{:.1}/{:.1}",
            k,
            pct(tot.ending[k - 1], reached),
            target_h[k - 1]
        );
    }
    println!("   (ours/elite)");
    let mut sv = StrokeStats::default();
    for i in 0..2 {
        for k in SERVES {
            sv.add(&tot.players[i].serves[k.index()]);
        }
    }
    println!(
        "  serve errors: net/short {} long {} wide {} of {}; lets {}",
        sv.net,
        sv.long,
        sv.wide,
        sv.played,
        tot.players[0].lets + tot.players[1].lets
    );
    let (sw, _) = tot.server_won();
    println!("  server wins {:.1}%   (52-55)", pct(sw, p));
    let how: Vec<u64> = (0..N_WON)
        .map(|i| tot.players[0].won_how[i] + tot.players[1].won_how[i])
        .collect();
    println!(
        "  points by: serve fault {:.1}%  receive error {:.1}% (11.7)  unforced {:.1}%  forced {:.1}%  winners {:.1}%  (winning strokes ~22%)",
        pct(how[0], p),
        pct(tot.receive_errors, p),
        pct(how[1], p),
        pct(how[2], p),
        pct(how[3], p)
    );
    // the difficulty a failed stroke needs to count as forced or as the opponent's winner, so
    // that winning strokes are 22% of all points and forced errors 36%
    let q = |share_of_points: f64| {
        let k = (share_of_points * p as f64).round() as usize;
        failed
            .get(failed.len().saturating_sub(k.max(1)))
            .copied()
            .unwrap_or(f64::NAN)
    };
    let ends = ends.into_inner().unwrap();
    print!("  how rallies end (% of points):");
    for (k, v) in &ends {
        print!(" {k} {:.1}", pct(*v, p));
    }
    println!();
    // edge balls count as winning strokes whatever their difficulty
    let edge = ends.get("edge").copied().unwrap_or(0) as f64 / p.max(1) as f64;
    println!(
        "  thresholds for winners 22% / forced 36%: winner_d {:.2}  forced {:.2}",
        q(0.22 - edge),
        q(0.58 - edge)
    );
    let rally: u64 = (0..2).map(|i| tot.players[i].rally_strokes()).sum();
    let kind = |k: Kind| -> StrokeStats {
        let mut s = tot.players[0].kind(k);
        s.add(&tot.players[1].kind(k));
        s
    };
    print!("  stroke use (after the serve):");
    for k in KINDS.iter().skip(1) {
        print!(" {} {:.1}%", k.id(), pct(kind(*k).played, rally));
    }
    println!(
        "\n  elite men: loop 55-60, push ~18 (short 12-14, long 4-7), block 8-12, flick ~8, smash 0.3"
    );
    let fh: u64 = (0..2)
        .map(|i| {
            KINDS
                .iter()
                .skip(1)
                .map(|k| tot.players[i].strokes[k.index()][0].played)
                .sum::<u64>()
        })
        .sum();
    println!(
        "  forehand {:.1}% of strokes (elite men ~50)",
        pct(fh, rally)
    );
    let serves: u64 = (0..2)
        .map(|i| tot.players[i].serves.iter().map(|s| s.played).sum::<u64>())
        .sum();
    let short: u64 = (0..2)
        .map(|i| {
            SERVES
                .iter()
                .filter(|s| !s.spec().long)
                .map(|s| tot.players[i].serves[s.index()].played)
                .sum::<u64>()
        })
        .sum();
    println!(
        "  short serves {:.1}% (86)   gap between contacts {:.3} s (0.64)",
        pct(short, serves),
        tot.mean_gap()
    );
    println!(
        "  mean difficulty: A {:.2}  B {:.2}",
        tot.players[0].mean_difficulty(),
        tot.players[1].mean_difficulty()
    );
    let g = acc.lock().unwrap();
    println!(
        "  {:7} {:>7} {:>6} {:>8} {:>7} {:>7}",
        "stroke", "count", "err%", "speed", "top rps", "face"
    );
    for k in KINDS {
        let c = g[k.index()][0];
        if c < 1.0 {
            continue;
        }
        let s = kind(k);
        println!(
            "  {:7} {:>7} {:>6.1} {:>8.1} {:>7.0} {:>7.1}",
            k.id(),
            c as u64,
            pct(s.errors, s.played),
            g[k.index()][1] / c,
            g[k.index()][2] / c,
            g[k.index()][3] / c
        );
    }
}
