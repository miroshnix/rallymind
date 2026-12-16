//! Perception check: how often players read the opponent's swing right, how often a disguised
//! stroke fools them, how far off they read the spin, and what each does to their errors.
//! cargo run --release --example reads -- allround allround 200 [name=value,...]
#![allow(clippy::needless_range_loop)]
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::rally::Outcome;
use ttsim::series::{Config, run};
use ttsim::strokes::{KINDS, Kind, N_KINDS};

fn pct(k: f64, n: f64) -> f64 {
    100.0 * k / n.max(1.0)
}

/// Misread bins (rev/s): played and errors.
const MB: usize = 5;
const M_EDGES: [f64; MB - 1] = [2.0, 5.0, 8.0, 15.0];
/// Lean bins: toward, none, away (not fooled), fooled.
const LB: usize = 4;
/// Per incoming stroke kind: [strokes, q sum, toward, away, fooled, |misread| sum, errors].
const KF: usize = 7;

fn m_bin(x: f64) -> usize {
    M_EDGES.iter().position(|&e| x.abs() < e).unwrap_or(MB - 1)
}

type Acc = (
    [[[f64; 2]; MB]; 2],
    [[[f64; 2]; LB]; 2],
    [[[f64; KF]; N_KINDS]; 2],
);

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
    let acc: Mutex<Acc> = Mutex::new(Default::default());
    let tot = run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut local: Acc = Default::default();
            for (_, p) in pts {
                for (i, s) in p.shots.iter().enumerate().skip(1) {
                    if s.outcome == Outcome::Missed {
                        continue;
                    }
                    let err = s.outcome.is_error() as u8 as f64;
                    let mb = &mut local.0[s.by][m_bin(s.misread)];
                    mb[0] += 1.0;
                    mb[1] += err;
                    let lb = if s.fooled {
                        3
                    } else {
                        match s.lean {
                            1 => 0,
                            0 => 1,
                            _ => 2,
                        }
                    };
                    local.1[s.by][lb][0] += 1.0;
                    local.1[s.by][lb][1] += err;
                    let k = &mut local.2[s.by][p.shots[i - 1].kind.index()];
                    k[0] += 1.0;
                    k[1] += s.read;
                    k[2] += (s.lean > 0) as u8 as f64;
                    k[3] += (s.lean < 0) as u8 as f64;
                    k[4] += s.fooled as u8 as f64;
                    k[5] += s.misread.abs();
                    k[6] += err;
                }
            }
            let mut g = acc.lock().unwrap();
            for i in 0..2 {
                for j in 0..MB {
                    for c in 0..2 {
                        g.0[i][j][c] += local.0[i][j][c];
                    }
                }
                for j in 0..LB {
                    for c in 0..2 {
                        g.1[i][j][c] += local.1[i][j][c];
                    }
                }
                for j in 0..N_KINDS {
                    for c in 0..KF {
                        g.2[i][j][c] += local.2[i][j][c];
                    }
                }
            }
        }),
    );
    let g = acc.into_inner().unwrap();
    println!(
        "{} vs {}: {} matches, mean {:.2} strokes a point, receive errors {:.1}% of points",
        a.id,
        b.id,
        n,
        tot.mean_rally(),
        pct(tot.receive_errors as f64, tot.points as f64)
    );
    let ids = [&a.id, &b.id];
    for i in 0..2 {
        let r = &tot.players[i].reading;
        let st = r.strokes as f64;
        println!(
            "  {:<10} toward {:.1}% · away {:.1}% · fooled {:.1}% · head {:+.3} s · knows at {:.3} s · misread {:.1} rps (>8: {:.1}%) · floats {} · errors {:.1}%",
            ids[i],
            pct(r.toward as f64, st),
            pct(r.away as f64, st),
            pct(r.fooled as f64, st),
            r.mean_head(),
            r.mean_know(),
            r.mean_misread(),
            pct(r.misread as f64, st),
            r.floats,
            pct(r.errors as f64, st),
        );
        let labels = ["toward", "none", "away", "fooled"];
        let cells: Vec<String> = (0..LB)
            .map(|j| {
                let c = g.1[i][j];
                format!(
                    "{} {:.1}% of strokes, errors {:.1}%",
                    labels[j],
                    pct(c[0], st),
                    pct(c[1], c[0])
                )
            })
            .collect();
        println!("    by lean: {}", cells.join(" · "));
        let mut lo = 0.0;
        let cells: Vec<String> = (0..MB)
            .map(|j| {
                let c = g.0[i][j];
                let label = if j < MB - 1 {
                    let l = format!("{lo:.0}-{:.0}", M_EDGES[j]);
                    lo = M_EDGES[j];
                    l
                } else {
                    format!(">={lo:.0}")
                };
                format!("{label} {:.1}% err {:.1}%", pct(c[0], st), pct(c[1], c[0]))
            })
            .collect();
        println!("    by misread (rps): {}", cells.join(" · "));
        let cells: Vec<String> = KINDS
            .iter()
            .filter(|k| g.2[i][k.index()][0] >= 50.0)
            .map(|k: &Kind| {
                let c = g.2[i][k.index()];
                format!(
                    "{}: q {:.2}, toward {:.0}%, away {:.0}%, fooled {:.1}%, misread {:.1}, err {:.0}%",
                    k.id(),
                    c[1] / c[0],
                    pct(c[2], c[0]),
                    pct(c[3], c[0]),
                    pct(c[4], c[0]),
                    c[5] / c[0],
                    pct(c[6], c[0])
                )
            })
            .collect();
        println!("    against the opponent's:");
        for c in cells {
            println!("      {c}");
        }
    }
}
