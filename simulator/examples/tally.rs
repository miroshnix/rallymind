//! Debug tallies over a series: by stroke number (2, 3, 4, 5+) and stroke, the error rate,
//! the mean difficulty, face error and time since the opponent's contact.
use std::collections::BTreeMap;
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::series::{Config, run};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = by_id(args.get(1).map(|s| s.as_str()).unwrap_or("allround")).unwrap();
    let b = by_id(args.get(2).map(|s| s.as_str()).unwrap_or("allround")).unwrap();
    let n: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);
    let mut cfg = Config {
        matches: n,
        ..Default::default()
    };
    // any further argument: tuning settings, name=value,...
    for extra in args.iter().skip(4) {
        cfg.tuning.apply(extra).expect("tuning");
    }
    // (stroke number bucket, situation, kind) -> [count, errors, sum D, sum sigma, sum dt, net, long, wide]
    let acc: Mutex<BTreeMap<(u16, String, String), [f64; 8]>> = Mutex::new(BTreeMap::new());
    run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut loc: BTreeMap<(u16, String, String), [f64; 8]> = BTreeMap::new();
            for (_, p) in pts {
                for s in p.shots.iter().skip(1) {
                    if s.outcome == ttsim::rally::Outcome::Missed {
                        continue;
                    }
                    let nb = s.n.min(5);
                    let sit = s.situation.map(|x| x.id()).unwrap_or("-").to_string();
                    let e = loc.entry((nb, sit, s.kind.id().to_string())).or_default();
                    e[0] += 1.0;
                    if s.outcome.is_error() {
                        e[1] += 1.0;
                    }
                    e[2] += s.difficulty;
                    e[3] += s.sigma;
                    e[4] += s.time;
                    match s.outcome {
                        ttsim::rally::Outcome::Long => e[6] += 1.0,
                        ttsim::rally::Outcome::Wide => e[7] += 1.0,
                        o if o.is_error() => e[5] += 1.0,
                        _ => {}
                    }
                }
            }
            let mut g = acc.lock().unwrap();
            for (k, v) in loc {
                let e = g.entry(k).or_default();
                for i in 0..8 {
                    e[i] += v[i];
                }
            }
        }),
    );
    let g = acc.lock().unwrap();
    let mut by_n: BTreeMap<u16, [f64; 2]> = BTreeMap::new();
    println!(
        "{:>2} {:10} {:6} {:>7} {:>6} {:>5} {:>5} {:>5}  {:>5} {:>5} {:>5}",
        "n", "situation", "stroke", "count", "err%", "D", "sigma", "dt", "net", "long", "wide"
    );
    for ((nb, sit, kind), v) in g.iter() {
        let c = v[0];
        let e = by_n.entry(*nb).or_default();
        e[0] += c;
        e[1] += v[1];
        if c < 50.0 {
            continue;
        }
        println!(
            "{:>2} {:10} {:6} {:>7} {:>6.1} {:>5.2} {:>5.2} {:>5.2}  {:>5.1} {:>5.1} {:>5.1}",
            nb,
            sit,
            kind,
            c as u64,
            100.0 * v[1] / c,
            v[2] / c,
            v[3] / c,
            v[4] / c,
            100.0 * v[5] / c,
            100.0 * v[6] / c,
            100.0 * v[7] / c
        );
    }
    for (nb, v) in by_n {
        println!(
            "stroke {nb}{}: {:.0} played, {:.1}% errors",
            if nb == 5 { "+" } else { "" },
            v[0],
            100.0 * v[1] / v[0]
        );
    }
}
