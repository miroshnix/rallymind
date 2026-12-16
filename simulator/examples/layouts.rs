//! A check that the two layouts of the luck (luck.rs) play the same matches in distribution:
//! the same matchup in each, with the shares of points and matches and their 95% intervals.
//! cargo run --release --example layouts -- forehand chopper 4000 [seed]
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::luck::Layout;
use ttsim::series::{Config, run};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let a = by_id(&args[1]).expect("player a");
    let b = by_id(&args[2]).expect("player b");
    let n: usize = args[3].parse().expect("matches");
    let seed: u64 = args.get(4).map_or(1, |s| s.parse().expect("seed"));
    for layout in [Layout::Seq, Layout::Roles] {
        let cfg = Config {
            matches: n,
            seed,
            layout,
            ..Default::default()
        };
        let per = Mutex::new(vec![(0.0, 0.0, 0.0); n]);
        let t = run(
            &a,
            &b,
            &cfg,
            Some(&|i, m, pts| {
                let won = pts.iter().filter(|(_, p)| p.winner == 0).count();
                per.lock().unwrap()[i] =
                    (won as f64, pts.len() as f64, (m.winner == 0) as u8 as f64);
            }),
        );
        let per = per.into_inner().unwrap();
        let nf = n as f64;
        let (w, p): (f64, f64) = per.iter().fold((0.0, 0.0), |s, x| (s.0 + x.0, s.1 + x.1));
        let share = w / p;
        let mean_p = p / nf;
        let var: f64 = per
            .iter()
            .map(|x| ((x.0 - share * x.1) / mean_p).powi(2))
            .sum::<f64>()
            / (nf - 1.0);
        let m = per.iter().map(|x| x.2).sum::<f64>() / nf;
        println!(
            "{:<5} points {:.2}% ± {:.2}, matches {:.1}% ± {:.1}, {:.2} strokes a point",
            format!("{layout:?}"),
            100.0 * share,
            196.0 * (var / nf).sqrt(),
            100.0 * m,
            196.0 * (m * (1.0 - m) / (nf - 1.0)).sqrt(),
            t.mean_rally()
        );
    }
}
