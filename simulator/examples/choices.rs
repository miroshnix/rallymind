//! Every choice of both players in a series: how often each arm of each decision was chosen in
//! each game, the points won after it and its own errors.
//!
//!     cargo run --release --example choices -- forehand[=tactics] chopper[=tactics] 300 [k=v,...]
use ttsim::archetypes::by_id;
use ttsim::series::{Config, run};
use ttsim::stats::GAMES;
use ttsim::tactics::DECISIONS;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // a player may be given another tactical sense: forehand=0.8
    let who = |i: usize, default: &str| {
        let spec = args.get(i).map_or(default, |s| s.as_str());
        let (id, t) = spec.split_once('=').unwrap_or((spec, ""));
        let mut p = by_id(id).unwrap();
        if let Ok(t) = t.parse() {
            p.tactics = t;
        }
        p
    };
    let a = who(1, "forehand");
    let b = who(2, "chopper");
    let mut cfg = Config {
        matches: args.get(3).and_then(|s| s.parse().ok()).unwrap_or(300),
        ..Default::default()
    };
    if let Some(t) = args.get(4) {
        cfg.tuning.apply(t).unwrap();
    }
    let t = run(&a, &b, &cfg, None);
    println!(
        "{} — {}: matches {:.1}% · points {:.1}% · rally {:.2} · first game kept {:.1}%",
        a.id,
        b.id,
        100.0 * t.players[0].matches_won as f64 / t.matches as f64,
        100.0 * t.players[0].points_won as f64 / t.points as f64,
        t.mean_rally(),
        100.0 * t.first_game_kept as f64 / t.matches as f64
    );
    for (i, p) in [&a, &b].iter().enumerate() {
        let c = &t.players[i].choices;
        let games: Vec<String> = (0..GAMES)
            .filter(|&g| c.game_points[g] > 0)
            .map(|g| {
                format!(
                    "{:.1}",
                    100.0 * c.game_won[g] as f64 / c.game_points[g] as f64
                )
            })
            .collect();
        let misread: Vec<String> = (0..GAMES)
            .filter(|&g| c.returns[g] > 0)
            .map(|g| {
                format!(
                    "{:.2}",
                    c.return_misread_deci[g] as f64 / 10.0 / c.returns[g] as f64
                )
            })
            .collect();
        println!(
            "\n{}: points by game {} · serve misread by game {}",
            p.id,
            games.join(" "),
            misread.join(" ")
        );
        for d in DECISIONS {
            let di = d.index();
            let all: u64 = (0..d.arms()).map(|a| c.total(di, a)).sum();
            if all == 0 {
                continue;
            }
            let won_all: u64 = (0..d.arms()).map(|a| c.won[di][a]).sum();
            println!(
                "  {} ({} choices, won {:.1}%)",
                d.id(),
                all,
                100.0 * won_all as f64 / all as f64
            );
            for arm in 0..d.arms() {
                let n = c.total(di, arm);
                if n == 0 {
                    continue;
                }
                let by_game: Vec<String> = (0..GAMES)
                    .filter(|&g| c.game_points[g] > 0)
                    .map(|g| {
                        let (k, m) = c.in_game(di, arm, g);
                        format!("{:5.1}", 100.0 * k as f64 / m.max(1) as f64)
                    })
                    .collect();
                println!(
                    "    {:<12} {} | won {:5.1}% err {:5.1}% n {}",
                    d.arm_id(arm),
                    by_game.join(" "),
                    100.0 * c.won[di][arm] as f64 / n as f64,
                    100.0 * c.errors[di][arm] as f64 / n as f64,
                    n
                );
            }
        }
    }
}
