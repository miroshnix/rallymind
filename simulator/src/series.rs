//! Many matches between two players on all cores. Match i always plays from its own seed,
//! so a series gives the same totals with any number of threads.
use crate::luck::Layout;
use crate::matchplay::{MatchRecord, play_match};
use crate::player::Player;
use crate::rally::{Point, Tuning};
use crate::rng::Rng;
use crate::stats::Totals;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[derive(Clone, Debug)]
pub struct Config {
    pub matches: usize,
    pub seed: u64,
    pub best_of: u32,
    pub threads: usize,
    pub tuning: Tuning,
    /// How the luck is laid out (luck.rs): as the model asks for it, or in roles for what-if
    /// runs.
    pub layout: Layout,
    /// Keep the way the bodies go in each point, for replays (replay.rs).
    pub record: bool,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            matches: 1000,
            seed: 1,
            best_of: 5,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
            tuning: Tuning::default(),
            layout: Layout::Seq,
            record: false,
        }
    }
}

/// Plays match `i` of a series.
pub fn one_match(
    a: &Player,
    b: &Player,
    cfg: &Config,
    i: usize,
    on_point: &mut dyn FnMut(usize, &Point),
) -> MatchRecord {
    let mut rng = Rng::stream(cfg.seed, i as u64);
    play_match(
        a,
        b,
        cfg.best_of,
        &cfg.tuning,
        &mut rng,
        cfg.layout,
        cfg.record,
        on_point,
    )
}

/// What sees each match of a series as it is played: its index, its record, and its points
/// with the index of the game each was in.
pub type OnMatch<'a> = dyn Fn(usize, &MatchRecord, &[(usize, Point)]) + Sync + 'a;

/// How far a series has got, for whoever waits for it (`ttsim serve`), and a way to stop it.
#[derive(Debug, Default)]
pub struct Progress {
    /// Matches played.
    pub done: AtomicUsize,
    /// Set to stop: the matches under way finish, no new ones start.
    pub stop: AtomicBool,
}

/// Plays the series and counts it. `each` sees every match with its index and points, from
/// whichever thread played it (for logs).
pub fn run(a: &Player, b: &Player, cfg: &Config, each: Option<&OnMatch<'_>>) -> Totals {
    run_with(a, b, cfg, each, None)
}

/// `run`, telling `progress` of every match played and stopping when it says so.
pub fn run_with(
    a: &Player,
    b: &Player,
    cfg: &Config,
    each: Option<&OnMatch<'_>>,
    progress: Option<&Progress>,
) -> Totals {
    let next = AtomicUsize::new(0);
    let total = Mutex::new(Totals::default());
    let threads = cfg.threads.max(1).min(cfg.matches.max(1));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut mine = Totals::default();
                let mut kept: Vec<(usize, Point)> = Vec::new();
                loop {
                    if progress.is_some_and(|p| p.stop.load(Ordering::Relaxed)) {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= cfg.matches {
                        break;
                    }
                    kept.clear();
                    let m = one_match(a, b, cfg, i, &mut |g, p| {
                        mine.add_point(g, p, &cfg.tuning);
                        if each.is_some() {
                            kept.push((g, p.clone()));
                        }
                    });
                    mine.add_match(&m);
                    if let Some(f) = each {
                        f(i, &m, &kept);
                    }
                    if let Some(p) = progress {
                        p.done.fetch_add(1, Ordering::Relaxed);
                    }
                }
                total.lock().unwrap().add(&mine);
            });
        }
    });
    total.into_inner().unwrap()
}
