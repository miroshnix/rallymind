//! The "why" analytics (stage 5): the luck in the series is laid out as before, so a seed
//! plays the matches it played in stage 4; the chain of strokes reproduces the series it is
//! counted from; what-if runs on the same matches change nothing when nothing changes, tell a
//! known change apart on few matches, and do not depend on the threads.
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::chain::{N_CHAIN, server_state};
use ttsim::lost;
use ttsim::player::Player;
use ttsim::rally::Tuning;
use ttsim::report::chain_model;
use ttsim::series::{Config, run};
use ttsim::whatif::{self, Experiment, What, effect};

fn player(id: &str) -> Player {
    by_id(id).expect("a known player")
}

fn cfg(matches: usize, seed: u64, threads: usize) -> Config {
    Config {
        matches,
        seed,
        threads,
        ..Default::default()
    }
}

#[test]
fn a_seed_plays_the_matches_it_played_before_the_luck_had_layouts() {
    // the numbers of these two series as the stage-4 program counted them, but for the serves:
    // since each is served in a way of its own (the pendulum, the tomahawk...), its die picks
    // the way before the toss rather than the sidespin's way at the end
    let t = run(&player("allround"), &player("chopper"), &cfg(6, 7, 2), None);
    assert_eq!(
        (
            t.points,
            t.strokes,
            t.games,
            t.players[0].points_won,
            t.players[0].matches_won
        ),
        (484, 4321, 24, 225, 2)
    );
    let mut c = cfg(4, 11, 2);
    c.tuning
        .apply("k_plan=0,k_learn=0,k_habit=0,k_used=0")
        .unwrap();
    let t = run(&player("forehand"), &player("server"), &c, None);
    assert_eq!(
        (
            t.points,
            t.strokes,
            t.games,
            t.players[0].points_won,
            t.players[0].matches_won
        ),
        (291, 1450, 16, 126, 0)
    );
}

#[test]
fn the_chain_reproduces_the_series_it_is_counted_from() {
    let t = run(
        &player("forehand"),
        &player("chopper"),
        &cfg(30, 3, 8),
        None,
    );
    let pl = &t.players;
    let m = chain_model(&t, 5);
    let (q, r) = m.serve_receive();
    assert!((q - pl[0].serve_won as f64 / pl[0].serve_points as f64).abs() < 1e-9);
    assert!((r - pl[0].recv_won as f64 / pl[0].recv_points as f64).abs() < 1e-9);
    for server in 0..2 {
        // the counts of the points one player served: theirs at the server's states, the
        // other's at the receiver's
        let k = |c: usize| pl[if server_state(c) { server } else { 1 - server }].chain[c];
        // every point starts at the serve and ends once
        assert_eq!(k(0)[0], pl[server].serve_points);
        let ends: u64 = (0..N_CHAIN).map(|c| k(c)[1] + k(c)[2]).sum();
        assert_eq!(ends, pl[server].serve_points);
        // the balls that go on reach the next stroke, and the rally's two states feed each other
        for c in 0..5 {
            assert_eq!(k(c)[0] - k(c)[1] - k(c)[2], k(c + 1)[0]);
        }
        let on = |c: usize| k(c)[0] - k(c)[1] - k(c)[2];
        assert_eq!(on(5) + on(7), k(6)[0]);
        assert_eq!(on(6), k(7)[0]);
    }
    // the model of independent points is near the simulated share of matches
    let sim = pl[0].matches_won as f64 / t.matches as f64;
    assert!((m.matches() - sim).abs() < 0.25, "{} {sim}", m.matches());
}

#[test]
fn an_unchanged_experiment_plays_the_same_matches() {
    let (a, b) = (player("allround"), player("server"));
    let c = cfg(16, 5, 4);
    let same = Experiment {
        owner: Some(0),
        what: What::Given,
        changes: String::new(),
        players: [a.clone(), b.clone()],
        tuning: c.tuning.clone(),
    };
    let runs = whatif::run(&a, &b, &c, &[same], &|_, _| {});
    assert_eq!(runs[0], runs[1]);
    let e = effect(&runs[0], &runs[1]);
    assert_eq!((e.points_ci, e.matches_ci, e.same_winner), (0.0, 0.0, 1.0));
}

#[test]
fn what_if_runs_do_not_depend_on_the_threads() {
    let (a, b) = (player("closer"), player("controller"));
    let exps = whatif::given(&a, &b, &Tuning::default(), "a.reaction=0.22;b.tactics=0").unwrap();
    let one = whatif::run(&a, &b, &cfg(10, 2, 1), &exps, &|_, _| {});
    let many = whatif::run(&a, &b, &cfg(10, 2, 8), &exps, &|_, _| {});
    assert_eq!(one, many);
}

#[test]
fn a_much_less_consistent_opponent_is_told_apart_on_few_matches() {
    let (a, b) = (player("allround"), player("allround"));
    let exps = whatif::given(&a, &b, &Tuning::default(), "b.consistency=1.6").unwrap();
    let runs = whatif::run(&a, &b, &cfg(40, 4, 8), &exps, &|_, _| {});
    let e = effect(&runs[0], &runs[1]);
    assert!(e.points_change(0) > 0.0 && e.clear(), "{e:?}");
    // the pairs of matches measure it more tightly than two independent series would
    assert!(e.points_ci < e.points_ci_apart, "{e:?}");
}

#[test]
fn every_ability_set_back_is_an_experiment_of_its_owner() {
    let (a, b) = (player("forehand"), player("chopper"));
    let exps = whatif::experiments(&a, &b, &Tuning::default());
    let norm = ttsim::archetypes::norm();
    for e in &exps {
        let who = e.owner.expect("an ability has an owner");
        // the other player is left as they are
        assert_eq!(
            format!("{:?}", e.players[1 - who]),
            format!("{:?}", [&a, &b][1 - who])
        );
        if let What::Norm(ab) = e.what {
            assert!(ab.changes(&e.players[who], &norm).is_empty(), "{ab:?}");
        }
    }
    // both players' tactics are taken away once each
    assert_eq!(exps.iter().filter(|e| e.what == What::NoTactics).count(), 2);
}

#[test]
fn every_lost_point_has_one_way_and_its_example_plays_again_the_same() {
    let (a, b) = (player("server"), player("closer"));
    let c = cfg(8, 6, 4);
    let kept = Mutex::new(Vec::new());
    let t = run(
        &a,
        &b,
        &c,
        Some(&|i, _, pts| {
            for (k, (_, p)) in pts.iter().enumerate() {
                kept.lock()
                    .unwrap()
                    .push((i, k, lost::classify(p, c.tuning.winner_d)));
            }
        }),
    );
    let mut all = kept.into_inner().unwrap();
    all.sort_by_key(|k| (k.0, k.1));
    for who in 0..2 {
        let ways = lost::ways(&all, who);
        let n: usize = ways.iter().map(|w| w.points.len()).sum();
        assert_eq!(n as u64, t.points - t.players[who].points_won);
        // the typical point of the commonest way, played again from its match's seed
        let (m, k, l) = ways[0].typical();
        let mut log = Vec::new();
        ttsim::series::one_match(&a, &b, &c, m, &mut |_, p| log.push(p.clone()));
        assert_eq!(lost::classify(&log[k], c.tuning.winner_d), l);
        assert_eq!(l.loss, ways[0].loss);
    }
}
