//! Whole-match checks: the same seed gives the same series however many threads play it,
//! the model is the same for left-handers in a mirror and whichever player is named first,
//! the levels are in the right order, quicker legs win more, reading the opponent's swing
//! wins points and time, a disguised swing fools the reader and hides its spin, a racket that
//! goes past the ball is called a whiff, and two all-rounders still look like elite men's
//! table tennis, moving as much as professionals do. Tactics (stage 4): without them players
//! keep to their style; a tactical player finds the opponent's weak side in the match and
//! wins more for it; drop shots bring a defender in to the table; a serve returned often is
//! read better.
use std::sync::Mutex;
use ttsim::archetypes::by_id;
use ttsim::player::{Player, Situation};
use ttsim::rally::Outcome;
use ttsim::series::{Config, run};
use ttsim::stats::Totals;
use ttsim::strokes::Kind;
use ttsim::tactics::{DROP, Decision};
use ttsim::vec3::Vec3;

fn player(id: &str) -> Player {
    by_id(id).expect("a known player")
}

fn series(a: &Player, b: &Player, matches: usize, seed: u64, threads: usize) -> Totals {
    let cfg = Config {
        matches,
        seed,
        threads,
        ..Default::default()
    };
    run(a, b, &cfg, None)
}

/// A series with some settings changed (`name=value,...`).
fn tuned(a: &Player, b: &Player, matches: usize, seed: u64, tune: &str) -> Totals {
    let mut cfg = Config {
        matches,
        seed,
        threads: 8,
        ..Default::default()
    };
    cfg.tuning.apply(tune).expect("known settings");
    run(a, b, &cfg, None)
}

const NO_TACTICS: &str = "k_plan=0,k_learn=0,k_habit=0,k_used=0";

fn share(k: u64, n: u64) -> f64 {
    k as f64 / n.max(1) as f64
}

#[test]
fn the_same_seed_gives_the_same_series_on_any_number_of_threads() {
    let (a, b) = (player("allround"), player("chopper"));
    let one = series(&a, &b, 24, 7, 1);
    let four = series(&a, &b, 24, 7, 4);
    assert_eq!(one, four);
    let other = series(&a, &b, 24, 8, 4);
    assert_ne!(one, other, "another seed should play other matches");
}

#[test]
fn two_left_handers_play_the_mirror_image_of_two_right_handers() {
    let (a, b) = (player("forehand"), player("closer"));
    let mut a_left = a.clone();
    let mut b_left = b.clone();
    a_left.left_handed = true;
    b_left.left_handed = true;
    let right = series(&a, &b, 24, 3, 4);
    let left = series(&a_left, &b_left, 24, 3, 4);
    assert_eq!(right, left);
}

#[test]
fn the_order_the_players_are_named_in_does_not_matter() {
    // each player sees the table from their own end: nothing may depend on which end it is
    let (a, b) = (player("chopper"), player("allround"));
    let ab = series(&a, &b, 300, 19, 8);
    let ba = series(&b, &a, 300, 19, 8);
    let (x, y) = (
        share(ab.players[0].points_won, ab.points),
        share(ba.players[1].points_won, ba.points),
    );
    assert!(
        (x - y).abs() < 0.016,
        "the chopper won {:.1}% of points named first, {:.1}% named second",
        100.0 * x,
        100.0 * y
    );
}

#[test]
fn a_professional_beats_a_club_player() {
    let t = series(&player("allround"), &player("amateur"), 60, 1, 8);
    assert!(
        share(t.players[0].matches_won, t.matches) >= 0.9,
        "won {} of {}",
        t.players[0].matches_won,
        t.matches
    );
    assert!(share(t.players[0].points_won, t.points) >= 0.7);
}

#[test]
fn a_player_against_themselves_wins_about_half() {
    let c = player("controller");
    let t = series(&c, &c, 200, 5, 8);
    let s = share(t.players[0].matches_won, t.matches);
    assert!((0.4..=0.6).contains(&s), "won {:.1}%", 100.0 * s);
}

#[test]
fn two_all_rounders_play_like_elite_men() {
    let a = player("allround");
    let t = series(&a, &a, 300, 11, 8);
    let rally = t.mean_rally();
    assert!(
        (4.3..=5.4).contains(&rally),
        "{rally:.2} strokes a point (elite men 4.4-5.0)"
    );
    let (won, of) = t.server_won();
    let server = share(won, of);
    assert!(
        (0.50..=0.57).contains(&server),
        "server wins {:.1}% (52-55)",
        100.0 * server
    );
    let receive = share(t.receive_errors, t.points);
    assert!(
        (0.08..=0.16).contains(&receive),
        "receive errors {:.1}% of points (11.7)",
        100.0 * receive
    );
}

#[test]
fn two_all_rounders_move_like_professionals() {
    let a = player("allround");
    let t = series(&a, &a, 150, 13, 8);
    for p in &t.players {
        let f = &p.feet;
        // a world champion's rallies of 3.5 s took 3.5-4 m of footwork at the ankles; the hips
        // move less, and our points are shorter on average
        let travel = f.travel_mm as f64 / 1000.0 / t.points as f64;
        assert!((1.5..=3.5).contains(&travel), "{travel:.2} m a point");
        let late = share(f.late, f.strokes);
        assert!((0.05..=0.30).contains(&late), "late {:.1}%", 100.0 * late);
        // being late or stretched costs errors
        let clean = share(f.clean_errors, f.strokes - f.troubled);
        let troubled = share(f.troubled_errors, f.troubled);
        assert!(troubled > clean + 0.05, "{troubled:.3} vs {clean:.3}");
        assert!(share(f.missed, t.points) < 0.02, "missed {}", f.missed);
    }
}

#[test]
fn quicker_legs_win_more() {
    let a = player("allround");
    let mut slow = a.clone();
    slow.move_speed = 2.2;
    slow.accel = 6.0;
    let t = series(&a, &slow, 120, 17, 8);
    let s = share(t.players[0].points_won, t.points);
    assert!(
        s > 0.52,
        "the quicker player won {:.1}% of points",
        100.0 * s
    );
    let (quick, slow) = (&t.players[0].feet, &t.players[1].feet);
    assert!(share(slow.late, slow.strokes) > share(quick.late, quick.strokes) + 0.05);
}

#[test]
fn reading_the_swing_wins_points_and_time() {
    let a = player("allround");
    let mut blind = a.clone();
    blind.anticipation = 0.0;
    let t = series(&a, &blind, 150, 23, 8);
    let s = share(t.players[0].points_won, t.points);
    let (reader, blind) = (&t.players[0], &t.players[1]);
    let late = |p: &ttsim::stats::PlayerStats| share(p.feet.late, p.feet.strokes);
    assert!(s > 0.52, "the reader won {:.1}% of points", 100.0 * s);
    // they start for the ball sooner, so they are late less often
    assert!(late(blind) > late(reader) + 0.03);
    assert!(reader.reading.mean_head() > 0.02);
    let r = &blind.reading;
    assert_eq!(
        r.toward + r.away + r.fooled,
        0,
        "a player who does not read never leans"
    );
}

#[test]
fn a_disguised_swing_fools_the_reader() {
    let a = player("allround");
    let (mut hider, mut open) = (a.clone(), a.clone());
    hider.disguise = 0.95;
    open.disguise = 0.2;
    let t = series(&hider, &open, 150, 29, 8);
    let s = share(t.players[0].points_won, t.points);
    // each player's own reading of the other's swings
    let (of_open, of_hider) = (&t.players[0].reading, &t.players[1].reading);
    let fooled = |r: &ttsim::stats::Reading| share(r.fooled, r.strokes);
    assert!(
        s > 0.51,
        "the disguising player won {:.1}% of points",
        100.0 * s
    );
    assert!(fooled(of_hider) > 2.0 * fooled(of_open));
    assert!(of_hider.mean_head() < of_open.mean_head());
}

#[test]
fn disguised_spin_is_misread_and_the_serve_returned_worse() {
    let a = player("allround");
    let (mut hider, mut open) = (a.clone(), a.clone());
    hider.disguise = 0.95;
    open.disguise = 0.1;
    let hidden = series(&hider, &a, 200, 31, 8);
    let shown = series(&open, &a, 200, 31, 8);
    // the same receiver against both: the all-rounder
    let misread = |t: &Totals| t.players[1].reading.mean_misread();
    let receive = |t: &Totals| share(t.receive_errors, t.points);
    assert!(misread(&hidden) > misread(&shown) + 0.3);
    assert!(receive(&hidden) > receive(&shown) + 0.005);
}

#[test]
fn a_racket_that_goes_past_the_ball_is_a_whiff() {
    // a brush set almost along the ball's path and a little off passes it: the ball goes on
    // as it came (the tossed ball has no spin), and the point is the other player's; no other
    // stroke leaves the ball as it was
    let a = player("allround");
    let cfg = Config {
        matches: 100,
        seed: 37,
        threads: 8,
        ..Default::default()
    };
    let whiffs = Mutex::new([0usize; 2]); // on the serve, in the rally
    run(
        &a,
        &a,
        &cfg,
        Some(&|_, _, pts| {
            let mut n = [0usize; 2];
            for (_, p) in pts {
                for (i, s) in p.shots.iter().enumerate() {
                    let untouched = match (s.ball_in, s.ball_out) {
                        (Some(b_in), Some(out)) => b_in.v == out.v && b_in.w == out.w,
                        (None, Some(out)) => out.w == Vec3::ZERO,
                        _ => false,
                    };
                    let whiff = s.outcome == Outcome::Whiff;
                    assert_eq!(untouched, whiff, "stroke {} ({:?})", s.n, s.outcome);
                    if whiff {
                        assert_eq!(i + 1, p.shots.len(), "a whiff ends the point");
                        assert_ne!(p.winner, s.by);
                        assert!(s.outcome.is_error() && s.land.is_none());
                        n[usize::from(s.n > 1)] += 1;
                    }
                }
            }
            let mut all = whiffs.lock().unwrap();
            all[0] += n[0];
            all[1] += n[1];
        }),
    );
    let [serve, rally] = *whiffs.lock().unwrap();
    assert!(
        serve > 0 && rally > 0,
        "whiffs: {serve} serves, {rally} in rallies"
    );
}

#[test]
fn every_setting_can_be_set_by_name() {
    let mut t = ttsim::rally::Tuning::default();
    for name in ttsim::rally::Tuning::NAMES.split(", ") {
        t.set(name, 0.5).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
    assert!(t.set("no_such_setting", 1.0).is_err());
    t.apply("k_read=0.2, sigma_scale=1.1").unwrap();
    assert_eq!((t.k_read, t.sigma_scale), (0.2, 1.1));
}

#[test]
fn without_tactics_players_keep_to_their_style() {
    let (a, b) = (player("forehand"), player("chopper"));
    let t = tuned(&a, &b, 60, 41, NO_TACTICS);
    let c = &t.players[0].choices;
    let (lb, tempo) = (Decision::LongBack.index(), Decision::Tempo.index());
    assert_eq!(c.total(lb, DROP), 0, "no drop shots without a plan");
    assert_eq!(c.total(tempo, 0) + c.total(tempo, 2), 0, "no other tempo");
    // the share of topspins against long backspin balls does not drift from game to game
    let loops = |g| {
        let (k, n) = c.in_game(lb, Kind::Loop.index(), g);
        share(k, n)
    };
    assert!((loops(0) - loops(2)).abs() < 0.03);
}

#[test]
fn a_tactical_player_finds_a_weak_backhand() {
    // the forehand player attacks little with the backhand: a controller who learns sends
    // more and more balls there and wins more points than one who keeps to their style
    let (a, b) = (player("controller"), player("forehand"));
    let learnt = tuned(&a, &b, 150, 43, "k_plan=0,k_habit=0,k_used=0");
    let fixed = tuned(&a, &b, 150, 43, NO_TACTICS);
    let c = &learnt.players[0].choices;
    let place = Decision::Place.index();
    let to_backhand = |g| {
        let (k, n) = c.in_game(place, 2, g);
        share(k, n)
    };
    assert!(
        to_backhand(2) > to_backhand(0) + 0.03,
        "to the backhand: {:.1}% in the first game, {:.1}% in the third",
        100.0 * to_backhand(0),
        100.0 * to_backhand(2)
    );
    let won_after = |arm| share(c.won[place][arm], c.total(place, arm));
    assert!(won_after(2) > won_after(0) + 0.03);
    let points = |t: &Totals| share(t.players[0].points_won, t.points);
    assert!(
        points(&learnt) > points(&fixed) + 0.015,
        "{:.1}% of points learning, {:.1}% not",
        100.0 * points(&learnt),
        100.0 * points(&fixed)
    );
}

#[test]
fn drop_shots_bring_a_defender_in() {
    // against a chopper far from the table the plan drops some long chops short: most of the
    // drops that land have the chopper come in and play a short ball over the table
    let (a, b) = (player("forehand"), player("chopper"));
    let cfg = Config {
        matches: 60,
        seed: 45,
        threads: 8,
        ..Default::default()
    };
    // [drops landed, short for the chopper, chopper's distance behind the end line summed];
    // the same for topspins against long backspin balls
    let tally = Mutex::new([[0.0f64; 3]; 2]);
    let t = run(
        &a,
        &b,
        &cfg,
        Some(&|_, _, pts| {
            let mut mine = [[0.0f64; 3]; 2];
            for (_, p) in pts {
                for w in p.shots.windows(2) {
                    let (s, next) = (&w[0], &w[1]);
                    if s.by != 0
                        || s.situation != Some(Situation::LongBack)
                        || s.outcome != Outcome::In
                    {
                        continue;
                    }
                    let row = match s.arm {
                        Some(x) if x as usize == DROP => 0,
                        Some(x) if x as usize == Kind::Loop.index() => 1,
                        _ => continue,
                    };
                    let Some(body) = next.body else { continue };
                    mine[row][0] += 1.0;
                    mine[row][1] += (next.situation == Some(Situation::Short)) as u8 as f64;
                    mine[row][2] += body.y.abs() - 1.37;
                }
            }
            let mut all = tally.lock().unwrap();
            for r in 0..2 {
                for k in 0..3 {
                    all[r][k] += mine[r][k];
                }
            }
        }),
    );
    let [drop, top] = tally.into_inner().unwrap();
    let lb = Decision::LongBack.index();
    let c = &t.players[0].choices;
    let all_lb: u64 = (0..Decision::LongBack.arms()).map(|x| c.total(lb, x)).sum();
    assert!(
        share(c.total(lb, DROP), all_lb) > 0.02,
        "drop shots are played"
    );
    assert!(
        drop[1] / drop[0] > 0.5,
        "{:.0}% of the drops were short",
        100.0 * drop[1] / drop[0]
    );
    let (after_drop, after_top) = (drop[2] / drop[0], top[2] / top[0]);
    assert!(
        after_drop < 1.0 && after_top > 1.8,
        "the chopper met the next ball {after_drop:.2} m behind the end line after a drop, {after_top:.2} m after a topspin"
    );
}

#[test]
fn a_serve_returned_often_is_read_better() {
    // the same serves, chosen without learning: the receiver gets used to them, unless
    // getting used to serves is switched off
    let (a, b) = (player("server"), player("allround"));
    let used = tuned(&a, &b, 150, 47, "k_learn=0");
    let fresh = tuned(&a, &b, 150, 47, "k_learn=0,k_used=0");
    let third_to_first = |t: &Totals| {
        let c = &t.players[1].choices;
        let mean = |g: usize| c.return_misread_deci[g] as f64 / c.returns[g].max(1) as f64;
        mean(2) / mean(0)
    };
    assert!(third_to_first(&used) < 0.9, "{:.2}", third_to_first(&used));
    assert!(
        (third_to_first(&fresh) - 1.0).abs() < 0.06,
        "{:.2}",
        third_to_first(&fresh)
    );
}
