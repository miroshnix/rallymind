//! The report of a series, in Russian for people and as JSON for programs.
use crate::chain::{Lever, Model, N_CHAIN};
use crate::player::Player;
use crate::stats::*;
use crate::strokes::*;
use crate::tactics::{DECISIONS, DROP, Decision};
use std::fmt::Write as _;

/// What a report says about how the series was played.
pub struct Meta<'a> {
    pub a: &'a Player,
    pub b: &'a Player,
    pub best_of: u32,
    pub seed: u64,
    pub threads: usize,
    pub seconds: f64,
}

/// A number with a decimal comma.
pub fn num(x: f64, digits: usize) -> String {
    format!("{x:.digits$}").replace('.', ",")
}

fn share(k: u64, n: u64) -> f64 {
    if n == 0 { 0.0 } else { k as f64 / n as f64 }
}

pub fn pct(k: u64, n: u64) -> String {
    if n == 0 {
        "—".into()
    } else {
        format!("{}%", num(100.0 * share(k, n), 1))
    }
}

fn pct0(k: u64, n: u64) -> String {
    if n == 0 {
        "—".into()
    } else {
        format!("{}%", num(100.0 * share(k, n), 0))
    }
}

/// Per 100 points of the series.
fn per100(k: u64, points: u64) -> String {
    num(100.0 * share(k, points), 1)
}

/// The Russian plural: 1 матч, 2 матча, 5 матчей.
pub fn plural(n: u64, one: &'static str, few: &'static str, many: &'static str) -> &'static str {
    let (d, h) = (n % 10, n % 100);
    if d == 1 && h != 11 {
        one
    } else if (2..=4).contains(&d) && !(12..=14).contains(&h) {
        few
    } else {
        many
    }
}

pub fn name(p: &Player) -> String {
    if p.left_handed {
        format!("{} (левша)", p.name)
    } else {
        p.name.clone()
    }
}

pub fn pad(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if n >= w {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(w - n))
    }
}

pub fn rpad(s: &str, w: usize) -> String {
    let n = s.chars().count();
    if n >= w {
        s.to_string()
    } else {
        format!("{}{s}", " ".repeat(w - n))
    }
}

const PHASE: [&str; N_PHASES] = ["1–2 удара", "3–4 удара", "5+ ударов"];

/// A row of the footwork table: its label and how to write a player's value.
type FootRow<'a> = (&'a str, &'a dyn Fn(&Footwork) -> String);
/// A row of the perception table.
type ReadRow<'a> = (&'a str, &'a dyn Fn(&Reading) -> String);

/// A phase of the point, for sentences.
const PHASE_WORDS: [&str; N_PHASES] = [
    "подача и приём (1–2-й удар)",
    "атака после подачи и ответ на неё (3–4-й удар)",
    "розыгрыш с 5-го удара",
];

/// The states of the chain of strokes (chain.rs), as rows of the report.
const CHAIN_ROWS: [&str; N_CHAIN] = [
    "1 — подача",
    "2 — приём",
    "3",
    "4",
    "5",
    "6",
    "7, 9, 11… — своя подача",
    "8, 10, 12… — подача соперника",
];

/// The same after «ошибки» or «выигрыши».
const CHAIN_AT: [&str; N_CHAIN] = [
    "на подаче",
    "на приёме",
    "на 3-м ударе",
    "на 4-м ударе",
    "на 5-м ударе",
    "на 6-м ударе",
    "с 7-го удара на своей подаче",
    "с 8-го удара на подаче соперника",
];

/// The chain of strokes of a series.
pub fn chain_model(t: &Totals, best_of: u32) -> Model {
    Model::of(&[t.players[0].chain, t.players[1].chain], best_of)
}

/// Each player's winners and errors at each state of the chain, with how many percentage
/// points of matches one percentage point more of them is worth to that player, the
/// strongest first.
pub fn levers(model: &Model) -> Vec<(usize, usize, Lever, f64)> {
    let mut v = Vec::new();
    for who in 0..2 {
        for c in 0..N_CHAIN {
            for lever in [Lever::Errors, Lever::Winners] {
                v.push((who, c, lever, model.slope(who, &[c], lever)));
            }
        }
    }
    v.sort_by(|a, b| b.3.abs().total_cmp(&a.3.abs()));
    v
}

/// How riskier play everywhere moves each player's share of matches: a percentage point more
/// winners and errors at every stroke.
pub fn risk(model: &Model) -> [f64; 2] {
    let all: Vec<usize> = (0..N_CHAIN).collect();
    [
        model.slope(0, &all, Lever::Risk),
        model.slope(1, &all, Lever::Risk),
    ]
}

/// A lever in words: «ошибки на приёме: на 1 пп меньше — +2,3 пп матчей».
fn lever_words(c: usize, lever: Lever, slope: f64) -> String {
    match lever {
        Lever::Errors => format!(
            "ошибки {}: на 1 пп меньше — {} пп матчей",
            CHAIN_AT[c],
            signed(-slope)
        ),
        _ => format!(
            "выигрыши {}: на 1 пп больше — {} пп матчей",
            CHAIN_AT[c],
            signed(slope)
        ),
    }
}

/// The chain section of the text report.
fn chain_section(o: &mut String, t: &Totals, m: &Meta, names: &[String; 2], w: usize) {
    let pl = &t.players;
    let model = chain_model(t, m.best_of);
    let _ = writeln!(
        o,
        "\nЦепочка ударов: на каждом ударе игрок выигрывает очко, ошибается или мяч уходит дальше"
    );
    let (lw, cw) = (32, w.max(19));
    let _ = writeln!(o, "  {}{}{}", pad("", lw), pad(&names[0], cw), names[1]);
    let both = format!("{}ошибка", pad("выигрыш", 9));
    let _ = writeln!(o, "  {}{}{}", pad("удар", lw), pad(&both, cw), both);
    for (c, label) in CHAIN_ROWS.iter().enumerate() {
        let mut row = String::new();
        for p in pl {
            let k = p.chain[c];
            row += &pad(
                &format!("{}{}", pad(&pct(k[1], k[0]), 9), pct(k[2], k[0])),
                cw,
            );
        }
        let _ = writeln!(o, "  {}{}", pad(label, lw), row.trim_end());
    }
    let _ = writeln!(
        o,
        "  Если бы очки были независимы, по этой цепочке и правилам счёта {} выигрывал бы {}% матчей (в серии — {}%).",
        names[0],
        num(100.0 * model.matches(), 1),
        num(100.0 * share(pl[0].matches_won, t.matches), 1)
    );
    let _ = writeln!(
        o,
        "  Что сильнее всего меняет исход — на сколько пунктов сдвинется доля матчей игрока, если частота сдвинется на 1 пункт, а другие исходы того же удара пропорционально:"
    );
    for &(who, c, lever, slope) in levers(&model).iter().take(4) {
        let _ = writeln!(o, "    {}, {}", names[who], lever_words(c, lever, slope));
    }
    let r = risk(&model);
    let _ = writeln!(
        o,
        "  Больше риска (на каждом ударе на 1 пп больше и выигрышей, и ошибок): {} {} пп матчей, {} {} пп.",
        names[0],
        signed(r[0]),
        names[1],
        signed(r[1])
    );
}

/// A stroke and its wing, in words: «топспин справа».
fn stroke_words(k: Kind, w: usize) -> String {
    if k == Kind::Serve {
        return k.ru().to_string();
    }
    format!(
        "{} {}",
        k.ru(),
        if w == 0 { Wing::Fh.ru() } else { Wing::Bh.ru() }
    )
}

/// Player i's points won minus lost per 100 points of the series, [0 serving / 1 receiving][phase].
fn edges(t: &Totals, i: usize) -> [[f64; N_PHASES]; 2] {
    let p = &t.players[i];
    let mut e = [[0.0; N_PHASES]; 2];
    for (s, row) in e.iter_mut().enumerate() {
        for (ph, cell) in row.iter_mut().enumerate() {
            *cell = 100.0 * (p.phase_won[s][ph] as f64 - p.phase_lost[s][ph] as f64)
                / t.points.max(1) as f64;
        }
    }
    e
}

fn signed(x: f64) -> String {
    if x >= 0.05 {
        format!("+{}", num(x, 1))
    } else if x <= -0.05 {
        format!("−{}", num(-x, 1))
    } else {
        "0".into()
    }
}

/// The first game counted as late in a match: the third in a match of five or seven games,
/// the second in a shorter one.
fn late_from(best_of: u32) -> usize {
    if best_of >= 5 { 2 } else { 1 }
}

/// How often an arm was chosen in some games, and its whole decision.
fn chosen(c: &Choices, d: usize, a: usize, games: std::ops::Range<usize>) -> (u64, u64) {
    games.fold((0, 0), |(k, n), g| {
        let (x, y) = c.in_game(d, a, g);
        (k + x, n + y)
    })
}

/// A choice that changed in the match: the decision and arm, its share of the decision in the
/// first game and in the late ones, and how many more times it was chosen per 100 points late
/// than at the start.
struct Change {
    d: Decision,
    arm: usize,
    first: f64,
    late: f64,
    per100: f64,
}

/// The choices a player changed from the first game to the late ones: by at least three points
/// of their decision's share, and by more than chance moves them (three standard errors of the
/// move from match to match), the biggest change in choices per 100 points first.
fn changes(c: &Choices, points: u64, best_of: u32) -> Vec<Change> {
    let from = late_from(best_of);
    let later = from..GAMES;
    let mut out = Vec::new();
    for d in DECISIONS {
        let di = d.index();
        let (_, n_first) = chosen(c, di, 0, 0..1);
        let (_, n_late) = chosen(c, di, 0, later.clone());
        if n_first < 50 || n_late < 50 {
            continue;
        }
        let all: u64 = (0..d.arms()).map(|a| c.total(di, a)).sum();
        let per_point = all as f64 / points.max(1) as f64;
        for arm in 0..d.arms() {
            let (k_first, k_late) = (
                chosen(c, di, arm, 0..1).0,
                chosen(c, di, arm, later.clone()).0,
            );
            let (first, late) = (share(k_first, n_first), share(k_late, n_late));
            let (mean, se) = c.moved_from(di, arm, from);
            if (late - first).abs() < 0.03 || mean.abs() < 3.0 * se || mean * (late - first) <= 0.0
            {
                continue;
            }
            out.push(Change {
                d,
                arm,
                first,
                late,
                per100: 100.0 * (late - first) * per_point,
            });
        }
    }
    out.sort_by(|x, y| y.per100.abs().total_cmp(&x.per100.abs()));
    out
}

/// The share of points won after choosing an arm, and after the other arms of its decision.
fn won_after(c: &Choices, d: usize, arm: usize, arms: usize) -> (f64, f64) {
    let (mut won, mut n) = (0, 0);
    for a in (0..arms).filter(|&a| a != arm) {
        won += c.won[d][a];
        n += c.total(d, a);
    }
    (share(c.won[d][arm], c.total(d, arm)), share(won, n))
}

/// The share of matches the first game's winner would win if games were independent, each
/// won with the share of games each player won in the series.
fn first_game_kept_if_independent(t: &Totals, best_of: u32) -> f64 {
    let k = (best_of / 2 + 1) as i32;
    let p = share(t.players[0].games_won, t.games);
    // after winning the first game: k - 1 more before the opponent gets k
    let after = |x: f64| {
        let y = 1.0 - x;
        let mut c = 1.0;
        let mut sum = 0.0;
        for j in 0..k {
            if j > 0 {
                c *= (k - 2 + j) as f64 / j as f64;
            }
            sum += c * y.powi(j);
        }
        x.powi(k - 1) * sum
    };
    p * after(p) + (1.0 - p) * after(1.0 - p)
}

/// The text report.
pub fn text(t: &Totals, m: &Meta) -> String {
    let mut o = String::new();
    let names = [name(m.a), name(m.b)];
    let w = names
        .iter()
        .map(|s| s.chars().count())
        .max()
        .unwrap_or(10)
        .max(12)
        + 2;
    let pl = &t.players;
    let to_win = m.best_of / 2 + 1;
    let _ = writeln!(o, "{} — {}", names[0], names[1]);
    let _ = writeln!(
        o,
        "{} {} до {} {} в партиях · сид {} · {} {} · {} с",
        t.matches,
        plural(t.matches, "матч", "матча", "матчей"),
        to_win,
        plural(to_win as u64, "победы", "побед", "побед"),
        m.seed,
        m.threads,
        plural(m.threads as u64, "поток", "потока", "потоков"),
        num(m.seconds, 1)
    );

    // the result
    let _ = writeln!(o, "\nИтог");
    let games: u64 = pl[0].games_won + pl[1].games_won;
    for i in 0..2 {
        let ci = if i == 0 {
            let (lo, hi) = wilson(pl[0].matches_won, t.matches);
            format!(" (95%: {}–{}%)", num(100.0 * lo, 1), num(100.0 * hi, 1))
        } else {
            String::new()
        };
        let _ = writeln!(
            o,
            "  {}{} матчей{} · {} партий · {} очков",
            pad(&names[i], w),
            pct(pl[i].matches_won, t.matches),
            pad(&ci, 18),
            pct(pl[i].games_won, games),
            pct(pl[i].points_won, t.points)
        );
    }
    let mut sc = Vec::new();
    for a in (0..=to_win).rev() {
        for b in 0..=to_win {
            let (aw, bw) = (a == to_win && b < to_win, b == to_win && a < to_win);
            if aw || bw {
                let n = t.scores[a.min(4) as usize][b.min(4) as usize];
                sc.push((
                    (if aw { 0 } else { 1 }, if aw { b } else { 10 - a }),
                    format!("{a}:{b} {}", pct(n, t.matches)),
                ));
            }
        }
    }
    sc.sort_by_key(|x| x.0);
    let _ = writeln!(
        o,
        "  Счёт: {}",
        sc.into_iter().map(|x| x.1).collect::<Vec<_>>().join(" · ")
    );

    // why
    let _ = writeln!(o, "\nПочему");
    for line in why(t, &names, m.best_of) {
        let _ = writeln!(o, "  • {line}");
    }

    // serve and receive
    let _ = writeln!(o, "\nПодача и приём (доля выигранных очков)");
    let _ = writeln!(
        o,
        "  {}{}на подаче соперника",
        pad("", w),
        pad("на своей подаче", 20)
    );
    for i in 0..2 {
        let _ = writeln!(
            o,
            "  {}{}{}",
            pad(&names[i], w),
            pad(&pct(pl[i].serve_won, pl[i].serve_points), 20),
            pct(pl[i].recv_won, pl[i].recv_points)
        );
    }
    let (sw, sp) = t.server_won();
    let _ = writeln!(o, "  Подающий выигрывает {} очков.", pct(sw, sp));

    // rallies
    let _ = writeln!(o, "\nРозыгрыши");
    let _ = writeln!(
        o,
        "  В среднем {} удара за очко (с подачей), между ударами соперников {} с.",
        num(t.mean_rally(), 1),
        num(t.mean_gap(), 2)
    );
    let bins: [(usize, usize, &str); 7] = [
        (1, 1, "1"),
        (2, 2, "2"),
        (3, 3, "3"),
        (4, 4, "4"),
        (5, 6, "5–6"),
        (7, 9, "7–9"),
        (10, RALLY_BINS - 1, "10+"),
    ];
    let cells: Vec<String> = bins
        .iter()
        .map(|&(lo, hi, label)| {
            format!("{label}: {}", pct0(t.rally[lo..=hi].iter().sum(), t.points))
        })
        .collect();
    let _ = writeln!(
        o,
        "  Ударов в очке (считая неудачный) — {}",
        cells.join(" · ")
    );

    // footwork
    let _ = writeln!(o, "\nПеремещения");
    let fw = 44;
    let _ = writeln!(o, "  {}{}{}", pad("", fw), pad(&names[0], w), names[1]);
    let rows: [FootRow; 8] = [
        ("пробегает за очко", &|f| {
            format!(
                "{} м",
                num(f.travel_mm as f64 / 1000.0 / t.points.max(1) as f64, 1)
            )
        }),
        ("пробегает к мячу на удар", &|f| {
            format!(
                "{} м",
                num(f.moved_mm as f64 / 1000.0 / f.strokes.max(1) as f64, 2)
            )
        }),
        ("опаздывает к мячу (> 0,05 с)", &|f| {
            pct(f.late, f.strokes)
        }),
        (
            "тянется к мячу (> 5 см за удобной зоной)",
            &|f| pct(f.stretched, f.strokes),
        ),
        (
            "ошибки: вовремя / опоздав или тянувшись",
            &|f| {
                format!(
                    "{} / {}",
                    pct0(f.clean_errors, f.strokes.saturating_sub(f.troubled)),
                    pct0(f.troubled_errors, f.troubled)
                )
            },
        ),
        (
            "не успел атаковать, защищался",
            &|f| pct(f.forced, f.strokes),
        ),
        ("обход слева", &|f| pct(f.pivots, f.strokes)),
        (
            "не достал мяч, раз на 100 очков",
            &|f| per100(f.missed, t.points),
        ),
    ];
    for (label, f) in rows {
        let _ = writeln!(
            o,
            "  {}{}{}",
            pad(label, fw),
            pad(&f(&pl[0].feet), w),
            f(&pl[1].feet)
        );
    }

    // perception
    let _ = writeln!(o, "\nВосприятие");
    let _ = writeln!(o, "  {}{}{}", pad("", fw), pad(&names[0], w), names[1]);
    let rows: [ReadRow; 8] = [
        (
            "угадывает по замаху, куда летит мяч",
            &|r| pct(r.toward, r.strokes),
        ),
        (
            "ошибается в направлении / обманут замахом",
            &|r| format!("{} / {}", pct(r.away, r.strokes), pct(r.fooled, r.strokes)),
        ),
        (
            "выигрывает времени, читая замах",
            &|r| format!("{} с", num(r.mean_head(), 2)),
        ),
        (
            "понимает, куда летит мяч, через",
            &|r| format!("{} с", num(r.mean_know(), 2)),
        ),
        (
            "ошибается в оценке вращения",
            &|r| format!("на {} об/с", num(r.mean_misread(), 1)),
        ),
        ("ошибки, вращение прочитано", &|r| {
            pct0(
                r.errors.saturating_sub(r.misread_errors),
                r.strokes.saturating_sub(r.misread),
            )
        }),
        (
            "ошибки, вращение не прочитано (> 8 об/с)",
            &|r| pct0(r.misread_errors, r.misread),
        ),
        (
            "срезки и подрезки без вращения",
            &|r| pct(r.floats, r.strokes),
        ),
    ];
    for (label, f) in rows {
        let _ = writeln!(
            o,
            "  {}{}{}",
            pad(label, fw),
            pad(&f(&pl[0].reading), w),
            f(&pl[1].reading)
        );
    }

    // tactics
    tactics_section(&mut o, t, m, &names);

    // phases
    let _ = writeln!(
        o,
        "\nПо фазам: доля выигранных очков (в скобках — сколько из 100 очков решилось там)"
    );
    let cw = 13;
    let _ = writeln!(
        o,
        "  {}{}подача соперника",
        pad("", w),
        pad("своя подача", cw * 3 + 2)
    );
    let mut head = String::new();
    for _ in 0..2 {
        for p in PHASE {
            head += &pad(p, cw);
        }
        head += "  ";
    }
    let _ = writeln!(o, "  {}{}", pad("", w), head.trim_end());
    for i in 0..2 {
        let mut row = String::new();
        for s in 0..2 {
            for ph in 0..N_PHASES {
                let (won, lost) = (pl[i].phase_won[s][ph], pl[i].phase_lost[s][ph]);
                row += &pad(
                    &format!(
                        "{} ({})",
                        pct0(won, won + lost),
                        num(100.0 * share(won + lost, t.points), 0)
                    ),
                    cw,
                );
            }
            row += "  ";
        }
        let _ = writeln!(o, "  {}{}", pad(&names[i], w), row.trim_end());
    }

    chain_section(&mut o, t, m, &names, w);

    // how points were won
    let _ = writeln!(o, "\nКак выиграны очки (на 100 очков серии)");
    let hw = 48;
    let _ = writeln!(o, "  {}{}{}", pad("", hw), pad(&names[0], w), names[1]);
    let rows: [(Won, &str); 4] = [
        (
            Won::Winner,
            "выигрышный удар (край, не достал, неберущийся)",
        ),
        (Won::Forced, "вынужденная ошибка соперника"),
        (Won::Unforced, "невынужденная ошибка соперника"),
        (Won::ServeFault, "ошибка соперника на подаче"),
    ];
    for (k, label) in rows {
        let _ = writeln!(
            o,
            "  {}{}{}",
            pad(label, hw),
            pad(&per100(pl[0].won_how[k as usize], t.points), w),
            per100(pl[1].won_how[k as usize], t.points)
        );
    }

    // strokes and serves
    for i in 0..2 {
        let _ = writeln!(o, "\nУдары — {}", names[i]);
        let total: u64 = KINDS.iter().map(|k| pl[i].kind(*k).played).sum::<u64>()
            - pl[i].kind(Kind::Serve).played;
        let _ = writeln!(
            o,
            "  {}{}{}{}{}",
            pad("удар", 20),
            rpad("доля", 7),
            rpad("ошибки (сетка/аут/сбоку)", 28),
            rpad("выигрышные", 12),
            rpad("соперник ошибся следом", 24)
        );
        let mut rows: Vec<(Kind, usize, &StrokeStats)> = Vec::new();
        for k in KINDS.iter().skip(1) {
            for wi in 0..2 {
                let s = &pl[i].strokes[k.index()][wi];
                if s.played > 0 && share(s.played, total) >= 0.005 {
                    rows.push((*k, wi, s));
                }
            }
        }
        rows.sort_by_key(|r| std::cmp::Reverse(r.2.played));
        for (k, wi, s) in rows {
            let errs = format!(
                "{} ({}/{}/{})",
                pct(s.errors, s.played),
                pct0(s.net, s.played).trim_end_matches('%'),
                pct0(s.long, s.played).trim_end_matches('%'),
                pct0(s.wide, s.played).trim_end_matches('%')
            );
            let _ = writeln!(
                o,
                "  {}{}{}{}{}",
                pad(&stroke_words(k, wi), 20),
                rpad(&pct0(s.played, total), 7),
                rpad(&errs, 28),
                rpad(&pct(s.winners, s.played), 12),
                rpad(&pct(s.won_next, s.played), 24)
            );
        }
        let _ = writeln!(o, "  Подачи:");
        let served: u64 = pl[i].serve_kind_points.iter().sum();
        for k in SERVES {
            let n = pl[i].serve_kind_points[k.index()];
            if n == 0 {
                continue;
            }
            let s = &pl[i].serves[k.index()];
            let _ = writeln!(
                o,
                "    {}{} подач, ошибки {}, выиграно очков {}",
                pad(k.ru(), 24),
                rpad(&pct0(n, served), 4),
                pct(s.errors, s.played),
                pct0(pl[i].serve_kind_won[k.index()], n)
            );
        }
    }
    o
}

/// The tactics: the plan against a defender, what changed in the match, the points by game
/// and getting used to the serves.
fn tactics_section(o: &mut String, t: &Totals, m: &Meta, names: &[String; 2]) {
    let pl = &t.players;
    let _ = writeln!(o, "\nТактика");
    for i in 0..2 {
        if let Some(line) = plan_line(&pl[i].choices, &names[i]) {
            let _ = writeln!(o, "  {line}");
        }
    }
    let games = (m.best_of as usize).min(GAMES);
    let late = late_from(m.best_of);
    let lw = 46;
    let mut head = String::new();
    for g in 0..games {
        head += &rpad(&format!("{}-я", g + 1), 7);
    }
    let _ = writeln!(
        o,
        "  Что менялось по ходу матча: доля выбора в каждой партии и очки, выигранные после него"
    );
    let _ = writeln!(o, "  {}{}{}", pad("", lw), head, rpad("выиграно", 10));
    for i in 0..2 {
        let c = &pl[i].choices;
        let _ = writeln!(o, "  {}", names[i]);
        let rows: Vec<Change> = changes(c, t.points, m.best_of)
            .into_iter()
            .filter(|x| x.per100.abs() >= 1.0)
            .take(4)
            .collect();
        if rows.is_empty() {
            let _ = writeln!(o, "    почти ничего не менял");
        }
        for r in rows {
            let di = r.d.index();
            let mut cells = String::new();
            for g in 0..games {
                let (k, n) = c.in_game(di, r.arm, g);
                cells += &rpad(&if n >= 20 { pct0(k, n) } else { "—".into() }, 7);
            }
            let _ = writeln!(
                o,
                "    {}{}{}",
                pad(&format!("{}: {}", r.d.ru(), r.d.arm_ru(r.arm)), lw - 2),
                cells,
                rpad(&pct0(c.won[di][r.arm], c.total(di, r.arm)), 10)
            );
        }
    }
    let c0 = &pl[0].choices;
    let by_game: Vec<String> = (0..games)
        .filter(|&g| c0.game_points[g] > 0)
        .map(|g| pct0(c0.game_won[g], c0.game_points[g]))
        .collect();
    let _ = writeln!(
        o,
        "  Очки по партиям — {}: {}",
        names[0],
        by_game.join(" · ")
    );
    if m.best_of > 1 {
        let _ = writeln!(
            o,
            "  Выигравший первую партию выиграл матч в {} матчей (если бы партии не зависели друг от друга — {}%)",
            pct0(t.first_game_kept, t.matches),
            num(100.0 * first_game_kept_if_independent(t, m.best_of), 0)
        );
    }
    let misread = |c: &Choices, games: std::ops::Range<usize>| {
        let (sum, n) = games.fold((0, 0), |(s, n), g| {
            (s + c.return_misread_deci[g], n + c.returns[g])
        });
        sum as f64 / 10.0 / n.max(1) as f64
    };
    if m.best_of >= 3 {
        let _ = writeln!(
            o,
            "  Привыкание к подачам: ошибка в чтении вращения подачи на приёме в первой партии и {} — {}: {} → {} об/с, {}: {} → {}",
            if late == 2 {
                "с третьей"
            } else {
                "со второй"
            },
            names[0],
            num(misread(c0, 0..1), 2),
            num(misread(c0, late..GAMES), 2),
            names[1],
            num(misread(&pl[1].choices, 0..1), 2),
            num(misread(&pl[1].choices, late..GAMES), 2)
        );
    }
}

/// The plan a player played against a defender, if they played drop shots: what they did
/// differently and what the drop shots brought.
fn plan_line(c: &Choices, name: &str) -> Option<String> {
    let lb = Decision::LongBack.index();
    if c.total(lb, DROP) == 0 {
        return None;
    }
    let of = |d: Decision, arms: &[usize]| {
        let di = d.index();
        let k: u64 = arms.iter().map(|&a| c.total(di, a)).sum();
        let n: u64 = (0..d.arms()).map(|a| c.total(di, a)).sum();
        pct0(k, n)
    };
    let (drop_won, _) = won_after(c, lb, DROP, Decision::LongBack.arms());
    let loop_won = share(
        c.won[lb][Kind::Loop.index()],
        c.total(lb, Kind::Loop.index()),
    );
    let long: Vec<usize> = SERVES
        .iter()
        .filter(|k| k.spec().long || **k == ServeKind::HalfLong)
        .map(|k| k.index())
        .collect();
    Some(format!(
        "{name} играет против защитника по плану: укороченные — {} длинных нижних мячей (после них выиграно {}% очков, после топспина — {}%), в середину — {} мячей, осторожнее — {}, длинные и полудлинные подачи — {}, подачи под бэкхенд — {}.",
        of(Decision::LongBack, &[DROP]),
        num(100.0 * drop_won, 0),
        num(100.0 * loop_won, 0),
        of(Decision::Place, &[1]),
        of(Decision::Tempo, &[0]),
        of(Decision::Serve, &long),
        of(Decision::ServeTo, &[2])
    ))
}

/// Sentences on why the series went as it did.
fn why(t: &Totals, names: &[String; 2], best_of: u32) -> Vec<String> {
    let pl = &t.players;
    let mut out = Vec::new();
    let lead = if pl[0].matches_won >= pl[1].matches_won {
        0
    } else {
        1
    };
    let other = 1 - lead;
    let (lo, hi) = wilson(pl[0].matches_won, t.matches);
    if lo <= 0.5 && hi >= 0.5 {
        out.push(format!(
            "Явного фаворита нет: при {} {} такая разница в победах укладывается в случайность.",
            t.matches,
            plural(t.matches, "матче", "матчах", "матчах")
        ));
    } else {
        out.push(format!(
            "{} выигрывает {}% матчей, хотя очков — {}%: перевес в несколько очков из ста копится в партиях и становится большим перевесом в матчах.",
            names[lead],
            num(100.0 * share(pl[lead].matches_won, t.matches), 0),
            num(100.0 * share(pl[lead].points_won, t.points), 1)
        ));
    }
    // where the points come from: each phase, on one's own serve and on the opponent's
    let e = edges(t, lead);
    let total: f64 = e.iter().flatten().sum();
    let mut phases: Vec<(usize, f64)> = (0..N_PHASES).map(|ph| (ph, e[0][ph] + e[1][ph])).collect();
    let parts: Vec<String> = phases
        .iter()
        .map(|&(ph, v)| {
            format!(
                "{} {} (на своей подаче {}, на приёме {})",
                PHASE_WORDS[ph],
                signed(v),
                signed(e[0][ph]),
                signed(e[1][ph])
            )
        })
        .collect();
    out.push(format!(
        "{} набирает на {} очка из 100 больше соперника. По фазам очка: {}.",
        names[lead],
        num(total, 1),
        parts.join("; ")
    ));
    phases.sort_by(|a, b| b.1.total_cmp(&a.1));
    if let (Some(best), Some(worst)) = (phases.first(), phases.last()) {
        if worst.1 <= -0.5 {
            out.push(format!(
                "Главный козырь — {}; зато в фазе «{}» сильнее {}.",
                PHASE_WORDS[best.0], PHASE_WORDS[worst.0], names[other]
            ));
        } else if best.1 >= 0.5 {
            out.push(format!(
                "Больше всего перевес даёт {}.",
                PHASE_WORDS[best.0]
            ));
        }
    }
    // errors and winning strokes
    let unforced = |i: usize| pl[1 - i].won_how[Won::Unforced as usize];
    out.push(format!(
        "На 100 очков невынужденных ошибок: {} — {}, {} — {}; выигрышных ударов: {} — {}, {} — {}.",
        names[0],
        per100(unforced(0), t.points),
        names[1],
        per100(unforced(1), t.points),
        names[0],
        per100(pl[0].won_how[Won::Winner as usize], t.points),
        names[1],
        per100(pl[1].won_how[Won::Winner as usize], t.points)
    ));
    // the legs: how often each is late or stretched, and what it costs in errors
    let feet = |i: usize| &pl[i].feet;
    let cost = |i: usize| 100.0 * feet(i).extra_errors() / t.points.max(1) as f64;
    let mut legs = format!(
        "Ноги: {} опаздывает к мячу или тянется за ним в {} ударов, {} — в {}; ошибки на таких мячах сверх обычных стоят им {} и {} очка из 100",
        names[0],
        pct0(feet(0).troubled, feet(0).strokes),
        names[1],
        pct0(feet(1).troubled, feet(1).strokes),
        num(cost(0).max(0.0), 1),
        num(cost(1).max(0.0), 1)
    );
    if feet(0).missed + feet(1).missed > t.points / 200 {
        legs += &format!(
            "; не достают мяч {} и {} раз на 100 очков",
            per100(feet(0).missed, t.points),
            per100(feet(1).missed, t.points)
        );
    }
    out.push(legs + ".");
    // reading: the swing and the spin, and what misreading them costs
    let rd = |i: usize| &pl[i].reading;
    let per = |x: f64| 100.0 * x.max(0.0) / t.points.max(1) as f64;
    let mut eyes = format!(
        "Чтение: {} угадывает по замаху, куда летит мяч, в {} ударов, {} — в {}; это даёт им в среднем {} и {} с",
        names[0],
        pct0(rd(0).toward, rd(0).strokes),
        names[1],
        pct0(rd(1).toward, rd(1).strokes),
        num(rd(0).mean_head(), 2),
        num(rd(1).mean_head(), 2)
    );
    let fooled = [per(rd(0).fooled_cost()), per(rd(1).fooled_cost())];
    let misread = [per(rd(0).misread_cost()), per(rd(1).misread_cost())];
    if fooled[0] + fooled[1] >= 0.3 {
        eyes += &format!(
            "; обманы замахом стоят им {} и {} очка из 100",
            num(fooled[0], 1),
            num(fooled[1], 1)
        );
    }
    if misread[0] + misread[1] >= 0.3 {
        eyes += &format!(
            "; неверно прочитанное вращение — {} и {}",
            num(misread[0], 1),
            num(misread[1], 1)
        );
    }
    out.push(eyes + ".");
    // tactics: the biggest change each player made in the match, and what it brought
    for i in [lead, other] {
        let c = &pl[i].choices;
        let Some(ch) = changes(c, t.points, best_of)
            .into_iter()
            .find(|x| x.per100.abs() >= 3.0)
        else {
            continue;
        };
        let (won, rest) = won_after(c, ch.d.index(), ch.arm, ch.d.arms());
        out.push(format!(
            "{} подстраивается по ходу матча: «{}: {}» — {}% в первой партии, {}% {}; после этого выбора выиграно {}% очков, после остальных — {}%.",
            names[i],
            ch.d.ru(),
            ch.d.arm_ru(ch.arm),
            num(100.0 * ch.first, 0),
            num(100.0 * ch.late, 0),
            if late_from(best_of) == 2 { "с третьей" } else { "со второй" },
            num(100.0 * won, 0),
            num(100.0 * rest, 0)
        ));
    }
    // the chain of strokes: what the outcome turns on most, and what riskier play would do
    let model = chain_model(t, best_of);
    if let Some(&(who, c, lever, slope)) = levers(&model).first() {
        let (how, more) = match lever {
            Lever::Errors => ("ошибается", "реже"),
            _ => ("выигрывает очко", "чаще"),
        };
        let r = risk(&model);
        out.push(format!(
            "Цепочка ударов: сильнее всего исход зависит от того, как часто {} {} {}: на 1 пп {} — {} пп к доле выигранных матчей. Больше риска (на каждом ударе +1 пп и выигрышей, и ошибок): {} {} пп матчей, {} {} пп.",
            how,
            names[who],
            CHAIN_AT[c],
            more,
            signed(slope.abs()),
            names[0],
            signed(r[0]),
            names[1],
            signed(r[1])
        ));
    }
    // each player's best and costliest stroke: what it wins minus what it loses
    for i in [lead, other] {
        let mut rows: Vec<(Kind, usize, i64, &StrokeStats)> = Vec::new();
        for k in KINDS.iter().skip(1) {
            for wi in 0..2 {
                let s = &pl[i].strokes[k.index()][wi];
                if s.played > 0 {
                    rows.push((*k, wi, (s.winners + s.won_next) as i64 - s.errors as i64, s));
                }
            }
        }
        rows.sort_by_key(|r| std::cmp::Reverse(r.2));
        if let (Some(b), Some(w)) = (rows.first(), rows.last()) {
            out.push(format!(
                "{}: лучший удар — {} ({} очка на 100 сверх своих ошибок: выигрышный или соперник ошибается следом в {}, ошибка в {}); самый убыточный — {} ({} на 100, ошибка в {}).",
                names[i],
                stroke_words(b.0, b.1),
                signed(100.0 * b.2 as f64 / t.points.max(1) as f64),
                pct0(b.3.winners + b.3.won_next, b.3.played),
                pct0(b.3.errors, b.3.played),
                stroke_words(w.0, w.1),
                signed(100.0 * w.2 as f64 / t.points.max(1) as f64),
                pct0(w.3.errors, w.3.played)
            ));
        }
    }
    out
}

pub fn jstr(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '\n' => o += "\\n",
            c if (c as u32) < 0x20 => o += &format!("\\u{:04x}", c as u32),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn jarr(v: &[u64]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

pub fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{:.6}", x)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    } else {
        "null".into()
    }
}

fn jstroke(s: &StrokeStats) -> String {
    format!(
        "\"played\": {}, \"errors\": {}, \"net\": {}, \"long\": {}, \"wide\": {}, \"forced\": {}, \"winners\": {}, \"won_next\": {}",
        s.played, s.errors, s.net, s.long, s.wide, s.forced, s.winners, s.won_next
    )
}

fn jplayer(p: &Player, s: &PlayerStats) -> String {
    let mut strokes = Vec::new();
    for k in KINDS.iter().skip(1) {
        for wi in 0..2 {
            let st = &s.strokes[k.index()][wi];
            if st.played > 0 {
                strokes.push(format!(
                    "{{\"kind\": {}, \"wing\": {}, {}}}",
                    jstr(k.id()),
                    jstr(if wi == 0 { "fh" } else { "bh" }),
                    jstroke(st)
                ));
            }
        }
    }
    let mut serves = Vec::new();
    for k in SERVES {
        let n = s.serve_kind_points[k.index()];
        if n > 0 {
            serves.push(format!(
                "{{\"kind\": {}, \"points\": {}, \"won\": {}, {}}}",
                jstr(k.id()),
                n,
                s.serve_kind_won[k.index()],
                jstroke(&s.serves[k.index()])
            ));
        }
    }
    let phase = |a: &[[u64; N_PHASES]; 2], i: usize| jarr(&a[i]);
    let f = &s.feet;
    let footwork = format!(
        "{{\"travel_m\": {}, \"strokes\": {}, \"moved_m\": {}, \"late\": {}, \"stretched\": {}, \
\"troubled\": {}, \"troubled_errors\": {}, \"clean_errors\": {}, \"forced\": {}, \"pivots\": {}, \"missed\": {}}}",
        jf(f.travel_mm as f64 / 1000.0),
        f.strokes,
        jf(f.moved_mm as f64 / 1000.0),
        f.late,
        f.stretched,
        f.troubled,
        f.troubled_errors,
        f.clean_errors,
        f.forced,
        f.pivots,
        f.missed
    );
    let r = &s.reading;
    let reading = format!(
        "{{\"strokes\": {}, \"errors\": {}, \"toward\": {}, \"away\": {}, \"fooled\": {}, \"fooled_errors\": {}, \
\"mean_head_s\": {}, \"mean_know_s\": {}, \"mean_misread_rps\": {}, \"misread\": {}, \"misread_errors\": {}, \"floats\": {}}}",
        r.strokes,
        r.errors,
        r.toward,
        r.away,
        r.fooled,
        r.fooled_errors,
        jf(r.mean_head()),
        jf(r.mean_know()),
        jf(r.mean_misread()),
        r.misread,
        r.misread_errors,
        r.floats
    );
    let c = &s.choices;
    let mut arms = Vec::new();
    for d in DECISIONS {
        for a in 0..d.arms() {
            if c.total(d.index(), a) > 0 {
                arms.push(format!(
                    "{{\"decision\": {}, \"arm\": {}, \"by_game\": {}, \"won\": {}, \"errors\": {}}}",
                    jstr(d.id()),
                    jstr(d.arm_id(a)),
                    jarr(&c.used[d.index()][a]),
                    c.won[d.index()][a],
                    c.errors[d.index()][a]
                ));
            }
        }
    }
    let tactics = format!(
        "{{\"tactics\": {}, \"points_by_game\": {}, \"won_by_game\": {}, \"returns_by_game\": {}, \
\"return_misread_decirps_by_game\": {}, \"choices\": [{}]}}",
        jf(p.tactics),
        jarr(&c.game_points),
        jarr(&c.game_won),
        jarr(&c.returns),
        jarr(&c.return_misread_deci),
        arms.join(", ")
    );
    format!(
        "{{\"id\": {}, \"name\": {}, \"left_handed\": {}, \"matches_won\": {}, \"games_won\": {}, \"points_won\": {}, \
\"serve\": {{\"points\": {}, \"won\": {}}}, \"receive\": {{\"points\": {}, \"won\": {}}}, \
\"won_by\": {{\"winners\": {}, \"forced_errors\": {}, \"unforced_errors\": {}, \"serve_faults\": {}}}, \
\"phases\": {{\"bounds\": [\"1-2\", \"3-4\", \"5+\"], \"served_won\": {}, \"served_lost\": {}, \"received_won\": {}, \"received_lost\": {}}}, \
\"mean_difficulty\": {}, \"lets\": {}, \"footwork\": {}, \"reading\": {}, \"tactics\": {}, \"strokes\": [{}], \"serves\": [{}]}}",
        jstr(&p.id),
        jstr(&name(p)),
        p.left_handed,
        s.matches_won,
        s.games_won,
        s.points_won,
        s.serve_points,
        s.serve_won,
        s.recv_points,
        s.recv_won,
        s.won_how[Won::Winner as usize],
        s.won_how[Won::Forced as usize],
        s.won_how[Won::Unforced as usize],
        s.won_how[Won::ServeFault as usize],
        phase(&s.phase_won, 0),
        phase(&s.phase_lost, 0),
        phase(&s.phase_won, 1),
        phase(&s.phase_lost, 1),
        jf(s.mean_difficulty()),
        s.lets,
        footwork,
        reading,
        tactics,
        strokes.join(", "),
        serves.join(", ")
    )
}

/// The JSON report.
pub fn json(t: &Totals, m: &Meta) -> String {
    let (lo, hi) = wilson(t.players[0].matches_won, t.matches);
    let mut scores = Vec::new();
    for a in 0..5 {
        for b in 0..5 {
            if t.scores[a][b] > 0 {
                scores.push(format!("\"{a}:{b}\": {}", t.scores[a][b]));
            }
        }
    }
    let (sw, sp) = t.server_won();
    format!(
        "{{\"matches\": {}, \"best_of\": {}, \"seed\": {}, \"threads\": {}, \"seconds\": {}, \
\"win_share_a\": {}, \"win_share_a_ci95\": [{}, {}], \"scores\": {{{}}}, \"games\": {}, \"points\": {}, \"strokes\": {}, \
\"mean_strokes_per_point\": {}, \"mean_time_between_contacts\": {}, \"server_won\": {}, \"receive_errors\": {}, \
\"strokes_per_point\": {}, \"ending_stroke\": {}, \"first_game_kept\": {}, \"players\": [{}, {}], \"chain\": {}}}",
        t.matches,
        m.best_of,
        m.seed,
        m.threads,
        jf(m.seconds),
        jf(share(t.players[0].matches_won, t.matches)),
        jf(lo),
        jf(hi),
        scores.join(", "),
        t.games,
        t.points,
        t.strokes,
        jf(t.mean_rally()),
        jf(t.mean_gap()),
        jf(share(sw, sp)),
        t.receive_errors,
        jarr(&t.rally),
        jarr(&t.ending),
        t.first_game_kept,
        jplayer(m.a, &t.players[0]),
        jplayer(m.b, &t.players[1]),
        jchain(t, m.best_of)
    )
}

/// The chain of strokes as JSON: each player's counts at each state (reached, won, erred),
/// and what the model makes of them.
fn jchain(t: &Totals, best_of: u32) -> String {
    let model = chain_model(t, best_of);
    let states = |i: usize| {
        let v: Vec<String> = t.players[i]
            .chain
            .iter()
            .map(|k| format!("[{}, {}, {}]", k[0], k[1], k[2]))
            .collect();
        format!("[{}]", v.join(", "))
    };
    let (q, r) = model.serve_receive();
    let lev: Vec<String> = levers(&model)
        .iter()
        .map(|&(who, c, lever, slope)| {
            format!(
                "{{\"player\": {who}, \"state\": {c}, \"lever\": \"{}\", \"matches_per_point\": {}}}",
                match lever {
                    Lever::Errors => "errors",
                    Lever::Winners => "winners",
                    Lever::Risk => "risk",
                },
                jf(slope)
            )
        })
        .collect();
    let rk = risk(&model);
    format!(
        "{{\"states\": [{}, {}], \"serve_won_a\": {}, \"receive_won_a\": {}, \"match_share_a\": {}, \"risk\": [{}, {}], \"levers\": [{}]}}",
        states(0),
        states(1),
        jf(q),
        jf(r),
        jf(model.matches()),
        jf(rk[0]),
        jf(rk[1]),
        lev.join(", ")
    )
}

/// One stroke in words.
pub fn describe(s: &crate::rally::Shot, names: &[String; 2]) -> String {
    let who = &names[s.by];
    let drop = s
        .situation
        .is_some_and(|x| x != crate::player::Situation::Short)
        && s.arm == Some(crate::tactics::DROP as u8)
        && s.kind == crate::strokes::Kind::Push;
    let what = match s.serve {
        Some(k) => match s.tech {
            Some(how) => format!("подача {}, {}", how.ru(), k.ru()),
            None => format!("подача {}", k.ru()),
        },
        None if drop => format!("укороченный {}", s.wing.ru()),
        None => format!("{} {}", s.kind.ru(), s.wing.ru()),
    };
    if s.outcome == crate::rally::Outcome::Missed {
        return format!(
            "{who}: не достаёт мяч (пробежал {} м, не хватило {} см)",
            num(s.moved, 1),
            num(100.0 * (s.stretch - crate::body::REACH).max(0.01), 0)
        );
    }
    let mut parts = Vec::new();
    if let Some(sit) = s.situation {
        parts.push(format!(
            "мяч {}, через {} с, сложность {}",
            sit.ru(),
            num(s.time, 2),
            num(s.difficulty, 1)
        ));
    }
    if s.n > 1 && s.moved >= 0.05 {
        parts.push(format!("сместился на {} м", num(s.moved, 1)));
    }
    if s.pivot {
        parts.push("с обходом слева".into());
    }
    if s.late >= 0.03 {
        parts.push(format!("опоздал на {} с", num(s.late, 2)));
    }
    if s.stretch >= 0.05 {
        parts.push(format!("тянулся на {} м", num(s.stretch, 1)));
    }
    if s.forced {
        parts.push("вынужденно".into());
    }
    match s.tempo {
        Some(0) => parts.push("осторожно".into()),
        Some(2) => parts.push("с риском".into()),
        _ => {}
    }
    if s.fooled {
        parts.push("обманут замахом".into());
    } else if s.head >= 0.1 {
        parts.push(format!("прочитал замах, выиграл {} с", num(s.head, 2)));
    } else if s.lean < 0 && s.head <= -0.02 {
        parts.push("не угадал направление".into());
    }
    if s.misread.abs() >= 5.0 {
        parts.push(format!(
            "ошибся во вращении на {} об/с",
            num(s.misread.abs(), 0)
        ));
    }
    if s.float {
        parts.push("без вращения".into());
    }
    let mut ball = String::new();
    if let Some(b) = s.ball_out {
        let (top, side) = crate::physics::spin_parts(b.v, b.w);
        let spin = if top >= 0.0 {
            format!("верхнее {}", num(top, 0))
        } else {
            format!("нижнее {}", num(-top, 0))
        };
        ball = format!("{} м/с, {spin}", num(b.v.length(), 1));
        if side.abs() >= 10.0 {
            ball += &format!(", боковое {}", num(side.abs(), 0));
        }
        ball += " об/с";
        if let Some(c) = s.clearance.filter(|c| *c > -0.02) {
            ball += &format!(", над сеткой {} см", num(100.0 * c.max(0.0), 0));
        }
    }
    let head = if parts.is_empty() {
        what
    } else {
        format!("{what} ({})", parts.join(", "))
    };
    if s.outcome == crate::rally::Outcome::Whiff {
        return format!("{who}: {head}: промахнулся по мячу");
    }
    if ball.is_empty() {
        return format!("{who}: {head} → {}", s.outcome.ru());
    }
    format!("{who}: {head}: {ball} → {}", s.outcome.ru())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn russian_plurals() {
        assert_eq!(plural(1, "матч", "матча", "матчей"), "матч");
        assert_eq!(plural(3, "матч", "матча", "матчей"), "матча");
        assert_eq!(plural(11, "матч", "матча", "матчей"), "матчей");
        assert_eq!(plural(1000, "матч", "матча", "матчей"), "матчей");
        assert_eq!(plural(22, "матч", "матча", "матчей"), "матча");
    }

    #[test]
    fn the_first_game_winner_keeps_the_match_as_independent_games_say() {
        // between even players: 11/16 of matches of five games, 21/32 of seven
        let mut t = Totals {
            games: 100,
            ..Default::default()
        };
        t.players[0].games_won = 50;
        assert!((first_game_kept_if_independent(&t, 5) - 0.6875).abs() < 1e-12);
        assert!((first_game_kept_if_independent(&t, 7) - 0.65625).abs() < 1e-12);
        assert!((first_game_kept_if_independent(&t, 1) - 1.0).abs() < 1e-12);
        // between unequal players the first game mostly goes to the stronger one, who keeps the match
        t.players[0].games_won = 70;
        assert!(first_game_kept_if_independent(&t, 5) > 0.6875);
    }

    #[test]
    fn json_strings_are_escaped() {
        assert_eq!(jstr("a\"b\\c"), "\"a\\\"b\\\\c\"");
        assert_eq!(jf(0.5), "0.5");
        assert_eq!(jf(2.0), "2");
    }
}
