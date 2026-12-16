//! ttsim: plays table tennis matches between made-up player types and reports who wins in
//! the long run, and why.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use ttsim::archetypes;
use ttsim::lost;
use ttsim::matchplay::MatchRecord;
use ttsim::physics::{TWO_PI, spin_parts};
use ttsim::player::Player;
use ttsim::rally::{Outcome, Point, Shot};
use ttsim::report::{self, Meta, describe, num, plural};
use ttsim::rules::Game;
use ttsim::series::{self, Config};
use ttsim::tactics::Decision;
use ttsim::whatif;

const USAGE: &str = "\
ttsim — симулятор матчей по настольному теннису

  ttsim list                          типажи игроков
  ttsim point A B [--points 5]        несколько очков удар за ударом
  ttsim match A B [-v]                один матч (с -v — каждое очко)
  ttsim series A B [-n 1000]          серия матчей и отчёт: кто выигрывает и почему
  ttsim table [-n 1000] [ID ...]      круговой турнир типажей
  ttsim whatif A B [-n 1000]          что решает матч: чего стоит каждое умение игроков,
                                      на одних и тех же матчах
  ttsim lost A B [-n 1000]            как чаще всего проигрываются очки, с примером каждого способа
  ttsim replay A B [--match N]        3D-повтор матча в браузере: страница HTML
  ttsim serve [--port 8000]           симулятор в браузере: игроки, их умения, матчи и серии,
                                      очки в 3D

Игрок — id из списка, с «:left» — левша (например forehand:left).
Общие параметры:
  -n, --matches N    матчей в серии или на пару (по умолчанию 1000)
  --seed S           зерно случайности (по умолчанию 1); тот же сид — тот же результат
  --best-of K        матч до K/2+1 побед в партиях: 1, 3, 5 или 7 (по умолчанию 5)
  --threads T        потоков (по умолчанию все ядра)
  --json             отчёт в JSON
  --shots FILE.csv   (series) записать каждый удар серии в CSV
  --tune k=v,...     поменять настройки модели, например --tune k_read=0,sigma_scale=1.2
                     (что они значат — в README и src/rally.rs, Tuning)
  --change ИЗМ       (whatif) свои эксперименты вместо умений: «a.reaction=0.2,b.tactics=0»
                     — одно, через «;» — несколько; поля игрока и настройки — в README
  --player a|b       (lost) только первый или только второй игрок
  --show K           (lost) сколько способов показать (по умолчанию 3, для одного игрока 5)
  --match N          (replay) N-й матч серии с этим сидом (по умолчанию 1, как ttsim match)
  --points СПИСОК    (replay) какие очки матча показать, например 1-5,9 (по умолчанию все)
  -o, --out FILE     (replay) куда записать: .html — страница с повтором, .json — данные
  --replay FILE      (point, lost) записать показанные очки как 3D-повтор, .html или .json
  --port P           (serve) порт на localhost (по умолчанию 8000)
  --dir DIR          (serve) откуда брать страницу (по умолчанию viewer/app проекта)";

struct Args {
    pos: Vec<String>,
    opts: BTreeMap<String, String>,
    flags: Vec<String>,
}

impl Args {
    fn num<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.opts.get(key) {
            Some(v) => v.parse().map_err(|_| format!("--{key}: не число «{v}»")),
            None => Ok(default),
        }
    }

    fn flag(&self, f: &str) -> bool {
        self.flags.iter().any(|x| x == f)
    }
}

fn parse(args: &[String]) -> Result<Args, String> {
    const WITH_VALUE: [&str; 15] = [
        "matches", "seed", "best-of", "threads", "shots", "points", "tune", "change", "player",
        "show", "match", "out", "replay", "port", "dir",
    ];
    const FLAGS: [&str; 5] = ["json", "verbose", "v", "help", "h"];
    let mut a = Args {
        pos: vec![],
        opts: BTreeMap::new(),
        flags: vec![],
    };
    let mut i = 0;
    while i < args.len() {
        let s = &args[i];
        let key = s
            .strip_prefix("--")
            .or_else(|| s.strip_prefix('-').filter(|k| k.chars().count() == 1));
        if let Some(k) = key {
            let (k, inline) = match k.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (k.to_string(), None),
            };
            let k = match k.as_str() {
                "n" => "matches".to_string(),
                "o" => "out".to_string(),
                _ => k,
            };
            if WITH_VALUE.contains(&k.as_str()) {
                let v = match inline {
                    Some(v) => v,
                    None => {
                        i += 1;
                        args.get(i)
                            .cloned()
                            .ok_or(format!("--{k}: нужно значение"))?
                    }
                };
                a.opts.insert(k, v);
            } else if FLAGS.contains(&k.as_str()) {
                a.flags.push(k);
            } else {
                return Err(format!("неизвестный параметр «{s}»"));
            }
        } else {
            a.pos.push(s.clone());
        }
        i += 1;
    }
    Ok(a)
}

fn player(spec: &str) -> Result<Player, String> {
    let (id, modifier) = spec.split_once(':').unwrap_or((spec, ""));
    let mut p =
        archetypes::by_id(id).ok_or_else(|| format!("нет игрока «{id}»; список: ttsim list"))?;
    match modifier {
        "" => {}
        "left" | "l" | "левша" => p.left_handed = true,
        m => return Err(format!("«{m}»: после двоеточия бывает только left")),
    }
    Ok(p)
}

fn two_players(a: &Args) -> Result<(Player, Player), String> {
    match a.pos.as_slice() {
        [x, y] => Ok((player(x)?, player(y)?)),
        _ => Err("нужно два игрока, например: allround chopper".into()),
    }
}

fn config(a: &Args, matches: usize) -> Result<Config, String> {
    let mut c = Config {
        matches: a.num("matches", matches)?,
        seed: a.num("seed", 1)?,
        best_of: a.num("best-of", 5)?,
        ..Default::default()
    };
    c.threads = a.num("threads", c.threads)?;
    if ![1, 3, 5, 7].contains(&c.best_of) {
        return Err("--best-of: 1, 3, 5 или 7".into());
    }
    if c.matches == 0 {
        return Err("--matches: хотя бы 1".into());
    }
    if let Some(t) = a.opts.get("tune") {
        c.tuning.apply(t).map_err(|e| format!("--tune: {e}"))?;
    }
    Ok(c)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_default();
    let result = parse(args.get(1..).unwrap_or(&[])).and_then(|a| {
        if a.flag("help") || a.flag("h") {
            println!("{USAGE}");
            return Ok(());
        }
        match cmd.as_str() {
            "list" => list(),
            "point" => points(&a),
            "match" => one_match(&a),
            "series" => series_cmd(&a),
            "table" => table(&a),
            "whatif" => whatif_cmd(&a),
            "lost" => lost_cmd(&a),
            "replay" => replay_cmd(&a),
            "serve" => serve_cmd(&a),
            "" | "help" | "-h" | "--help" => {
                println!("{USAGE}");
                Ok(())
            }
            c => Err(format!("неизвестная команда «{c}»\n\n{USAGE}")),
        }
    });
    if let Err(e) = result {
        eprintln!("ttsim: {e}");
        std::process::exit(2);
    }
}

fn list() -> Result<(), String> {
    println!("Типажи (id — имя: стиль)\n");
    for p in archetypes::all() {
        println!("  {:<11} {} — {}", p.id, p.name, p.style);
        println!(
            "  {:<11} от стола {} м · агрессия {} · риск {} · надёжность ×{}{}",
            "",
            num(p.distance, 1),
            num(p.aggression, 2),
            num(p.risk, 2),
            num(1.0 / p.consistency, 2),
            if p.rubbers[1].grips() {
                ""
            } else {
                " · слева длинные шипы"
            }
        );
        println!(
            "  {:<11} реакция {} с · скорость {} м/с · разгон {} м/с²",
            "",
            num(p.reaction, 2),
            num(p.move_speed, 1),
            num(p.accel, 1)
        );
        println!(
            "  {:<11} чтение замаха {} · чтение вращения {} · маскировка {} · тактика {}",
            "",
            num(p.anticipation, 2),
            num(p.spin_reading, 2),
            num(p.disguise, 2),
            num(p.tactics, 2)
        );
    }
    println!("\nЛевша: добавьте «:left», например forehand:left.");
    Ok(())
}

fn points(a: &Args) -> Result<(), String> {
    let (pa, pb) = two_players(a)?;
    let cfg = config(a, 1)?;
    let n: usize = a.num("points", 5)?;
    let names = [report::name(&pa), report::name(&pb)];
    let mut rng = ttsim::rng::Rng::stream(cfg.seed, 0);
    let mut sides = ttsim::rally::sides(&pa, &pb, &cfg.tuning);
    let replay = a.opts.get("replay");
    if replay.is_some() {
        for s in &mut sides {
            s.record();
        }
    }
    let mut played: Vec<(Point, [u32; 2], [u32; 2], usize)> = Vec::new();
    let mut game = Game::new(0);
    let mut games = [0u32; 2];
    for k in 0..n {
        if let Some(w) = game.winner() {
            games[w] += 1;
            game = Game::new(1 - game.first_server);
        }
        let server = game.server();
        let score = game.points;
        let p = ttsim::rally::play_point(
            &mut sides,
            server,
            &cfg.tuning,
            &mut rng,
            ttsim::luck::Layout::Seq,
        );
        game.add(p.winner);
        let strokes = ttsim::stats::strokes_played(&p);
        println!(
            "Очко {} — подаёт {}{}. Выиграл {} ({} {}), счёт {}:{}",
            k + 1,
            names[server],
            if p.lets > 0 {
                format!(" (переподач: {})", p.lets)
            } else {
                String::new()
            },
            names[p.winner],
            strokes,
            plural(strokes as u64, "удар", "удара", "ударов"),
            game.points[0],
            game.points[1]
        );
        for s in &p.shots {
            println!("  {:>2}. {}", s.n, describe(s, &names));
        }
        println!(
            "      За очко пробежали: {} — {} м, {} — {} м",
            names[0],
            num(p.travel[0], 1),
            names[1],
            num(p.travel[1], 1)
        );
        println!();
        if replay.is_some() {
            played.push((p, score, games, k));
        }
    }
    if let Some(out) = replay {
        let clips: Vec<_> = played
            .iter()
            .map(|(p, score, games, k)| {
                let label = format!(
                    "Очко {}, {}:{}, подаёт {}",
                    k + 1,
                    score[0],
                    score[1],
                    names[p.server]
                );
                let game_no = (games[0] + games[1] + 1) as usize;
                ttsim::replay::clip(p, label, 1, game_no, *score, *games, &names)
            })
            .collect();
        write_replay(out, [&pa, &pb], &names, cfg.best_of, &clips)?;
    }
    Ok(())
}

fn one_match(a: &Args) -> Result<(), String> {
    let (pa, pb) = two_players(a)?;
    let cfg = config(a, 1)?;
    let names = [report::name(&pa), report::name(&pb)];
    let verbose = a.flag("v") || a.flag("verbose");
    let mut log: Vec<(usize, Point)> = Vec::new();
    let m = series::one_match(&pa, &pb, &cfg, 0, &mut |g, p| log.push((g, p.clone())));
    let sc = m.score();
    println!(
        "{} — {}: {}:{} (сид {})",
        names[0], names[1], sc[0], sc[1], cfg.seed
    );
    println!(
        "Партии: {}",
        m.games
            .iter()
            .map(|g| format!("{}:{}", g[0], g[1]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut serve = [[0u32; 2]; 2];
    let mut longest = 0;
    for (_, p) in &log {
        serve[p.server][0] += 1;
        if p.winner == p.server {
            serve[p.server][1] += 1;
        }
        longest = longest.max(ttsim::stats::strokes_played(p));
    }
    for i in 0..2 {
        println!(
            "{}: выиграл {} из {} очков на своей подаче",
            names[i], serve[i][1], serve[i][0]
        );
    }
    let strokes: usize = log
        .iter()
        .map(|(_, p)| ttsim::stats::strokes_played(p))
        .sum();
    println!(
        "В среднем {} удара за очко, самый длинный розыгрыш — {} {}",
        num(strokes as f64 / log.len().max(1) as f64, 1),
        longest,
        plural(longest as u64, "удар", "удара", "ударов")
    );
    if verbose {
        let mut game = usize::MAX;
        let mut score = [0u32; 2];
        for (g, p) in &log {
            if *g != game {
                game = *g;
                score = [0, 0];
                println!("\nПартия {}", g + 1);
            }
            score[p.winner] += 1;
            let last = p
                .shots
                .iter()
                .rev()
                .find(|s| s.outcome != Outcome::Missed)
                .unwrap_or(&p.shots[0]);
            let stroke = if last.serve.is_some() {
                "подача".to_string()
            } else {
                format!("{} {}", last.kind.ru(), last.wing.ru())
            };
            let how = if last.outcome.is_error() {
                format!("{} — {stroke} {}", names[last.by], last.outcome.ru())
            } else {
                format!("{} — {stroke}, выигрышный", names[last.by])
            };
            let n = ttsim::stats::strokes_played(p);
            println!(
                "  {:>2}:{:<2} подаёт {}, {} {}: {}",
                score[0],
                score[1],
                names[p.server],
                n,
                plural(n as u64, "удар", "удара", "ударов"),
                how
            );
        }
    }
    Ok(())
}

/// Writes the strokes of a series as CSV, in the order of the matches.
struct ShotLog {
    next: usize,
    waiting: BTreeMap<usize, String>,
    out: BufWriter<File>,
}

const CSV_HEAD: &str = "match,game,point,server,winner,stroke,by,kind,wing,serve,tech,situation,outcome,difficulty,effort,sigma_deg,time_s,t_s,\
in_speed,in_spin_rps,out_speed,out_top_rps,out_side_rps,face_speed,x,y,z,target_x,target_y,land_x,land_y,clearance,\
aim_speed,aim_top_rps,body_x,body_y,moved_m,late_s,stretch_m,forced,pivot,\
read,lean,fooled,head_s,know_s,misread_rps,float,choice,place,tempo";

/// The choice a stroke came from, as an id: its serve, or its arm among the strokes for its
/// ball (the drop shot among them).
fn choice_id(s: &Shot) -> &'static str {
    match (s.serve, s.situation, s.arm) {
        (Some(k), _, _) => k.id(),
        (None, Some(sit), Some(a)) => Decision::of(sit).arm_id(a as usize),
        _ => "",
    }
}

fn csv_rows(i: usize, pts: &[(usize, Point)]) -> String {
    let mut o = String::new();
    let f = |x: Option<f64>| x.map(|v| format!("{v:.4}")).unwrap_or_default();
    for (k, (g, p)) in pts.iter().enumerate() {
        for s in &p.shots {
            let (in_speed, in_spin) = s
                .ball_in
                .map(|b| (Some(b.v.length()), Some(b.w.length() / TWO_PI)))
                .unwrap_or((None, None));
            let (out_speed, top, side) = s
                .ball_out
                .map(|b| {
                    let (t, sd) = spin_parts(b.v, b.w);
                    (Some(b.v.length()), Some(t), Some(sd))
                })
                .unwrap_or((None, None, None));
            let at = s.ball_out.map(|b| b.p);
            let (aim_speed, aim_top) = s
                .aimed
                .map(|b| (Some(b.v.length()), Some(spin_parts(b.v, b.w).0)))
                .unwrap_or((None, None));
            o += &format!(
                "{i},{g},{k},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{},{:.3},{},{},{:.3},{:.3},{:.2},{},{},{},{}\n",
                p.server,
                p.winner,
                s.n,
                s.by,
                s.kind.id(),
                s.wing.id(),
                s.serve.map(|x| x.id()).unwrap_or(""),
                s.tech.map(|x| x.id()).unwrap_or(""),
                s.situation.map(|x| x.id()).unwrap_or(""),
                s.outcome.id(),
                s.difficulty,
                s.effort,
                s.sigma,
                s.time,
                s.t,
                f(in_speed),
                f(in_spin),
                f(out_speed),
                f(top),
                f(side),
                s.face_speed,
                f(at.map(|p| p.x)),
                f(at.map(|p| p.y)),
                f(at.map(|p| p.z)),
                f(s.target.map(|p| p.x)),
                f(s.target.map(|p| p.y)),
                f(s.land.map(|p| p.x)),
                f(s.land.map(|p| p.y)),
                f(s.clearance),
                f(aim_speed),
                f(aim_top),
                f(s.body.map(|p| p.x)),
                f(s.body.map(|p| p.y)),
                s.moved,
                s.late,
                s.stretch,
                s.forced as u8,
                s.pivot as u8,
                s.read,
                s.lean,
                s.fooled as u8,
                s.head,
                s.know,
                s.misread,
                s.float as u8,
                choice_id(s),
                s.place
                    .map(|x| Decision::Place.arm_id(x as usize))
                    .unwrap_or(""),
                s.tempo
                    .map(|x| Decision::Tempo.arm_id(x as usize))
                    .unwrap_or("")
            );
        }
    }
    o
}

fn series_cmd(a: &Args) -> Result<(), String> {
    let (pa, pb) = two_players(a)?;
    let cfg = config(a, 1000)?;
    let log = match a.opts.get("shots") {
        Some(path) => {
            let mut out = BufWriter::new(File::create(path).map_err(|e| format!("{path}: {e}"))?);
            writeln!(out, "{CSV_HEAD}").map_err(|e| e.to_string())?;
            Some(Mutex::new(ShotLog {
                next: 0,
                waiting: BTreeMap::new(),
                out,
            }))
        }
        None => None,
    };
    let write = |i: usize, _: &MatchRecord, pts: &[(usize, Point)]| {
        let Some(log) = &log else { return };
        let rows = csv_rows(i, pts);
        let mut guard = log.lock().unwrap();
        let l = &mut *guard;
        l.waiting.insert(i, rows);
        while let Some(r) = l.waiting.remove(&l.next) {
            let _ = l.out.write_all(r.as_bytes());
            l.next += 1;
        }
    };
    let t0 = Instant::now();
    let each: Option<&series::OnMatch<'_>> = if log.is_some() { Some(&write) } else { None };
    let tot = series::run(&pa, &pb, &cfg, each);
    let seconds = t0.elapsed().as_secs_f64();
    if let Some(log) = &log {
        log.lock().unwrap().out.flush().map_err(|e| e.to_string())?;
    }
    let meta = Meta {
        a: &pa,
        b: &pb,
        best_of: cfg.best_of,
        seed: cfg.seed,
        threads: cfg.threads,
        seconds,
    };
    if a.flag("json") {
        println!("{}", report::json(&tot, &meta));
    } else {
        print!("{}", report::text(&tot, &meta));
        if let Some(path) = a.opts.get("shots") {
            println!("\nУдары записаны в {path}: строка на удар, колонки описаны в README.");
        }
        let (x, y) = (&a.pos[0], &a.pos[1]);
        println!(
            "\nДальше: `ttsim whatif {x} {y}` — чего стоит каждое умение игроков; `ttsim lost {x} {y}` — как чаще всего проигрываются очки, с примерами."
        );
    }
    Ok(())
}

fn table(a: &Args) -> Result<(), String> {
    let players: Vec<Player> = if a.pos.is_empty() {
        archetypes::all()
    } else {
        a.pos.iter().map(|s| player(s)).collect::<Result<_, _>>()?
    };
    if players.len() < 2 {
        return Err("нужно хотя бы два игрока".into());
    }
    let cfg = config(a, 1000)?;
    let n = players.len();
    // share of matches and of points the row player won against the column player
    let mut wins = vec![vec![f64::NAN; n]; n];
    let mut pts = vec![vec![f64::NAN; n]; n];
    let mut rally = vec![vec![f64::NAN; n]; n];
    let t0 = Instant::now();
    let pairs = n * (n - 1) / 2;
    let mut done = 0;
    for i in 0..n {
        for j in i + 1..n {
            let t = series::run(&players[i], &players[j], &cfg, None);
            let w = t.players[0].matches_won as f64 / t.matches as f64;
            let p = t.players[0].points_won as f64 / t.points as f64;
            wins[i][j] = w;
            wins[j][i] = 1.0 - w;
            pts[i][j] = p;
            pts[j][i] = 1.0 - p;
            rally[i][j] = t.mean_rally();
            rally[j][i] = t.mean_rally();
            done += 1;
            eprint!(
                "\r{done}/{pairs} пар, {} с   ",
                num(t0.elapsed().as_secs_f64(), 0)
            );
        }
    }
    eprintln!();
    let mean = |m: &Vec<Vec<f64>>, i: usize| -> f64 {
        (0..n).filter(|&j| j != i).map(|j| m[i][j]).sum::<f64>() / (n - 1) as f64
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| mean(&wins, y).total_cmp(&mean(&wins, x)));
    if a.flag("json") {
        let row = |m: &Vec<Vec<f64>>, i: usize| {
            format!(
                "[{}]",
                (0..n)
                    .map(|j| if i == j {
                        "null".to_string()
                    } else {
                        format!("{:.4}", m[i][j])
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let ids: Vec<String> = players
            .iter()
            .map(|p| format!("\"{}{}\"", p.id, if p.left_handed { ":left" } else { "" }))
            .collect();
        println!(
            "{{\"matches_per_pair\": {}, \"best_of\": {}, \"seed\": {}, \"players\": [{}], \"win_share\": [{}], \"point_share\": [{}], \"mean_strokes\": [{}]}}",
            cfg.matches,
            cfg.best_of,
            cfg.seed,
            ids.join(", "),
            (0..n).map(|i| row(&wins, i)).collect::<Vec<_>>().join(", "),
            (0..n).map(|i| row(&pts, i)).collect::<Vec<_>>().join(", "),
            (0..n)
                .map(|i| row(&rally, i))
                .collect::<Vec<_>>()
                .join(", ")
        );
        return Ok(());
    }
    let names: Vec<String> = players.iter().map(report::name).collect();
    let w = names.iter().map(|s| s.chars().count()).max().unwrap_or(10) + 5;
    println!(
        "Круговой турнир: каждая пара — {} {} до {} побед в партиях (сид {}, {} с)\n",
        cfg.matches,
        plural(cfg.matches as u64, "матч", "матча", "матчей"),
        cfg.best_of / 2 + 1,
        cfg.seed,
        num(t0.elapsed().as_secs_f64(), 0)
    );
    println!("Доля побед игрока в строке над игроком в столбце:\n");
    let mut head = format!("{:w$}", "");
    for k in 0..n {
        head += &format!("{:>7}", k + 1);
    }
    println!("{head}   в среднем");
    for (r, &i) in order.iter().enumerate() {
        let label = format!("{} {}", r + 1, names[i]);
        let mut line = format!(
            "{label}{}",
            " ".repeat(w.saturating_sub(label.chars().count()))
        );
        for &j in &order {
            line += &if i == j {
                format!("{:>7}", "—")
            } else {
                format!("{:>7}", num(100.0 * wins[i][j], 1))
            };
        }
        println!("{line}   {}%", num(100.0 * mean(&wins, i), 1));
    }
    println!("\nДоля выигранных очков (видно, насколько близки силы):\n");
    println!("{head}");
    for (r, &i) in order.iter().enumerate() {
        let label = format!("{} {}", r + 1, names[i]);
        let mut line = format!(
            "{label}{}",
            " ".repeat(w.saturating_sub(label.chars().count()))
        );
        for &j in &order {
            line += &if i == j {
                format!("{:>7}", "—")
            } else {
                format!("{:>7}", num(100.0 * pts[i][j], 1))
            };
        }
        println!("{line}");
    }
    println!("\nСредняя длина розыгрыша, ударов:\n");
    println!("{head}");
    for (r, &i) in order.iter().enumerate() {
        let label = format!("{} {}", r + 1, names[i]);
        let mut line = format!(
            "{label}{}",
            " ".repeat(w.saturating_sub(label.chars().count()))
        );
        for &j in &order {
            line += &if i == j {
                format!("{:>7}", "—")
            } else {
                format!("{:>7}", num(rally[i][j], 1))
            };
        }
        println!("{line}");
    }
    println!("\nПочему кто-то выигрывает у конкретного соперника — смотрите `ttsim series A B`.");
    Ok(())
}

fn whatif_cmd(a: &Args) -> Result<(), String> {
    let (pa, pb) = two_players(a)?;
    let cfg = config(a, 1000)?;
    if cfg.matches < 2 {
        return Err("--matches: для сравнения нужно хотя бы 2 матча".into());
    }
    let exps = match a.opts.get("change") {
        Some(spec) => {
            whatif::given(&pa, &pb, &cfg.tuning, spec).map_err(|e| format!("--change: {e}"))?
        }
        None => whatif::experiments(&pa, &pb, &cfg.tuning),
    };
    let t0 = Instant::now();
    let shown = AtomicUsize::new(0);
    let series = exps.len() + 1;
    let progress = |done: usize, total: usize| {
        let pct = done * 100 / total;
        if shown.fetch_max(pct + 1, Ordering::Relaxed) <= pct {
            eprint!(
                "\r{series} {} по {} {} · {pct}% · {} с   ",
                plural(series as u64, "серия", "серии", "серий"),
                cfg.matches,
                plural(cfg.matches as u64, "матчу", "матча", "матчей"),
                num(t0.elapsed().as_secs_f64(), 0)
            );
        }
    };
    let runs = whatif::run(&pa, &pb, &cfg, &exps, &progress);
    eprintln!();
    let study = whatif::Study {
        a: &pa,
        b: &pb,
        cfg: &cfg,
        exps: &exps,
        runs: &runs,
        seconds: t0.elapsed().as_secs_f64(),
    };
    if a.flag("json") {
        println!("{}", whatif::json(&study));
    } else {
        print!("{}", whatif::text(&study));
    }
    Ok(())
}

/// The first letter in capitals.
fn cap(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

fn lost_cmd(a: &Args) -> Result<(), String> {
    let (pa, pb) = two_players(a)?;
    let cfg = config(a, 1000)?;
    let names = [report::name(&pa), report::name(&pb)];
    let who: Vec<usize> = match a.opts.get("player").map(String::as_str) {
        None => vec![0, 1],
        Some("a" | "1") => vec![0],
        Some("b" | "2") => vec![1],
        Some(x) => {
            return Err(format!(
                "--player: a или b (первый или второй игрок), а не «{x}»"
            ));
        }
    };
    let show: usize = a.num("show", if who.len() == 1 { 5 } else { 3 })?;
    let t0 = Instant::now();
    let kept = Mutex::new(Vec::new());
    let winner_d = cfg.tuning.winner_d;
    let each = |i: usize, _: &MatchRecord, pts: &[(usize, Point)]| {
        let mut v: Vec<lost::Kept> = pts
            .iter()
            .enumerate()
            .map(|(k, (_, p))| (i, k, lost::classify(p, winner_d)))
            .collect();
        kept.lock().unwrap().append(&mut v);
    };
    let tot = series::run(&pa, &pb, &cfg, Some(&each));
    let mut all = kept.into_inner().unwrap();
    // the typical points are played again with the bodies recorded, for a replay
    let shown = Config {
        record: a.opts.contains_key("replay"),
        ..cfg.clone()
    };
    let mut reel: Vec<Shown> = Vec::new();
    all.sort_by_key(|k| (k.0, k.1));
    println!("Как проигрываются очки: {} — {}", names[0], names[1]);
    println!(
        "{} {} до {} побед в партиях · сид {} · {} с",
        tot.matches,
        plural(tot.matches, "матч", "матча", "матчей"),
        cfg.best_of / 2 + 1,
        cfg.seed,
        num(t0.elapsed().as_secs_f64(), 1)
    );
    let pct0 = |x: f64| format!("{}%", num(100.0 * x, 0));
    for &i in &who {
        let ways = lost::ways(&all, i);
        let other = lost::ways(&all, 1 - i);
        let count = |w: &[lost::Way]| w.iter().map(|x| x.points.len()).sum::<usize>();
        let (mine, theirs) = (count(&ways), count(&other));
        println!(
            "\n{} проигрывает {} очков: {} из {}. Чаще всего так:",
            names[i],
            report::pct(mine as u64, tot.points),
            mine,
            tot.points
        );
        for (r, w) in ways.iter().take(show).enumerate() {
            let same = other
                .iter()
                .find(|x| x.loss == w.loss)
                .map_or(0, |x| x.points.len());
            println!(
                "\n  {}. {} — {} проигранных очков (у соперника так — {})",
                r + 1,
                cap(&w.loss.ru()),
                report::pct(w.points.len() as u64, mine as u64),
                report::pct(same as u64, theirs as u64)
            );
            let mut parts = Vec::new();
            let serve_only = matches!(w.loss, lost::Loss::ServeFault(_))
                || matches!(w.loss, lost::Loss::Beaten { serve: Some(_), .. });
            if !serve_only {
                parts.push(format!("на своей подаче {}", pct0(w.share(|l| l.served))));
                parts.push(format!(
                    "в розыгрыше 1–2 удара {}, 3–4 удара {}, 5 и больше {}",
                    pct0(w.share(|l| ttsim::stats::phase(l.strokes) == 0)),
                    pct0(w.share(|l| ttsim::stats::phase(l.strokes) == 1)),
                    pct0(w.share(|l| ttsim::stats::phase(l.strokes) == 2))
                ));
            }
            if w.loss.own_stroke() {
                parts.push(format!(
                    "опоздание {}, на вытянутой руке {}, обманный замах {}, непрочитанное вращение {}, вынужденный удар {}, без этих помех {}",
                    pct0(w.share(|l| l.cause.late)),
                    pct0(w.share(|l| l.cause.stretched)),
                    pct0(w.share(|l| l.cause.fooled)),
                    pct0(w.share(|l| l.cause.misread)),
                    pct0(w.share(|l| l.cause.forced)),
                    pct0(w.share(|l| l.cause == lost::Cause::default()))
                ));
            }
            if matches!(
                w.loss,
                lost::Loss::Beaten {
                    how: lost::Beaten::Unreached,
                    ..
                }
            ) {
                let lacked: f64 =
                    w.points.iter().map(|k| k.2.difficulty).sum::<f64>() / w.points.len() as f64;
                parts.push(format!(
                    "до мяча не хватало в среднем {} см",
                    num(100.0 * lacked, 0)
                ));
            }
            if !parts.is_empty() {
                println!("     {}.", cap(&parts.join("; ")));
            }
            // the typical point, played again from its match's seed
            let (m, k, _) = w.typical();
            let mut log: Vec<(usize, Point)> = Vec::new();
            series::one_match(&pa, &pb, &shown, m, &mut |g, p| log.push((g, p.clone())));
            let (g, p) = &log[k];
            let (score, games) = ttsim::replay::score_before(&log, k);
            if shown.record {
                let label = format!("{}: {}", names[i], w.loss.ru());
                reel.push(Shown {
                    label,
                    match_no: m + 1,
                    game_no: g + 1,
                    score,
                    games,
                    point: p.clone(),
                });
            }
            println!(
                "     Типичное очко — матч {}, партия {}, при счёте {}:{}, подаёт {}:",
                m + 1,
                g + 1,
                score[0],
                score[1],
                names[p.server]
            );
            let from = p.shots.len().saturating_sub(6);
            if from > 0 {
                println!(
                    "        … {} {} до этого",
                    from,
                    plural(from as u64, "удар", "удара", "ударов")
                );
            }
            for s in &p.shots[from..] {
                println!("       {:>2}. {}", s.n, describe(s, &names));
            }
        }
    }
    println!(
        "\nТипичное очко — то, что ближе всех к середине своего способа по длине розыгрыша и сложности последнего мяча; счёт — в порядке игроков в заголовке; матч N — N-й матч серии с этим сидом, он всегда тот же."
    );
    if let Some(out) = a.opts.get("replay") {
        let clips: Vec<_> = reel
            .iter()
            .map(|r| {
                ttsim::replay::clip(
                    &r.point,
                    r.label.clone(),
                    r.match_no,
                    r.game_no,
                    r.score,
                    r.games,
                    &names,
                )
            })
            .collect();
        write_replay(out, [&pa, &pb], &names, cfg.best_of, &clips)?;
    }
    Ok(())
}

/// A point shown as an example, kept for a replay.
struct Shown {
    label: String,
    match_no: usize,
    game_no: usize,
    score: [u32; 2],
    games: [u32; 2],
    point: Point,
}

/// The points and the games each player had before point k of a match.
/// Writes a replay: a page to open in a browser, or the data alone for a .json file.
fn write_replay(
    out: &str,
    players: [&Player; 2],
    names: &[String; 2],
    best_of: u32,
    clips: &[ttsim::replay::Clip],
) -> Result<(), String> {
    let json = ttsim::replay::json(players, names, best_of, clips);
    let text = if out.ends_with(".json") {
        json
    } else {
        ttsim::replay::page(&json)
    };
    std::fs::write(out, text).map_err(|e| format!("{out}: {e}"))?;
    println!(
        "\n3D-повтор записан в {out}: {} {}{}.",
        clips.len(),
        plural(clips.len() as u64, "очко", "очка", "очков"),
        if out.ends_with(".json") {
            ""
        } else {
            ", откройте его в браузере"
        }
    );
    Ok(())
}

/// Which points of a match of n: «1-5,9» (from 1).
fn pick(spec: &str, n: usize) -> Result<Vec<usize>, String> {
    let bad = || format!("--points: «{spec}» — нужны номера очков от 1 до {n}, например 1-5,9");
    let mut v = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a.trim(), b.trim()),
            None => (part, part),
        };
        let a: usize = a.parse().map_err(|_| bad())?;
        let b: usize = b.parse().map_err(|_| bad())?;
        if a == 0 || b < a || b > n {
            return Err(bad());
        }
        v.extend(a - 1..b);
    }
    v.sort_unstable();
    v.dedup();
    if v.is_empty() {
        return Err(bad());
    }
    Ok(v)
}

fn serve_cmd(a: &Args) -> Result<(), String> {
    let port: u16 = a.num("port", 8000)?;
    let dir = a
        .opts
        .get("dir")
        .cloned()
        .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/viewer/app").to_string());
    ttsim::serve::run(port, std::path::Path::new(&dir))
}

fn replay_cmd(a: &Args) -> Result<(), String> {
    let (pa, pb) = two_players(a)?;
    let mut cfg = config(a, 1)?;
    cfg.record = true;
    let m: usize = a.num("match", 1)?;
    if m == 0 {
        return Err("--match: матчи считаются с 1".into());
    }
    let names = [report::name(&pa), report::name(&pb)];
    let mut log: Vec<(usize, Point)> = Vec::new();
    let rec = series::one_match(&pa, &pb, &cfg, m - 1, &mut |g, p| log.push((g, p.clone())));
    let which = match a.opts.get("points") {
        Some(spec) => pick(spec, log.len())?,
        None => (0..log.len()).collect(),
    };
    let clips = ttsim::replay::match_clips(&log, &which, m, &names);
    let sc = rec.score();
    println!(
        "{} — {}: матч {} серии с сидом {}, {}:{} по партиям ({}).",
        names[0],
        names[1],
        m,
        cfg.seed,
        sc[0],
        sc[1],
        rec.games
            .iter()
            .map(|g| format!("{}:{}", g[0], g[1]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let out = a
        .opts
        .get("out")
        .cloned()
        .unwrap_or_else(|| format!("replay_{}_{}_{}.html", pa.id, pb.id, m));
    write_replay(&out, [&pa, &pb], &names, cfg.best_of, &clips)
}
