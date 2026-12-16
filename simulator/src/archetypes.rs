//! The seven made-up player types. Each starts from a professional all-round attacker and
//! changes what makes the type: distance to the table, strokes, choices, serves, margins.
use crate::physics::Rubber;
use crate::player::{Coping, N_SIT, Player, Skill, Timing};
use crate::strokes::Kind::{self, *};
use crate::strokes::ServeKind::{self, *};
use crate::strokes::{N_KINDS, N_SERVES, N_TECHS, Wing};

fn table(pairs: &[(Kind, f64)]) -> [f64; N_KINDS] {
    let mut a = [0.0; N_KINDS];
    for &(k, w) in pairs {
        a[k.index()] = w;
    }
    a
}

fn serves(pairs: &[(ServeKind, f64)]) -> [f64; N_SERVES] {
    let mut a = [0.0; N_SERVES];
    for &(k, w) in pairs {
        a[k.index()] = w;
    }
    a
}

/// The weights of the ways to serve: pendulum, reverse pendulum, tomahawk, reverse tomahawk,
/// backhand.
fn techs(w: [f64; N_TECHS]) -> [f64; N_TECHS] {
    w
}

fn timing(pairs: &[(Kind, Timing)]) -> [Timing; N_KINDS] {
    let mut a = [Timing::Peak; N_KINDS];
    a[Loop.index()] = Timing::Late(1.0);
    a[Block.index()] = Timing::Early;
    a[Chop.index()] = Timing::Late(2.3);
    a[Lob.index()] = Timing::Late(3.2);
    for &(k, t) in pairs {
        a[k.index()] = t;
    }
    a
}

fn set(p: &mut Player, kind: Kind, wing: Option<Wing>, f: impl Fn(&mut Skill)) {
    for w in [Wing::Fh, Wing::Bh] {
        if wing.is_none_or(|x| x == w) {
            f(&mut p.skills[kind.index()][w.index()]);
        }
    }
}

/// The professional all-round attacker everyone starts from.
fn base(id: &str, name: &str, style: &str) -> Player {
    let choices: [[f64; N_KINDS]; N_SIT] = [
        table(&[]), // short balls: `short_receive`
        table(&[(Loop, 0.85), (Push, 0.15)]),
        table(&[(Loop, 0.75), (Drive, 0.17), (Block, 0.08)]),
        table(&[(Loop, 0.68), (Block, 0.22), (Drive, 0.10)]),
        table(&[(Smash, 0.60), (Loop, 0.40)]),
    ];
    Player {
        id: id.into(),
        name: name.into(),
        style: style.into(),
        left_handed: false,
        distance: 1.0,
        home_x: -0.25,
        pivot: 0.30,
        fh_bias: 0.0,
        bh_attack: 1.0,
        consistency: 1.0,
        skills: [[Skill::PRO; 2]; N_KINDS],
        rubbers: [Rubber::INVERTED; 2],
        coping: Coping {
            speed: 1.0,
            spin: 1.0,
            reach: 1.0,
            distance: 1.0,
        },
        aggression: 0.65,
        risk: 0.5,
        choices,
        short_receive: [0.35, 0.30, 0.35],
        timing: timing(&[]),
        placement: [0.35, 0.30, 0.35],
        serves: serves(&[
            (ShortBack, 0.33),
            (ShortSide, 0.30),
            (ShortFloat, 0.13),
            (HalfLong, 0.10),
            (LongFast, 0.07),
            (LongSide, 0.04),
            (LongFlat, 0.03),
        ]),
        // most professionals serve the forehand pendulum, some of them the reverse one or
        // the backhand serve as well, few the tomahawk
        serve_techs: techs([0.55, 0.15, 0.08, 0.02, 0.20]),
        reaction: 0.18,
        move_speed: 3.0,
        accel: 10.0,
        anticipation: 0.6,
        spin_reading: 0.75,
        disguise: 0.6,
        tactics: 0.6,
    }
}

/// The norm every type is built from: the professional all-round attacker before any of a
/// type's changes (whatif.rs sets a player's abilities back to it).
pub fn norm() -> Player {
    base(
        "norm",
        "Эталон",
        "профессионал-универсал, от которого построены все типажи",
    )
}

pub fn allround() -> Player {
    let mut p = base(
        "allround",
        "Атакующий универсал",
        "топспин с обеих сторон, в метре от стола; силён в розыгрыше, слабее в коротких мячах",
    );
    set(&mut p, Loop, Some(Wing::Fh), |s| s.power = 1.05);
    p.short_receive = [0.32, 0.38, 0.30];
    p
}

pub fn forehand() -> Player {
    let mut p = base(
        "forehand",
        "Форхендщик",
        "мощный топспин справа и самые быстрые ноги, часто обходит мяч слева; слева больше держит мяч, чем атакует",
    );
    p.distance = 1.15;
    p.home_x = -0.30;
    p.fh_bias = 0.08;
    p.bh_attack = 0.6;
    p.pivot = 0.75;
    p.aggression = 0.75;
    p.risk = 0.45;
    p.coping.reach = 0.85;
    // the style lives on footwork and the forehand, less on thinking
    p.move_speed = 3.5;
    p.accel = 12.0;
    p.tactics = 0.5;
    set(&mut p, Loop, Some(Wing::Fh), |s| {
        s.power = 1.15;
        s.spin = 1.1;
        s.precision = 0.88;
    });
    set(&mut p, Drive, Some(Wing::Fh), |s| s.precision = 0.95);
    set(&mut p, Loop, Some(Wing::Bh), |s| {
        s.power = 0.85;
        s.precision = 1.25;
    });
    set(&mut p, Block, Some(Wing::Bh), |s| s.precision = 1.05);
    set(&mut p, Drive, Some(Wing::Bh), |s| s.precision = 1.1);
    p.choices[1] = table(&[(Loop, 0.92), (Push, 0.08)]);
    p.choices[2] = table(&[(Loop, 0.85), (Drive, 0.10), (Block, 0.05)]);
    p.choices[3] = table(&[(Loop, 0.60), (Block, 0.30), (Drive, 0.10)]);
    p.timing = timing(&[(Loop, Timing::Late(1.2))]);
    p.short_receive = [0.35, 0.35, 0.30];
    p.serves = serves(&[
        (ShortBack, 0.35),
        (ShortSide, 0.35),
        (ShortFloat, 0.10),
        (HalfLong, 0.10),
        (LongFast, 0.07),
        (LongFlat, 0.03),
    ]);
    p.serve_techs = techs([0.70, 0.15, 0.10, 0.0, 0.05]); // the forehand serves
    p
}

pub fn closer() -> Player {
    let mut p = base(
        "closer",
        "Игрок у стола",
        "бьёт рано, на подъёме: накаты, блоки, флики; лучше всех читает замах; спокойно встречает быстрый мяч, но теряется против сильного нижнего вращения",
    );
    p.distance = 0.45;
    p.home_x = -0.15;
    p.fh_bias = -0.02;
    p.pivot = 0.10;
    p.aggression = 0.6;
    // at the table there is no time to wait for the flight: they read the swing
    p.anticipation = 0.75;
    p.coping = Coping {
        speed: 0.9,
        spin: 1.4,
        reach: 1.0,
        distance: 1.4,
    };
    set(&mut p, Block, None, |s| s.precision = 0.8);
    set(&mut p, Drive, None, |s| {
        s.precision = 0.8;
        s.power = 1.05;
    });
    set(&mut p, Loop, None, |s| {
        s.power = 0.9;
        s.spin = 0.9;
    });
    set(&mut p, Flick, None, |s| s.precision = 0.9);
    p.choices[1] = table(&[(Loop, 0.65), (Push, 0.30), (Drive, 0.05)]);
    p.choices[2] = table(&[(Drive, 0.50), (Loop, 0.30), (Block, 0.20)]);
    p.choices[3] = table(&[(Block, 0.55), (Drive, 0.35), (Loop, 0.10)]);
    p.choices[4] = table(&[(Smash, 0.80), (Drive, 0.20)]);
    p.timing = timing(&[
        (Drive, Timing::Early),
        (Loop, Timing::Peak),
        (Smash, Timing::Early),
    ]);
    p.short_receive = [0.30, 0.20, 0.50];
    p.serves = serves(&[
        (ShortBack, 0.30),
        (ShortSide, 0.30),
        (ShortFloat, 0.20),
        (LongFast, 0.14),
        (LongFlat, 0.06),
    ]);
    p.serve_techs = techs([0.45, 0.10, 0.10, 0.0, 0.35]); // often from the backhand, by the table
    p
}

pub fn chopper() -> Player {
    let mut p = base(
        "chopper",
        "Защитник-чоппер",
        "срезает далеко от стола, слева длинные шипы; надёжен, но уязвим укороченными мячами",
    );
    p.distance = 2.0;
    p.home_x = -0.05;
    p.pivot = 0.15;
    p.aggression = 0.25;
    p.risk = 0.55;
    p.rubbers = [Rubber::INVERTED, Rubber::LONG_PIPS];
    // defenders run a lot, in and out and from corner to corner, but they get there by
    // reading the attack early rather than by faster legs than other pros
    p.coping = Coping {
        speed: 0.9,
        spin: 0.8,
        reach: 1.0,
        distance: 1.0,
    };
    set(&mut p, Chop, None, |s| s.precision = 0.75);
    p.spin_reading = 0.9;
    // a defender wins by patience and by changing the spin, not by power
    p.tactics = 0.7;
    set(&mut p, Loop, None, |s| {
        s.power = 0.85;
        s.precision = 1.05;
    });
    set(&mut p, Push, None, |s| s.precision = 0.75);
    set(&mut p, Smash, None, |s| s.precision = 1.1);
    p.choices[1] = table(&[(Push, 0.65), (Loop, 0.20), (Chop, 0.15)]);
    p.choices[2] = table(&[(Chop, 0.90), (Loop, 0.08), (Lob, 0.02)]);
    p.choices[3] = table(&[(Chop, 0.92), (Lob, 0.08)]);
    p.choices[4] = table(&[(Smash, 0.45), (Loop, 0.30), (Chop, 0.25)]);
    p.timing = timing(&[
        (Chop, Timing::Late(2.4)),
        (Loop, Timing::Late(1.0)),
        (Lob, Timing::Late(3.5)),
    ]);
    p.short_receive = [0.45, 0.45, 0.10];
    p.placement = [0.40, 0.20, 0.40];
    p.serves = serves(&[
        (ShortBack, 0.45),
        (ShortFloat, 0.30),
        (ShortSide, 0.10),
        (LongFast, 0.10),
        (LongFlat, 0.05),
    ]);
    p.serve_techs = techs([0.45, 0.05, 0.15, 0.0, 0.35]);
    p
}

pub fn server() -> Player {
    let mut p = base(
        "server",
        "Мастер подачи",
        "сложные подачи и атака третьим ударом, маскирует удары лучше всех; слабее в длинных розыгрышах и на приёме",
    );
    p.aggression = 0.75;
    p.pivot = 0.40;
    p.coping.spin = 1.1;
    p.coping.speed = 1.1;
    set(&mut p, Kind::Serve, None, |s| {
        s.precision = 0.7;
        s.spin = 1.2;
    });
    set(&mut p, Loop, Some(Wing::Fh), |s| s.power = 1.08);
    set(&mut p, Block, None, |s| s.precision = 1.12);
    set(&mut p, Flick, None, |s| s.precision = 1.12);
    p.short_receive = [0.40, 0.35, 0.25];
    p.serves = serves(&[
        (ShortBack, 0.28),
        (ShortSide, 0.25),
        (ShortFloat, 0.20),
        (HalfLong, 0.12),
        (LongFast, 0.07),
        (LongSide, 0.05),
        (LongFlat, 0.03),
    ]);
    // every way to serve, the sidespin either way
    p.serve_techs = techs([0.35, 0.20, 0.15, 0.10, 0.20]);
    p.disguise = 0.9;
    // plans each point from the serve
    p.tactics = 0.75;
    p
}

pub fn controller() -> Player {
    let mut p = base(
        "controller",
        "Контролёр",
        "мало рискует и точно кладёт мяч по углам; мало силы, ждёт ошибок соперника и лучше всех подстраивается под него",
    );
    p.distance = 0.7;
    p.tactics = 0.85;
    p.pivot = 0.15;
    p.aggression = 0.35;
    p.risk = 0.3;

    p.coping.speed = 0.85;
    for k in [Drive, Loop, Smash, Flick] {
        set(&mut p, k, None, |s| s.power = 0.9);
    }
    set(&mut p, Block, None, |s| s.precision = 0.7);
    set(&mut p, Drive, None, |s| s.precision = 0.8);
    set(&mut p, Push, None, |s| s.precision = 0.85);
    p.placement = [0.45, 0.10, 0.45];
    p.choices[1] = table(&[(Push, 0.45), (Loop, 0.55)]);
    p.choices[2] = table(&[(Drive, 0.50), (Block, 0.30), (Loop, 0.20)]);
    p.choices[3] = table(&[(Block, 0.60), (Drive, 0.30), (Loop, 0.10)]);
    p.choices[4] = table(&[(Smash, 0.50), (Drive, 0.50)]);
    p.short_receive = [0.50, 0.40, 0.10];
    p.serves = serves(&[
        (ShortBack, 0.40),
        (ShortFloat, 0.25),
        (ShortSide, 0.20),
        (LongFast, 0.10),
        (LongFlat, 0.05),
    ]);
    p.serve_techs = techs([0.55, 0.10, 0.05, 0.0, 0.30]);
    p
}

pub fn amateur() -> Player {
    let mut p = base(
        "amateur",
        "Любитель",
        "клубный уровень: медленная реакция, плохо читает замах и вращение, ошибается вдвое чаще",
    );
    p.distance = 0.8;
    p.pivot = 0.10;
    p.aggression = 0.5;
    p.risk = 0.55;
    p.consistency = 2.0;
    for k in crate::strokes::KINDS {
        set(&mut p, k, None, |s| {
            s.power = 0.75;
            s.spin = 0.7;
            s.precision = 1.4;
        });
    }
    set(&mut p, Kind::Serve, None, |s| s.precision = 1.6);
    p.coping = Coping {
        speed: 1.6,
        spin: 1.8,
        reach: 1.4,
        distance: 1.2,
    };
    p.choices[1] = table(&[(Push, 0.60), (Loop, 0.30), (Drive, 0.10)]);
    p.choices[2] = table(&[(Drive, 0.55), (Block, 0.30), (Loop, 0.15)]);
    p.choices[3] = table(&[(Block, 0.75), (Drive, 0.25)]);
    p.choices[4] = table(&[(Smash, 0.50), (Drive, 0.50)]);
    p.short_receive = [0.15, 0.75, 0.10];
    p.serves = serves(&[(ShortBack, 0.25), (HalfLong, 0.25), (LongFast, 0.30), (LongFlat, 0.20)]);
    p.serve_techs = techs([0.50, 0.0, 0.10, 0.0, 0.40]); // the simple ones
    p.reaction = 0.26;
    p.move_speed = 2.2;
    p.accel = 6.5;
    p.anticipation = 0.2;
    p.spin_reading = 0.3;
    p.disguise = 0.2;
    p.tactics = 0.3;
    p
}

/// All seven, in the order of the plan.
pub fn all() -> Vec<Player> {
    vec![
        allround(),
        forehand(),
        closer(),
        chopper(),
        server(),
        controller(),
        amateur(),
    ]
}

pub fn by_id(id: &str) -> Option<Player> {
    all().into_iter().find(|p| p.id == id)
}
