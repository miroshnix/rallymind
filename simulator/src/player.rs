//! A player as a set of parameters: where and when they take the ball, how well each stroke
//! works for them, what they choose in each situation, and their serves.
use crate::physics::Rubber;
use crate::strokes::{Kind, N_KINDS, N_SERVES, N_TECHS, Wing};

/// What kind of ball the player has to answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Situation {
    /// Would bounce twice on their half: played over the table.
    Short,
    /// Long with backspin.
    LongBack,
    /// Long with topspin or no spin, not fast.
    TopSlow,
    /// Fast or heavy topspin.
    TopFast,
    /// High enough to kill.
    High,
}

pub const N_SIT: usize = 5;
pub const SITUATIONS: [Situation; N_SIT] = [
    Situation::Short,
    Situation::LongBack,
    Situation::TopSlow,
    Situation::TopFast,
    Situation::High,
];

impl Situation {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn id(self) -> &'static str {
        match self {
            Situation::Short => "short",
            Situation::LongBack => "long_back",
            Situation::TopSlow => "top_slow",
            Situation::TopFast => "top_fast",
            Situation::High => "high",
        }
    }

    pub fn ru(self) -> &'static str {
        match self {
            Situation::Short => "короткий",
            Situation::LongBack => "длинный нижний",
            Situation::TopSlow => "верхний",
            Situation::TopFast => "быстрый верхний",
            Situation::High => "высокий",
        }
    }
}

/// When they take the ball after its bounce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Timing {
    /// On the rise, close to the bounce.
    Early,
    /// At the top of the bounce.
    Peak,
    /// Falling, at this distance behind the end line (m).
    Late(f64),
}

/// How a stroke works for this player, relative to the professional norm (strokes.rs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skill {
    /// Multiplies the ball speed.
    pub power: f64,
    /// Multiplies the spin.
    pub spin: f64,
    /// Multiplies the execution errors (lower is better).
    pub precision: f64,
}

impl Skill {
    pub const PRO: Skill = Skill {
        power: 1.0,
        spin: 1.0,
        precision: 1.0,
    };
}

/// How much each kind of difficulty adds to a player's errors: multipliers, lower copes
/// better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coping {
    /// Little time since the opponent's contact, and a fast ball.
    pub speed: f64,
    /// Heavy spin on the incoming ball.
    pub spin: f64,
    /// Getting to the ball late, and reaching for it.
    pub reach: f64,
    /// Playing far from their usual distance to the table.
    pub distance: f64,
}

#[derive(Clone, Debug)]
pub struct Player {
    pub id: String,
    pub name: String,
    /// How they play, in one line.
    pub style: String,
    pub left_handed: bool,

    /// Their usual distance behind the end line in rallies, where they meet the ball (m).
    pub distance: f64,
    /// Ready position of their hips across the table, + towards their forehand (m), with
    /// the opponent in the middle.
    pub home_x: f64,
    /// The chance they step round a ball on their backhand side to attack it with the
    /// forehand, when it leaves them the time.
    pub pivot: f64,
    /// How much they like the forehand: they take it when it gets them comfortable no more
    /// than this much later than the backhand (s).
    pub fh_bias: f64,
    /// The share of the topspins and smashes they want that they also play with the
    /// backhand when the ball comes there; the rest become the backhand's control stroke: a
    /// push, a drive or a block.
    pub bh_attack: f64,

    /// Multiplies every execution error (1 = professional norm; lower is better).
    pub consistency: f64,
    pub skills: [[Skill; 2]; N_KINDS],
    /// Forehand and backhand rubber.
    pub rubbers: [Rubber; 2],
    pub coping: Coping,

    /// 0..1: how hard they go for it.
    pub aggression: f64,
    /// 0..1: how small the margins they leave over the net and inside the lines.
    pub risk: f64,
    /// Weights of each stroke in each situation (Situation::Short uses `short_receive`).
    pub choices: [[f64; N_KINDS]; N_SIT],
    /// Against a short ball: push short, push long, flick.
    pub short_receive: [f64; 3],
    pub timing: [Timing; N_KINDS],
    /// Where they send the ball: the opponent's forehand corner, their elbow, their backhand corner.
    pub placement: [f64; 3],
    /// Weights of their serves (strokes::SERVES).
    pub serves: [f64; N_SERVES],
    /// Weights of the ways they serve (strokes::TECHS): pendulum, reverse pendulum, tomahawk,
    /// reverse tomahawk, backhand.
    pub serve_techs: [f64; N_TECHS],

    /// Time from the opponent's contact until they see where the ball flies and can answer
    /// it, s: the eye and the brain need about 0.18 s to notice a motion and set the muscles
    /// going. It varies a little from ball to ball. Reading the swing lets them start sooner.
    pub reaction: f64,
    /// Top speed along the end line, m/s.
    pub move_speed: f64,
    /// Acceleration and braking along the end line, m/s².
    pub accel: f64,
    /// 0..1: how well they read the opponent's swing: where the ball will go before it
    /// leaves the racket (perception.rs).
    pub anticipation: f64,
    /// 0..1: how well they read the spin.
    pub spin_reading: f64,
    /// 0..1: how well they hide their serve and stroke: where it goes and how much spin it
    /// has. A player who hides the spin of their chops and pushes also floats some of them.
    pub disguise: f64,
    /// 0..1: how much they think about the game (tactics.rs): how much of a plan against the
    /// opponent they come in with, how much what works in the match changes their choices,
    /// and how soon they notice the opponent's habits.
    pub tactics: f64,
}

impl Player {
    pub fn skill(&self, kind: Kind, wing: Wing) -> Skill {
        self.skills[kind.index()][wing.index()]
    }

    pub fn rubber(&self, wing: Wing) -> &Rubber {
        &self.rubbers[wing.index()]
    }

    /// Changes one of the player's numbers by its name, for experiments (examples/vs.rs,
    /// whatif.rs): distance, home_x, reaction, move_speed, accel, fh_bias, bh_attack, pivot,
    /// aggression, risk, consistency, anticipation, spin_reading, disguise, tactics,
    /// coping.speed, coping.spin, coping.reach, coping.distance; power, spin and precision of
    /// a stroke on both wings (`precision.loop`) or on one (`precision.loop.bh`); and
    /// timing.<stroke>: 0 early, below 0 at the peak, above 0 late by that much behind the
    /// end line (m).
    pub fn set(&mut self, field: &str, v: f64) -> Result<(), String> {
        let slot = match field {
            "distance" => &mut self.distance,
            "home_x" => &mut self.home_x,
            "reaction" => &mut self.reaction,
            "move_speed" => &mut self.move_speed,
            "accel" => &mut self.accel,
            "fh_bias" => &mut self.fh_bias,
            "bh_attack" => &mut self.bh_attack,
            "pivot" => &mut self.pivot,
            "aggression" => &mut self.aggression,
            "risk" => &mut self.risk,
            "consistency" => &mut self.consistency,
            "anticipation" => &mut self.anticipation,
            "spin_reading" => &mut self.spin_reading,
            "disguise" => &mut self.disguise,
            "tactics" => &mut self.tactics,
            "coping.speed" => &mut self.coping.speed,
            "coping.spin" => &mut self.coping.spin,
            "coping.reach" => &mut self.coping.reach,
            "coping.distance" => &mut self.coping.distance,
            _ => return self.set_stroke(field, v),
        };
        *slot = v;
        Ok(())
    }

    /// `set` for the numbers of a stroke.
    fn set_stroke(&mut self, field: &str, v: f64) -> Result<(), String> {
        let unknown = || format!("нет такого поля игрока: «{field}»");
        let mut parts = field.split('.');
        let (what, stroke, wing) = (parts.next(), parts.next(), parts.next());
        if parts.next().is_some() {
            return Err(unknown());
        }
        let kind = crate::strokes::KINDS
            .into_iter()
            .find(|k| Some(k.id()) == stroke)
            .ok_or_else(unknown)?;
        let wings = match wing {
            None => vec![Wing::Fh, Wing::Bh],
            Some(w) => vec![
                [Wing::Fh, Wing::Bh]
                    .into_iter()
                    .find(|x| x.id() == w)
                    .ok_or_else(unknown)?,
            ],
        };
        for w in wings {
            let s = &mut self.skills[kind.index()][w.index()];
            match what {
                Some("power") => s.power = v,
                Some("spin") => s.spin = v,
                Some("precision") => s.precision = v,
                Some("timing") if wing.is_none() => {
                    self.timing[kind.index()] = if v == 0.0 {
                        Timing::Early
                    } else if v < 0.0 {
                        Timing::Peak
                    } else {
                        Timing::Late(v)
                    };
                }
                _ => return Err(unknown()),
            }
        }
        Ok(())
    }

    /// The stroke weights for a situation, with the strokes the situation does not allow
    /// taken out.
    pub fn weights(&self, sit: Situation) -> [f64; N_KINDS] {
        let mut w = self.choices[sit.index()];
        for k in crate::strokes::KINDS {
            if !allowed(sit, k) {
                w[k.index()] = 0.0;
            }
        }
        w
    }
}

/// Which strokes can answer which ball.
pub fn allowed(sit: Situation, kind: Kind) -> bool {
    use Kind::*;
    match sit {
        Situation::Short => matches!(kind, Push | Flick),
        Situation::LongBack => matches!(kind, Push | Drive | Loop | Chop),
        Situation::TopSlow => matches!(kind, Push | Drive | Loop | Block | Chop | Lob),
        Situation::TopFast => matches!(kind, Drive | Loop | Block | Chop | Lob),
        Situation::High => matches!(kind, Drive | Loop | Chop | Smash),
    }
}
