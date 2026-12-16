//! One point: the serve, then strokes until one fails.
//!
//! Each stroke is the player's decision (forehand or backhand, where along the ball's path
//! to meet it, which stroke, where to and how hard), aimed exactly and turned into the
//! racket face that does it, then delivered with errors. The errors grow with the ball's
//! difficulty: little time, a fast or heavily spun ball, and, since stage 2, the body. The
//! players stand somewhere, react to the opponent's stroke after a delay, run to the ball
//! as fast as their legs allow and recover between strokes (body.rs): a ball they get to
//! late or reach for stretching is harder, one they cannot get to is lost. Since stage 3
//! they also read the opponent's swing (perception.rs): a good reader starts moving to the
//! ball before seeing it fly, a disguised stroke sends them the wrong way now and then, and
//! the spin is read from the swing and the flight, misread towards what the stroke usually
//! has when the hitter hides it. Since stage 4 every choice comes from the player's tactics
//! (tactics.rs): their style, their plan against this opponent and what has worked in the
//! match so far, and the opponent's habits they have noticed move where they wait.
use crate::aim::{Aim, Spin, aim_clearance, aim_serve, aim_speed};
use crate::body::{CLOSEST, Feet, Leg, Legs, Move, REACH, Reach, Way, stroke_time, sweet_spot};
use crate::flight::{End, Flight, Window, fly, window};
use crate::frame::Frame;
use crate::luck::{Dice, Layout, Role};
use crate::perception::{
    FLOAT, READ_AT, disguisable, far, fool_chance, misread_share, read_error, read_quality,
    swing_share,
};
use crate::physics::*;
use crate::player::{Player, Situation, Timing, allowed};
use crate::racket::{Errors, Face, deliver, grip_face, slide_face};
use crate::rng::Rng;
use crate::strokes::*;
use crate::tactics::{
    DROP, DROP_CLEAR, DROP_REACH, Decision, Habits, TEMPO, Tactics, draw, stroke_of,
};
use crate::vec3::Vec3;

/// The difficulty model and the error scale.
#[derive(Clone, Debug)]
pub struct Tuning {
    /// Difficulty from little time to prepare the stroke: k * (prep + know - t) / t_scale,
    /// where t is the time since the opponent's contact, know when the player knew where the
    /// ball was going (their reaction, less what reading the swing gained them) and prep how
    /// long the stroke takes from the start of its backswing (body.rs).
    pub k_time: f64,
    pub t_scale: f64,
    /// From the incoming ball's speed at contact: k * (speed / 10 m/s)^2. A fast ball leaves
    /// little room for error in the timing of a swing.
    pub k_speed: f64,
    /// The share of that a stroke with hardly any swing takes (block, chop, lob, push): it
    /// uses the ball's own pace, so its timing matters less.
    pub passive_speed: f64,
    /// From the incoming ball's spin, per 100 rev/s.
    pub k_spin: f64,
    /// From attacking against backspin, per 100 rev/s of it.
    pub k_back: f64,
    /// How much players misread the incoming spin. They read its topspin or backspin a share
    /// r of the way towards the look of the stroke (what that stroke of that player has on
    /// average; a serve looks like the server's average short or long serve), with some noise
    /// on top, and see its sidespin as it is:
    /// r = k * swing * (0.15 * (1 - reading) + 0.3 * hidden * (1.25 - reading)), where hidden
    /// is how well the hitter hides it (their disguise times how much the stroke lets them,
    /// at least `pips_disguise` off long pips) and swing the share of the reading that comes
    /// from the swing rather than the flight (perception.rs). The face is set for the spin
    /// they see, while the ball keeps the spin it has: heavy backspin read too light goes
    /// into the net, a float taken for backspin pops up or flies long, topspin read too light
    /// flies long.
    pub k_read: f64,
    /// How disguised the spin off long pips is: the swing does not show it, since it comes
    /// from the incoming ball.
    pub pips_disguise: f64,
    /// Off long pips, the share of the spin the opponent does not expect: they know the pips
    /// send their own spin back the other way, but not how much of it.
    pub pips_surprise: f64,
    /// Spin read off anyway, from the noise of seeing a spinning ball (rev/s).
    pub spin_noise: f64,
    /// After this long watching the ball fly (s), the flight tells as much of the spin as the
    /// swing (`perception::swing_share`).
    pub view_tau: f64,
    /// From the opponent's contact until a player who read the swing can start moving (s).
    pub read_lag: f64,
    /// How much of what a swing shows a fully disguising hitter hides.
    pub k_hide: f64,
    /// The chance a fully disguised topspin sends a poor reader the wrong way.
    pub k_fool: f64,
    /// How much the reaction varies from ball to ball (standard deviation, a share of it).
    pub react_sd: f64,
    /// The share of chops and pushes a fully disguising player floats.
    pub vary: f64,
    /// From getting to the ball late: k per 0.1 s past the moment the body should have been
    /// set for the stroke (counted up to 0.25 s).
    pub k_late: f64,
    /// From reaching for a ball beyond the comfortable zone of the stroke: k * (stretch / 0.3 m)^2.
    pub k_stretch: f64,
    /// How much a player minds meeting the ball earlier or later than they like, per 0.1 s:
    /// they move the contact only when that saves more in lateness and stretch.
    pub k_pref: f64,
    /// The time it takes to decide on a ball as far from the forehand as from the backhand (s).
    pub hesitate: f64,
    /// An attacking stroke this late (s) or this stretched (m) turns into a defensive one.
    pub force_late: f64,
    pub force_stretch: f64,
    /// How far the ready position moves to cover the angles the opponent has: 0 not at all,
    /// 1 to the middle of them.
    pub k_cover: f64,
    /// Moving in and out, the share of the speed and acceleration along the end line.
    pub depth_move: f64,
    /// From attacking a ball below net height, per 20 cm.
    pub k_low: f64,
    /// From playing far from one's usual distance, per metre beyond 1 m.
    pub k_dist: f64,
    /// Multiplies every face angle error.
    pub sigma_scale: f64,
    /// Error in the speed the ball leaves with (fraction) per degree of face angle error.
    pub speed_err: f64,
    /// Face direction error relative to the face angle error.
    pub dir_ratio: f64,
    /// Error multiplier for the face speed: base + gain * (speed / stroke's top speed)^2.
    pub effort_base: f64,
    pub effort_gain: f64,
    /// A failed stroke at least this difficult counts as forced by the opponent.
    pub forced: f64,
    /// A failed stroke at least this difficult counts as a winning stroke by the opponent.
    pub winner_d: f64,
    /// How much of their plan against the opponent a player comes in with, times their
    /// `tactics` (tactics.rs): 0 plays the style whatever the opponent.
    pub k_plan: f64,
    /// How much what each choice has brought in the match changes it, times their `tactics`:
    /// an arm that has won 10% more points than the rest of its decision, once they trust it
    /// fully, is chosen exp(0.2 * k * tactics) times as often. 0: they learn nothing.
    pub k_learn: f64,
    /// How far the opponent's habits move where a player waits for the ball, times their
    /// `tactics`: towards the side most of the opponent's balls come to, and nearer the table
    /// the more the opponent drops the ball short. 0: not at all.
    pub k_habit: f64,
    /// How much less a receiver misreads the spin of a serve they are fully used to, one they
    /// have returned many times in the match (half used to it after `tactics::USED_N0`).
    pub k_used: f64,
}

impl Default for Tuning {
    fn default() -> Tuning {
        Tuning {
            k_time: 1.3,
            t_scale: 0.2,
            k_speed: 2.4,
            passive_speed: 0.4,
            k_spin: 0.35,
            k_back: 1.0,
            k_read: 3.0,
            pips_disguise: 0.8,
            pips_surprise: 0.3,
            spin_noise: 0.5,
            view_tau: 0.6,
            read_lag: 0.06,
            k_hide: 0.6,
            k_fool: 0.15,
            react_sd: 0.12,
            vary: 0.3,
            k_late: 1.5,
            k_stretch: 2.5,
            k_pref: 0.4,
            hesitate: 0.06,
            force_late: 0.15,
            force_stretch: 0.3,
            k_cover: 1.0,
            depth_move: 0.85,
            k_low: 0.4,
            k_dist: 0.35,
            sigma_scale: 1.12,
            speed_err: 0.025,
            dir_ratio: 0.5,
            effort_base: 0.7,
            effort_gain: 0.6,
            forced: 2.9,
            winner_d: 5.0,
            k_plan: 1.0,
            k_learn: 5.0,
            k_habit: 1.0,
            k_used: 0.4,
        }
    }
}

impl Tuning {
    /// The names of the settings `set` takes.
    pub const NAMES: &'static str = "k_time, t_scale, k_speed, passive_speed, k_spin, k_back, k_read, pips_disguise, pips_surprise, spin_noise, view_tau, read_lag, k_hide, k_fool, react_sd, vary, k_late, k_stretch, k_pref, hesitate, force_late, force_stretch, k_cover, depth_move, k_low, k_dist, sigma_scale, speed_err, dir_ratio, effort_base, effort_gain, forced, winner_d, k_plan, k_learn, k_habit, k_used";

    /// Sets one setting by its name, as in `k_read=0.5`.
    pub fn set(&mut self, name: &str, value: f64) -> Result<(), String> {
        let slot = match name {
            "k_time" => &mut self.k_time,
            "t_scale" => &mut self.t_scale,
            "k_speed" => &mut self.k_speed,
            "passive_speed" => &mut self.passive_speed,
            "k_spin" => &mut self.k_spin,
            "k_back" => &mut self.k_back,
            "k_read" => &mut self.k_read,
            "pips_disguise" => &mut self.pips_disguise,
            "pips_surprise" => &mut self.pips_surprise,
            "spin_noise" => &mut self.spin_noise,
            "view_tau" => &mut self.view_tau,
            "read_lag" => &mut self.read_lag,
            "k_hide" => &mut self.k_hide,
            "k_fool" => &mut self.k_fool,
            "react_sd" => &mut self.react_sd,
            "vary" => &mut self.vary,
            "k_late" => &mut self.k_late,
            "k_stretch" => &mut self.k_stretch,
            "k_pref" => &mut self.k_pref,
            "hesitate" => &mut self.hesitate,
            "force_late" => &mut self.force_late,
            "force_stretch" => &mut self.force_stretch,
            "k_cover" => &mut self.k_cover,
            "depth_move" => &mut self.depth_move,
            "k_low" => &mut self.k_low,
            "k_dist" => &mut self.k_dist,
            "sigma_scale" => &mut self.sigma_scale,
            "speed_err" => &mut self.speed_err,
            "dir_ratio" => &mut self.dir_ratio,
            "effort_base" => &mut self.effort_base,
            "effort_gain" => &mut self.effort_gain,
            "forced" => &mut self.forced,
            "winner_d" => &mut self.winner_d,
            "k_plan" => &mut self.k_plan,
            "k_learn" => &mut self.k_learn,
            "k_habit" => &mut self.k_habit,
            "k_used" => &mut self.k_used,
            _ => {
                return Err(format!(
                    "unknown setting {name}; the settings are: {}",
                    Tuning::NAMES
                ));
            }
        };
        *slot = value;
        Ok(())
    }

    /// Applies settings written `name=value`, separated by commas.
    pub fn apply(&mut self, list: &str) -> Result<(), String> {
        for item in list.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let (k, v) = item
                .split_once('=')
                .ok_or_else(|| format!("expected name=value, got {item}"))?;
            let v: f64 = v
                .trim()
                .parse()
                .map_err(|_| format!("not a number in {item}"))?;
            self.set(k.trim(), v)?;
        }
        Ok(())
    }
}

/// A player in a match: who, at which end, the serves they have solved before, their body
/// (the move it is on, in their own frame, and the way covered in the point), what they
/// choose and have learnt in the match, and what they have noticed of the opponent's play.
pub struct Side<'a> {
    pub player: &'a Player,
    pub frame: Frame,
    serve_memory: [Option<[f64; 4]>; N_SERVES],
    pub mv: Move,
    pub travel: f64,
    pub tactics: Tactics,
    pub habits: Habits,
    /// The way the body goes in the point, kept only for replays (`record`).
    way: Option<Way>,
}

/// The two players of a match: `a` at the near end, `b` at the far one.
pub fn sides<'a>(a: &'a Player, b: &'a Player, tun: &Tuning) -> [Side<'a>; 2] {
    [Side::new(a, b, false, tun), Side::new(b, a, true, tun)]
}

impl<'a> Side<'a> {
    /// A player at the near end or the far one, against `opp`, with their plan for the match.
    pub fn new(player: &'a Player, opp: &Player, far: bool, tun: &Tuning) -> Side<'a> {
        Side {
            player,
            frame: Frame::new(far, player.left_handed),
            serve_memory: [None; N_SERVES],
            mv: Move::rest(-1.0, Vec3::ZERO),
            travel: 0.0,
            tactics: Tactics::new(player, opp, tun.k_plan, tun.k_learn),
            habits: Habits::default(),
            way: None,
        }
    }

    fn legs(&self, tun: &Tuning) -> Legs {
        Legs {
            speed: self.player.move_speed,
            accel: self.player.accel,
            depth: tun.depth_move,
        }
    }

    /// Keeps the way the body goes in each point, for replays (replay.rs): each point then
    /// carries it (`Point::ways`). It changes nothing in the play.
    pub fn record(&mut self) {
        self.way = Some(Way::new(self.frame));
    }

    /// Standing at p before the point.
    fn stand(&mut self, p: Vec3) {
        self.mv = Move::rest(-1.0, p);
        if let Some(w) = &mut self.way {
            w.legs.clear();
            w.go(f64::NEG_INFINITY, Leg::Stand(p));
        }
    }

    /// From time t on, the body is on another move.
    fn switch(&mut self, t: f64, mv: Move) {
        self.travel += self.mv.path(self.mv.t0, t);
        self.mv = mv;
        if let Some(w) = &mut self.way {
            w.go(t, Leg::Move(mv));
        }
    }

    /// After a stroke at t_c with the body at p moving at v: the follow-through, in which the
    /// body comes to a stop, then back to the ready position for the ball sent (`win`, the
    /// ball after its bounce on the opponent's half).
    #[allow(clippy::too_many_arguments)]
    fn recover(
        &mut self,
        t_c: f64,
        kind: Kind,
        p: Vec3,
        v: Vec3,
        win: &Window,
        opp: &Player,
        tun: &Tuning,
    ) {
        let free = stroke_time(kind).free;
        let mut q = p + v * (0.5 * free);
        q.y = q.y.min(-HALF_L - CLOSEST);
        self.travel += self.mv.path(self.mv.t0, t_c) + (q - p).length();
        let ready = self.ready(kind, win, opp, tun);
        self.mv = Move::new(t_c + free, q, Vec3::ZERO, ready, &self.legs(tun));
        if let Some(w) = &mut self.way {
            w.go(t_c, Leg::Follow { p, q, dur: free });
            w.go(t_c + free, Leg::Move(self.mv));
        }
    }

    /// Where to wait for the opponent's answer to the ball `win` they sent with `kind`: at
    /// their usual distance, but close to the table after a ball the opponent has to play over
    /// it and no farther than 1.2 m after a push (a push is answered with a push or an
    /// opening topspin), across where the middle of the angles open to the opponent crosses
    /// that line, as far as `k_cover` says. A player who has noticed the opponent's habits
    /// waits nearer the table the more the opponent drops the ball short, and more on the side
    /// most of their balls come to (`k_habit`).
    fn ready(&self, kind: Kind, win: &Window, opp: &Player, tun: &Tuning) -> Vec3 {
        let pl = self.player;
        let fr = self.frame;
        let last = fr.vec(win.samples.last().expect("a window has its bounce").1.p);
        // where the opponent meets it: at their distance, or over the table for a short ball
        let o = if win.second_bounce {
            last
        } else {
            win.samples
                .iter()
                .map(|(_, b)| fr.vec(b.p))
                .find(|p| p.y >= HALF_L + opp.distance)
                .unwrap_or(last)
        };
        let dist = if win.second_bounce {
            pl.distance.min(0.6)
        } else if kind == Kind::Push {
            pl.distance.min(1.2)
        } else {
            pl.distance
        };
        // where the opponent's next ball is expected: short as often as they have dropped it,
        // and in each corner as often as they have sent it there (a corner is 0.6 m out)
        let tac = tun.k_habit * pl.tactics;
        let dist = dist - tac * self.habits.drop_share() * (dist - 0.6).max(0.0);
        let lean = tac * self.habits.forehand_lean() * 0.6;
        let y_line = -HALF_L - dist;
        let y_corner = -HALF_L + 0.3;
        let cross = |cx: f64| o.x + (cx - o.x) * (y_line - o.y) / (y_corner - o.y);
        let mid = 0.5 * (cross(HALF_W - 0.08) + cross(-HALF_W + 0.08));
        let x = pl.home_x + tun.k_cover * mid + lean;
        Vec3::new(x.clamp(-1.2, 1.2), y_line - 0.35, 0.0)
    }
}

/// Where a receiver waits for the serve: close to the table, towards their backhand side.
fn receive_stance(pl: &Player) -> Vec3 {
    Vec3::new(pl.home_x - 0.15, -HALF_L - 0.55, 0.0)
}

/// Where a player's forehand and backhand meet, across from the middle of their hips (m):
/// halfway between the sweet spots of a forehand and a backhand drive, nearer the backhand
/// for a player who likes the forehand.
pub fn crossover(pl: &Player) -> f64 {
    0.25 - 2.0 * pl.fh_bias
}

/// The hitter and the other side.
fn pair<'s, 'a>(sides: &'s mut [Side<'a>; 2], i: usize) -> (&'s mut Side<'a>, &'s Side<'a>) {
    let (a, b) = sides.split_at_mut(1);
    if i == 0 {
        (&mut a[0], &b[0])
    } else {
        (&mut b[0], &a[0])
    }
}

/// The opponent's elbow, across the table in the hitter's frame: where their forehand and
/// backhand meet, with the body where it will be at time t.
fn elbow_x(me: &Side, them: &Side, t: f64) -> f64 {
    let p = them.mv.at(t).0;
    let c = Vec3::new(p.x + crossover(them.player), p.y, 0.0);
    me.frame.vec(them.frame.vec(c)).x
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// Landed on the opponent's half.
    In,
    /// A serve that touched the net and landed right: played again.
    Let,
    /// Into the net, or fell back without crossing it.
    Net,
    /// Past the end line without touching the table.
    Long,
    /// Past a side line without touching the table.
    Wide,
    /// A serve that missed the server's own half, or a stroke that came down on it.
    OwnHalf,
    /// Touched the edge of the opponent's half: good, and unplayable.
    Edge,
    /// The ball could not be reached.
    Missed,
    /// The racket passed the ball without touching it.
    Whiff,
    /// No stroke could be found to send it back.
    NoShot,
}

impl Outcome {
    pub fn id(self) -> &'static str {
        match self {
            Outcome::In => "in",
            Outcome::Let => "let",
            Outcome::Net => "net",
            Outcome::Long => "long",
            Outcome::Wide => "wide",
            Outcome::OwnHalf => "own_half",
            Outcome::Edge => "edge",
            Outcome::Missed => "missed",
            Outcome::Whiff => "whiff",
            Outcome::NoShot => "no_shot",
        }
    }

    pub fn is_error(self) -> bool {
        !matches!(self, Outcome::In | Outcome::Let | Outcome::Edge)
    }

    pub fn ru(self) -> &'static str {
        match self {
            Outcome::In => "в стол",
            Outcome::Let => "переподача",
            Outcome::Net => "в сетку",
            Outcome::Long => "в аут за стол",
            Outcome::Wide => "в аут сбоку",
            Outcome::OwnHalf => "на свою половину",
            Outcome::Edge => "в край стола",
            Outcome::Missed => "не достал",
            Outcome::Whiff => "мимо мяча",
            Outcome::NoShot => "не нашёл удара",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Shot {
    /// 1 for the serve.
    pub n: u16,
    pub by: usize,
    pub kind: Kind,
    pub wing: Wing,
    pub serve: Option<ServeKind>,
    /// How the serve was served (the pendulum, the tomahawk...).
    pub tech: Option<ServeTech>,
    pub situation: Option<Situation>,
    pub outcome: Outcome,
    pub difficulty: f64,
    pub effort: f64,
    /// Face angle error used (standard deviation, degrees).
    pub sigma: f64,
    /// Time since the opponent's contact (s).
    pub time: f64,
    /// Time of contact within the point (s; the serve is 0).
    pub t: f64,
    /// The incoming ball at contact and the ball just after it (world frame); after a whiff
    /// the ball goes on as it came.
    pub ball_in: Option<Ball>,
    pub ball_out: Option<Ball>,
    /// The ball just after contact as the player meant it (world frame).
    pub aimed: Option<Ball>,
    /// Speed of the face at contact (m/s).
    pub face_speed: f64,
    /// Where the player aimed and where the ball came down (world frame).
    pub target: Option<Vec3>,
    pub land: Option<Vec3>,
    pub clearance: Option<f64>,
    /// The hitter's hips at contact (world frame).
    pub body: Option<Vec3>,
    /// The way the hitter covered from reacting to the ball to contact (m).
    pub moved: f64,
    /// How late they got there, past the moment the body should have been set (s).
    pub late: f64,
    /// How far beyond the comfortable zone they reached for the ball (m).
    pub stretch: f64,
    /// A defensive stroke they had to play, late or stretched, instead of the attack they
    /// wanted.
    pub forced: bool,
    /// They stepped round the backhand corner to play a forehand.
    pub pivot: bool,
    /// How much of where the ball was going they read from the opponent's swing: the share
    /// of the way towards it they moved before seeing it fly (0 for the serve).
    pub read: f64,
    /// The swing showed the other wing, and they leaned the wrong way.
    pub fooled: bool,
    /// Where reading the swing took them: 1 towards where they had to be, -1 away from it,
    /// 0 hardly anywhere.
    pub lean: i8,
    /// How much sooner the body was set for the stroke thanks to reading the swing (s;
    /// negative when it cost time).
    pub head: f64,
    /// When they knew where the ball was going, after the opponent's contact (s).
    pub know: f64,
    /// How far off they read the incoming topspin (rev/s, + read as more topspin than it had).
    pub misread: f64,
    /// A chop or push played nearly without spin, looking like the others.
    pub float: bool,
    /// The choice the stroke came from (tactics.rs): its arm among the strokes for the ball
    /// it answered (a `Kind`, or `tactics::DROP`), or against a short ball push short, push
    /// long or flick.
    pub arm: Option<u8>,
    /// Where it was meant to go: 0 the opponent's forehand, 1 their elbow, 2 their backhand.
    pub place: Option<u8>,
    /// How much was risked on it, after the serve: 0 safer, 1 as usual, 2 harder.
    pub tempo: Option<u8>,
}

impl Shot {
    pub(crate) fn new(n: u16, by: usize, kind: Kind, wing: Wing) -> Shot {
        Shot {
            n,
            by,
            kind,
            wing,
            serve: None,
            tech: None,
            situation: None,
            outcome: Outcome::NoShot,
            difficulty: 1.0,
            effort: 0.0,
            sigma: 0.0,
            time: 0.0,
            t: 0.0,
            ball_in: None,
            ball_out: None,
            aimed: None,
            face_speed: 0.0,
            target: None,
            land: None,
            clearance: None,
            body: None,
            moved: 0.0,
            late: 0.0,
            stretch: 0.0,
            forced: false,
            pivot: false,
            read: 0.0,
            fooled: false,
            lean: 0,
            head: 0.0,
            know: 0.0,
            misread: 0.0,
            float: false,
            arm: None,
            place: None,
            tempo: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Point {
    pub server: usize,
    pub winner: usize,
    pub lets: u32,
    pub shots: Vec<Shot>,
    /// The way each player covered in the point (m).
    pub travel: [f64; 2],
    /// The way each body went, when the sides were recording (`Side::record`).
    pub ways: Option<Box<[Way; 2]>>,
}

/// The ball just after its bounce on the next hitter's half, and when.
type Bounce = (Ball, f64);

/// In the role layout, the slots of a point's streams from which its strokes draw (stroke n
/// from this plus n); the serve attempts take the slots below.
const STROKE_SLOTS: u64 = 64;

/// Ends a point: counts the way covered up to its last contact, and lets both players learn
/// from it.
fn finish(
    sides: &mut [Side; 2],
    server: usize,
    winner: usize,
    lets: u32,
    shots: Vec<Shot>,
) -> Point {
    let t_end = shots.last().map_or(0.0, |s| s.t);
    let mut travel = [0.0; 2];
    for (i, s) in sides.iter_mut().enumerate() {
        s.travel += s.mv.path(s.mv.t0, t_end);
        travel[i] = s.travel;
    }
    let ways = match sides.each_mut().map(|s| s.way.as_mut()) {
        [Some(a), Some(b)] => Some(Box::new([
            std::mem::replace(a, Way::new(a.frame)),
            std::mem::replace(b, Way::new(b.frame)),
        ])),
        _ => None,
    };
    let point = Point {
        server,
        winner,
        lets,
        shots,
        travel,
        ways,
    };
    // both learn from it: what their choices brought, and what the opponent did
    for (i, s) in sides.iter_mut().enumerate() {
        s.tactics.learn(&point, i);
        s.habits.watch(&point, i);
    }
    point
}

/// Plays a point served by `server`, drawing its luck from `rng` in the layout `layout`
/// (luck.rs): in `Layout::Roles` every serve attempt and stroke draws from a stream of its
/// own, keyed by the first number of `rng`.
pub fn play_point(
    sides: &mut [Side; 2],
    server: usize,
    tun: &Tuning,
    rng: &mut Rng,
    layout: Layout,
) -> Point {
    let receiver = 1 - server;
    for s in sides.iter_mut() {
        s.travel = 0.0;
    }
    let stance = receive_stance(sides[receiver].player);
    sides[receiver].stand(stance);
    let key = match layout {
        Layout::Seq => 0,
        Layout::Roles => rng.next_u64(),
    };
    let mut lets = 0;
    let mut shots = Vec::with_capacity(8);
    let (mut win, mut t_prev) = loop {
        let mut dice = Dice::of(layout, rng, key, lets as u64);
        let (shot, bounce) = serve(sides, server, &mut dice);
        if shot.outcome == Outcome::Let && lets < 20 {
            lets += 1;
            continue;
        }
        let out = shot.outcome;
        shots.push(shot);
        match (out, bounce) {
            (Outcome::In, Some(b)) => {
                let win = window(b.0, b.1);
                let opp = sides[receiver].player;
                let at = sides[server].mv.at(0.0).0;
                sides[server].recover(0.0, Kind::Serve, at, Vec3::ZERO, &win, opp, tun);
                break (win, 0.0);
            }
            _ => {
                let winner = if out == Outcome::Edge {
                    server
                } else {
                    receiver
                };
                return finish(sides, server, winner, lets, shots);
            }
        }
    };
    let mut hitter = receiver;
    loop {
        let n = shots.len() as u16 + 1;
        let prev = shots.last().expect("the serve");
        let seen = look_of(prev, sides[1 - hitter].player, tun);
        let mut dice = Dice::of(layout, rng, key, STROKE_SLOTS + n as u64);
        let (shot, next, contact) = stroke(sides, hitter, n, (&win, t_prev, seen), tun, &mut dice);
        let (out, t, kind) = (shot.outcome, shot.t, shot.kind);
        shots.push(shot);
        match (out, next, contact) {
            (Outcome::In, Some(b), Some((p, v))) => {
                win = window(b.0, b.1);
                let opp = sides[1 - hitter].player;
                sides[hitter].recover(t, kind, p, v, &win, opp, tun);
                t_prev = t;
                hitter = 1 - hitter;
            }
            (Outcome::Edge, _, _) => return finish(sides, server, hitter, lets, shots),
            _ => return finish(sides, server, 1 - hitter, lets, shots),
        }
        if shots.len() >= 200 {
            // the expedite rule's spirit: an endless rally goes to the receiver
            return finish(sides, server, receiver, lets, shots);
        }
    }
}

/// What the opponent's swing showed of the incoming ball: the stroke, how disguised it was
/// (not at all when the hitter was forced into it), how well its spin was hidden, and how much
/// more topspin than the look of that stroke the ball has when it arrives (rev/s).
#[derive(Clone, Copy)]
struct Seen {
    kind: Kind,
    disguise: f64,
    hidden: f64,
    dev: f64,
    /// Where the hitter met the ball (world frame).
    from: Option<Vec3>,
    /// The serve it was, if a serve.
    serve: Option<ServeKind>,
}

/// What the swing of the stroke `prev` by `hitter` showed.
fn look_of(prev: &Shot, hitter: &Player, tun: &Tuning) -> Seen {
    let disguise = if prev.forced { 0.0 } else { hitter.disguise };
    let mut hidden = disguise * disguisable(prev.kind);
    let pips = prev.n > 1 && !hitter.rubber(prev.wing).grips();
    if pips {
        hidden = hidden.max(tun.pips_disguise);
    }
    let launch = prev.ball_out.map_or(0.0, |b| spin_parts(b.v, b.w).0);
    // the bounces take part of a difference in spin away: two for a serve, one for the rest
    // (measured on the model's own balls)
    let (look, keep) = if let Some(k) = prev.serve {
        (serve_look(hitter, k.spec().long), 0.5)
    } else if pips {
        ((1.0 - tun.pips_surprise) * launch, 0.7)
    } else {
        (stroke_look(hitter, prev.kind, prev.wing, tun), 0.7)
    };
    Seen {
        kind: prev.kind,
        disguise,
        hidden,
        dev: keep * (launch - look),
        from: prev.ball_out.map(|b| b.p),
        serve: prev.serve,
    }
}

/// The topspin a server's short or long serves have on average just after contact (rev/s):
/// a long fast serve shows itself in the swing, but the short ones look alike, and so do the
/// long ones, so a serve looks like the average of its group.
fn serve_look(server: &Player, long: bool) -> f64 {
    let sk = server.skill(Kind::Serve, Wing::Fh);
    let group = SERVES.iter().filter(|k| k.spec().long == long);
    let total: f64 = group.clone().map(|k| server.serves[k.index()]).sum();
    let mean: f64 = group
        .map(|k| server.serves[k.index()] * k.spec().top)
        .sum::<f64>()
        / total.max(1e-9);
    mean * sk.spin
}

/// The topspin a player's stroke of a kind has on average just after contact (rev/s): what
/// it looks like. A disguising player's chops and pushes count their floats in.
fn stroke_look(pl: &Player, kind: Kind, wing: Wing, tun: &Tuning) -> f64 {
    let top = lerp(envelope(kind).top, pl.aggression) * pl.skill(kind, wing).spin;
    top * (1.0 - (1.0 - FLOAT) * float_share(pl, kind, wing, tun))
}

/// The share of their strokes of a kind a player floats: chops and pushes, the more the
/// better they hide the spin.
fn float_share(pl: &Player, kind: Kind, wing: Wing, tun: &Tuning) -> f64 {
    if matches!(kind, Kind::Chop | Kind::Push) && pl.rubber(wing).grips() {
        tun.vary * pl.disguise
    } else {
        0.0
    }
}

/// The opponent's forehand side, as the sign of x in the hitter's frame.
fn opp_forehand(me: &Player, opp: &Player) -> f64 {
    if me.left_handed == opp.left_handed {
        -1.0
    } else {
        1.0
    }
}

fn lerp(r: (f64, f64), t: f64) -> f64 {
    r.0 + (r.1 - r.0) * t
}

/// Classifies how a flight ended for the hitter (frame fr).
fn outcome_of(f: &Flight, fr: Frame) -> Outcome {
    let p = fr.vec(f.ball.p);
    match f.end {
        End::Table if p.y > 0.0 => Outcome::In,
        End::Table if f.cord => Outcome::Net,
        End::Table => Outcome::OwnHalf,
        End::Edge if p.y > 0.0 => Outcome::Edge,
        End::Edge => Outcome::OwnHalf,
        End::NetMesh => Outcome::Net,
        End::Floor | End::Timeout => {
            if f.net.is_none() || p.y < 0.0 {
                Outcome::Net
            } else if p.x.abs() > HALF_W + 0.25 && p.y.abs() < HALF_L + 1.0 {
                Outcome::Wide
            } else {
                Outcome::Long
            }
        }
    }
}

fn serve(sides: &mut [Side; 2], by: usize, dice: &mut Dice) -> (Shot, Option<Bounce>) {
    let (side, recv) = pair(sides, by);
    let pl = side.player;
    let opp = recv.player;
    let fr = side.frame;
    let kind = SERVES[side.tactics.pick(Decision::Serve, dice, Role::ServeKind)];
    let spec = kind.spec();
    // how they serve it: the pendulum, the tomahawk... (where they stand, the racket's side,
    // which way the sidespin goes)
    let tech = TECHS[crate::rng::pick_by(&pl.serve_techs, dice.uniform(Role::ServeTech))];
    let sk = pl.skill(Kind::Serve, tech.wing());
    let mut shot = Shot::new(1, by, Kind::Serve, tech.wing());
    shot.serve = Some(kind);
    shot.tech = Some(tech);
    // the toss: a forehand serve's from the backhand corner, the server side-on behind it; a
    // backhand serve's nearer the middle, the server facing the table, the ball before their
    // left hip
    let (at, stance) = if tech == ServeTech::Backhand {
        let at = (dice.range(Role::Toss, -0.30, -0.05), -HALF_L - 0.15);
        (at, Vec3::new(at.0 + 0.12, -HALF_L - 0.45, 0.0))
    } else {
        let at = (dice.range(Role::Toss, -0.55, -0.30), -HALF_L - 0.15);
        (at, Vec3::new(at.0 - 0.30, -HALF_L - 0.45, 0.0))
    };
    side.stand(stance);
    shot.body = Some(fr.vec(stance));
    // where to: the opponent's forehand, their elbow or their backhand
    let s_fh = opp_forehand(pl, opp);
    let wide = if spec.long { HALF_W - 0.15 } else { 0.45 };
    let to = side.tactics.pick(Decision::ServeTo, dice, Role::ServeTo);
    shot.place = Some(to as u8);
    let x_t = match to {
        0 => s_fh * wide,
        1 => elbow_x(side, recv, 0.0).clamp(-wide, wide),
        _ => -s_fh * wide,
    } + dice.gauss(Role::ServeAcross, 0.06);
    let y_t = dice.range(Role::ServeDepth, spec.depth.0, spec.depth.1);
    let clear = dice.range(Role::ServeClear, spec.clear.0, spec.clear.1);
    let y1 = -dice.range(Role::ServeFirst, spec.first.0, spec.first.1);
    let spin = Spin::rps(spec.top * sk.spin, spec.side * sk.spin * tech.side_sign());
    let memo = side.serve_memory[kind.index()];
    let aim = aim_serve(at, spin, y1, (x_t, y_t), clear, memo)
        .or_else(|| aim_serve(at, spin, y1, (x_t, y_t), clear, None));
    shot.target = Some(fr.vec(Vec3::new(x_t, y_t, TABLE_C)));
    let Some(aim) = aim else {
        shot.outcome = Outcome::NoShot;
        return (shot, None);
    };
    side.serve_memory[kind.index()] = Some(aim.x);
    let p0 = aim.p0;
    // the racket: the tossed ball falls at 1.8 m/s without spin
    let toss = Vec3::new(0.0, 0.0, -1.8);
    let env = envelope(Kind::Serve);
    let rubber = Rubber::INVERTED;
    let (face, _) = grip_face(toss, Vec3::ZERO, aim.v, aim.w, &rubber, env.brush_max);
    let fast = face.v.length() / (env.racket_max * sk.power);
    let sigma = env.face_err * sk.precision * pl.consistency * (0.7 + 0.6 * fast * fast);
    let gain = speed_gain(toss, Vec3::ZERO, &face, &rubber);
    let errs = Errors {
        face: sigma.to_radians(),
        speed: 0.025 * sigma / gain,
        dir: 0.5 * sigma.to_radians(),
    };
    let real = deliver(face, aim.v, &errs, dice);
    let (v, w) = racket_impact(toss, Vec3::ZERO, real.v, real.n, &rubber);
    let start = fr.ball(Ball::new(p0, v, w));
    shot.sigma = sigma;
    shot.face_speed = face.v.length();
    shot.ball_out = Some(start);
    if !meets(toss, real.v, real.n) {
        shot.outcome = Outcome::Whiff;
        return (shot, None);
    }
    // first bounce on the server's own half, then on the receiver's
    let f1 = fly(start, 0.0, 3.0);
    let own = |p: Vec3| fr.vec(p).y < 0.0;
    if f1.end != End::Table || !own(f1.ball.p) {
        shot.outcome = match outcome_of(&f1, fr) {
            Outcome::In => Outcome::OwnHalf,
            o => o,
        };
        return (shot, None);
    }
    let (bv, bw) = table_bounce(f1.ball.v, f1.ball.w);
    let f2 = fly(Ball::new(f1.ball.p, bv, bw), f1.t, 3.0);
    let cord = f1.cord || f2.cord;
    shot.clearance = f2.net.map(|n| n.clearance());
    shot.land = Some(f2.ball.p);
    shot.outcome = match outcome_of(&f2, fr) {
        Outcome::In | Outcome::Edge if cord => Outcome::Let,
        Outcome::OwnHalf => Outcome::Net,
        o => o,
    };
    if shot.outcome == Outcome::In {
        let (v2, w2) = table_bounce(f2.ball.v, f2.ball.w);
        return (shot, Some((Ball::new(f2.ball.p, v2, w2), f2.t)));
    }
    (shot, None)
}

/// What the hitter reads of the incoming ball after its bounce (exactly, in this stage).
struct Read {
    short: bool,
    peak: usize,
    z_peak: f64,
    /// Spin relative to its direction of flight, rev/s (+ topspin).
    top: f64,
    speed: f64,
}

/// A ball the racket can get to: over the table high enough to get under it, behind the
/// table above knee height, not absurdly far.
fn playable(p: Vec3) -> bool {
    let z_min = if p.y > -HALF_L { TABLE_C + 0.02 } else { 0.30 };
    p.z >= z_min && p.y > -6.0 && p.x.abs() < HALF_W + 1.6
}

fn situation(r: &Read) -> Situation {
    if r.z_peak >= 1.20 {
        Situation::High
    } else if r.short {
        Situation::Short
    } else if r.top <= -12.0 {
        Situation::LongBack
    } else if r.speed >= 8.5 || r.top >= 55.0 {
        Situation::TopFast
    } else {
        Situation::TopSlow
    }
}

/// The lowest a falling ball is taken with a stroke.
fn lowest(kind: Kind) -> f64 {
    match kind {
        Kind::Chop | Kind::Lob => 0.45,
        Kind::Loop => 0.65,
        _ => 0.80,
    }
}

/// Where along the path the player likes to hit the ball, for a timing.
fn contact_index(
    path: &[Ball],
    ok: &[bool],
    timing: Timing,
    kind: Kind,
    r: &Read,
) -> Option<usize> {
    let n = path.len();
    let first_ok = (0..n).find(|&i| ok[i])?;
    let nearest_ok = |i: usize| -> usize {
        if ok[i] {
            return i;
        }
        (i..n)
            .find(|&j| ok[j])
            .or_else(|| (0..i).rev().find(|&j| ok[j]))
            .unwrap_or(first_ok)
    };
    let timing = if r.short {
        match timing {
            Timing::Late(_) => Timing::Peak,
            t => t,
        }
    } else {
        timing
    };
    let i = match timing {
        Timing::Peak => r.peak,
        Timing::Early => {
            let z = TABLE_C + 0.65 * (r.z_peak - TABLE_C);
            (0..=r.peak).find(|&i| path[i].p.z >= z).unwrap_or(r.peak)
        }
        Timing::Late(d) => {
            let z_low = lowest(kind);
            let y = -HALF_L - d;
            match (r.peak..n).find(|&i| path[i].p.y <= y) {
                Some(i) if path[i].p.z >= z_low => i,
                _ => (r.peak..n)
                    .rev()
                    .find(|&i| path[i].p.z >= z_low && ok[i])
                    .unwrap_or(r.peak),
            }
        }
    };
    Some(nearest_ok(i.min(n - 1)))
}

/// The stroke a player chooses for a ball of a kind, from their tactics (a drop shot only if
/// `drop_ok`): the stroke, whether a push is to go short, and the arm it came from.
fn choose_stroke(
    tac: &Tactics,
    sit: Situation,
    drop_ok: bool,
    dice: &mut Dice,
) -> (Kind, bool, usize) {
    let mut w = tac.weights(Decision::of(sit));
    if !drop_ok {
        w[DROP] = 0.0;
    }
    if sit != Situation::Short && w.iter().all(|&x| x <= 0.0) {
        let k = match sit {
            Situation::LongBack => Kind::Push,
            Situation::High => Kind::Drive,
            _ => Kind::Block,
        };
        return (k, false, k.index());
    }
    let a = draw(&w, dice, Role::Choice);
    let (k, short) = stroke_of(sit, a);
    (k, short, a)
}

/// What a slippery rubber plays instead of a stroke that needs its own topspin.
fn on_pips(pl: &Player, wing: Wing, kind: Kind, sit: Situation, b: Vec3) -> Kind {
    if pl.rubber(wing).grips() {
        return kind;
    }
    let attack = matches!(kind, Kind::Loop | Kind::Drive | Kind::Smash | Kind::Lob);
    match sit {
        _ if attack && -HALF_L - b.y > 1.2 => Kind::Chop,
        // near the table a backspin or slow ball is pushed back, its spin turned round
        Situation::Short | Situation::LongBack | Situation::TopSlow
            if attack || kind == Kind::Block =>
        {
            Kind::Push
        }
        _ if attack => Kind::Block,
        _ if kind == Kind::Flick => Kind::Push,
        _ => kind,
    }
}

/// How a backhand that does not attack keeps a ball in play.
fn control(sit: Situation, kind: Kind) -> Kind {
    let k = match sit {
        Situation::Short | Situation::LongBack => Kind::Push,
        Situation::TopSlow | Situation::High => Kind::Drive,
        Situation::TopFast => Kind::Block,
    };
    if allowed(sit, k) { k } else { kind }
}

/// What a player too late or too stretched for an attack plays instead.
fn defensive(kind: Kind, sit: Situation, b: Vec3) -> Kind {
    let behind = -HALF_L - b.y;
    let k = match (kind, sit) {
        (Kind::Flick, _) => Kind::Push,
        (Kind::Smash, Situation::High) => Kind::Drive,
        (_, Situation::High) => kind,
        (_, Situation::LongBack | Situation::Short) if behind < 1.2 => Kind::Push,
        (_, Situation::LongBack | Situation::Short) => Kind::Chop,
        _ if behind < 1.5 => Kind::Block,
        _ => Kind::Lob,
    };
    if allowed(sit, k) { k } else { kind }
}

/// Difficulty from the body: lateness and stretch. Lateness costs a stroke in proportion to
/// how long it takes to prepare: a late block is still a block, a late topspin is a poor one.
fn move_cost(kind: Kind, r: &Reach, tun: &Tuning) -> f64 {
    let big = stroke_time(kind).prep / 0.4;
    tun.k_late * big * r.late.min(0.25) / 0.1 + tun.k_stretch * (r.stretch / 0.3).powi(2)
}

/// Difficulty from where the ball is met: far from the player's distance, or an attack on a
/// ball below the net.
fn place_cost(pl: &Player, kind: Kind, b: &Ball, tun: &Tuning) -> f64 {
    let behind = -HALF_L - b.p.y;
    let mut d = tun.k_dist * pl.coping.distance * ((behind - pl.distance).abs() - 1.0).max(0.0);
    if kind.attacking() {
        d += tun.k_low * ((0.92 - b.p.z).max(0.0) / 0.2);
    }
    d
}

/// The point of the ball's path to meet it at with a stroke: the one the player likes
/// (`pref`), unless another saves more in lateness, stretch and comfort than the change
/// costs them. None when the racket cannot get to the ball anywhere.
#[allow(clippy::too_many_arguments)]
fn best_contact(
    path: &[Ball],
    times: &[f64],
    ok: &[bool],
    peak: usize,
    kind: Kind,
    wing: Wing,
    pref: usize,
    feet: &Feet,
    pl: &Player,
    tun: &Tuning,
) -> Option<(usize, Reach)> {
    let low = lowest(kind);
    let mut best: Option<(f64, usize, Reach)> = None;
    for i in (0..path.len()).step_by(2).chain(std::iter::once(pref)) {
        let b = &path[i];
        if !ok[i] || (i > peak && b.p.z < low && i != pref) {
            continue;
        }
        let r = feet.reach(kind, wing, b.p, times[i]);
        if r.out() {
            continue;
        }
        let cost = pl.coping.reach * move_cost(kind, &r, tun)
            + place_cost(pl, kind, b, tun)
            + tun.k_pref * (times[i] - times[pref]).abs() / 0.1;
        if best.as_ref().is_none_or(|(c, _, _)| cost < *c) {
            best = Some((cost, i, r));
        }
    }
    best.map(|(_, i, r)| (i, r))
}

/// How difficult a stroke is: `dt` is the time since the opponent's contact, `know` when the
/// player knew where the ball was going.
#[allow(clippy::too_many_arguments)]
fn difficulty(
    pl: &Player,
    kind: Kind,
    b: &Ball,
    dt: f64,
    know: f64,
    reach: &Reach,
    tun: &Tuning,
) -> f64 {
    let spin = b.w.length() / TWO_PI;
    let prep = stroke_time(kind).prep + know;
    let mut d = 1.0
        + tun.k_time * pl.coping.speed * ((prep - dt).max(0.0) / tun.t_scale)
        + tun.k_speed
            * if kind.attacking() {
                1.0
            } else {
                tun.passive_speed
            }
            * pl.coping.speed
            * (b.v.length() / 10.0).powi(2)
        + tun.k_spin * pl.coping.spin * (spin / 100.0)
        + pl.coping.reach * move_cost(kind, reach, tun)
        + place_cost(pl, kind, b, tun);
    if kind.attacking() {
        let (top, _) = spin_parts(b.v, b.w);
        d += tun.k_back * pl.coping.spin * ((-top).max(0.0) / 100.0);
    }
    d
}

/// Where to send the ball (hitter's frame) with the risk `risk` takes, and the arm of the
/// placement chosen: the opponent's forehand corner, their elbow or their backhand corner.
#[allow(clippy::too_many_arguments)]
fn choose_target(
    pl: &Player,
    opp: &Player,
    tac: &Tactics,
    kind: Kind,
    push_short: bool,
    elbow: f64,
    risk: f64,
    dice: &mut Dice,
) -> ((f64, f64), usize) {
    let s_fh = opp_forehand(pl, opp);
    // the depth margin: about 0.4 m short of the end line balances the risk of going long
    // with that of the net for a rally topspin (examples/margins.rs); risk takers aim deeper
    let m_d = 0.18 + 0.40 * (1.0 - risk);
    let m_s = 0.06 + 0.20 * (1.0 - risk);
    let corner = HALF_W - m_s;
    let to = tac.pick(Decision::Place, dice, Role::Place);
    let mut x = match to {
        0 => s_fh * corner,
        1 => elbow.clamp(-corner, corner),
        _ => -s_fh * corner,
    } + dice.gauss(Role::AimAcross, 0.07);
    let y = match kind {
        Kind::Push if push_short => {
            x *= 0.6;
            0.30 + dice.gauss(Role::AimDepth, 0.04)
        }
        Kind::Block => HALF_L - m_d - 0.12 + dice.gauss(Role::AimDepth, 0.06),
        _ => HALF_L - m_d + dice.gauss(Role::AimDepth, 0.06),
    };
    (
        (
            x.clamp(-HALF_W + 0.04, HALF_W - 0.04),
            y.clamp(0.18, HALF_L - 0.04),
        ),
        to,
    )
}

/// The face for a planned ball, and the spin it really gives.
fn face_for(b: &Ball, aim: &Aim, rubber: &Rubber, env: &Envelope) -> Option<(Face, Vec3)> {
    if rubber.grips() {
        Some(grip_face(b.v, b.w, aim.v, aim.w, rubber, env.brush_max))
    } else {
        slide_face(b.v, b.w, aim.v, rubber, env.slide)
    }
}

/// How much the speed the ball leaves with changes with the face's speed, both as fractions.
/// Brushing a fast ball, a small change of the face's speed changes the ball's a lot more.
fn speed_gain(v_in: Vec3, w_in: Vec3, face: &Face, rubber: &Rubber) -> f64 {
    let out = |k: f64| {
        racket_impact(v_in, w_in, face.v * k, face.n, rubber)
            .0
            .length()
    };
    let mid = out(1.0);
    if mid < 1e-6 {
        return 1.0;
    }
    ((out(1.01) - out(0.99)) / (0.02 * mid)).clamp(0.3, 5.0)
}

/// The plan of a stroke: what it should do to the ball, how much to risk on it (0..1, the
/// player's `risk` changed by the tempo), and whether it is a drop shot.
struct Plan {
    target: (f64, f64),
    speed: f64,
    top: f64,
    side: f64,
    risk: f64,
    drop: bool,
}

/// The ball to aim at for a plan. A push off a slippery rubber has no backspin of its own to
/// hold it up, so it is played over the net twice as high (`floats`).
fn aim_plan(
    b: &Ball,
    env: &Envelope,
    plan: &Plan,
    spin: Spin,
    effort: f64,
    floats: bool,
) -> Option<Aim> {
    match env.aim {
        AimBy::Speed => {
            let min_c = lerp(env.clear, plan.risk);
            match aim_speed(b.p, spin, plan.target, plan.speed) {
                Some(a) if a.clearance() >= min_c => Some(a),
                _ => aim_clearance(b.p, spin, plan.target, min_c, plan.speed),
            }
        }
        AimBy::Clearance if plan.drop => {
            aim_clearance(b.p, spin, plan.target, lerp(DROP_CLEAR, effort), plan.speed)
        }
        AimBy::Clearance => {
            let c = lerp(env.clear, 0.5 * effort + 0.5 * plan.risk);
            let c = if floats { 2.0 * c } else { c };
            aim_clearance(b.p, spin, plan.target, c, plan.speed)
        }
    }
}

/// A stroke as played: the ball just after contact, the face planned, the face angle error
/// used, where it was aimed, and the ball as it was meant to leave.
struct Played {
    ball: Ball,
    face: Face,
    sigma: f64,
    target: (f64, f64),
    aimed: Ball,
    /// Whether the face as delivered met the ball at all.
    touched: bool,
}

/// Aims the plan, finds the face, and delivers it with errors. `power` is the share of the
/// player's racket speed the stroke has (less when stretched or late).
#[allow(clippy::too_many_arguments)]
fn execute(
    pl: &Player,
    kind: Kind,
    wing: Wing,
    b: &Ball,
    seen: Vec3,
    mut plan: Plan,
    effort: f64,
    d: f64,
    power: f64,
    tun: &Tuning,
    dice: &mut Dice,
) -> Option<Played> {
    let env = envelope(kind);
    // the player sets the face for the ball as they see it
    let b_seen = Ball::new(b.p, b.v, seen);
    let sk = pl.skill(kind, wing);
    let rubber = *pl.rubber(wing);
    let mut found = None;
    for attempt in 0..2 {
        let spin = Spin::rps(plan.top, plan.side);
        let floats = kind == Kind::Push && !rubber.grips();
        let mut aim = aim_plan(b, &env, &plan, spin, effort, floats).or_else(|| {
            aim_clearance(b.p, Spin::rps(plan.top * 0.5, 0.0), (0.0, 0.95), 0.18, 8.0)
        })?;
        let (mut face, mut w_real) = face_for(&b_seen, &aim, &rubber, &env)?;
        // with the spin the face really gives, aim again
        let off = |w_real: Vec3, aim: &Aim| (w_real - aim.w).length() > 0.06 * aim.w.length() + 6.0;
        for _ in 0..3 {
            if !off(w_real, &aim) {
                break;
            }
            let again = match env.aim {
                AimBy::Speed => aim_speed(b.p, Spin::Abs(w_real), plan.target, aim.v.length()),
                AimBy::Clearance => aim_clearance(
                    b.p,
                    Spin::Abs(w_real),
                    plan.target,
                    aim.clearance(),
                    aim.v.length(),
                ),
            }
            // failing that, a safe ball with the spin the face really gives
            .or_else(|| aim_clearance(b.p, Spin::Abs(w_real), plan.target, 0.15, aim.v.length()));
            let Some(a) = again else { break };
            aim = a;
            (face, w_real) = face_for(&b_seen, &aim, &rubber, &env)?;
        }
        if off(w_real, &aim) && (w_real - aim.w).length() > 0.3 * aim.w.length() + 20.0 {
            return None; // no stroke this rubber can make sends the ball where it is wanted
        }
        let fast = face.v.length() / (env.racket_max * sk.power * power);
        found = Some((aim, face, fast));
        if fast <= 1.25 || attempt == 1 {
            break;
        }
        // too fast a face for this stroke: less spin and speed
        plan.top *= 0.7;
        plan.speed *= 0.9;
    }
    let (aim, face, fast) = found?;
    let sigma = env.face_err
        * sk.precision
        * pl.consistency
        * d
        * (tun.effort_base + tun.effort_gain * fast * fast)
        * tun.sigma_scale;
    let gain = speed_gain(b.v, b.w, &face, &rubber);
    let errs = Errors {
        face: sigma.to_radians(),
        speed: tun.speed_err * sigma / gain,
        dir: tun.dir_ratio * sigma.to_radians(),
    };
    let real = deliver(face, aim.v, &errs, dice);
    let (v, w) = racket_impact(b.v, b.w, real.v, real.n, &rubber);
    Some(Played {
        ball: Ball::new(b.p, v, w),
        face,
        sigma,
        target: plan.target,
        aimed: Ball::new(b.p, aim.v, aim.w),
        touched: meets(b.v, real.v, real.n),
    })
}

/// Forehand or backhand for a ball at p at time t: whichever puts it beside them sooner, the
/// forehand helped by how much they like it (stepping in or back is the same for both). Also
/// how close the call was (s; negative for the forehand).
fn pick_wing(feet: &Feet, kind: Kind, p: Vec3, t: f64, fh_bias: f64) -> (Wing, f64) {
    let when = |r: &Reach| r.mv.across() + if r.out() { 9.0 } else { 0.0 };
    let fh = feet.reach(kind, Wing::Fh, p, t);
    let bh = feet.reach(kind, Wing::Bh, p, t);
    let call = when(&fh) - fh_bias - when(&bh);
    (if call < 0.0 { Wing::Fh } else { Wing::Bh }, call)
}

/// What reading the opponent's swing does for the body: from t0, just after the opponent's
/// contact, it heads q of the way towards where the player reads the ball goes (to the other
/// wing when the swing fooled them), until they see the ball fly.
struct Anticipation {
    mv: Move,
    t0: f64,
    q: f64,
    fooled: bool,
}

/// `times`: the opponent's contact, when the ball gets to where the player means to meet it
/// (`ball`, their frame), and when they see it fly.
fn anticipate(
    me: &Side,
    look: Seen,
    kind: Kind,
    ball: Vec3,
    times: (f64, f64, f64),
    tun: &Tuning,
    dice: &mut Dice,
) -> Anticipation {
    let (t_prev, t_ball, t_see) = times;
    let pl = me.player;
    let before = me.mv;
    // not before their own follow-through is over
    let t0 = (t_prev + tun.read_lag).max(before.t0);
    let q = read_quality(pl.anticipation, look.kind, look.disguise, tun.k_hide);
    let fooled = dice.chance(
        Role::Fool,
        fool_chance(pl.anticipation, look.kind, look.disguise, tun.k_fool),
    );
    // where the hitter met the ball, in the reader's frame like `ball`
    let dist = look.from.map_or(READ_AT, |f| {
        let f = me.frame.vec(f);
        (ball.x - f.x).hypot(ball.y - f.y)
    });
    let (sx, sy) = read_error(q, dist);
    let s = far(dist);
    let (ex, ey) = (
        dice.gauss(Role::ReadAcross, sx).clamp(-1.2 * s, 1.2 * s),
        dice.gauss(Role::ReadDepth, sy).clamp(-0.9 * s, 0.9 * s),
    );
    if q < 0.02 || t0 >= t_see.min(t_ball) {
        return Anticipation {
            mv: before,
            t0,
            q: 0.0,
            fooled: false,
        };
    }
    let ready = before.to();
    let read = if fooled {
        // the other wing: the ball mirrored about where their forehand and backhand meet
        let cross = ready.x + crossover(pl);
        Vec3::new(2.0 * cross - ball.x, ball.y + ey, ball.z)
    } else {
        Vec3::new(ball.x + ex, ball.y + ey, ball.z)
    };
    let feet = Feet {
        before,
        t_react: t0,
        legs: me.legs(tun),
    };
    let (wing, _) = pick_wing(&feet, kind, read, t_ball, pl.fh_bias);
    let to = feet.reach(kind, wing, read, t_ball).mv.to();
    let mut aim = ready + (to - ready) * q;
    aim.x = aim.x.clamp(-1.5, 1.5);
    aim.y = aim.y.min(-HALF_L - CLOSEST);
    let (p, v) = before.at(t0);
    Anticipation {
        mv: Move::new(t0, p, v, aim, &feet.legs),
        t0,
        q,
        fooled,
    }
}

/// Where reading the swing took the body, against where the stroke wants the hips: 1 nearer,
/// -1 farther, 0 hardly anywhere.
fn lean_of(before: &Move, ant: &Anticipation, kind: Kind, wing: Wing, ball: Vec3) -> i8 {
    let (side, front) = sweet_spot(kind, wing);
    let goal = Vec3::new(ball.x - side, ball.y - front, 0.0);
    let (ready, leaned) = (before.to(), ant.mv.to());
    if ant.q <= 0.0 || (leaned - ready).length() < 0.05 {
        return 0;
    }
    if (leaned - goal).length() < (ready - goal).length() {
        1
    } else {
        -1
    }
}

/// Puts the body on its way: on the move reading the swing started, then, once they see the
/// ball, on the move to the stroke at t_c. Returns the way covered to the ball, from just
/// after the opponent's contact (from seeing the ball, when they read nothing).
fn go(me: &mut Side, ant: &Anticipation, feet: &Feet, reach: &Reach, t_c: f64) -> f64 {
    let mut moved = 0.0;
    if ant.q > 0.0 && ant.t0 < t_c {
        me.switch(ant.t0, ant.mv);
        moved += ant.mv.path(ant.t0, feet.t_react.min(t_c));
    }
    if t_c > feet.t_react {
        me.switch(feet.t_react, reach.mv);
        moved += reach.mv.path(feet.t_react, t_c);
    }
    moved
}

/// The body at contact (hitter's frame): where and how fast.
type Contact = (Vec3, Vec3);

#[allow(clippy::too_many_arguments)]
fn stroke(
    sides: &mut [Side; 2],
    by: usize,
    n: u16,
    came: (&Window, f64, Seen),
    tun: &Tuning,
    dice: &mut Dice,
) -> (Shot, Option<Bounce>, Option<Contact>) {
    let (win, t_prev, look) = came;
    let (me, them) = pair(sides, by);
    let pl = me.player;
    let opp = them.player;
    let fr = me.frame;
    let path: Vec<Ball> = win.samples.iter().map(|(_, b)| fr.ball(*b)).collect();
    let times: Vec<f64> = win.samples.iter().map(|(t, _)| *t).collect();
    let ok: Vec<bool> = path.iter().map(|b| playable(b.p)).collect();
    let mut shot = Shot::new(n, by, Kind::Block, Wing::Fh);
    let after = path[0];
    let peak = (0..path.len())
        .filter(|&i| ok[i])
        .max_by(|&a, &b| path[a].p.z.total_cmp(&path[b].p.z));
    let Some(peak) = peak else {
        shot.outcome = Outcome::Missed;
        return (shot, None, None);
    };
    let (top, _) = spin_parts(after.v, after.w);
    let read = Read {
        short: win.second_bounce,
        peak,
        z_peak: path[peak].p.z,
        top,
        speed: after.v.length(),
    };
    let sit = situation(&read);
    // a drop shot only against a ball that can be met near the table
    let drop_ok = -HALF_L - path[peak].p.y <= DROP_REACH;
    let (wanted, push_short, arm) = choose_stroke(&me.tactics, sit, drop_ok, dice);
    shot.arm = Some(arm as u8);
    // a slow backspin ball is attacked close to the table, at the top of its bounce
    let timing = match (sit, pl.timing[wanted.index()]) {
        (Situation::LongBack, Timing::Late(_)) if wanted.attacking() => Timing::Peak,
        (_, t) => t,
    };
    let Some(pref) = contact_index(&path, &ok, timing, wanted, &read) else {
        shot.outcome = Outcome::Missed;
        return (shot, None, None);
    };
    let (b_pref, t_pref) = (path[pref], times[pref]);
    let before = me.mv;
    // they see the ball fly a reaction time after the opponent's contact; reading the swing,
    // they have been moving towards where they think it goes since just after the contact
    let reaction = pl.reaction * (1.0 + dice.gauss(Role::Reaction, tun.react_sd)).clamp(0.6, 1.6);
    let t_see = t_prev + reaction;
    let ant = anticipate(
        me,
        look,
        wanted,
        b_pref.p,
        (t_prev, t_pref, t_see),
        tun,
        dice,
    );
    let mut feet = Feet {
        before: ant.mv,
        t_react: t_see,
        legs: me.legs(tun),
    };
    let (mut wing, call) = pick_wing(&feet, wanted, b_pref.p, t_pref, pl.fh_bias);
    // a ball as far from either takes a moment to decide on
    feet.t_react += tun.hesitate * (1.0 - call.abs() / 0.06).max(0.0);
    // stepping round the backhand corner to attack with the forehand, when there is time
    let mut pivot = false;
    if wing == Wing::Bh && matches!(wanted, Kind::Loop | Kind::Drive | Kind::Smash) {
        let r = feet.reach(wanted, Wing::Fh, b_pref.p, t_pref);
        if r.late == 0.0 && r.stretch == 0.0 && dice.chance(Role::Pivot, pl.pivot) {
            wing = Wing::Fh;
            pivot = true;
        }
    }
    // a backhand that is not for attacking keeps the ball in play instead
    let wanted = if wing == Wing::Bh
        && matches!(wanted, Kind::Loop | Kind::Smash)
        && pl.bh_attack < 1.0
        && !dice.chance(Role::BhAttack, pl.bh_attack)
    {
        control(sit, wanted)
    } else {
        wanted
    };
    // a slippery rubber cannot make topspin of its own: it blocks, chops and pushes
    let wanted = on_pips(pl, wing, wanted, sit, b_pref.p);
    shot.kind = wanted;
    shot.wing = wing;
    shot.situation = Some(sit);
    shot.pivot = pivot;
    // where to meet the ball: as they like it, unless moving the contact saves enough
    let Some((mut i, mut reach)) =
        best_contact(&path, &times, &ok, peak, wanted, wing, pref, &feet, pl, tun)
    else {
        // nowhere along its path can they get the racket to it
        let r = feet.reach(wanted, wing, b_pref.p, t_pref);
        shot.moved = go(me, &ant, &feet, &r, t_pref);
        shot.outcome = Outcome::Missed;
        shot.time = t_pref - t_prev;
        shot.t = t_pref;
        shot.ball_in = Some(fr.ball(b_pref));
        shot.body = Some(fr.vec(me.mv.at(t_pref).0));
        shot.late = r.late;
        shot.stretch = r.stretch;
        shot.read = ant.q;
        return (shot, None, None);
    };
    let mut kind = wanted;
    // too late or too stretched to attack: a defensive stroke instead
    if kind.attacking() && (reach.late > tun.force_late || reach.stretch > tun.force_stretch) {
        let k = defensive(kind, sit, path[i].p);
        if k != kind
            && let Some((j, r)) = best_contact(&path, &times, &ok, peak, k, wing, i, &feet, pl, tun)
        {
            kind = k;
            i = j;
            reach = r;
            shot.forced = true;
        }
    }
    let b = path[i];
    let t_c = times[i];
    // where reading the swing took them, and the time it gained them
    let lean = lean_of(&before, &ant, kind, wing, b.p);
    shot.read = ant.q;
    shot.lean = lean;
    shot.fooled = ant.fooled && lean < 0;
    if t_c > feet.t_react {
        let plain = Feet { before, ..feet }.reach(kind, wing, b.p, t_c);
        shot.head = plain.mv.arrival() - reach.mv.arrival();
    }
    // when they knew where it was going: when they saw it fly, sooner the more they read of
    // the swing, a moment later when it fooled them
    let t_know = if shot.fooled {
        feet.t_react + tun.hesitate
    } else if lean > 0 {
        feet.t_react - ant.q * (feet.t_react - ant.t0)
    } else {
        feet.t_react
    };
    shot.know = t_know - t_prev;
    let d = difficulty(pl, kind, &b, t_c - t_prev, shot.know, &reach, tun);
    // the body goes for it
    shot.moved = go(me, &ant, &feet, &reach, t_c);
    let (p_c, v_c) = me.mv.at(t_c);
    shot.body = Some(fr.vec(p_c));
    shot.late = reach.late;
    shot.stretch = reach.stretch;
    // reaching or late, the racket does not get its full speed
    let power = 1.0 - 0.35 * (reach.stretch / REACH).min(1.0) - 0.8 * reach.late.min(0.15);
    // the topspin as the player reads it: towards the look of the stroke, the more the less
    // they could watch the ball fly before their forward swing, with some noise (the side of
    // a sidespin the swing shows)
    let t_view = t_c - stroke_time(kind).set - t_see;
    let swing = swing_share(t_view, tun.view_tau);
    let r = misread_share(pl.spin_reading, look.hidden, swing, tun.k_read);
    // a serve they have returned many times in the match they read better
    let r = r * (1.0 - tun.k_used * look.serve.map_or(0.0, |k| me.habits.used_to(k)));
    let off = -r * look.dev + dice.gauss(Role::Misread, 0.6 * r * look.dev.abs());
    let n0 = tun.spin_noise * TWO_PI;
    let noise = Vec3::new(
        dice.gauss(Role::SeeX, n0),
        dice.gauss(Role::SeeY, n0),
        dice.gauss(Role::SeeZ, n0),
    );
    let seen = b.w + topspin(b.v, off) + noise;
    shot.misread = spin_parts(b.v, seen).0 - spin_parts(b.v, b.w).0;
    // how much to risk on it: their aggression and margins, safer or harder as their tactics say
    let tempo = me.tactics.pick(Decision::Tempo, dice, Role::Tempo);
    shot.tempo = Some(tempo as u8);
    let (more, more_risk) = TEMPO[tempo];
    let base = match sit {
        Situation::High => 0.65 + 0.35 * pl.aggression,
        Situation::TopFast => 0.8 * pl.aggression,
        _ => pl.aggression,
    } + more;
    let risk = (pl.risk + more_risk).clamp(0.0, 1.0);
    let effort =
        ((base + dice.gauss(Role::Effort, 0.10)) / (1.0 + 0.3 * (d - 1.0))).clamp(0.0, 1.0);
    let elbow = elbow_x(me, them, t_c + 0.45);
    let (target, to) = choose_target(pl, opp, &me.tactics, kind, push_short, elbow, risk, dice);
    shot.place = Some(to as u8);
    let env = envelope(kind);
    let sk = pl.skill(kind, wing);
    let mut speed = lerp(env.speed, effort) * sk.power * power;
    let mut top = lerp(env.top, effort) * sk.spin;
    if kind == Kind::Loop && read.top < -12.0 {
        speed *= 0.82;
        top *= 1.1;
    } else if kind == Kind::Loop && sit == Situation::TopFast {
        top *= 0.85;
    }
    // a disguising player floats some chops and pushes: the same swing, hardly any spin
    if !shot.forced && dice.chance(Role::Float, float_share(pl, kind, wing, tun)) {
        top *= FLOAT;
        shot.float = true;
    }
    let plan = Plan {
        target,
        speed,
        top,
        side: dice.gauss(Role::Sidespin, env.side),
        risk,
        drop: arm == DROP && kind == Kind::Push,
    };
    shot.kind = kind;
    shot.difficulty = d;
    shot.effort = effort;
    shot.time = t_c - t_prev;
    shot.t = t_c;
    shot.ball_in = Some(fr.ball(b));
    let contact = Some((p_c, v_c));
    let Some(Played {
        ball: out,
        face,
        sigma,
        target,
        aimed,
        touched,
    }) = execute(pl, kind, wing, &b, seen, plan, effort, d, power, tun, dice)
    else {
        shot.outcome = Outcome::NoShot;
        return (shot, None, contact);
    };
    shot.sigma = sigma;
    shot.face_speed = face.v.length();
    shot.aimed = Some(fr.ball(aimed));
    shot.target = Some(fr.vec(Vec3::new(target.0, target.1, TABLE_C)));
    let start = fr.ball(out);
    shot.ball_out = Some(start);
    if !touched {
        // a face set almost along the ball's path, a little off, goes past it
        shot.outcome = Outcome::Whiff;
        return (shot, None, contact);
    }
    let f = fly(start, t_c, 3.0);
    shot.clearance = f.net.map(|c| c.clearance());
    shot.land = Some(f.ball.p);
    shot.outcome = outcome_of(&f, fr);
    if shot.outcome == Outcome::In {
        let (v2, w2) = table_bounce(f.ball.v, f.ball.w);
        return (shot, Some((Ball::new(f.ball.p, v2, w2), f.t)), contact);
    }
    (shot, None, contact)
}
