//! The strokes and serves, and what a professional's version of each does to the ball.
//! The numbers are typical elite values (ball speed and spin just after contact); a
//! player's skill scales them (player.rs).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Serve,
    Push,
    Drive,
    Loop,
    Flick,
    Block,
    Chop,
    Smash,
    Lob,
}

pub const N_KINDS: usize = 9;
pub const KINDS: [Kind; N_KINDS] = [
    Kind::Serve,
    Kind::Push,
    Kind::Drive,
    Kind::Loop,
    Kind::Flick,
    Kind::Block,
    Kind::Chop,
    Kind::Smash,
    Kind::Lob,
];

impl Kind {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn id(self) -> &'static str {
        match self {
            Kind::Serve => "serve",
            Kind::Push => "push",
            Kind::Drive => "drive",
            Kind::Loop => "loop",
            Kind::Flick => "flick",
            Kind::Block => "block",
            Kind::Chop => "chop",
            Kind::Smash => "smash",
            Kind::Lob => "lob",
        }
    }

    /// The Russian name, for reports.
    pub fn ru(self) -> &'static str {
        match self {
            Kind::Serve => "подача",
            Kind::Push => "подрезка",
            Kind::Drive => "накат",
            Kind::Loop => "топспин",
            Kind::Flick => "флик",
            Kind::Block => "блок",
            Kind::Chop => "срезка",
            Kind::Smash => "добивание",
            Kind::Lob => "свеча",
        }
    }

    /// Strokes that attack the ball (speed and topspin from the player's own swing).
    pub fn attacking(self) -> bool {
        matches!(self, Kind::Drive | Kind::Loop | Kind::Flick | Kind::Smash)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wing {
    Fh,
    Bh,
}

impl Wing {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn id(self) -> &'static str {
        match self {
            Wing::Fh => "fh",
            Wing::Bh => "bh",
        }
    }

    pub fn ru(self) -> &'static str {
        match self {
            Wing::Fh => "справа",
            Wing::Bh => "слева",
        }
    }
}

/// How the player aims a stroke: at a speed (the arc follows) or at a height over the net
/// (the speed follows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AimBy {
    Speed,
    Clearance,
}

/// A professional's stroke. Ranges run from effort 0 (safe) to effort 1 (all out).
#[derive(Clone, Copy, Debug)]
pub struct Envelope {
    pub aim: AimBy,
    /// Launch speed, m/s (for Clearance strokes, the solver's first guess).
    pub speed: (f64, f64),
    /// Clearance strokes: height over the net, m. Speed strokes: the least height over the net
    /// the player accepts, from a careful player (risk 0) to a daring one (risk 1).
    pub clear: (f64, f64),
    /// Spin, rev/s (+ topspin, - backspin).
    pub top: (f64, f64),
    /// Random sidespin, rev/s (standard deviation).
    pub side: f64,
    /// Face angle error at difficulty 1, degrees.
    pub face_err: f64,
    /// The fastest the face moves at contact for this stroke, m/s.
    pub racket_max: f64,
    /// How far off a square hit the face may brush the ball, rad.
    pub brush_max: f64,
    /// For a slippery rubber: the face's speed along itself, downwards, m/s.
    pub slide: f64,
}

pub fn envelope(kind: Kind) -> Envelope {
    use AimBy::*;
    let e = |aim, speed, clear, top, side, face_err, racket_max, brush_max, slide| Envelope {
        aim,
        speed,
        clear,
        top,
        side,
        face_err,
        racket_max,
        brush_max,
        slide,
    };
    match kind {
        Kind::Serve => e(
            Clearance,
            (4.0, 12.0),
            (0.05, 0.02),
            (0.0, 0.0),
            0.0,
            1.0,
            15.0,
            1.45,
            1.0,
        ),
        Kind::Push => e(
            Clearance,
            (4.0, 6.0),
            (0.09, 0.035),
            (-30.0, -55.0),
            5.0,
            0.8,
            8.0,
            1.40,
            1.5,
        ),
        Kind::Drive => e(
            Speed,
            (10.0, 14.0),
            (0.10, 0.04),
            (30.0, 45.0),
            4.0,
            0.9,
            17.0,
            1.20,
            0.0,
        ),
        Kind::Loop => e(
            Speed,
            (13.0, 20.0),
            (0.14, 0.05),
            (85.0, 120.0),
            8.0,
            1.0,
            24.0,
            1.40,
            0.0,
        ),
        Kind::Flick => e(
            Speed,
            (8.0, 13.0),
            (0.10, 0.04),
            (25.0, 50.0),
            10.0,
            1.35,
            15.0,
            1.30,
            0.0,
        ),
        Kind::Block => e(
            Speed,
            (7.0, 11.0),
            (0.08, 0.03),
            (5.0, 20.0),
            4.0,
            0.85,
            9.0,
            1.00,
            0.0,
        ),
        Kind::Chop => e(
            Clearance,
            (7.0, 9.0),
            (0.30, 0.10),
            (-60.0, -105.0),
            8.0,
            0.55,
            13.0,
            1.45,
            3.0,
        ),
        Kind::Smash => e(
            Speed,
            (17.0, 24.0),
            (0.10, 0.04),
            (10.0, 30.0),
            4.0,
            0.9,
            28.0,
            1.00,
            0.0,
        ),
        Kind::Lob => e(
            Clearance,
            (9.0, 12.0),
            (1.8, 1.0),
            (60.0, 95.0),
            20.0,
            0.8,
            16.0,
            1.40,
            -1.0,
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServeKind {
    /// Short with backspin: the receiver can hardly attack it.
    ShortBack,
    /// Short sidespin (the pendulum serve).
    ShortSide,
    /// Short and nearly without spin, looking like the backspin one.
    ShortFloat,
    /// Half-long backspin: its second bounce would be about the end line.
    HalfLong,
    /// Long and fast, with topspin, to a corner.
    LongFast,
    /// Long with heavy sidespin.
    LongSide,
    /// Long, fast and flat: hit through the ball more than brushed, nearly without spin.
    LongFlat,
}

pub const N_SERVES: usize = 7;
pub const SERVES: [ServeKind; N_SERVES] = [
    ServeKind::ShortBack,
    ServeKind::ShortSide,
    ServeKind::ShortFloat,
    ServeKind::HalfLong,
    ServeKind::LongFast,
    ServeKind::LongSide,
    ServeKind::LongFlat,
];

/// A professional's serve: spin (rev/s), where it bounces on the server's half and on the
/// receiver's (distances from the net, m), and its height over the net (m).
#[derive(Clone, Copy, Debug)]
pub struct ServeSpec {
    pub top: f64,
    pub side: f64,
    pub first: (f64, f64),
    pub depth: (f64, f64),
    pub clear: (f64, f64),
    pub long: bool,
}

impl ServeKind {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn spec(self) -> ServeSpec {
        let s = |top, side, first, depth, clear, long| ServeSpec {
            top,
            side,
            first,
            depth,
            clear,
            long,
        };
        match self {
            ServeKind::ShortBack => s(
                -55.0,
                12.0,
                (0.40, 0.75),
                (0.25, 0.45),
                (0.035, 0.07),
                false,
            ),
            ServeKind::ShortSide => s(5.0, 40.0, (0.40, 0.75), (0.28, 0.48), (0.035, 0.07), false),
            ServeKind::ShortFloat => s(-8.0, 5.0, (0.40, 0.75), (0.25, 0.45), (0.035, 0.07), false),
            ServeKind::HalfLong => s(-45.0, 15.0, (0.45, 0.65), (0.62, 0.80), (0.04, 0.08), false),
            ServeKind::LongFast => s(35.0, 10.0, (1.05, 1.30), (1.10, 1.28), (0.05, 0.10), true),
            ServeKind::LongSide => s(15.0, 45.0, (1.00, 1.25), (1.05, 1.25), (0.06, 0.11), true),
            ServeKind::LongFlat => s(6.0, 4.0, (1.05, 1.30), (1.10, 1.28), (0.04, 0.09), true),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            ServeKind::ShortBack => "short_back",
            ServeKind::ShortSide => "short_side",
            ServeKind::ShortFloat => "short_float",
            ServeKind::HalfLong => "half_long",
            ServeKind::LongFast => "long_fast",
            ServeKind::LongSide => "long_side",
            ServeKind::LongFlat => "long_flat",
        }
    }

    pub fn ru(self) -> &'static str {
        match self {
            ServeKind::ShortBack => "короткая нижняя",
            ServeKind::ShortSide => "короткая боковая",
            ServeKind::ShortFloat => "короткая без вращения",
            ServeKind::HalfLong => "полудлинная нижняя",
            ServeKind::LongFast => "длинная быстрая с верхним",
            ServeKind::LongSide => "длинная боковая",
            ServeKind::LongFlat => "длинная плоская",
        }
    }
}

/// How the server's racket goes across the ball: it decides where they stand, which side of
/// the racket meets the ball and which way its sidespin goes. For a right-hander, in their
/// own frame (frame.rs mirrors it for a left-hander).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ServeTech {
    /// The forehand pendulum, the commonest serve: side-on in the backhand corner, the racket
    /// tip down, swinging from right to left across the back of the ball.
    Pendulum,
    /// The reverse pendulum: the same stance, the elbow up and the forehand side turned out,
    /// the racket from left to right.
    Reverse,
    /// The tomahawk: a forehand with the racket tip up, from left to right.
    Tomahawk,
    /// The reverse tomahawk: tip up, from right to left.
    ReverseTomahawk,
    /// The backhand serve: facing the table nearer its middle, the racket across the body
    /// from left to right.
    Backhand,
}

pub const N_TECHS: usize = 5;
pub const TECHS: [ServeTech; N_TECHS] = [
    ServeTech::Pendulum,
    ServeTech::Reverse,
    ServeTech::Tomahawk,
    ServeTech::ReverseTomahawk,
    ServeTech::Backhand,
];

impl ServeTech {
    pub fn index(self) -> usize {
        self as usize
    }

    /// Which way the sidespin goes about the vertical: +1 the racket from left to right
    /// (counterclockwise seen from above), -1 from right to left.
    pub fn side_sign(self) -> f64 {
        match self {
            ServeTech::Pendulum | ServeTech::ReverseTomahawk => -1.0,
            _ => 1.0,
        }
    }

    /// The side of the racket that meets the ball.
    pub fn wing(self) -> Wing {
        match self {
            ServeTech::Backhand => Wing::Bh,
            _ => Wing::Fh,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            ServeTech::Pendulum => "pendulum",
            ServeTech::Reverse => "reverse_pendulum",
            ServeTech::Tomahawk => "tomahawk",
            ServeTech::ReverseTomahawk => "reverse_tomahawk",
            ServeTech::Backhand => "backhand",
        }
    }

    /// «подача маятником».
    pub fn ru(self) -> &'static str {
        match self {
            ServeTech::Pendulum => "маятником",
            ServeTech::Reverse => "обратным маятником",
            ServeTech::Tomahawk => "томагавком",
            ServeTech::ReverseTomahawk => "обратным томагавком",
            ServeTech::Backhand => "слева",
        }
    }
}
