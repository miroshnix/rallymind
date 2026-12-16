//! Where the random numbers of a serve or a stroke come from. The same luck comes in two
//! layouts:
//!
//! - `Dice::Seq` draws each number from the match's stream when the model asks for it, in the
//!   order it asks. Series are played so, and a seed gives the same matches as it did before
//!   this layout existed.
//! - `Dice::Roles` has drawn, at the start of the serve or stroke, every number it may need,
//!   each for its own role (the reaction, the read of the swing, the errors of the face...),
//!   from a stream of its own: the point's, found by its game and its number in the game, and
//!   in it the stroke's number. A change in the model then leaves the luck of every other role,
//!   stroke and point as it was, so two series on the same seeds differ only where the change
//!   matters, and what a player learns from it in the match (whatif.rs compares a player with
//!   and without one of their abilities so). The numbers are as random as in `Seq`: a series
//!   in this layout is another sample of the same matches, a little different from it.
use crate::rng::Rng;

/// The layout a series draws its luck in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// From the match's stream, as the model asks.
    #[default]
    Seq,
    /// Each number in its own role, from streams of the point and the stroke.
    Roles,
}

/// What each random number of a serve or a stroke is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    // a serve: which one, where the ball is tossed, where to and how far off across, how
    // deep, how high over the net, where its first bounce is, and how it is served (the
    // pendulum, the tomahawk...: which way its sidespin goes)
    ServeKind,
    Toss,
    ServeTo,
    ServeAcross,
    ServeDepth,
    ServeClear,
    ServeFirst,
    ServeTech,
    // a stroke: which one, the reaction to the ball, fooled by the swing or not, the error of
    // reading it (across and in depth), stepping round, attacking with the backhand, the error
    // of reading the spin and the noise of seeing it, the tempo, the effort, where to (the
    // corner, and how far off across and in depth), a floated ball, the sidespin
    Choice,
    Reaction,
    Fool,
    ReadAcross,
    ReadDepth,
    Pivot,
    BhAttack,
    Misread,
    SeeX,
    SeeY,
    SeeZ,
    Tempo,
    Effort,
    Place,
    AimAcross,
    AimDepth,
    Float,
    Sidespin,
    // both: the errors of the face as it is delivered (racket::deliver), its tilt and turn,
    // its speed, and the tilt and turn of its direction
    FaceTilt,
    FaceTurn,
    Speed,
    DirTilt,
    DirTurn,
}

pub const N_ROLES: usize = 31;

/// Whether a role's number is standard normal (else uniform in [0, 1)), in the order of `Role`.
const NORMAL: [bool; N_ROLES] = [
    false, false, false, true, false, false, false, false, // serve
    false, true, false, true, true, false, false, true, true, true, true, // stroke, to SeeZ
    false, true, false, true, true, false, true, // stroke, from Tempo
    true, true, true, true, true, // the face
];

/// The random numbers of one serve or stroke. It lives on the stack for one stroke, so the
/// roles' numbers stay in it rather than in a box allocated for every stroke.
#[allow(clippy::large_enum_variant)]
pub enum Dice<'r> {
    /// Drawn from the match's stream as they are asked for.
    Seq(&'r mut Rng),
    /// Drawn all at once, one for each role.
    Roles([f64; N_ROLES]),
}

impl Dice<'_> {
    /// One number for each role, drawn from `rng` in the order of the roles.
    pub fn roles(rng: &mut Rng) -> Dice<'static> {
        let mut v = [0.0; N_ROLES];
        for (x, normal) in v.iter_mut().zip(NORMAL) {
            *x = if normal { rng.normal() } else { rng.uniform() };
        }
        Dice::Roles(v)
    }

    /// The dice of slot `slot` of a point (a serve attempt or a stroke): the match's stream
    /// itself, or the slot's own stream of the point's `key`.
    pub fn of<'r>(layout: Layout, rng: &'r mut Rng, key: u64, slot: u64) -> Dice<'r> {
        match layout {
            Layout::Seq => Dice::Seq(rng),
            Layout::Roles => Dice::roles(&mut Rng::stream(key, slot)),
        }
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self, r: Role) -> f64 {
        match self {
            Dice::Seq(rng) => rng.uniform(),
            Dice::Roles(v) => {
                debug_assert!(!NORMAL[r as usize], "{r:?} is a normal number");
                v[r as usize]
            }
        }
    }

    /// Uniform in [a, b), as `Rng::range`.
    pub fn range(&mut self, r: Role, a: f64, b: f64) -> f64 {
        a + (b - a) * self.uniform(r)
    }

    /// True with probability p.
    pub fn chance(&mut self, r: Role, p: f64) -> bool {
        self.uniform(r) < p
    }

    /// Normal with mean 0 and standard deviation `sd`.
    pub fn gauss(&mut self, r: Role, sd: f64) -> f64 {
        match self {
            Dice::Seq(rng) => rng.gauss(sd),
            Dice::Roles(v) => {
                debug_assert!(NORMAL[r as usize], "{r:?} is a uniform number");
                sd * v[r as usize]
            }
        }
    }

    /// -1 or +1 with equal chance.
    pub fn sign(&mut self, r: Role) -> f64 {
        match self {
            Dice::Seq(rng) => rng.sign(),
            Dice::Roles(v) => {
                if v[r as usize] < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_role_has_its_kind_of_number() {
        assert_eq!(Role::DirTurn as usize + 1, N_ROLES);
        let normal = [
            Role::ServeAcross,
            Role::Reaction,
            Role::ReadAcross,
            Role::ReadDepth,
            Role::Misread,
            Role::SeeX,
            Role::SeeY,
            Role::SeeZ,
            Role::Effort,
            Role::AimAcross,
            Role::AimDepth,
            Role::Sidespin,
            Role::FaceTilt,
            Role::FaceTurn,
            Role::Speed,
            Role::DirTilt,
            Role::DirTurn,
        ];
        let count = NORMAL.iter().filter(|x| **x).count();
        assert_eq!(count, normal.len());
        for r in normal {
            assert!(NORMAL[r as usize], "{r:?}");
        }
    }

    #[test]
    fn the_sequential_layout_draws_as_the_stream_does() {
        let mut a = Rng::new(9);
        let mut b = Rng::new(9);
        let mut d = Dice::Seq(&mut a);
        assert_eq!(d.range(Role::Toss, -0.55, -0.3), b.range(-0.55, -0.3));
        assert_eq!(d.gauss(Role::Reaction, 0.12), b.gauss(0.12));
        assert_eq!(d.chance(Role::Pivot, 0.3), b.chance(0.3));
        assert_eq!(d.sign(Role::ServeTech), b.sign());
    }

    #[test]
    fn the_role_layout_keeps_each_number_whatever_is_asked_before_it() {
        let d = |seed| Dice::roles(&mut Rng::stream(seed, 3));
        let (mut x, mut y) = (d(5), d(5));
        // one asks for the pivot first, the other does not: the reaction is the same
        let _ = x.chance(Role::Pivot, 0.5);
        assert_eq!(x.gauss(Role::Reaction, 1.0), y.gauss(Role::Reaction, 1.0));
        assert_ne!(d(5).uniform(Role::Choice), d(6).uniform(Role::Choice));
    }
}
