//! Perception (stage 3): what a player makes of the opponent's stroke, and when.
//!
//! Two things tell a player about a ball on its way: the opponent's swing, before the ball
//! leaves the racket, and the ball's flight, which they see only a reaction time after the
//! contact: the eye and the brain need about 0.18 s to notice a motion and set the muscles
//! going (`Player::reaction`).
//!
//! **The swing** shows where the ball will go. A player who reads it starts moving just after
//! the opponent's contact, towards the ball they read, as far as they trust the reading: the
//! weight a Bayesian reader would give it against the spread of the opponent's balls
//! (`read_quality`). How much a swing shows depends on the reader (`anticipation`), on the
//! stroke (a topspin's long swing shows more than a block) and on the hitter's `disguise`,
//! which hides it and now and then shows the other wing (`fool_chance`): the reader leans the
//! wrong way and has to turn round when the ball comes.
//!
//! **The spin** is read from the swing and the flight together. The swing shows what a stroke
//! of that kind has (its look); how much more or less this one has, a disguising hitter hides.
//! The flight gives the rest away, the more the longer the ball is watched before the forward
//! swing has to start (`swing_share`), so a fast ball is misread more than a slow one.
use crate::strokes::Kind;

/// How spread the opponent's balls are where a player meets them (m), across and along the
/// table, in a rally at `READ_AT`: a reading is weighed against that.
pub const SPREAD: (f64, f64) = (0.45, 0.35);

/// The distance between the hitter's contact and the receiver's (m) that `SPREAD` is given
/// for: the middle of a rally between two topspin players a metre or so from the table.
pub const READ_AT: f64 = 3.8;

/// The share of its spin a ball played "without spin" keeps: a chop or a push that looks like
/// the others but floats.
pub const FLOAT: f64 = 0.35;

/// How much of where a stroke goes its swing shows, 0..1: a long swing turns the body towards
/// the target early, a block or a push decides it with the racket at the last moment.
pub fn readable(kind: Kind) -> f64 {
    match kind {
        Kind::Loop | Kind::Smash => 1.0,
        Kind::Drive | Kind::Lob => 0.9,
        Kind::Chop => 0.8,
        Kind::Flick => 0.7,
        Kind::Push | Kind::Serve => 0.6,
        Kind::Block => 0.5,
    }
}

/// How much of a stroke's spin a disguising hitter can hide, 0..1: a serve the most, then the
/// strokes that brush the ball slowly, a smash hardly at all.
pub fn disguisable(kind: Kind) -> f64 {
    match kind {
        Kind::Serve => 1.0,
        Kind::Chop => 0.8,
        Kind::Push => 0.7,
        Kind::Block | Kind::Flick => 0.4,
        Kind::Drive | Kind::Lob => 0.3,
        Kind::Loop => 0.25,
        Kind::Smash => 0.1,
    }
}

/// The share of the way towards the ball they read that a player moves before they see it
/// fly, 0..0.95: their trust in the reading, which is also how good it is. `k_hide` is how
/// much of it a fully disguising hitter takes away.
pub fn read_quality(anticipation: f64, kind: Kind, disguise: f64, k_hide: f64) -> f64 {
    (anticipation * readable(kind) * (1.0 - k_hide * disguise)).clamp(0.0, 0.95)
}

/// The chance the swing shows the other wing than the ball goes to: a disguised stroke that
/// fools the reader. Good readers are fooled less often, but lean further when they are.
pub fn fool_chance(anticipation: f64, kind: Kind, disguise: f64, k_fool: f64) -> f64 {
    (k_fool * disguise * readable(kind) * (1.0 - 0.5 * anticipation)).clamp(0.0, 0.5)
}

/// How much farther than in a usual rally the ball flies from the hitter to the receiver,
/// `dist` m apart: what a swing shows is a direction, so a reading misses by more, and the
/// balls are spread wider, the farther apart the two are.
pub fn far(dist: f64) -> f64 {
    (dist / READ_AT).clamp(0.5, 2.0)
}

/// The error of a reading of quality q where the ball is met, `dist` m from the hitter (m,
/// standard deviations across and along): a reader who trusts it to q has this much error,
/// so that moving q of the way is the best they can do.
pub fn read_error(q: f64, dist: f64) -> (f64, f64) {
    let k = ((1.0 - q) / q.max(0.05)).sqrt() * far(dist);
    (SPREAD.0 * k, SPREAD.1 * k)
}

/// The share of what a player makes of the spin that comes from the swing; the rest comes
/// from watching the ball fly for `t_view` seconds before the forward swing (`tau`: after
/// that long the two weigh the same).
pub fn swing_share(t_view: f64, tau: f64) -> f64 {
    tau / (tau + t_view.max(0.0))
}

/// The share of how much this ball's spin differs from the look of its stroke that the player
/// misses: more for a disguised stroke (`hidden`), for a poor reader, and for a ball read
/// mostly from the swing (`swing`, from `swing_share`). `k_read` sets the scale.
pub fn misread_share(reading: f64, hidden: f64, swing: f64, k_read: f64) -> f64 {
    (k_read * swing * (0.15 * (1.0 - reading) + 0.3 * hidden * (1.25 - reading))).clamp(0.0, 0.9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_good_reader_reads_more_and_disguise_hides() {
        let q = |a, k, d| read_quality(a, k, d, 0.6);
        assert!(q(0.8, Kind::Loop, 0.5) > q(0.4, Kind::Loop, 0.5));
        assert!(q(0.6, Kind::Loop, 0.9) < q(0.6, Kind::Loop, 0.2));
        assert!(q(0.6, Kind::Loop, 0.5) > q(0.6, Kind::Block, 0.5));
        assert_eq!(q(0.0, Kind::Smash, 0.0), 0.0);
        assert!(q(1.0, Kind::Smash, 0.0) <= 0.95);
    }

    #[test]
    fn only_a_disguised_stroke_fools_and_less_so_a_good_reader() {
        let f = |a, d| fool_chance(a, Kind::Loop, d, 0.15);
        assert_eq!(f(0.6, 0.0), 0.0);
        assert!(f(0.6, 0.9) > f(0.6, 0.3));
        assert!(f(0.9, 0.9) < f(0.2, 0.9));
    }

    #[test]
    fn a_trusted_reading_is_a_precise_one() {
        let (x9, _) = read_error(0.9, READ_AT);
        let (x5, _) = read_error(0.5, READ_AT);
        assert!(x9 < x5);
        // moving q of the way leaves q * error: largest for a reading trusted half way
        let off = |q: f64| q * read_error(q, READ_AT).0;
        assert!(off(0.5) > off(0.9) && off(0.5) > off(0.1));
        assert!((x5 - SPREAD.0).abs() < 1e-12);
        // a defender far from the table reads the same swing to a wider spot
        assert!(read_error(0.5, 6.0).0 > 1.5 * x5);
    }

    #[test]
    fn spin_is_misread_less_the_longer_the_ball_is_watched() {
        assert!((swing_share(0.0, 0.3) - 1.0).abs() < 1e-12);
        assert!((swing_share(0.3, 0.3) - 0.5).abs() < 1e-12);
        let m = |t| misread_share(0.75, 0.6, swing_share(t, 0.3), 1.0);
        assert!(m(0.2) > m(0.6));
        // a perfect reader of an undisguised stroke misses nothing
        assert_eq!(misread_share(1.0, 0.0, 1.0, 1.0), 0.0);
        // a disguised one is misread more, and more by a poor reader
        assert!(misread_share(0.75, 0.9, 0.5, 1.0) > misread_share(0.75, 0.2, 0.5, 1.0));
        assert!(misread_share(0.3, 0.6, 0.5, 1.0) > misread_share(0.9, 0.6, 0.5, 1.0));
    }
}
