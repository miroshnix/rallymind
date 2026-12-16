//! The racket at contact: which face angle and face velocity send the ball where the player
//! wants it, and the errors of a real stroke.
//!
//! With a rubber that grips (the impact model of physics.rs), angular momentum about the
//! contact point gives the spin after the impact in closed form:
//!   w_out = w_in + (1.5 / r) n x (v_in - v_out)
//! (1.5 = m r^2 / I for a hollow sphere). So the face normal alone sets the spin for a
//! wanted outgoing velocity, and the face velocity then follows linearly. A slippery
//! rubber (long pips) does not grip, so there the stroke's own motion is given and the
//! face is found numerically.
use crate::luck::{Dice, Role};
use crate::physics::{R_BALL, Rubber, racket_impact};
use crate::vec3::Vec3;

/// The face at contact: its normal (towards the ball) and the velocity of its contact point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub n: Vec3,
    pub v: Vec3,
}

/// The face that sends a gripping rubber's ball out at v_out, with the spin as close to
/// w_want as the impact allows: the spin can only change across (v_in - v_out), and the face
/// may brush the ball at most `max_brush` radians off a square hit. Returns the face and the
/// spin it gives.
pub fn grip_face(
    v_in: Vec3,
    w_in: Vec3,
    v_out: Vec3,
    w_want: Vec3,
    rubber: &Rubber,
    max_brush: f64,
) -> (Face, Vec3) {
    let d = v_in - v_out;
    let dl = d.length().max(1e-9);
    let dh = d / dl;
    let a = 1.5 / R_BALL;
    let q = (w_want - w_in) / a;
    let q_perp = q - dh * q.dot(dh);
    let mut m = dh.cross(q_perp) / dl;
    let ml = m.length();
    let m_max = max_brush.sin();
    if ml > m_max {
        m = m * (m_max / ml);
    }
    let alpha = -(1.0 - m.length_sq()).max(0.0).sqrt();
    let n = (m + dh * alpha).normalized();
    let k = 0.4 * (1.0 + rubber.e_t);
    let vn_in = v_in.dot(n);
    let vt_in = v_in - n * vn_in;
    let vt_out = v_out - n * v_out.dot(n);
    let face_n = (v_out.dot(n) + rubber.e_n * vn_in) / (1.0 + rubber.e_n);
    let face_t = (vt_out - vt_in * (1.0 - k) - w_in.cross(n) * (k * R_BALL)) / k;
    let w_out = w_in + n.cross(d) * a;
    (
        Face {
            n,
            v: n * face_n + face_t,
        },
        w_out,
    )
}

/// The face that sends a slippery rubber's ball out at v_out when the stroke moves the face
/// along itself, downwards, at `brush` m/s (a chop; 0 for a block). Solved by Newton on the
/// normal's two angles and the face's speed along the normal.
pub fn slide_face(
    v_in: Vec3,
    w_in: Vec3,
    v_out: Vec3,
    rubber: &Rubber,
    brush: f64,
) -> Option<(Face, Vec3)> {
    let n0 = (v_out.normalized() - v_in.normalized()).normalized();
    let mut x = [n0.z.clamp(-1.0, 1.0).asin(), n0.x.atan2(n0.y), 0.0];
    x[2] = (v_out.dot(n0) + rubber.e_n * v_in.dot(n0)) / (1.0 + rubber.e_n);
    let face = |x: &[f64; 3]| -> Face {
        let n = Vec3::new(x[0].cos() * x[1].sin(), x[0].cos() * x[1].cos(), x[0].sin());
        let up = (Vec3::Z - n * n.z).normalized();
        Face {
            n,
            v: n * x[2] - up * brush,
        }
    };
    let resid = |x: &[f64; 3]| -> Option<[f64; 3]> {
        let f = face(x);
        if (v_in - f.v).dot(f.n) >= 0.0 {
            return None;
        }
        let (v, _) = racket_impact(v_in, w_in, f.v, f.n, rubber);
        Some([v.x - v_out.x, v.y - v_out.y, v.z - v_out.z])
    };
    let (x, _) = crate::solve::newton(
        &resid,
        x,
        [1e-4, 1e-4, 1e-3],
        [-1.4, -3.2, -30.0],
        [1.4, 3.2, 30.0],
        1e-4,
        20,
    )?;
    let f = face(&x);
    let (_, w) = racket_impact(v_in, w_in, f.v, f.n, rubber);
    Some((f, w))
}

/// How exactly a stroke is executed: standard deviations of the face angle (rad), of the
/// face's speed (fraction) and of its direction (rad).
#[derive(Clone, Copy, Debug)]
pub struct Errors {
    pub face: f64,
    pub speed: f64,
    pub dir: f64,
}

/// The face as the player actually delivers it: tilted up or down about the horizontal axis
/// across the shot and turned left or right about the vertical, its speed and direction off.
pub fn deliver(face: Face, heading: Vec3, e: &Errors, dice: &mut Dice) -> Face {
    let across = Vec3::Z.cross(heading.flat().normalized()).normalized();
    let n = face
        .n
        .rotated(across, dice.gauss(Role::FaceTilt, e.face))
        .rotated(Vec3::Z, dice.gauss(Role::FaceTurn, e.face));
    let v = (face.v * (1.0 + dice.gauss(Role::Speed, e.speed)))
        .rotated(across, dice.gauss(Role::DirTilt, e.dir))
        .rotated(Vec3::Z, dice.gauss(Role::DirTurn, e.dir));
    Face {
        n: n.normalized(),
        v,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{TWO_PI, topspin};

    #[test]
    fn the_grip_face_gives_the_wanted_ball() {
        // a loop against a long push: 40 rps backspin in, 13 m/s and 95 rps topspin out
        let v_in = Vec3::new(0.3, -5.0, 1.2);
        let w_in = topspin(v_in, -40.0);
        let v_out = Vec3::new(-0.8, 12.5, 3.2);
        let w_want = topspin(v_out, 95.0);
        let (face, w_out) = grip_face(v_in, w_in, v_out, w_want, &Rubber::INVERTED, 1.45);
        let (v2, w2) = racket_impact(v_in, w_in, face.v, face.n, &Rubber::INVERTED);
        assert!((v2 - v_out).length() < 1e-9, "velocity {v2:?}");
        assert!((w2 - w_out).length() < 1e-6, "spin {w2:?} vs {w_out:?}");
        assert!(
            (w_out - w_want).length() < 0.05 * w_want.length(),
            "spin reached {:.1} rps",
            w_out.length() / TWO_PI
        );
        // a closed face moving forward and up, fast
        assert!(face.n.z < 0.0 && face.v.y > 0.0 && face.v.z > 0.0);
        assert!(
            face.v.length() > 12.0 && face.v.length() < 25.0,
            "racket {:.1} m/s",
            face.v.length()
        );
    }

    #[test]
    fn long_pips_return_topspin_as_backspin() {
        // a chop with long pips against a loop: the topspin comes back as backspin
        let v_in = Vec3::new(0.0, -9.0, -2.0);
        let w_in = topspin(v_in, 80.0);
        let v_out = Vec3::new(0.0, 8.0, 1.5);
        let (face, w) = slide_face(v_in, w_in, v_out, &Rubber::LONG_PIPS, 3.0).expect("a face");
        let (v2, _) = racket_impact(v_in, w_in, face.v, face.n, &Rubber::LONG_PIPS);
        assert!((v2 - v_out).length() < 1e-3);
        let (top, _) = crate::physics::spin_parts(v_out, w);
        assert!(top < -40.0, "backspin {top:.0} rps");
    }
}
