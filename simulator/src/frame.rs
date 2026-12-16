//! A player's own frame: they stand at the y < 0 end facing +y with their forehand on the
//! +x side. Player B's view turns the table half a turn about the vertical; a left-hander's
//! view is mirrored across x. Both are their own inverses, so one call converts either way.
//!
//! Spin is an axial vector: a mirror flips its sign as well, which keeps the physics the
//! same in every frame.
use crate::physics::Ball;
use crate::vec3::Vec3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The player stands at the y > 0 end.
    pub far: bool,
    /// The player is left-handed.
    pub left: bool,
}

impl Frame {
    pub fn new(far: bool, left: bool) -> Frame {
        Frame { far, left }
    }

    /// A position or a velocity.
    #[inline]
    pub fn vec(&self, v: Vec3) -> Vec3 {
        let mut q = v;
        if self.far {
            q.x = -q.x;
            q.y = -q.y;
        }
        if self.left {
            q.x = -q.x;
        }
        q
    }

    /// An angular velocity.
    #[inline]
    pub fn spin(&self, w: Vec3) -> Vec3 {
        let mut q = w;
        if self.far {
            q.x = -q.x;
            q.y = -q.y;
        }
        if self.left {
            q.y = -q.y;
            q.z = -q.z;
        }
        q
    }

    pub fn ball(&self, b: Ball) -> Ball {
        Ball::new(self.vec(b.p), self.vec(b.v), self.spin(b.w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::{End, fly};
    use crate::physics::{Rubber, racket_impact, topspin};

    fn sample() -> Ball {
        let v = Vec3::new(1.2, 10.0, 2.2);
        let mut w = topspin(v, 70.0);
        w.z = 90.0; // and some sidespin
        Ball::new(Vec3::new(0.3, -1.9, 1.0), v, w)
    }

    #[test]
    fn every_frame_flies_the_same_ball() {
        let b = sample();
        let direct = fly(b, 0.0, 3.0);
        assert_eq!(direct.end, End::Table);
        for far in [false, true] {
            for left in [false, true] {
                let fr = Frame::new(far, left);
                let f = fly(fr.ball(b), 0.0, 3.0);
                assert_eq!(f.end, End::Table);
                let back = fr.ball(f.ball);
                assert!((back.p - direct.ball.p).length() < 1e-9, "{fr:?}");
                assert!((back.w - direct.ball.w).length() < 1e-6, "{fr:?}");
            }
        }
    }

    #[test]
    fn every_frame_hits_the_same_ball() {
        let b = sample();
        let (vr, n) = (
            Vec3::new(0.5, -6.0, 3.0),
            Vec3::new(0.1, -0.8, 0.5).normalized(),
        );
        let (v1, w1) = racket_impact(b.v, b.w, vr, n, &Rubber::INVERTED);
        let fr = Frame::new(true, true);
        let (v2, w2) = racket_impact(
            fr.vec(b.v),
            fr.spin(b.w),
            fr.vec(vr),
            fr.vec(n),
            &Rubber::INVERTED,
        );
        assert!((fr.vec(v2) - v1).length() < 1e-9);
        assert!((fr.spin(w2) - w1).length() < 1e-6);
    }
}
