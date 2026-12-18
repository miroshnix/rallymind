// Fan Zhendong's pendulum serve as the browser plays it. It was captured from a broadcast video
// in serve/ (Blender: serve/scripts/mocap_serve.py export_web writes assets/serve_pendulum.json):
// every video frame, what the pose solvers need (the pelvis and the trunk's turns, the girdles,
// each wrist's place and turn with its elbow's pole, each foot's ball, heading and lift with its
// knee's pole), both hands' fingers, the racket in the right wrist's frame and the ball on the
// free palm. motion.js poses the rig from them with the same solvers (anim.py's port), moved to
// where the simulation meets the ball (ServeFit, motion.js clipFit), and tosses the ball as the
// video does from the palm so moved (motion.js adaptServes). Pure: three.js maths only.
import { Vector3, Quaternion } from "../vendor/three/build/three.module.js";

const GRAVITY = 9.81;
const V = (x, y, z) => new Vector3(x, y, z);
const vec = (a) => new Vector3(a[0], a[1], a[2]);
const quat = (a) => new Quaternion(a[1], a[2], a[3], a[0]);
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smooth = (u) => {
  u = clamp(u, 0, 1);
  return u * u * (3 - 2 * u);
};

/** s over which the clip sets off from its first frame held still to its own speed (the video
 *  begins with the free hand already lifting the ball): its frames played slower at first, then
 *  as they are, on time from LEAD / 2 after the first. */
export const LEAD = 0.3;
// When the racket hand takes its share of the change in the contact's height and of the body's
// offset (s from contact): in from the backswing's top, all of it from just before to just
// after the contact, out by the follow-through's end.
const ARM_IN = [-0.45, -0.1],
  ARM_OUT = [0.05, 0.35];

function slerp(a, b, u) {
  const q = b.clone();
  if (a.dot(q) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
  return a.clone().slerp(q, u);
}

/** How the clip is moved to one serve: turned by `yaw` (rad, about +z) round the clip's contact C
 *  and shifted to the serve's contact P; the body further by `off` across the floor (away from the
 *  table, the racket hand reaching back to the ball at contact) and up by dzBody (the feet stay on
 *  the floor), the racket hand up by dzArm more about the contact. */
export class ServeFit {
  constructor(C, P, yaw, dzBody, dzArm, off = V(0, 0, 0)) {
    this.C = C.clone();
    this.P = P.clone();
    this.yaw = yaw;
    this.dzBody = dzBody;
    this.dzArm = dzArm;
    this.off = off.clone().setZ(0);
    this.q = new Quaternion().setFromAxisAngle(V(0, 0, 1), yaw);
    this.liftL = null; // how much higher the free hand goes, each frame of the clip (motion.js clipFit)
  }
  /** A value per frame of the clip (or none: 0) at its frame x (fractional). */
  static at(arr, x) {
    if (!arr) return 0;
    const i = Math.min(Math.max(0, Math.floor(x)), arr.length - 2);
    const u = Math.min(Math.max(x - i, 0), 1);
    return arr[i] * (1 - u) + arr[i + 1] * u;
  }
  /** A point of the clip's body where it is in this serve (up: false for the feet, which stay down). */
  point(v, up = true) {
    const p = v.clone().sub(this.C).applyQuaternion(this.q).add(this.C);
    return p.add(V(this.P.x - this.C.x + this.off.x, this.P.y - this.C.y + this.off.y, up ? this.dzBody : 0));
  }
  /** The racket hand's wrist at serve time t: as the body, and toward the ball about the contact. */
  wrist(v, t) {
    const w = this.armShare(t);
    return this.point(v).add(V(-w * this.off.x, -w * this.off.y, w * this.dzArm));
  }
  dir(v) {
    return v.clone().applyQuaternion(this.q);
  }
  rot(q) {
    return this.q.clone().multiply(q);
  }
  /** A foot's heading (deg, + to the right). */
  heading(h) {
    return h - (this.yaw * 180) / Math.PI;
  }
  /** How much of the hand's own change it has at serve time t (0 to 1). */
  armShare(t) {
    return t < ARM_OUT[0] ? smooth((t - ARM_IN[0]) / (ARM_IN[1] - ARM_IN[0])) : 1 - smooth((t - ARM_OUT[0]) / (ARM_OUT[1] - ARM_OUT[0]));
  }
}

export class ServeClip {
  constructor(j) {
    this.tech = "pendulum";
    this.dt = j.dt;
    this.t0 = j.t0;
    this.n = j.n;
    this.tEnd = j.t0 + (j.n - 1) * j.dt;
    this.tRelease = j.t_release;
    this.tRegrip = j.t_regrip;
    this.contact = vec(j.contact);
    this.vOut = vec(j.v_out);
    this.hit = vec(j.hit); // the ball's centre at contact in the racket's frame
    this.check = j.check;
    const F = j.frames;
    this.pel = F.pel.map(vec);
    this.Dp = F.Dp.map(quat);
    this.Dt = F.Dt.map(quat);
    this.Dh = F.Dh.map(quat);
    this.gir = F.gir;
    this.arms = {};
    for (const s of ["L", "R"]) this.arms[s] = { W: F[`wrist${s}`].map(vec), D: F[`hand${s}`].map(quat), pole: F[`pole${s}`].map(vec) };
    this.feet = {};
    for (const s of ["L", "R"])
      this.feet[s] = { b: F[`foot${s}`].map(vec), h: F[`foot${s}`].map((f) => f[3]), lift: F[`foot${s}`].map((f) => f[4]), pole: F[`knee${s}`].map(vec) };
    this.fingers = new Map(Object.entries(j.fingers).map(([n, a]) => [n, a.map(quat)]));
    this.racket = F.racket.map((a) => [quat(a.slice(0, 4)), vec(a.slice(4))]);
    this.palm = F.palm.map((p) => (p ? vec(p) : null));
    this.kRelease = Math.round((this.tRelease - this.t0) / this.dt);
  }

  /** The clip's own time at serve time t (s from contact): its first frame until LEAD / 2 before
   *  it, then slower at first, its own from LEAD / 2 after it. */
  warp(t) {
    const h = 0.5 * LEAD;
    if (t <= this.t0 - h) return this.t0;
    if (t >= this.t0 + h) return t;
    const u = t - this.t0 + h;
    return this.t0 + (u * u) / (2 * LEAD);
  }

  /** The serve time at which the clip is at its own time x (warp's inverse, the earliest). */
  unwarp(x) {
    if (x >= this.t0 + 0.5 * LEAD) return x;
    return this.t0 - 0.5 * LEAD + Math.sqrt(2 * LEAD * Math.max(0, x - this.t0));
  }

  /** The serve time at which the clip shows its frame k. */
  frameTime(k) {
    return this.unwarp(this.t0 + k * this.dt);
  }

  /** The solvers' inputs at serve time t: the frames on either side of its clip time (warp)
   *  blended, the last one after the end; x is the frame (fractional). */
  sample(t) {
    const x = clamp((this.warp(t) - this.t0) / this.dt, 0, this.n - 1);
    const i = Math.min(Math.floor(x), this.n - 2),
      u = x - i;
    const lv = (a) => a[i].clone().lerp(a[i + 1], u);
    const sq = (a) => slerp(a[i], a[i + 1], u);
    const ln = (a, b) => a + (b - a) * u;
    const out = {
      x,
      pel: lv(this.pel),
      Dp: sq(this.Dp),
      Dt: sq(this.Dt),
      Dh: sq(this.Dh),
      gir: this.gir[i].map((g, k) => ln(g, this.gir[i + 1][k])),
      arms: {},
      feet: {},
      fingers: new Map(),
      racket: [slerp(this.racket[i][0], this.racket[i + 1][0], u), this.racket[i][1].clone().lerp(this.racket[i + 1][1], u)],
      palm: this.palm[i] && this.palm[i + 1] ? this.palm[i].clone().lerp(this.palm[i + 1], u) : (this.palm[i]?.clone() ?? null),
    };
    for (const s of ["L", "R"]) {
      const A = this.arms[s];
      out.arms[s] = { W: lv(A.W), D: sq(A.D), pole: lv(A.pole) };
      const f = this.feet[s];
      out.feet[s] = { b: lv(f.b), h: ln(f.h[i], f.h[i + 1]), lift: ln(f.lift[i], f.lift[i + 1]), pole: lv(f.pole) };
    }
    for (const [n, qs] of this.fingers) out.fingers.set(n, slerp(qs[i], qs[i + 1], u));
    return out;
  }

  /** The ball on the free palm at serve time t (own frame, up to the release), the clip moved by fit. */
  palmAt(fit, t) {
    const s = this.sample(Math.min(t, this.tRelease));
    return fit
      .point(s.arms.L.W)
      .add(V(0, 0, ServeFit.at(fit.liftL, s.x)))
      .add(s.palm.clone().applyQuaternion(fit.rot(s.arms.L.D)));
  }

  /** The ball of the serve before contact (own frame): on the palm until the release, then up and
   *  down to where it is met at time 0. */
  ballAt(fit, t) {
    if (t <= this.tRelease) return this.palmAt(fit, t);
    const T = -this.tRelease;
    const R0 = this.palmAt(fit, this.tRelease);
    const v0 = fit.P.clone().sub(R0).divideScalar(T);
    v0.z += 0.5 * GRAVITY * T;
    const s = t - this.tRelease;
    return R0.addScaledVector(v0, s).add(V(0, 0, -0.5 * GRAVITY * s * s));
  }
}
