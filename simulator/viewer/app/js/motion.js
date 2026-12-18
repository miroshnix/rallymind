// The players' bodies in the 3D replays: the pose solver of the topspin animations
// (~/Documents/TableTennisTopspin/scripts/anim.py) and the planner of the Blender clips
// (blender/replay_bl.py), here so the browser poses the players itself, frame by frame.
//
// Every bone's pose is a world-space "delta" rotation D on its rest orientation (posed = D·rest);
// heads follow the parents by forward kinematics. Arms and legs are two-bone IK with a pole, the
// spine shares the trunk's rotation over its five bones, the neck the head's. A point is planned
// once: the trunk placed for every stroke (the shoulder where the stroke wants it), the feet,
// the three keys of the racket arm for every stroke (end of the backswing, contact, end of the
// follow-through, each solved so the sweet spot meets the ball with the face as the stroke wants
// it), where the head looks, how the free hand holds and tosses the ball. Then `poseAt(t)` gives
// the whole body at any time. Everything is in the player's own frame (a right-hander at the near
// end, facing +y); `anchor` turns it into the hall's.
//
// Pure: three.js maths only, so node runs it too (the checks in the README).
import { Vector2, Vector3, Quaternion, Matrix4 } from "../vendor/three/build/three.module.js";
import { ServeClip, ServeFit, LEAD } from "./serveclip.js";

const DEG = Math.PI / 180;
export const FPS = 60;
export const PELVIS_Z = 0.815; // the hips' height in the ready stance (root bone over the floor)
export const BALL_R = 0.02;

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const smooth = (u) => {
  u = clamp(u, 0, 1);
  return u * u * (3 - 2 * u);
};
const V = (x, y, z) => new Vector3(x, y, z);
const vec = (a) => new Vector3(a[0], a[1], a[2]);
const qAxis = (axis, a) => new Quaternion().setFromAxisAngle(axis, a);
const AX = V(1, 0, 0),
  AY = V(0, 1, 0),
  AZ = V(0, 0, 1);
const col = (m, i) => new Vector3().setFromMatrixColumn(m, i);
const inv = (q) => q.clone().invert();
const mul = (...qs) => qs.reduce((a, b) => a.multiply(b), new Quaternion());

function dirAE(az, el) {
  az *= DEG;
  el *= DEG;
  return V(Math.cos(el) * Math.sin(az), Math.cos(el) * Math.cos(az), Math.sin(el));
}
function ae(v) {
  v = v.clone().normalize();
  return [Math.atan2(v.x, v.y) / DEG, Math.asin(clamp(v.z, -1, 1)) / DEG];
}
function ang(u, v) {
  return Math.acos(clamp(u.clone().normalize().dot(v.clone().normalize()), -1, 1)) / DEG;
}
/** v made square to the unit vector n (its part along n taken away), unit. */
function squareTo(v, n) {
  const u = v.clone().sub(n.clone().multiplyScalar(v.dot(n)));
  return u.length() > 1e-6 ? u.normalize() : V(0, 0, 1).sub(n.clone().multiplyScalar(n.z)).normalize();
}
function wrapPi(a) {
  const m = 2 * Math.PI;
  return ((((a + Math.PI) % m) + m) % m) - Math.PI;
}

// ----------------------------------------------------------------------------- anim.py
function frame(a, b) {
  a = a.clone().normalize();
  b = b.clone().sub(a.clone().multiplyScalar(b.dot(a))).normalize();
  return new Matrix4().makeBasis(a, b, a.clone().cross(b));
}
function rotFrames(a0, b0, a1, b1) {
  return new Quaternion().setFromRotationMatrix(frame(a1, b1).multiply(frame(a0, b0).transpose()));
}
function swingTwist(q, axis) {
  const d = V(q.x, q.y, q.z).dot(axis);
  let tw = new Quaternion(axis.x * d, axis.y * d, axis.z * d, q.w);
  if (Math.hypot(tw.x, tw.y, tw.z, tw.w) < 1e-9) tw = new Quaternion();
  else tw.normalize();
  return [q.clone().multiply(inv(tw)), tw];
}
function twistAngle(tw, axis) {
  return wrapPi(2 * Math.atan2(V(tw.x, tw.y, tw.z).dot(axis), tw.w));
}
function qslerp(q, t) {
  if (q.w < 0) q = new Quaternion(-q.x, -q.y, -q.z, -q.w);
  return new Quaternion().slerp(q, t);
}
/** World rotation: yaw to the player's right, then lean forward, then side bend. */
export function bodyRot(yawRight, leanFwd = 0, sideRightDown = 0) {
  return mul(qAxis(AZ, -yawRight * DEG), qAxis(AX, -leanFwd * DEG), qAxis(AY, sideRightDown * DEG));
}
function twoBone(S, W, L1, L2, pole) {
  const dv = W.clone().sub(S);
  const d = Math.max(Math.min(dv.length(), (L1 + L2) * 0.9995), Math.abs(L1 - L2) + 1e-4);
  const w = dv.normalize();
  const b = pole.clone().sub(w.clone().multiplyScalar(pole.dot(w))).normalize();
  const ca = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
  const sa = Math.sqrt(1 - ca * ca);
  const E = S.clone().addScaledVector(w, L1 * ca).addScaledVector(b, L1 * sa);
  return [E, S.clone().addScaledVector(w, d), b.clone().cross(w).normalize()];
}

// Hermite splines through keys [t, value, tangent]; values are numbers or Vector3s.
function hermite(keys, t) {
  const n = keys.length;
  const cp = (v) => (typeof v === "number" ? v : v.clone());
  if (t <= keys[0][0]) return cp(keys[0][1]);
  if (t >= keys[n - 1][0]) return cp(keys[n - 1][1]);
  let lo = 0,
    hi = n - 1;
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (keys[m][0] < t) lo = m;
    else hi = m;
  }
  const [t0, p0, m0] = keys[lo],
    [t1, p1, m1] = keys[lo + 1];
  const h = t1 - t0,
    s = (t - t0) / h;
  const h00 = 2 * s ** 3 - 3 * s ** 2 + 1,
    h10 = s ** 3 - 2 * s ** 2 + s,
    h01 = -2 * s ** 3 + 3 * s ** 2,
    h11 = s ** 3 - s ** 2;
  if (typeof p0 === "number") return h00 * p0 + h10 * h * m0 + h01 * p1 + h11 * h * m1;
  return p0
    .clone()
    .multiplyScalar(h00)
    .addScaledVector(m0, h10 * h)
    .addScaledVector(p1, h01)
    .addScaledVector(m1, h11 * h);
}

/** The rest pose of the topspin player (rig.json, written by blender/export_web.py). */
export class Rig {
  constructor(j) {
    this.sole = j.sole;
    this.M = new Map();
    this.R = new Map();
    this.H = new Map();
    this.P = new Map();
    this.order = [];
    this.kids = new Map();
    for (const b of j.bones) {
      const m = new Matrix4().fromArray(b.m).transpose(); // rows -> three's columns
      this.M.set(b.name, m);
      this.R.set(b.name, new Quaternion().setFromRotationMatrix(m));
      this.H.set(b.name, new Vector3().setFromMatrixPosition(m));
      this.P.set(b.name, b.parent);
      this.order.push(b.name);
      this.kids.set(b.name, []);
      if (b.parent) this.kids.get(b.parent).push(b.name);
    }
    this.ball = { L: vec(j.ball.L), R: vec(j.ball.R) };
    this.heading = j.heading;
    this.neutralTau = j.neutral_tau;
    this.rigMatrix = new Matrix4().fromArray(j.rig_matrix).transpose();
    this.gripFh = new Matrix4().fromArray(j.grip_fh).transpose(); // the racket in the wrist's frame
    this.gripBh = this.gripFh.clone().multiply(new Matrix4().makeScale(-1, 1, -1)); // +z out of the backhand
    this.gripQP = [new Quaternion(), new Vector3()];
    this.gripFh.decompose(this.gripQP[1], this.gripQP[0], new Vector3());
    this.clip = null; // the pendulum serve's clip (attachClip)
    this.sweet = vec(j.sweet);
    this.fingers = new Map(Object.entries(j.fingers).map(([n, q]) => [n, new Quaternion(q[1], q[2], q[3], q[0])]));
    const H = this.H;
    this.armL = [H.get("lowerarm01.R").distanceTo(H.get("upperarm01.R")), H.get("wrist.R").distanceTo(H.get("lowerarm01.R"))];
    this.legL =
      H.get("lowerleg01.L").distanceTo(H.get("upperleg01.L")) + H.get("foot.L").distanceTo(H.get("lowerleg01.L"));
    this.hipOff = {};
    this.ankleOff = {};
    for (const s of ["L", "R"]) {
      this.hipOff[s] = H.get(`upperleg01.${s}`).clone().sub(H.get("root"));
      this.ankleOff[s] = H.get(`foot.${s}`).clone().sub(this.ball[s]);
    }
  }
  axis(n, i) {
    return col(this.M.get(n), i).normalize();
  }
  /** Every bone under n, parents first. */
  below(n) {
    const out = [];
    const walk = (b) => {
      for (const k of this.kids.get(b)) {
        out.push(k);
        walk(k);
      }
    };
    walk(n);
    return out;
  }
}

export class Pose {
  constructor(rig) {
    this.rig = rig;
    this.D = new Map();
    this.H = new Map();
  }
  head(n) {
    const h = this.H.get(n);
    if (h) return h.clone();
    const p = this.rig.P.get(n);
    return this.rig.H.get(n).clone().sub(this.rig.H.get(p)).applyQuaternion(this.D.get(p)).add(this.H.get(p));
  }
  set(n, D) {
    this.H.set(n, this.head(n));
    this.D.set(n, D.clone().normalize());
  }
  matrix(n) {
    return new Matrix4().compose(this.H.get(n), this.D.get(n).clone().multiply(this.rig.R.get(n)), V(1, 1, 1));
  }
  clone() {
    const p = new Pose(this.rig);
    p.D = new Map(this.D);
    p.H = new Map(this.H);
    return p;
  }
  /** The bone's rotation relative to its rest place under its parent (Blender's pose basis),
   *  and for the root its offset too. */
  basis(n) {
    const R = this.rig.R.get(n);
    const p = this.rig.P.get(n);
    const Dp = p ? this.D.get(p) : new Quaternion();
    const q = mul(inv(R), inv(Dp), this.D.get(n), R);
    const loc = p ? null : this.H.get(n).clone().sub(this.rig.H.get(n)).applyQuaternion(inv(R));
    return [q, loc];
  }
}

const SPINE = [
  ["spine05", 0.12],
  ["spine04", 0.13],
  ["spine03", 0.17],
  ["spine02", 0.25],
  ["spine01", 0.33],
];
const NECK = [
  ["neck01", 0.2],
  ["neck02", 0.3],
  ["neck03", 0.25],
  ["head", 0.25],
];

function solveTrunk(pose, pelPos, Dpel, Dtho, Dhead) {
  pose.H.set("root", pelPos.clone());
  pose.D.set("root", Dpel.clone().normalize());
  for (const n of ["pelvis.L", "pelvis.R"]) pose.set(n, Dpel);
  let q = inv(Dpel).multiply(Dtho),
    c = 0;
  for (const [n, w] of SPINE) {
    c += w;
    pose.set(n, Dpel.clone().multiply(qslerp(q, c)));
  }
  q = inv(Dtho).multiply(Dhead);
  c = 0;
  for (const [n, w] of NECK) {
    c += w;
    pose.set(n, Dtho.clone().multiply(qslerp(q, c)));
  }
}

function girdle(pose, side, Dtho, elev, protr) {
  const sgn = side === "R" ? 1 : -1;
  const g = qAxis(AY, -sgn * elev * DEG).multiply(qAxis(AZ, sgn * protr * DEG));
  const D = Dtho.clone().multiply(g);
  pose.set(`clavicle.${side}`, D);
  pose.set(`shoulder01.${side}`, D);
}

function solveArm(pose, s, W, Dhand, pole, share = 0.5) {
  const r = pose.rig;
  const [ua1, ua2, la1, la2, wr] = [`upperarm01.${s}`, `upperarm02.${s}`, `lowerarm01.${s}`, `lowerarm02.${s}`, `wrist.${s}`];
  const S = pose.head(ua1);
  const Sr = r.H.get(ua1),
    Er = r.H.get(la1),
    Wr = r.H.get(wr);
  const L1 = Er.distanceTo(Sr),
    L2 = Wr.distanceTo(Er);
  const ur = Er.clone().sub(Sr).normalize(),
    fr = Wr.clone().sub(Er).normalize();
  const hr = ur.clone().cross(fr).normalize();
  const [E, Wc, h] = twoBone(S, W, L1, L2, pole);
  const u = E.clone().sub(S).normalize();
  const Dup = rotFrames(ur, hr, u, h);
  const Dp = pose.D.get(`shoulder01.${s}`);
  const [sw, tw] = swingTwist(inv(Dp).multiply(Dup), ur);
  const angU = twistAngle(tw, ur);
  pose.set(ua1, mul(Dp, sw, qAxis(ur, 0.5 * angU)));
  const M = pose.head(ua2);
  pose.set(ua2, rotFrames(Er.clone().sub(r.H.get(ua2)).normalize(), hr, E.clone().sub(M).normalize(), h));
  const Eh = pose.head(la1);
  const f = Wc.clone().sub(Eh).normalize();
  const Df0 = rotFrames(fr, hr, f, h);
  let Dh = Dhand;
  if (!(Dhand instanceof Quaternion)) {
    // anatomical: pronation, palmar flexion, radial deviation (degrees)
    const [pr, fl, dv] = Dhand;
    const zx = r.axis(wr, 2),
      xx = r.axis(wr, 0);
    const tauH = s === "R" ? r.neutralTau.R - pr : r.neutralTau.L + pr;
    const flS = s === "R" ? fl : -fl;
    Dh = mul(Df0, qAxis(fr, tauH * DEG), qAxis(zx, flS * DEG), qAxis(xx, dv * DEG));
  }
  const [, tw2] = swingTwist(inv(Df0).multiply(Dh), fr);
  const tau = twistAngle(tw2, fr);
  pose.set(la1, Df0.clone().multiply(qAxis(fr, share * tau)));
  pose.set(la2, Df0.clone().multiply(qAxis(fr, tau)));
  pose.set(wr, Dh);
  return { elbow: Math.acos(clamp(u.dot(f), -1, 1)) / DEG, pron: tau / DEG, err: pose.head(wr).distanceTo(W), E };
}

function solveLeg(pose, s, ballPt, heading, liftDeg, kneePole) {
  const r = pose.rig;
  const [ul1, ul2, ll1, ll2, ft] = [`upperleg01.${s}`, `upperleg02.${s}`, `lowerleg01.${s}`, `lowerleg02.${s}`, `foot.${s}`];
  const Dyaw = qAxis(AZ, -(heading - r.heading[s]) * DEG);
  const Dfoot = Dyaw.clone().multiply(qAxis(AX, -liftDeg * DEG));
  const A = r.H.get(ft).clone().sub(r.ball[s]).applyQuaternion(Dfoot).add(ballPt);
  const H = pose.head(ul1);
  const Hr = r.H.get(ul1),
    Kr = r.H.get(ll1),
    Ar = r.H.get(ft);
  const L1 = Kr.distanceTo(Hr),
    L2 = Ar.distanceTo(Kr);
  const ur = Kr.clone().sub(Hr).normalize(),
    fr = Ar.clone().sub(Kr).normalize();
  const xr = r.axis(ul2, 0);
  const hr = xr.clone().sub(ur.clone().multiplyScalar(xr.dot(ur))).normalize();
  const [K, Ac, h] = twoBone(H, A, L1, L2, kneePole);
  const u = K.clone().sub(H).normalize();
  const Dth = rotFrames(ur, hr, u, h);
  const Dp = pose.D.get(`pelvis.${s}`);
  const [sw, tw] = swingTwist(inv(Dp).multiply(Dth), ur);
  const a = twistAngle(tw, ur);
  pose.set(ul1, mul(Dp, sw, qAxis(ur, 0.5 * a)));
  const M = pose.head(ul2);
  pose.set(ul2, rotFrames(Kr.clone().sub(r.H.get(ul2)).normalize(), hr, K.clone().sub(M).normalize(), h));
  const Kh = pose.head(ll1);
  const f = Ac.clone().sub(Kh).normalize();
  const Dsh = rotFrames(fr, hr, f, h);
  pose.set(ll1, Dsh);
  pose.set(ll2, Dsh);
  pose.set(ft, Dfoot);
  for (const b of r.below(ft)) pose.set(b, Dyaw);
  return { knee: Math.acos(clamp(u.dot(f), -1, 1)) / DEG, err: pose.head(ft).distanceTo(A) };
}

// ----------------------------------------------------------------------------- the strokes
const ARM7 = ["az", "el", "elbow", "swivel", "pron", "flex", "dev"];
const READY_ARM = [-8.0, -38.0, 90.0, 0.0, 20.0, 5.0, -5.0]; // racket in front of the belly
const SERVE_HOLD_ARM = [40.0, -72.0, 55.0, 10.0, 20.0, 0.0, -10.0]; // racket by the right thigh
const RELAX_ARM = [-5.0, -62.0, 70.0, 10.0, 15.0, 5.0, -5.0];
const FH_LIMITS = [[-60, 110], [-80, 85], [-65, 70], [-32, 20]]; // swivel, pronation, flexion, deviation
const BH_LIMITS = [[-60, 120], [-72, 60], [-65, 75], [-32, 20]];
const READY = { pel_yaw: 12.0, pel_lean: 27.0, pel_side: 0.0, tho_yaw: 12.0, tho_lean: 36.0, tho_side: 0.0, stance: 10.0 };
const REACHING = { push: 12.0, flick: 12.0 }; // the right shoulder pushed forward at contact (deg)

/** The hips tip forward with the thorax: a deep lean bends at the hips, not only the spine. */
const pelLean = (thoLean) => clamp(27.0 + 0.45 * (thoLean - 36.0), 10.0, 45.0);

// Measured from the topspin animations, relative to the right shoulder in the heading frame
// (horizontal, turned with the thorax; x right, y forward, z up): the face and the tip (azimuth
// from forward to the right, elevation) at the three keys, the elbow's flexion, the hand's priors,
// the girdles, the free hand.
const REF = {
  fh: {
    face: [[-36.5, -40.7], [-36.2, -35.6], [-67.4, -35.0]],
    tip: [[64.8, -12.8], [27.0, 32.2], [-115.8, 43.5]],
    elbow: [46.0, 59.1, 100.8],
    prior: [[15, 40, -20, -20], [23.8, 24.6, -8.0, -16.1], [7.3, 59.3, 10.1, 0.1]],
    db: [-0.1, -0.3, -0.38],
    df: [-0.67, -0.09, 0.32],
    elbow_pos: null,
    gr: [[-3, -8], [2, 0], [10, 12]],
    gl: [[3, 10], [0, 0], [2, -10]],
    side: [11, 4, -6],
    lh: [[0.24, 0.3, -0.08], [0.02, 0.22, -0.2], [-0.16, 0.02, -0.3]],
    lpole: [[-0.6, -0.1, -0.8], [-0.5, -0.3, -0.8], [-0.35, -0.55, -0.75]],
    lpron: [75.0, 60.0, 40.0],
    limits: FH_LIMITS,
  },
  bh: {
    face: [[-15.0, -62.0], [23.4, -35.5], [15.0, -20.0]],
    tip: [[-100.0, 0.0], [-54.0, 28.0], [60.0, 38.0]],
    elbow: [96.0, 72.0, 66.0],
    prior: [[40, -50, 45, -20], [40, -55, 14, -12], [40, -45, -25, 0]],
    db: [-0.03, -0.4, -0.2],
    df: [0.61, 0.07, 0.24],
    elbow_pos: [[0.04, 0.07, -0.24], [0.05, 0.14, -0.21], [0.1, 0.22, -0.1]],
    gr: [[-2, 12], [3, 8], [8, 6]],
    gl: [[0, -4], [0, 0], [2, 4]],
    side: [1, -1, -3],
    lh: [[-0.12, 0.3, -0.09], [-0.18, 0.27, -0.07], [-0.22, 0.2, -0.1]],
    lpole: [[-0.55, -0.2, -0.8], [-0.55, -0.25, -0.8], [-0.6, -0.3, -0.75]],
    lpron: [60.0, 52.0, 45.0],
    limits: BH_LIMITS,
  },
};

// Each kind: the contact (from the right shoulder, heading frame), backswing and follow-through
// offsets, the face's tilt at contact (deg, + open), the elbow's flexion, the hand's priors, the
// thorax's yaw at contact (deg, + right) and how far it turns back and through, its forward lean,
// the forward swing and the follow-through (s), the stance's yaw (+ right foot back).
function K(c, db, df, face, elbow, prior, yaw, tb, tf, lean, fwd, fol, stance) {
  return { c: vec(c), db: vec(db), df: vec(df), face, elbow, prior, yaw, tb, tf, lean, fwd, fol, stance };
}
const KIND = {
  "loop.fh": K([0.4, 0.4, -0.16], [-0.1, -0.3, -0.38], [-0.67, -0.09, 0.32], -36, 59, [24, 25, -8, -16], 23, 51, -53, 34, 0.13, 0.18, 25),
  "drive.fh": K([0.38, 0.42, -0.14], [-0.05, -0.3, -0.18], [-0.5, 0.02, 0.26], -25, 70, [20, 20, -5, -15], 20, 35, -35, 33, 0.11, 0.14, 20),
  "smash.fh": K([0.35, 0.4, 0.05], [0.08, -0.38, 0.12], [-0.55, 0.12, -0.2], -10, 80, [20, 25, -5, -10], 20, 50, -50, 26, 0.12, 0.18, 25),
  "block.fh": K([0.32, 0.46, -0.16], [0.02, -0.1, -0.03], [-0.1, 0.12, 0.04], -20, 90, [15, 15, 0, -10], 12, 10, -10, 34, 0.06, 0.08, 12),
  "flick.fh": K([0.28, 0.5, -0.25], [0.06, -0.14, -0.08], [-0.22, 0.12, 0.18], -10, 85, [20, 10, -25, -10], 10, 15, -20, 42, 0.08, 0.12, -25),
  "push.fh": K([0.25, 0.5, -0.3], [0.05, -0.16, 0.08], [-0.06, 0.2, -0.07], 45, 100, [20, -35, 0, -10], 8, 10, -10, 45, 0.1, 0.12, -25),
  "chop.fh": K([0.3, 0.18, -0.45], [0.06, -0.14, 0.42], [-0.36, 0.12, -0.3], 50, 105, [30, -45, 10, -10], 20, 40, -25, 30, 0.14, 0.16, 45),
  "lob.fh": K([0.35, 0.22, -0.4], [0.05, -0.15, -0.4], [-0.28, 0.1, 0.55], 12, 70, [20, -10, -5, -15], 25, 35, -40, 18, 0.14, 0.16, 35),
  "serve.fh": K([0.35, 0.32, -0.3], [0.12, -0.22, 0.15], [-0.25, 0.22, -0.06], 35, 90, [20, -20, 0, -10], 45, 25, -30, 30, 0.12, 0.2, 45),
  "loop.bh": K([-0.3, 0.38, -0.12], [-0.03, -0.4, -0.2], [0.61, 0.07, 0.24], -35, 72, [40, -55, 14, -12], -6, -12, 16, 35, 0.13, 0.14, 0),
  "drive.bh": K([-0.28, 0.4, -0.12], [-0.03, -0.3, -0.1], [0.45, 0.1, 0.18], -25, 80, [40, -45, 10, -12], -6, -10, 14, 34, 0.11, 0.12, 0),
  "smash.bh": K([-0.25, 0.4, 0.0], [-0.05, -0.3, 0.05], [0.45, 0.15, -0.02], -12, 75, [40, -40, 5, -12], -6, -12, 16, 28, 0.12, 0.14, 0),
  "block.bh": K([-0.2, 0.45, -0.12], [0.0, -0.1, -0.02], [0.08, 0.12, 0.03], -20, 85, [35, -35, 5, -12], -4, -4, 4, 34, 0.06, 0.08, 0),
  "flick.bh": K([-0.18, 0.48, -0.22], [-0.08, -0.14, -0.04], [0.25, 0.1, 0.16], -10, 90, [40, -50, 30, -12], -4, -8, 10, 42, 0.08, 0.12, -15),
  "push.bh": K([-0.15, 0.48, -0.28], [-0.04, -0.16, 0.06], [0.08, 0.2, -0.07], 45, 100, [35, 30, 0, -12], -2, -6, 6, 45, 0.1, 0.12, -15),
  "chop.bh": K([-0.28, 0.18, -0.4], [0.0, -0.12, 0.4], [0.3, 0.12, -0.32], 50, 95, [40, 40, -5, -12], -30, -25, 20, 30, 0.14, 0.16, -35),
  "lob.bh": K([-0.28, 0.2, -0.38], [-0.02, -0.15, -0.38], [0.25, 0.1, 0.5], 12, 75, [40, 0, 0, -12], -15, -15, 20, 18, 0.14, 0.16, -20),
  "serve.bh": K([-0.25, 0.3, -0.3], [-0.15, -0.15, 0.05], [0.3, 0.15, -0.06], 30, 95, [40, 20, 10, -12], -10, -15, 15, 30, 0.12, 0.2, -10),
  // over the head: a forehand met above the shoulder (after a lob), from behind the head down
  // across the body
  "over.fh": K([0.18, 0.3, 0.42], [0.1, -0.3, 0.2], [-0.5, 0.15, -0.65], -20, 35, [20, 25, -5, -10], 15, 45, -45, 8, 0.12, 0.18, 30),
};
// the forehands met higher than this (m) are hit over the head, whatever the stroke
const OVER_Z = 1.55;

// The table in the player's own frame (the same for both ends and both hands): the arms and the
// racket go over it, never into it.
const TABLE = { x: 0.7625, y: 1.37, z0: 0.685, z1: 0.76, frame: 0.05 };
/** How deep a sphere of radius r at p is in the table (m; 0 or less: it is clear of it): how
 *  far it would have to go to get out, up or past the edge. Under the top, further in than the
 *  frame under its edges, is in it too: an arm or a racket gets there only through it. */
function intoTable(p, r) {
  const dx = Math.max(0, Math.abs(p.x) - TABLE.x),
    dy = Math.max(0, Math.abs(p.y) - TABLE.y);
  if (dx >= r || dy >= r || p.z - r >= TABLE.z1) return -1;
  if (dx === 0 && dy === 0) {
    const out = Math.min(TABLE.x - Math.abs(p.x), TABLE.y - Math.abs(p.y)) + r - (p.z + r <= TABLE.z0 ? TABLE.frame : 0);
    return Math.min(TABLE.z1 + r - p.z, out);
  }
  if (p.z + r <= TABLE.z0) return -1;
  // (by the edge, only as far as the sphere reaches over it)
  const over = Math.sqrt(Math.max(0, r * r - dx * dx - dy * dy));
  return TABLE.z1 + over - p.z;
}
/** How deep a sphere of radius r at p is in the table's top or the frame under its edges (m; 0 or
 *  less: clear): under them is free, as for a leg going in under the table. */
function slabIn(p, r) {
  return slabAt(p.x, p.y, p.z, r);
}
/** slabIn of a sphere at (x, y, z). */
function slabAt(x, y, z, r) {
  const mid = TABLE.z1 - 0.025; // (the top's underside)
  return Math.max(boxAt(x, y, z, r, TABLE.x, TABLE.y, mid, TABLE.z1), boxAt(x, y, z, r, TABLE.x - 0.04, TABLE.y - TABLE.frame, TABLE.z0, mid));
}
/** How deep a sphere of radius r at (x, y, z) is in a box about the table's middle line, hx and hy
 *  to its sides, from height z0 to z1 (m; 0 or less: clear). */
function boxAt(x, y, z, r, hx, hy, z0, z1) {
  const qx = Math.abs(x) - hx,
    qy = Math.abs(y) - hy,
    qz = Math.abs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0);
  return r - Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) - Math.min(Math.max(qx, qy, qz), 0);
}
// The trunk as the drawn body is round its spine: spheres a little in front of its bones (the belly
// and the chest stand out 16-21 cm in front of them, the back 7-11 cm behind), as [bone, how far in
// front, how far up, radius] (m)
const TRUNK = [
  ["spine05", 0.015, 0, 0.14],
  ["spine04", 0.045, 0, 0.14],
  ["spine03", 0.03, 0, 0.13],
  ["spine02", 0.03, 0, 0.145],
  ["spine01", 0.06, 0.03, 0.15],
  ["neck01", 0, 0, 0.08],
];
/** How deep a sphere of the trunk (radius r at p) is in the table (m; 0 or less: clear): under it
 *  is no way out for the trunk, as it is for a leg. */
function blockIn(p, r) {
  return blockAt(p.x, p.y, p.z, r);
}
/** blockIn of a sphere at (x, y, z). */
function blockAt(x, y, z, r) {
  const qx = Math.abs(x) - TABLE.x,
    qy = Math.abs(y) - TABLE.y,
    qz = z - TABLE.z1;
  return r - Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) - Math.min(Math.max(qx, qy, qz), 0);
}
/** How deep the trunk of a pose is in the table (m; 0 or less: clear), and the hip joints with it. */
function trunkIn(pose) {
  let d = Math.max(blockIn(pose.head("upperleg01.L"), THIGH_R[0]), blockIn(pose.head("upperleg01.R"), THIGH_R[0]));
  for (const [n, f, u, r] of TRUNK) d = Math.max(d, blockIn(V(0, f, u).applyQuaternion(pose.D.get(n)).add(pose.head(n)), r));
  return d;
}
const THIGH_R = [0.115, 0.08]; // m: a thigh's thickness in front and to the sides, at the hip and at the knee
/** trunkIn by parts: the chest and the belly over the table, which leaning less lifts out, and the
 *  belly's lowest part and the hip joints, which only the hips going back take out: each {d, p},
 *  the deepest's depth and where it is. */
function trunkInParts(pose) {
  const hi = { d: -1, p: null },
    lo = { d: -1, p: null };
  const put = (g, p, r) => {
    const d = blockIn(p, r);
    if (d > g.d) [g.d, g.p] = [d, p];
  };
  for (const [n, f, u, r] of TRUNK) put(n === "spine05" || n === "spine04" ? lo : hi, V(0, f, u).applyQuaternion(pose.D.get(n)).add(pose.head(n)), r);
  for (const s of ["L", "R"]) put(lo, pose.head(`upperleg01.${s}`), THIGH_R[0]);
  return [hi, lo];
}
// The hips (the root bone) keep this far from the table's edges and round its corners (m), where a
// ball does not draw them nearer (the trunk and the thighs then kept out of it as they are round)
const HIPS_OFF = 0.27;
/** How far the hips at q (over the floor) are inside HIPS_OFF of the table (m; 0 or less: clear
 *  of it), and the nearest place that is clear. */
function hipsInTable(q, off = HIPS_OFF) {
  const sx = q.x < 0 ? -1 : 1,
    sy = q.y < 0 ? -1 : 1;
  const qx = Math.abs(q.x) - TABLE.x,
    qy = Math.abs(q.y) - TABLE.y;
  let d, x, y;
  if (qx > 0 && qy > 0) {
    d = Math.hypot(qx, qy);
    [x, y] = [TABLE.x + (qx * off) / d, TABLE.y + (qy * off) / d];
  } else if (qx > qy) [d, x, y] = [qx, TABLE.x + off, Math.abs(q.y)];
  else [d, x, y] = [qy, Math.abs(q.x), TABLE.y + off];
  return d >= off ? [off - d, q] : [off - d, new Vector2(sx * x, sy * y)];
}
/** Forgets where the bones under n are, so that n's limb can be solved again in the same pose. */
function unsetBelow(pose, n) {
  for (const b of pose.rig.below(n)) {
    pose.H.delete(b);
    pose.D.delete(b);
  }
}
// the racket's rim in its own frame (x across, y from the handle's end to the tip, z out of the forehand)
const RIM = [];
for (let k = 0; k < 12; k++) RIM.push(V(0.0755 * Math.cos((k * Math.PI) / 6), 0.1755 + 0.0815 * Math.sin((k * Math.PI) / 6), 0));
const RIM4 = [RIM[0], RIM[3], RIM[6], RIM[9]];
// the lowest a shoulder goes over the table (m)
const SHOULDER_OVER = TABLE.z1 + 0.24;
const TIP_REACH = 0.06; // m: how much nearer its tip than the sweet spot a ball out of reach is met
const BESIDE_EDGE = 0.2; // m out from the table's edges at the least for a racket swung back or through lower than it

// The serves, by how they are served (the replay's "tech"), for a right-hander, in the heading
// frame at each key (x right, y forward, z up, turned with the thorax): the side of the racket,
// the thorax's yaw at contact (+ right) and how far it turns back and through, its lean, the
// stance's yaw and half width, the contact from the right shoulder, the backswing and the
// follow-through from it, the forward swing and the follow-through (s); the racket's tip at
// contact as a hint (made square to the face there) and at the backswing and the
// follow-through (az, el), the face's turn there from the contact's (az, el), the face's turn
// at contact from where the ball goes and how much of its opening it keeps; the elbow's
// flexion and place, the hand's priors at the three keys; where the racket waits beside the
// ball before the toss (from the ball, own frame); and where the free hand goes once it has
// let the ball go, out of the space between the ball and the net (from the left shoulder).
const SERVES = {
  // side-on, the tip down, swung from the right across the back of the ball to the left
  pendulum: {
    wing: "fh", yaw: 50, tb: 18, tf: -22, lean: 30, stance: 50, half: 0.33,
    c: [0.22, 0.36, -0.4], db: [0.2, -0.12, 0.18], df: [-0.3, 0.06, 0.08], fwd: 0.16, fol: 0.25,
    hint: [-0.55, 0.15, -0.8], tip: [[120, 45], [-110, 10]], face: [[40, -10], [-40, 10]], faceAz: 0, faceTilt: 1,
    elbow: [100, 85, 65], elbowPos: null,
    prior: [[25, -10, -35, -10], [20, -20, 10, -10], [15, -30, 25, -10]],
    hold: [0.17, -0.05, 0.03],
    lh: [[0.04, -0.08, -0.38], [0.04, -0.1, -0.4], [0.04, -0.1, -0.4]],
  },
  // the elbow up, the tip down, swung from the left across the back of the ball to the right
  reverse_pendulum: {
    wing: "fh", yaw: 40, tb: -12, tf: 15, lean: 30, stance: 45, half: 0.33,
    c: [0.12, 0.38, -0.38], db: [-0.25, -0.06, 0.12], df: [0.3, 0.06, 0.1], fwd: 0.16, fol: 0.25,
    hint: [0.5, 0.2, -0.85], tip: [[-60, -30], [80, -10]], face: [[-30, 0], [35, 5]], faceAz: 0, faceTilt: 1,
    elbow: [80, 75, 60], elbowPos: [[0.02, 0.22, -0.08], [0.08, 0.22, -0.1], [0.18, 0.18, -0.1]],
    prior: [[80, 50, 0, -10], [80, 60, 0, -10], [70, 65, 10, -10]],
    hold: [0.1, -0.06, 0.06],
    lh: [[0.03, -0.1, -0.38], [0.03, -0.11, -0.4], [0.03, -0.11, -0.4]],
  },
  // the tip up, the face turned to the left, brushing the ball's right side forwards
  tomahawk: {
    wing: "fh", yaw: 30, tb: 10, tf: -15, lean: 28, stance: 35, half: 0.33,
    c: [0.18, 0.4, -0.32], db: [0.1, -0.2, 0.12], df: [-0.15, 0.22, 0.05], fwd: 0.16, fol: 0.25,
    hint: [0.05, 0, 1], tip: [[30, 70], [-40, 40]], face: [[25, 0], [-20, 0]], faceAz: -55, faceTilt: 0.5,
    elbow: [95, 85, 70], elbowPos: null,
    prior: [[30, 10, -20, -10], [30, 0, 0, -10], [25, -10, 10, -10]],
    hold: [0.15, -0.05, 0.1],
    lh: [[0, -0.11, -0.38], [0, -0.11, -0.4], [0, -0.11, -0.4]],
  },
  // the tip up, the face turned to the right, brushing the ball's left side forwards. A right hand
  // cannot hold the forehand face to the right with the tip straight up (it would take the forearm
  // turned 180°): the tip comes down to the side at contact, as far as the arm goes, and up again
  reverse_tomahawk: {
    wing: "fh", yaw: 20, tb: -10, tf: 12, lean: 28, stance: 25, half: 0.33,
    c: [0.0, 0.4, -0.3], db: [-0.12, -0.18, 0.12], df: [0.18, 0.22, 0.05], fwd: 0.16, fol: 0.25,
    hint: [-0.2, 0.5, 0.8], tip: [[-30, 70], [40, 40]], face: [[-25, 0], [20, 0]], faceAz: 35, faceTilt: 0.2,
    elbow: [90, 80, 65], elbowPos: null,
    prior: [[30, 40, 0, -10], [30, 45, 0, -10], [25, 40, 10, -10]],
    hold: [0.1, -0.06, 0.1],
    lh: [[-0.01, -0.11, -0.38], [-0.01, -0.11, -0.4], [-0.01, -0.11, -0.4]],
  },
  // facing the table, the backhand, swung from the left across the back of the ball to the right
  backhand: {
    wing: "bh", yaw: -10, tb: -20, tf: 15, lean: 30, stance: -10, half: 0.31,
    c: [-0.22, 0.34, -0.32], db: [-0.22, -0.1, 0.06], df: [0.3, 0.1, 0.08], fwd: 0.16, fol: 0.25,
    hint: [-1, 0.1, 0.15], tip: [[-150, 10], [40, 30]], face: [[-30, 0], [30, 5]], faceAz: 0, faceTilt: 1,
    elbow: [100, 90, 70], elbowPos: [[0.04, 0.07, -0.24], [0.05, 0.14, -0.21], [0.1, 0.22, -0.1]],
    prior: [[40, -50, 45, -20], [40, -45, 20, -12], [40, -40, -20, 0]],
    hold: [0.12, -0.06, 0.04],
    lh: [[-0.12, -0.08, -0.38], [-0.12, -0.08, -0.4], [-0.12, -0.08, -0.4]],
  },
};

/** A serve's kind and reference (as KIND's and REF's) for the way it is served. */
function serveSpec(tech) {
  const S = SERVES[tech] ?? SERVES.pendulum;
  const base = REF[S.wing];
  const T = K(S.c, S.db, S.df, 0, S.elbow[1], S.prior[1], S.yaw, S.tb, S.tf, S.lean, S.fwd, S.fol, S.stance);
  Object.assign(T, { tech, half: S.half, hint: vec(S.hint), faceAz: S.faceAz, faceTilt: S.faceTilt, hold: vec(S.hold) });
  const R = {
    ...base,
    face: [S.face[0], [0, 0], S.face[1]],
    tip: [S.tip[0], [0, 0], S.tip[1]],
    elbow: S.elbow,
    prior: S.prior,
    db: S.db,
    df: S.df,
    elbow_pos: S.elbowPos,
    lh: S.lh,
    lpole: [[-0.3, -0.5, -0.8], [-0.3, -0.5, -0.8], [-0.3, -0.5, -0.8]],
    lpron: [40, 35, 35],
  };
  return { T, R };
}
const OVERHEAD = new Set(["loop", "drive", "smash", "block", "flick"]);

// ----------------------------------------------------------------------------- footwork
// Players stand still while a ball is near enough to reach by shifting their weight, and move in
// the patterns players use when it is not (at the top level, by Malagoli Lanzoni et al. 2019: no
// step for 20% of the strokes, one step 36%, the chassé 20%, the crossover 11%): one foot out, or one
// and the other after it; the chassé, the near foot out and the far one after it so quickly that
// both are off the floor a moment; the crossover, the far foot crossing in front of the near one.
// The feet are planned first, from stance to stance (each stroke's, and the ready stance a split
// step lands in as the opponent meets the ball), each stance under where the body's centre of mass
// will be (a trunk leant over the table has the feet further in), and the hips go where those feet
// can carry them (Body.planBalance).
const WIDE = [0.42, 1.0]; // m between the feet of a stance
const TWIST = 45.0; // deg a stance may be turned from the one a stroke wants (the ready stance: READY_TWIST)
const READY_TWIST = 55.0;
const MAX_STEP = 0.95; // m a foot goes in one step
const LEAN_NEXT = 0.4; // the ready stance is this much of the way to where the next stroke is played
const STROKE_IN = 0.03; // m the centre of mass at contact is inside the feet of the stroke's stance
const REACH_OVER = 4.0; // how much worse a stroke may be placed (in place's cost) to be played from
// where the feet are, without a step: reaching for the ball rather than stepping to it
const READY_OUT = 0.15; // m the centre of mass may be outside the feet as the opponent meets the ball (the
// balance holds it in, and the hips stay that much nearer to where they were)
const SWIVEL = 12.0; // deg: a foot that stays turns on its ball if its place turned more
const CHASSE = 0.42; // m: a move sideways further than this is a chassé...
const CROSSOVER = 0.8; // ...and further than this a crossover
const PREP = 0.05; // s a foot takes to leave the floor once the weight is off it
const SHIFT_MAX = 0.12; // s at most to take the weight off a foot (pushing the floor, not falling)
const RUN_STEP = 1.3; // m a foot goes in one step of a run (a move of more than a step for each foot)
const SPREAD = 1.45; // m the feet are apart at most as one steps (wider, the legs could not hold the hips up)
const LOADED = 0.62; // a foot nearer the centre of mass than this share of the stance's width steps second
const HOP_BEFORE = 0.17; // s before the opponent meets the ball the feet are set for the split step
const HOP_AFTER = 0.04; // and after
const CROSS_BULGE = 0.17; // m: a foot crossing the other goes round it in front, as far as it takes, but
const CROSS_WIDE = 0.26; // m no further (it is lifted higher then)...
const CROSS_TURN = 35.0; // ...its toes turned the way the run goes (deg)...
const CROSS_YAW = 25.0; // ...and the hips open this far meanwhile (deg)
const FOOT = [-0.17, 0.07]; // m from the ball of a foot back to its heel and on to its toes
const PASS = 0.11; // m at the least between the middle lines of two feet as one passes the other (each is 10 cm wide)
const FOOT_LEFT = 0.6; // m from a foot at the most for the hips to go before it steps after them
/** How near two segments over the floor come to each other (m). */
function segGap(a0, a1, b0, b1) {
  const cross = (o, p, q) => (p.x - o.x) * (q.y - o.y) - (p.y - o.y) * (q.x - o.x);
  if (cross(a0, a1, b0) * cross(a0, a1, b1) < 0 && cross(b0, b1, a0) * cross(b0, b1, a1) < 0) return 0;
  const toSeg = (p, q0, q1) => {
    const d = q1.clone().sub(q0),
      L2 = d.lengthSq();
    const u = L2 > 1e-12 ? clamp(p.clone().sub(q0).dot(d) / L2, 0, 1) : 0;
    return p.distanceTo(q0.clone().addScaledVector(d, u));
  };
  return Math.min(toSeg(a0, b0, b1), toSeg(a1, b0, b1), toSeg(b0, a0, a1), toSeg(b1, a0, a1));
}
const BESIDE = 0.15; // m at the least between the middle lines of a foot landing and the other, still down
const fwOf = (h) => new Vector2(Math.sin(h * DEG), Math.cos(h * DEG));
/** How near two feet ({p, h}, p at the ball of the foot) come to each other: their middle lines, heel to toes (m). */
function feetGap(a, b) {
  const fa = fwOf(a.h),
    fb = fwOf(b.h);
  return segGap(a.p.clone().addScaledVector(fa, FOOT[0]), a.p.clone().addScaledVector(fa, FOOT[1]), b.p.clone().addScaledVector(fb, FOOT[0]), b.p.clone().addScaledVector(fb, FOOT[1]));
}
/** Where foot s lands that would land at f ({p, h}) while the other is still down at q: there, or
 *  if that is too near the other or past it, as little further away as keeps it clear of it, on
 *  its own side (s): the right foot further than the left along lat. */
function besideOf(s, f, q, lat) {
  const out = lat.clone().multiplyScalar(s === "R" ? 1 : -1);
  const side = (p) => p.clone().sub(q.p).dot(out);
  const ok = (p) => side(p) >= 0 && feetGap({ p, h: f.h }, q) >= BESIDE;
  if (ok(f.p)) return f.p.clone();
  // past the other's middle line: back across it and out to its own side; else straight away from
  // the nearest point of the other foot
  let at;
  if (side(f.p) < 0) {
    const across = side(f.p);
    at = (m) => f.p.clone().addScaledVector(out, m - across);
  } else {
    const fq = fwOf(q.h);
    const q0 = q.p.clone().addScaledVector(fq, FOOT[0]);
    const u = clamp(f.p.clone().sub(q0).dot(fq) / (FOOT[1] - FOOT[0]), 0, 1);
    const away = f.p.clone().sub(q0.addScaledVector(fq, u * (FOOT[1] - FOOT[0])));
    if (away.length() < 0.01) away.copy(out);
    away.normalize();
    at = (m) => f.p.clone().addScaledVector(away, m);
  }
  let lo = 0,
    hi = 0.6;
  for (let k = 0; k < 16; k++) {
    const m = 0.5 * (lo + hi);
    if (ok(at(m))) hi = m;
    else lo = m;
  }
  return at(hi);
}
/** How a foot stepping from a to b ({p, h}) goes round the other one, standing at q: its way bowed
 *  out this far at the middle of the step (a vector over the floor), or null when it passes clear
 *  of it. Away from the other foot, or with that right on its way, in front of it when it crosses
 *  it sideways and else out to its own side (s), or the way given; as little as keeps the feet
 *  PASS apart. */
function passBy(s, a, b, q, toward = null) {
  const d = b.p.clone().sub(a.p);
  if (d.length() < 0.08) return null;
  const fw = (h) => new Vector2(Math.sin(h * DEG), Math.cos(h * DEG));
  const fq = fw(q.h);
  const q0 = q.p.clone().addScaledVector(fq, FOOT[0]),
    q1 = q.p.clone().addScaledVector(fq, FOOT[1]);
  const foot = (t, off) => {
    const e = t * t * t * (10 - 15 * t + 6 * t * t);
    const p = a.p.clone().lerp(b.p, e).add(off),
      f = fw(a.h + (b.h - a.h) * e);
    return [p.clone().addScaledVector(f, FOOT[0]), p.clone().addScaledVector(f, FOOT[1])];
  };
  const gap = (t, off) => segGap(...foot(t, off), q0, q1);
  const Z = new Vector2();
  // (where it starts and ends is the stances' business: no nearer than those anywhere between)
  const [g0, g1] = [gap(0, Z), gap(1, Z)];
  const ts = [];
  for (let t = 0.05; t < 0.96; t += 0.05) ts.push([t, Math.min(PASS, g0 + (g1 - g0) * t) - 0.002]);
  let worst = null;
  for (const [t, need] of ts) {
    const g = gap(t, Z);
    if (g < need && (!worst || g - need < worst.o)) worst = { t, o: g - need };
  }
  if (!worst) return null;
  const n = toward ? toward.clone().normalize() : new Vector2(-d.y, d.x).normalize();
  const [h0, t0] = foot(worst.t, Z);
  const side = n.dot(q.p.clone().add(q0).add(q1).multiplyScalar(1 / 3).sub(h0.lerp(t0, 0.5)));
  if (toward) {
    // (the way given)
  } else if (Math.abs(side) > 0.03) {
    if (side > 0) n.negate();
  } else if (Math.abs(d.x) > Math.abs(d.y)) {
    if (n.y < 0) n.negate();
  } else if ((s === "R") !== n.x > 0) n.negate();
  const clears = (m) => ts.every(([t, need]) => gap(t, n.clone().multiplyScalar(m * Math.sin(Math.PI * t))) >= need);
  let lo = 0,
    hi = 0.45;
  if (!clears(hi)) return n.multiplyScalar(hi);
  for (let k = 0; k < 14; k++) {
    const m = 0.5 * (lo + hi);
    if (clears(m)) hi = m;
    else lo = m;
  }
  return n.multiplyScalar(hi);
}
// how long a step of d m turning dh° takes, the hips moving v m/s meanwhile: the faster they go,
// the quicker the foot swings to keep under them
const stepDur = (d, dh, v = 0) => clamp(Math.min(0.13 + 0.19 * d + 0.002 * dh, d / (1.0 + 1.6 * v)), 0.15, 0.32);

// ----------------------------------------------------------------------------- balance
// The body as an inverted pendulum, as walking robots are planned: the floor pushes it at the
// centre of pressure p, which lies under the feet on the floor, and its centre of mass m accelerates
// away from p,  m'' = ω² (m − p),  ω² = g over its height. The centre of mass is the hips' place
// moved by the trunk, head and arms above them (UPPER of the body) and by the legs between them and
// the feet (LEGS, each with its centre LEG_COM of the way down; de Leva 1996).
const G = 9.81;
const COM_UP = 0.06; // m the centre of mass is above the root bone
const UPPER = 0.6028;
const LEGS = 0.3972;
const LEG_COM = 0.369;
const K_PEL = 1 - LEGS * LEG_COM;
const MARGIN = 0.015; // m the centre of pressure keeps inside the feet's edge
const LUNGE = 0.15; // m the hips may come down for the legs to reach the feet (Body.fixHips)...
const CONTACT_DIP = 0.12; // ...and at a stroke's contact
const HOLD_OFF = 0.04; // m: a stroke the balance has further than this from where it is placed is held there

/** The sole of a foot on the floor around its ball p, turned to h: from the heel to the toes, or
 *  with the heel up only the front of the foot. Corners [x, y]. */
function solePts(p, h, heel) {
  const r = h * DEG,
    f = [Math.sin(r), Math.cos(r)],
    l = [Math.cos(r), -Math.sin(r)];
  const back = heel > 8 ? -0.04 : -0.18;
  const pt = (u, v) => [p.x + f[0] * u + l[0] * v, p.y + f[1] * u + l[1] * v];
  return [pt(back, -0.035), pt(back, 0.035), pt(0.07, 0.045), pt(0.07, -0.045)];
}

/** Where the centre of mass c is between the feet of stance F: 0 over the left, 1 over the right. */
function weightOn(F, c) {
  const e = F.R.p.clone().sub(F.L.p);
  return clamp(c.clone().sub(F.L.p).dot(e) / Math.max(1e-6, e.lengthSq()), 0, 1);
}

/** The convex hull of points [x, y], counter-clockwise. */
function hull2(pts) {
  pts = pts.slice().sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const cr = (o, p, q) => (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]);
  const lo = [],
    up = [];
  for (const p of pts) {
    while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop();
    lo.push(p);
  }
  for (const p of pts.reverse()) {
    while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop();
    up.push(p);
  }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

/** How far q is from being margin inside convex polygon P (+: too near its edge or out of it), and
 *  the point there that is. */
function intoPoly(P, q, margin) {
  let [x, y] = q,
    out = 0;
  for (let it = 0; it < 4; it++) {
    let wd = Infinity,
      nrm = null;
    for (let i = 0; i < P.length; i++) {
      const [ax, ay] = P[i],
        [bx, by] = P[(i + 1) % P.length];
      const ex = bx - ax,
        ey = by - ay,
        L = Math.hypot(ex, ey) || 1;
      const sd = (ex * (y - ay) - ey * (x - ax)) / L; // + inside
      if (sd < wd) {
        wd = sd;
        nrm = [-ey / L, ex / L];
      }
    }
    if (it === 0) out = margin - wd;
    if (wd >= margin - 1e-6) break;
    x += nrm[0] * (margin - wd);
    y += nrm[1] * (margin - wd);
  }
  return [[x, y], out];
}

/** A symmetric banded matrix (half-bandwidth B) built from least-squares rows, factored once
 *  (Cholesky) and then solved for as many right-hand sides as wanted. */
class Band {
  constructor(N, B) {
    this.N = N;
    this.B = B;
    this.W = B + 1;
    this.H = new Float64Array(N * this.W);
  }
  /** Adds row c (starting at unknown i0) with weight w: w cᵀc. */
  add(i0, c, w) {
    const { H, W } = this;
    for (let u = 0; u < c.length; u++) for (let v = u; v < c.length; v++) H[(i0 + u) * W + v - u] += w * c[u] * c[v];
  }
  factor() {
    const { N, B, W, H } = this;
    const L = (this.L = new Float64Array(N * W)); // L(i, i - d) at i * W + d
    for (let i = 0; i < N; i++)
      for (let d = Math.min(B, i); d >= 0; d--) {
        const j = i - d;
        let sum = H[j * W + d];
        for (let k = Math.max(0, i - B); k < j; k++) sum -= L[i * W + i - k] * L[j * W + j - k];
        if (d === 0) L[i * W] = Math.sqrt(Math.max(sum, 1e-12));
        else L[i * W + d] = sum / L[j * W];
      }
    return this;
  }
  solve(rhs) {
    const { N, B, W, L } = this;
    const z = new Float64Array(N),
      x = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      let sum = rhs[i];
      for (let d = 1; d <= Math.min(B, i); d++) sum -= L[i * W + d] * z[i - d];
      z[i] = sum / L[i * W];
    }
    for (let i = N - 1; i >= 0; i--) {
      let sum = z[i];
      for (let d = 1; d <= Math.min(B, N - 1 - i); d++) sum -= L[(i + d) * W + d] * x[i + d];
      x[i] = sum / L[i * W];
    }
    return x;
  }
}

/** How far the trunk, head and arms (held in front) and the legs' upper part move the centre of
 *  mass over the floor from the hips' place pel (the K_PEL share of it aside), in a pose whose
 *  trunk is set; hips, if given, gets the hip joints from pel. */
function shiftOf(pose, pel, Dtho, hips = null) {
  const hm = pose.head("upperleg01.L").lerp(pose.head("upperleg01.R"), 0.5);
  const sh = pose.head("upperarm01.L").lerp(pose.head("upperarm01.R"), 0.5);
  const head = V(0, 0.02, 0.1).applyQuaternion(Dtho).add(pose.head("head"));
  const arms = V(0, 0.12, -0.18).applyQuaternion(Dtho).add(sh);
  const up = hm.clone().lerp(sh, 0.5).multiplyScalar(43.46).addScaledVector(head, 6.94).addScaledVector(arms, 9.88).multiplyScalar(1 / 60.28);
  const k = LEGS * (1 - LEG_COM);
  if (hips) for (const s of ["L", "R"]) hips[s] = pose.head(`upperleg01.${s}`).sub(pel);
  return new Vector2(UPPER * (up.x - pel.x) + k * (hm.x - pel.x), UPPER * (up.y - pel.y) + k * (hm.y - pel.y));
}

/** The body's centre of mass in a pose, by its parts' masses and centres (de Leva 1996). */
function centreOfMass(pose) {
  const at = (a, b, u) => pose.head(a).lerp(pose.head(b), u);
  const hips = at("upperleg01.L", "upperleg01.R", 0.5),
    shoulders = at("upperarm01.L", "upperarm01.R", 0.5);
  const c = hips.lerp(shoulders, 0.5).multiplyScalar(0.4346);
  c.addScaledVector(pose.head("head").add(V(0, 0, 0.05)), 0.0694);
  for (const s of ["L", "R"]) {
    c.addScaledVector(at(`upperarm01.${s}`, `lowerarm01.${s}`, 0.577), 0.0271);
    c.addScaledVector(at(`lowerarm01.${s}`, `wrist.${s}`, 0.457), 0.0162);
    c.addScaledVector(at(`lowerarm01.${s}`, `wrist.${s}`, 1.3), 0.0061);
    c.addScaledVector(at(`upperleg01.${s}`, `lowerleg01.${s}`, 0.41), 0.1416);
    c.addScaledVector(at(`lowerleg01.${s}`, `foot.${s}`, 0.446), 0.0433);
    c.addScaledVector(at(`foot.${s}`, `toe1-1.${s}`, 0.44), 0.0137);
  }
  return c;
}

/** Catmull-Rom through samples a of grid g at t. */
function smoothAt(g, a, t) {
  const [i, u] = g.idx(t);
  const p0 = a[Math.max(0, i - 1)],
    p1 = a[i],
    p2 = a[Math.min(g.n - 1, i + 1)],
    p3 = a[Math.min(g.n - 1, i + 2)];
  return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (3 * p1 - p0 - 3 * p2 + p3) * u * u * u);
}

const SHORT = new Set(["push", "flick"]);
const DRIVES = new Set(["loop", "drive", "smash"]);

/** The stance a stroke is played in: its yaw (deg, + right foot back) and half its width. */
function strokeStance(st) {
  const T = st.T;
  if (st.serve) return [T.stance, T.half ?? 0.33];
  if (SHORT.has(st.kind)) return [st.wing === "fh" ? -35 : -30, 0.4]; // the right foot in, under the table
  if (st.wing === "fh" && DRIVES.has(st.kind) && st.P.x < -0.15) return [55, 0.38]; // a pivot: a forehand from the backhand corner
  if (DRIVES.has(st.kind)) return [T.stance, st.wing === "fh" ? 0.38 : 0.35];
  if (st.kind === "chop") return [T.stance, 0.38];
  return [T.stance, 0.34];
}

/** The feet of a stance around the hips' place c: its yaw turns it (+ right foot back), the toes out. */
function stanceFeet(c, yaw, half) {
  const r = yaw * DEG;
  const fwd = new Vector2(Math.sin(r), Math.cos(r)),
    lat = new Vector2(Math.cos(r), -Math.sin(r));
  const ctr = c.clone().addScaledVector(fwd, 0.05);
  return {
    L: { p: ctr.clone().addScaledVector(lat, -half), h: yaw - 12.0 },
    R: { p: ctr.clone().addScaledVector(lat, half), h: yaw + 18.0 },
    c: c.clone(),
  };
}

// ----------------------------------------------------------------------------- data over time
/** Curves through keys (t, value, mode): mode "flat" (the motion stops there) or a number (it
 *  passes through at that many times the Catmull-Rom speed). Values: numbers or Vector3s. */
class Chan {
  constructor() {
    this.raw = new Map();
    this.keys = new Map();
  }
  key(name, t, v, mode = "flat") {
    if (!this.raw.has(name)) this.raw.set(name, []);
    this.raw.get(name).push([t, typeof v === "number" ? v : v.clone(), mode]);
  }
  build() {
    for (const [name, ks0] of this.raw) {
      const ks = ks0.slice().sort((a, b) => a[0] - b[0]);
      const merged = [];
      for (const k of ks) {
        if (merged.length && k[0] - merged[merged.length - 1][0] < 0.008) merged[merged.length - 1] = k;
        else merged.push(k);
      }
      this.keys.set(
        name,
        merged.map(([t, v, mode], i) => {
          let tan = typeof v === "number" ? 0 : V(0, 0, 0);
          if (typeof mode !== "string" && i > 0 && i < merged.length - 1) {
            const [t0, v0] = merged[i - 1],
              [t1, v1] = merged[i + 1];
            const k = mode / (t1 - t0);
            tan = typeof v === "number" ? (v1 - v0) * k : v1.clone().sub(v0).multiplyScalar(k);
          }
          return [t, v, tan];
        }),
      );
    }
  }
  has(name) {
    return this.keys.has(name);
  }
  at(name, t) {
    return hermite(this.keys.get(name), t);
  }
}

class Grid {
  constructor(t0, t1, dt) {
    this.t0 = t0;
    this.dt = dt;
    this.n = Math.ceil((t1 - t0) / dt) + 1;
    this.ts = Array.from({ length: this.n }, (_, i) => t0 + i * dt);
  }
  idx(t) {
    const x = (t - this.t0) / this.dt;
    const i = clamp(Math.floor(x), 0, this.n - 2);
    return [i, clamp(x - i, 0, 1)];
  }
  at(arr, t) {
    const [i, u] = this.idx(t);
    return arr[i] * (1 - u) + arr[i + 1] * u;
  }
  atV(arr, t) {
    const [i, u] = this.idx(t);
    return arr[i].clone().lerp(arr[i + 1], u);
  }
}

/** The ball of a replay point: t, x, y, z every 0.01 s, flat. */
export class BallTrack {
  constructor(flat) {
    this.t = [];
    this.p = [];
    for (let i = 0; i + 3 < flat.length; i += 4) {
      this.t.push(flat[i]);
      this.p.push(V(flat[i + 1], flat[i + 2], flat[i + 3]));
    }
  }
  at(t) {
    const ts = this.t;
    if (t <= ts[0]) return this.p[0].clone();
    if (t >= ts[ts.length - 1]) return this.p[ts.length - 1].clone();
    let lo = 0,
      hi = ts.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (ts[m] <= t) lo = m;
      else hi = m;
    }
    const u = (t - ts[lo]) / Math.max(1e-9, ts[lo + 1] - ts[lo]);
    return this.p[lo].clone().lerp(this.p[lo + 1], u);
  }
}

function blur(arr, half) {
  const n = arr.length,
    acc = [0];
  for (const v of arr) acc.push(acc[acc.length - 1] + v);
  return arr.map((_, i) => {
    const a = Math.max(0, i - half),
      b = Math.min(n, i + half + 1);
    return (acc[b] - acc[a]) / (b - a);
  });
}
function erode(arr, half) {
  const n = arr.length;
  return arr.map((_, i) => Math.min(...arr.slice(Math.max(0, i - half), Math.min(n, i + half + 1))));
}

// ----------------------------------------------------------------------------- pose pieces
function armPose(pose, Dyaw, X, grip) {
  const [az, el, elbow, swivel, pron, flex, dev] = X;
  const [L1, L2] = pose.rig.armL;
  const reach = Math.sqrt(L1 * L1 + L2 * L2 + 2 * L1 * L2 * Math.cos(elbow * DEG));
  const S = pose.head("upperarm01.R");
  const W = dirAE(az, el).multiplyScalar(reach).applyQuaternion(Dyaw).add(S);
  const axis = W.clone().sub(S).normalize();
  let e1 = V(0, 0, -1);
  e1.sub(axis.clone().multiplyScalar(e1.dot(axis)));
  e1 = e1.length() > 1e-6 ? e1.normalize() : V(0, 1, 0);
  const sw = swivel * DEG;
  const pole = e1.clone().multiplyScalar(Math.cos(sw)).add(e1.clone().cross(axis).multiplyScalar(Math.sin(sw)));
  const info = solveArm(pose, "R", W, [pron, flex, dev], pole);
  return [info, pose.matrix("wrist.R").multiply(grip), pose.head("wrist.R")];
}

const STARTS = [];
for (const [daz, dl] of [[0, 0], [25, 0], [-25, 0], [0, 20]])
  for (const dsw of [0, -40, 40]) for (const dpr of [0, 30]) STARTS.push([daz, dl, dsw, dpr]);
const STARTS_FEW = [[0, 0, 0, 0], [25, 0, 0, 0], [-25, 0, 0, 0], [0, 0, -40, 0], [0, 0, 40, 0], [0, 20, 0, 30]];

/** Arm parameters that put the sweet spot on target with the face and the tip as given (own
 *  frame), the elbow near its flexion (and place), the hand within its limits, near its priors. */
function solveKey(pose0, Dyaw, target, face, tip, spec, grip, starts, extra = []) {
  const rig = pose0.rig;
  const S = pose0.head("upperarm01.R");
  const prior = spec.prior,
    wPrior = spec.w_prior ?? [20, 20, 20, 20];
  const wFace = spec.w_face ?? 1.5,
    wTip = spec.w_tip ?? 15,
    wElbow = spec.w_elbow ?? 8;
  const limits = spec.limits,
    elbowPos = spec.elbow_pos ?? null;
  const evaluate = (X) => {
    const [info, rk, W] = armPose(pose0.clone(), Dyaw, X, grip);
    return [info, rk, rig.sweet.clone().applyMatrix4(rk), W];
  };
  const cost = (X) => {
    const [info, rk, ss, W] = evaluate(X);
    let c = (ss.distanceTo(target) / 0.003) ** 2;
    // by the table the arm and the racket keep out of it (turning the racket about its face if need be)
    if (spec.table) {
      const pts = [[W, 0.035], [info.E, 0.045], [W.clone().lerp(info.E, 0.5), 0.035], [V(0, 0, 0).applyMatrix4(rk), 0.012]];
      for (const q of RIM4) pts.push([q.clone().applyMatrix4(rk), 0.004]);
      for (const [p, r] of pts) {
        const d = intoTable(p, r);
        if (d > 0) c += (d / 0.004) ** 2;
      }
    }
    c += (ang(col(rk, 2), face) / wFace) ** 2 + (ang(col(rk, 1), tip) / wTip) ** 2;
    c += ((X[2] - spec.elbow) / wElbow) ** 2;
    c += 2.0 * (Math.max(0, 5 - X[2]) ** 2 + Math.max(0, X[2] - 150) ** 2);
    if (elbowPos) c += (info.E.distanceTo(elbowPos) / 0.03) ** 2;
    for (let i = 0; i < limits.length; i++) {
      const [lo, hi] = limits[i],
        v = X[3 + i];
      c += 2.0 * (Math.max(0, lo - v) ** 2 + Math.max(0, v - hi) ** 2);
      c += ((v - prior[i]) / wPrior[i]) ** 2;
    }
    return c;
  };
  const [az0, el0] = ae(target.clone().sub(S).applyQuaternion(inv(Dyaw)));
  const begin = starts
    .map(([daz, dl, dsw, dpr]) => [az0 + daz, el0 + dl, spec.elbow, prior[0] + dsw, prior[1] + dpr, prior[2], prior[3]])
    .concat(extra.map((x) => x.slice()));
  let best = null;
  for (let X of begin) {
    let c0 = cost(X);
    for (let k = 0; k < 7; k++) {
      const st = 8.0 / 2 ** k;
      let imp = true;
      while (imp) {
        imp = false;
        for (let i = 0; i < 7; i++)
          for (const sg of [1, -1]) {
            const Y = X.slice();
            Y[i] += sg * st;
            const cy = cost(Y);
            if (cy < c0 - 1e-9) {
              X = Y;
              c0 = cy;
              imp = true;
            }
          }
      }
    }
    if (!best || c0 < best[1]) best = [X, c0];
  }
  const [, rk, ss] = evaluate(best[0]);
  return [best[0], { err: ss.distanceTo(target), face: ang(col(rk, 2), face), cost: best[1] }];
}

function aimEyes(pose, target, limit = 35.0) {
  const Dhead = pose.D.get("head");
  const fwd = V(0, 1, 0).applyQuaternion(Dhead);
  for (const s of ["L", "R"]) {
    const n = `eye.${s}`;
    const chain = [];
    let p = pose.rig.P.get(n);
    while (!pose.D.has(p)) {
      chain.push(p);
      p = pose.rig.P.get(p);
    }
    for (const c of chain.reverse()) pose.set(c, pose.D.get(pose.rig.P.get(c)));
    const want = target.clone().sub(pose.head(n)).normalize();
    let q = new Quaternion().setFromUnitVectors(fwd, want);
    const a = 2 * Math.acos(clamp(q.w, -1, 1));
    if (a > limit * DEG) {
      const s2 = Math.sqrt(Math.max(1e-12, 1 - q.w * q.w));
      q = qAxis(V(q.x / s2, q.y / s2, q.z / s2), limit * DEG);
    }
    pose.set(n, q.multiply(Dhead));
  }
}

// ----------------------------------------------------------------------------- the serve's clip
// Fan Zhendong's pendulum serve (serveclip.js) plays every pendulum serve: moved to where the
// simulation meets the ball (clipFit), the ball tossed as he tosses it (adaptServes), handed over
// to the planned motion before the opponent's return (Body.poseAt).
const CLIP_TURN = 0.7; // of the turn between his ball's way off the racket and the serve's
const CLIP_TURN_MAX = 15 * DEG;
const CLIP_TURN_TABLE = 30 * DEG; // the furthest it turns from that to keep the body out of the table
const CLIP_BODY = [0.6, -0.07, 0.1]; // the body's share of the contact's height, and its range (m)
const CLIP_CLEAR = 0.01; // m the trunk keeps off the table
const CLIP_REACH = 0.94; // of the racket arm's length, the furthest from the shoulder its wrist goes at the contact
const CLIP_THIGHS_TO = 0.1; // s after the contact up to which the clip keeps its thighs out of the table
const CLIP_THIGHS_POSED = 10; // frames of the clip posed to see how deep its thighs go (those deepest moved as the body)
const HANDOVER = 0.3; // s over which the clip hands the body to the planned motion
const CLIP_BEFORE_BACK = 0.22; // s before the opponent's return the planned motion has the body
// s after the contact the clip hands the body over by at the latest: its recovery is the
// planner's (the capture's feet slide over the floor once the right one sets off, 0.07 s after it)
const CLIP_LAST = 0.33;
const CLIP_FEET = 0.08; // s over which the feet go over to the planned ones after the clip

function slerpQ(a, b, u) {
  const q = b.clone();
  if (a.dot(q) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
  return a.clone().slerp(q, u);
}

/** Gives the rig the serve's clip (assets/serve_pendulum.json), with what clipFit keeps out of
 *  the table, every frame where the clip has it: its trunk (spheres of it), its thighs (as round
 *  as the drawn body, from the hip joint to the knee), and the free hand
 *  (its wrist, knuckles and fingertips, and the ball on its palm until the release) and the middle
 *  of its forearm. */
export function attachClip(rig, j) {
  const clip = new ServeClip(j);
  const still = new ServeFit(clip.contact, clip.contact, 0, 0, 0);
  // (the trunk's and the thighs' balls as numbers, [x, y, z, r] each, x and y from the contact,
  // which clipFit turns them about: the thighs a frame's after another's)
  const trunk = [],
    thighs = [];
  const put = (arr, p, r) => arr.push(p.x - clip.contact.x, p.y - clip.contact.y, p.z, r);
  clip.hand = [];
  for (let k = 0; k < clip.n; k++) {
    const pose = posedClip(rig, clip, still, clip.frameTime(k));
    for (const x of ["L", "R"]) put(trunk, pose.head(`upperleg01.${x}`), THIGH_R[0]);
    for (const [n, f, u, r] of TRUNK) put(trunk, V(0, f, u).applyQuaternion(pose.D.get(n)).add(pose.head(n)), r);
    for (const [p, r] of thighBalls(pose)) put(thighs, p, r);
    const hand = [[pose.head("wrist.L"), 0.03, 1]];
    for (const n of ["finger2-1.L", "finger4-1.L", "finger5-1.L"]) hand.push([pose.head(n), 0.016, 1]);
    for (let f = 1; f <= 5; f++) hand.push([pose.head(`finger${f}-3.L`), 0.026, 1]);
    // (the middle of the forearm goes up half as far as the hand)
    hand.push([pose.head("lowerarm01.L").lerp(pose.head("wrist.L"), 0.5), 0.035, 0.5]);
    if (k <= clip.kRelease) {
      const s = clip.sample(clip.frameTime(k));
      hand.push([s.arms.L.W.clone().add(s.palm.clone().applyQuaternion(s.arms.L.D)), BALL_R + 0.005, 1]);
    }
    clip.hand.push(hand);
  }
  // the racket arm at the contact: from the wrist's target to the shoulder, and how far it reaches
  const pose = posedClip(rig, clip, still, 0);
  clip.toShoulder = pose.head("upperarm01.R").sub(clip.sample(0).arms.R.W);
  clip.armReach = CLIP_REACH * (rig.H.get("lowerarm01.R").distanceTo(rig.H.get("upperarm01.R")) + rig.H.get("wrist.R").distanceTo(rig.H.get("lowerarm01.R")));
  clip.trunk = Float64Array.from(trunk);
  clip.thighs = Float64Array.from(thighs);
  clip.rig = rig;
  rig.clip = clip;
  return clip;
}

/** A pose's thighs as balls as round as the drawn body, [centre, radius], from the hip joint to the
 *  knee (as viewer/check.mjs has them). */
function thighBalls(pose) {
  const out = [];
  for (const s of ["L", "R"])
    for (const u of THIGH_AT) out.push([pose.head(`upperleg01.${s}`).lerp(pose.head(`lowerleg01.${s}`), u), THIGH_R[0] + (THIGH_R[1] - THIGH_R[0]) * u]);
  return out;
}
const THIGH_AT = [0, 0.1, 0.3, 0.5, 0.7, 0.9]; // of the way from the hip joint to the knee
const THIGH_BALLS = 2 * THIGH_AT.length;

/** Which way an arm's elbow bends from the line from its shoulder to its wrist (unit). */
function armPole(pose, s) {
  const S = pose.head(`upperarm01.${s}`),
    E = pose.head(`lowerarm01.${s}`);
  const axis = pose.head(`wrist.${s}`).sub(S).normalize();
  const o = E.sub(S);
  return o.sub(axis.multiplyScalar(o.dot(axis))).normalize();
}

/** How deep the free hand and arm are in the table (m; 0 or less: clear), as Body.leftArm sees it. */
function freeArmIn(pose) {
  return Math.max(
    intoTable(pose.head("wrist.L"), 0.03),
    intoTable(pose.head("wrist.L").lerp(pose.head("finger3-1.L"), 0.6), 0.025),
    ...["finger2-1.L", "finger4-1.L", "finger5-1.L"].map((n) => intoTable(pose.head(n), 0.016)),
    ...[1, 2, 3, 4, 5].map((f) => intoTable(pose.head(`finger${f}-3.L`), 0.026)),
    intoTable(pose.head("lowerarm01.L"), 0.045),
    intoTable(pose.head("lowerarm01.L").lerp(pose.head("wrist.L"), 0.5), 0.035),
    intoTable(pose.head("upperarm01.L").lerp(pose.head("lowerarm01.L"), 0.5), 0.045),
  );
}

/** A value per frame eased over time: each the most of those within `reach` frames, then blurred. */
function easedUp(arr, reach, soft) {
  const wide = arr.map((_, i) => Math.max(...arr.slice(Math.max(0, i - reach), i + reach + 1)));
  return blur(blur(wide, soft), soft);
}

/** How the clip is moved to a serve met at P (own frame) whose ball goes off with velocity out:
 *  turned about the contact some way toward the ball's way (and further, as little as keeps the
 *  trunk out of the table; past that the body stands further out, the hand reaching back to the
 *  ball), the contact's height taken by the legs and the racket arm. */
export function clipFit(clip, P, out) {
  const azC = Math.atan2(clip.vOut.x, clip.vOut.y);
  const az = out && Math.hypot(out.x, out.y) > 0.5 ? Math.atan2(out.x, out.y) : azC;
  const want = clamp(-CLIP_TURN * wrapPi(az - azC), -CLIP_TURN_MAX, CLIP_TURN_MAX);
  const dz = P.z - clip.contact.z;
  const dzBody = clamp(CLIP_BODY[0] * dz, CLIP_BODY[1], CLIP_BODY[2]);
  const make = (yaw, off, zb = dzBody) => new ServeFit(clip.contact, P, yaw, zb, dz - zb, off);
  // (the balls of the clip's own where the fit has them, ball i of B: turned about the contact,
  // moved to P and off the table by off, and up by dzBody, as ServeFit.point moves them)
  const moved = (fit) => [Math.cos(fit.yaw), Math.sin(fit.yaw), P.x + fit.off.x, P.y + fit.off.y, fit.dzBody];
  const ball = ([c, s, ox, oy, zb], B, i) => V(c * B[i] - s * B[i + 1] + ox, s * B[i] + c * B[i + 1] + oy, B[i + 2] + zb);
  const depth = (fit) => {
    const m = moved(fit),
      [c, s, ox, oy, zb] = m,
      B = clip.trunk;
    let d = -1,
      deep = -1;
    for (let i = 0; i < B.length; i += 4) {
      const e = blockAt(c * B[i] - s * B[i + 1] + ox, s * B[i] + c * B[i + 1] + oy, B[i + 2] + zb, B[i + 3]);
      if (e > d) {
        d = e;
        deep = i;
      }
    }
    return [d, deep < 0 ? null : ball(m, B, deep)];
  };
  const freed = (fit) => {
    // the free hand (and the ball on it) over the table, not in it: how much higher it goes
    const need = clip.hand.map((pts) => Math.max(0, ...pts.map(([p, r, share]) => intoTable(fit.point(p), r) / share)));
    if (need.some((x) => x > 0)) fit.liftL = easedUp(need.map((x) => (x > 0 ? x + 0.01 : 0)), 14, 4);
    return fit;
  };
  // the thighs out of the table's top too, until the handover, as the clip's legs pose them: not
  // moved with the body as the trunk is (a body lower or higher than his bends the knees more or
  // less), so the frames where so moved they would go deepest posed again; the body further out
  // by as deep as they go, off the face of the table they are by
  const kLast = Math.min(clip.n - 1, Math.floor((CLIP_THIGHS_TO - clip.t0) / clip.dt));
  const per = 4 * THIGH_BALLS;
  const thighsIn = (fit) => {
    const [c, s, ox, oy, zb] = moved(fit),
      B = clip.thighs;
    const rough = [];
    for (let k = 0; k <= kLast; k++) {
      let d = -Infinity;
      for (let i = k * per; i < (k + 1) * per; i += 4) d = Math.max(d, slabAt(c * B[i] - s * B[i + 1] + ox, s * B[i] + c * B[i + 1] + oy, B[i + 2] + zb, B[i + 3]));
      rough.push([d, k]);
    }
    rough.sort((a, b) => b[0] - a[0]);
    let d = -1,
      at = null;
    for (const [, k] of rough.slice(0, CLIP_THIGHS_POSED))
      for (const [p, r] of thighBalls(posedClip(clip.rig, clip, fit, clip.frameTime(k)))) {
        const e = slabIn(p, r);
        if (e > d) [d, at] = [e, p];
      }
    return [d, at];
  };
  const thighsOut = (fit) => {
    for (let it = 0; it < 4; it++) {
      const [d, at] = thighsIn(fit);
      if (d <= 0) break;
      const qx = Math.abs(at.x) - TABLE.x,
        qy = Math.abs(at.y) - TABLE.y;
      const add = qx > qy ? V(Math.sign(at.x) * (d + 0.003), 0, 0) : V(0, Math.sign(at.y) * (d + 0.003), 0);
      fit = make(fit.yaw, fit.off.clone().add(add), fit.dzBody);
    }
    return fit;
  };
  let best = null;
  for (let k = 0; k * DEG <= CLIP_TURN_TABLE + 1e-9; k++)
    for (const sg of k ? [1, -1] : [1]) {
      const fit = make(want + sg * k * DEG);
      const [d] = depth(fit);
      if (d <= -CLIP_CLEAR) return freed(thighsOut(fit));
      if (!best || d < best[0]) best = [d, fit.yaw];
    }
  // the body further out, off the face of the table the trunk is deepest by
  const outFrom = (yaw, zb) => {
    let off = V(0, 0, 0);
    for (let it = 0; it < 6; it++) {
      const [d, at] = depth(make(yaw, off, zb));
      if (d <= -CLIP_CLEAR) break;
      const qx = Math.abs(at.x) - TABLE.x,
        qy = Math.abs(at.y) - TABLE.y;
      off = off.add(qx > qy ? V(Math.sign(at.x) * (d + CLIP_CLEAR), 0, 0) : V(0, Math.sign(at.y) * (d + CLIP_CLEAR), 0));
    }
    return make(yaw, off, zb);
  };
  // how far the racket arm reaches at the contact (the wrist's target there from the shoulder)
  const reach = (fit) => clip.toShoulder.clone().applyQuaternion(fit.q).add(fit.off).add(V(0, 0, -fit.dzArm)).length();
  const fit = thighsOut(outFrom(best[1], dzBody));
  if (reach(fit) <= clip.armReach) return freed(fit);
  // further out than the hand reaches back: of the fits it does reach from (at any of the turns,
  // the body also as high as his, the arm alone taking a low contact), the least change from that
  let pick = null;
  for (const zb of dzBody < 0 ? [dzBody, 0] : [dzBody])
    for (let k = -CLIP_TURN_TABLE / DEG; k <= CLIP_TURN_TABLE / DEG + 1e-9; k++) {
      const f = outFrom(want + k * DEG, zb);
      const miss = Math.max(0, reach(f) - clip.armReach);
      const cost = f.off.length() + 0.3 * Math.abs(f.yaw - best[1]) + Math.abs(zb - dzBody);
      if (!pick || miss < pick[0] - 1e-9 || (miss <= pick[0] + 1e-9 && cost < pick[1])) pick = [miss, cost, f];
    }
  return freed(thighsOut(pick[2]));
}

/** The serves of a replay the clip plays, tossed as it tosses: on the server's palm, then up and
 *  down to where the simulation meets the ball, in place of the simulation's short straight toss
 *  (the simulation decides only where and when it is met). Changes the replay in place. */
export function adaptServes(replay, rig) {
  const clip = rig.clip;
  if (!clip) return replay;
  for (const p of replay.points) {
    const s = p.strokes.find((x) => x.n === 1);
    if (!s || s.tech !== clip.tech || !s.at || s.outcome === "no_shot" || Math.abs(s.t) > 1e-6 || p.clipServe) continue;
    const far = s.by === 1;
    const sx = (far ? -1 : 1) * (replay.players[s.by].left ? -1 : 1),
      sy = far ? -1 : 1;
    const own = (a) => V(sx * a[0], sy * a[1], a[2]);
    const fit = clipFit(clip, own(s.at), s.out ? own(s.out) : null);
    const flat = p.ball;
    let j = 0;
    while (j + 3 < flat.length && flat[j] < -1e-9) j += 4;
    const t0 = Math.min(flat[0], p.start);
    const head = [];
    const r4 = (x) => Math.round(x * 1e4) / 1e4;
    for (let k = 0; ; k++) {
      const t = r4(t0 + 0.01 * k);
      if (t > -1e-9) break;
      const b = clip.ballAt(fit, t);
      head.push(t, r4(sx * b.x), r4(sy * b.y), r4(b.z));
    }
    p.ball = head.concat(flat.slice(j));
    p.toss = clip.tRelease;
    p.lift = clip.t0 - 0.5 * LEAD;
    p.clipServe = true;
  }
  return replay;
}

/** The fingers of a hand (and its metacarpals) as the bases give them (Blender's pose basis;
 *  none: straight). */
function handFingers(pose, side, bases) {
  const rig = pose.rig;
  const put = (n) => {
    if (!rig.R.has(n)) return;
    const R = rig.R.get(n);
    pose.set(n, mul(pose.D.get(rig.P.get(n)), R, bases.get(n) ?? new Quaternion(), inv(R)));
  };
  for (let m = 1; m <= 4; m++) put(`metacarpal${m}.${side}`);
  for (let f = 1; f <= 5; f++) for (let j = 1; j <= 3; j++) put(`finger${f}-${j}.${side}`);
}

/** The rig as the clip has it at serve time t, moved by fit: the free hand as much higher as
 *  fit.liftL has it, the racket hand as liftR does (per frame of the clip; none: as the clip
 *  has it), the eyes on `look` (none: as the head looks). With the racket in the hand
 *  (pose.racket: its turn and place in the wrist's frame, pose.racketM the same as a matrix). */
export function posedClip(rig, clip, fit, t, liftR = null, look = null) {
  const s = clip.sample(t);
  const pose = new Pose(rig);
  const Dt = fit.rot(s.Dt);
  solveTrunk(pose, fit.point(s.pel), fit.rot(s.Dp), Dt, fit.rot(s.Dh));
  if (look) aimEyes(pose, look);
  girdle(pose, "R", Dt, s.gir[2], s.gir[3]);
  girdle(pose, "L", Dt, s.gir[0], s.gir[1]);
  solveArm(pose, "R", fit.wrist(s.arms.R.W, t).add(V(0, 0, ServeFit.at(liftR, s.x))), fit.rot(s.arms.R.D), fit.dir(s.arms.R.pole));
  solveArm(pose, "L", fit.point(s.arms.L.W).add(V(0, 0, ServeFit.at(fit.liftL, s.x))), fit.rot(s.arms.L.D), fit.dir(s.arms.L.pole));
  handFingers(pose, "L", s.fingers);
  handFingers(pose, "R", s.fingers);
  for (const side of ["L", "R"]) {
    const f = s.feet[side];
    solveLeg(pose, side, fit.point(f.b, false), fit.heading(f.h), f.lift, fit.dir(f.pole));
  }
  pose.racket = s.racket;
  pose.racketM = new Matrix4().compose(s.racket[1], s.racket[0], V(1, 1, 1));
  pose.x = s.x;
  return pose;
}

/** The clip's own poses (unmoved) at its checked frames against Blender's, as the largest turn of
 *  any bone (deg) and move of the root (m): the solvers here pose the rig as anim.py does. */
export function checkClip(rig) {
  const clip = rig.clip;
  const fit = new ServeFit(clip.contact, clip.contact, 0, 0, 0);
  let turn = 0,
    move = 0,
    worst = null;
  for (const [k, c] of Object.entries(clip.check)) {
    const pose = posedClip(rig, clip, fit, clip.frameTime(Number(k)));
    for (const [n, a] of Object.entries(c.D)) {
      if (n.startsWith("eye") || !pose.D.has(n)) continue;
      const d = 2 * Math.acos(clamp(Math.abs(pose.D.get(n).dot(new Quaternion(a[1], a[2], a[3], a[0]))), 0, 1)) / DEG;
      if (d > turn) [turn, worst] = [d, `${n} at frame ${k}`];
    }
    move = Math.max(move, pose.head("root").distanceTo(vec(c.root)));
  }
  return { turn, move, worst };
}

// ----------------------------------------------------------------------------- one player
/** One player's body through a point: plan() once, then poseAt(t). */
export class Body {
  constructor(rig, i, info, point, ball, tLast) {
    this.rig = rig;
    this.i = i;
    this.name = info.name;
    this.left = !!info.left;
    this.far = i === 1;
    this.sx = (this.far ? -1 : 1) * (this.left ? -1 : 1);
    this.sy = this.far ? -1 : 1;
    this.ball = ball;
    this.start = point.start;
    this.end = point.end;
    this.toss = point.toss ?? null;
    // when the server's hand began to lift the ball off its palm (older replays: just before the toss)
    this.lift = point.lift ?? (this.toss != null ? this.toss - 0.09 : null);
    this.tLast = tLast;
    const flat = point.bodies[i];
    this.hxy = [];
    for (let k = 0; k + 1 < flat.length; k += 2) this.hxy.push(new Vector2(this.sx * flat[k], this.sy * flat[k + 1]));
    if (this.hxy.length < 2) this.hxy = [new Vector2(-0.3, -2.3), new Vector2(-0.3, -2.3)];
    // (the simulation's body is a point: the hips go no nearer the table than a body can)
    this.hxy = this.hxy.map((p) => hipsInTable(p)[1]);
    this.hstep = point.body_step;
    this.C = new Chan();
    this.zfix = null;
    this.server = false;
    this.strokes = this.readStrokes(point);
    // when the opponent meets the ball: the split steps are timed to it
    this.opp = point.strokes.filter((s) => s.by !== i && s.at != null).map((s) => s.t);
    // a serve the clip plays (its toss the clip's, adaptServes): the clip to just after the contact,
    // handing over to the planned motion then, which has the body from CLIP_LAST after it (or a
    // little before the opponent's return), its feet the clip's at the contact until they move
    this.clip = null;
    const s0 = this.strokes[0];
    if (rig.clip && point.clipServe && s0?.serve && !s0.miss && s0.T.tech === rig.clip.tech) {
      const back = Math.min(...this.opp.filter((to) => to > 0.05), Infinity);
      const tB = clamp(back - CLIP_BEFORE_BACK, 0.2, Math.min(CLIP_LAST, rig.clip.tEnd));
      s0.tf = tB;
      this.clip = { clip: rig.clip, fit: clipFit(rig.clip, s0.P, s0.out), st: s0, tA: Math.max(0.03, tB - HANDOVER), tB, lift: null };
    }
  }

  /** The hall's frame from the player's own: a mirror for a left-hander, half a turn for the far end. */
  get anchor() {
    return new Matrix4().makeScale(this.sx, this.sy, 1);
  }
  own(v) {
    return Array.isArray(v) ? V(this.sx * v[0], this.sy * v[1], v[2]) : V(this.sx * v.x, this.sy * v.y, v.z);
  }
  hips(t) {
    const x = (t - this.start) / this.hstep;
    const i = clamp(Math.floor(x), 0, this.hxy.length - 2);
    return this.hxy[i].clone().lerp(this.hxy[i + 1], clamp(x - i, 0, 1));
  }
  ballOwn(t) {
    return this.own(this.ball.at(t));
  }

  readStrokes(point) {
    const out = [];
    let prevT = -1e9;
    for (const s of point.strokes) {
      if (s.by !== this.i || s.outcome === "no_shot") continue;
      const high = s.at != null && s.n !== 1 && s.wing === "fh" && OVERHEAD.has(s.kind) && s.at[2] > OVER_Z;
      let T = KIND[high ? "over.fh" : `${s.kind}.${s.wing}`],
        R = REF[s.wing];
      // a serve as it is served: the pendulum, the tomahawk... (older replays: by its side)
      if (s.n === 1) ({ T, R } = serveSpec(s.tech ?? (s.wing === "bh" ? "backhand" : "pendulum")));
      const st = { t: s.t, kind: s.kind, wing: s.wing, n: s.n, T, R, top: s.top, serve: s.n === 1, miss: null, out: null };
      if (s.at != null) {
        st.P = this.own(s.at);
        st.out = s.out ? this.own(s.out) : null;
      } else {
        // a stroke that never met the ball: swung at it (whiff) or reached for it (missed)
        if (s.t <= prevT + 0.2) continue;
        const P = this.ballOwn(s.t);
        const h = this.hips(s.t);
        if (Math.hypot(P.x - h.x, P.y - h.y) > 1.6) continue;
        st.P = s.outcome === "whiff" ? P.clone().sub(V(0, 0, 0.07)) : P;
        st.miss = s.outcome;
      }
      let faceEl = T.face,
        az = st.out ? Math.atan2(st.out.x, st.out.y) / DEG : 0.0;
      if (st.serve) {
        this.server = true;
        // open, more so under a backspin serve; turned as the technique brushes the ball
        faceEl = (s.top < 0 ? 55.0 : 30.0) * T.faceTilt;
        az += T.faceAz;
      }
      st.face = dirAE(az, faceEl);
      st.tb = s.t - T.fwd;
      st.tc = s.t;
      st.tf = s.t + T.fol;
      // a serve's racket leaves the ball's side as the free hand begins to lift it
      st.b0 = st.serve && this.lift != null ? this.lift + 0.04 : s.t - Math.max(s.prep, T.fwd + 0.15);
      st.ampB = T.db.length() / vec(st.R.db).length();
      st.ampF = T.df.length() / vec(st.R.df).length();
      st.stance = strokeStance(st);
      out.push(st);
      prevT = s.t;
    }
    return out;
  }

  // -- trunk: where the hips go and how the trunk turns and leans to bring the shoulder to the
  //    place the stroke wants it, with the contact at the stroke's usual spot from the shoulder
  place(st, com = null, feet = null) {
    const { T, P, tc } = st;
    const sole = feet ? hull2(solePts(feet.L.p, feet.L.h, 0).concat(solePts(feet.R.p, feet.R.h, 0))) : null;
    const H = this.hips(tc);
    const sideC = st.R.side[1];
    const gr = [st.R.gr[1][0], st.R.gr[1][1] + (REACHING[st.kind] ?? 0)];
    const zHi = 0.08; // (no higher: the legs could not reach the floor)
    const reach = Math.min(0.62, T.c.length()) - 0.02;
    const shoulder = (X) => {
      const [dx, dy, dz, dyaw, dlean, dside] = X;
      const yaw = T.yaw + dyaw;
      const Dtho = bodyRot(yaw, T.lean + dlean, sideC + dside);
      const Dpel = bodyRot(READY.pel_yaw + 0.55 * (yaw - READY.tho_yaw), pelLean(T.lean + dlean), 0.4 * (sideC + dside));
      const pose = new Pose(this.rig);
      const pel = V(H.x + dx, H.y + dy, PELVIS_Z + this.rig.sole + dz);
      solveTrunk(pose, pel, Dpel, Dtho, Dtho);
      girdle(pose, "R", Dtho, gr[0], gr[1]);
      girdle(pose, "L", Dtho, 0, 0);
      const hj = {};
      const m = shiftOf(pose, pel, Dtho, hj).multiplyScalar(1 / K_PEL).add(new Vector2(pel.x, pel.y));
      // (no higher than the legs reach the feet from: the hips come down for them, Body.fixHips)
      const low = lowFor(pel, hj, feetFor(m));
      if (pel.z > low) {
        const d = V(0, 0, low - pel.z);
        for (const [n, h] of pose.H) pose.H.set(n, h.clone().add(d));
        pel.z = low;
      }
      return [pose.head("upperarm01.R"), bodyRot(yaw, 0, 0), pose.head("upperarm01.L"), m, pose, pel, hj];
    };
    // the feet the stroke is played on: those given; once the feet are planned, where they are
    // then; else its stance's around the centre of mass
    const planted = !feet && this.fgrid ? { L: this.footAt("L", tc), R: this.footAt("R", tc) } : null;
    const feetFor = (m) =>
      feet ?? (planted ? { L: { p: planted.L[0], h: planted.L[1] }, R: { p: planted.R[0], h: planted.R[1] } } : stanceFeet(m, st.stance[0], st.stance[1]));
    const top = 0.975 * this.rig.legL;
    const lowFor = (pel, hj, F) => {
      let z = Infinity;
      for (const s of ["L", "R"]) {
        const f = F[s];
        const A = this.rig.ankleOff[s].clone().applyQuaternion(qAxis(AZ, -(f.h - this.rig.heading[s]) * DEG));
        const hor = Math.hypot(pel.x + hj[s].x - f.p.x - A.x, pel.y + hj[s].y - f.p.y - A.y);
        z = Math.min(z, this.rig.sole + A.z + Math.sqrt(Math.max(0.04, top * top - hor * hor)) - hj[s].z);
      }
      return z;
    };
    // the trunk and the thighs clear of the table (the thighs as the legs go to those feet)
    const bodyIn = (pose, pel, hj, m) => {
      const F = feetFor(m);
      return Math.max(0, trunkIn(pose), this.thighIn("L", pel.clone().add(hj.L), F.L), this.thighIn("R", pel.clone().add(hj.R), F.R));
    };
    const cost = (X) => {
      const [S, Dyaw, SL, m, pose, pel, hj] = shoulder(X);
      let c = (T.c.clone().applyQuaternion(Dyaw).add(S).distanceTo(P) / 0.05) ** 2;
      // (before all else: a ball further than the body can lean is reached with the arm stretched)
      c += (bodyIn(pose, pel, hj, m) / 0.0003) ** 2;
      // over the table the shoulders stay high enough for the arms to swing over it: a ball low over
      // the table is reached with the arm, not by lying on the table
      for (const q of [S, SL])
        if (Math.abs(q.x) < TABLE.x + 0.1 && Math.abs(q.y) < TABLE.y + 0.1) c += (Math.max(0, SHOULDER_OVER - q.z) / 0.003) ** 2;
      c += (Math.max(0, P.distanceTo(S) - reach) / (com ? 0.002 : 0.004)) ** 2; // within the arm's easy reach
      // lower hips cost more than a deeper lean: a low ball is met bent over, not kneeling
      // near the hips' place in the simulation; or, played from where the feet carry the body, its
      // centre of mass where the balance has it
      if (com) c += m.distanceToSquared(com) / 0.015 ** 2 + (X[0] ** 2 + X[1] ** 2) / 0.5 ** 2;
      else if (feet) c += (Math.max(0, intoPoly(sole, [m.x, m.y], STROKE_IN)[1]) / 0.005) ** 2 + (X[0] ** 2 + X[1] ** 2) / 0.4 ** 2;
      else c += (X[0] ** 2 + X[1] ** 2) / 0.15 ** 2;
      c += (X[2] / 0.11) ** 2 + (X[3] / 25) ** 2 + (X[4] / 16) ** 2 + (X[5] / 10) ** 2;
      c += (Math.max(0, Math.abs(sideC + X[5]) - 25) / 2) ** 2;
      c += (50 * (Math.max(0, -0.32 - X[2]) ** 2 + Math.max(0, X[2] - zHi) ** 2)) / 0.01;
      const lean = T.lean + X[4];
      c += (Math.max(0, 2 - lean) ** 2 + Math.max(0, lean - 75) ** 2) / 4;
      if (com) c += Math.max(0, lean - 60) ** 2;
      c += (Math.max(0, hipsInTable(new Vector2(H.x + X[0], H.y + X[1]))[0]) / 0.03) ** 2; // the hips back from the table
      return c;
    };
    const steps = [0.08, 0.08, 0.08, 8, 8, 8];
    let best = null;
    const starts = [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 15, 0],
      [0, 0, 0, 0, 30, 0],
      [0, 0, 0, 20, 0, 0],
      [0, 0, 0, -20, 0, 0],
      [0, 0, -0.1, 0, 15, 0],
      [0, 0, -0.1, 0, 0, 12],
    ];
    for (let X of starts) {
      let c0 = cost(X);
      for (let k = 0; k < 6; k++) {
        let imp = true;
        while (imp) {
          imp = false;
          for (let i = 0; i < 6; i++)
            for (const sg of [1, -1]) {
              const Y = X.slice();
              Y[i] += (sg * steps[i]) / 2 ** k;
              const cy = cost(Y);
              if (cy < c0 - 1e-9) {
                X = Y;
                c0 = cy;
                imp = true;
              }
            }
        }
      }
      if (!best || c0 < best[1]) best = [X, c0];
    }
    const X = best[0];
    // the cost as placed without a stance to keep to, which a stroke placed over one is held to
    if (feet) {
      const [, , , m, , pel, hj] = shoulder(X);
      const out = intoPoly(sole, [m.x, m.y], STROKE_IN)[1];
      if (out > 0.005 || best[1] > st.cost + REACH_OVER) return false;
      // each leg reaches its foot (the hips coming down a little for it, if they must)
      for (const s of ["L", "R"]) if (!this.legReaches(s, feet[s], { pel, hj }, CONTACT_DIP)) return false;
    } else if (!com) st.cost = best[1];
    // (the hips as high as the legs reach the feet from)
    st.off = V(X[0], X[1], Math.min(X[2], shoulder(X)[5].z - PELVIS_Z - this.rig.sole));
    st.yaw = T.yaw + X[3];
    st.lean = T.lean + X[4];
    st.side = sideC + X[5];
    const [S] = shoulder(X);
    st.reachMiss = Math.max(0, P.distanceTo(S) - reach);
    return true;
  }

  // -- the keys of the trunk, the free arm, the feet's stance
  readyKeys(t, kind = "ready") {
    const C = this.C;
    let vals, arm, off;
    if (kind === "serve") {
      const T = this.strokes[0].T;
      vals = {
        pel_yaw: READY.pel_yaw + 0.55 * (T.yaw - READY.tho_yaw),
        pel_lean: 24.0,
        pel_side: 0.0,
        tho_yaw: T.yaw,
        tho_lean: 30.0,
        tho_side: 0.0,
        stance: T.stance,
      };
      arm = SERVE_HOLD_ARM;
      off = V(0, 0, -0.03);
    } else if (kind === "relax") {
      vals = { pel_yaw: 6.0, pel_lean: 12.0, pel_side: 0.0, tho_yaw: 6.0, tho_lean: 16.0, tho_side: 0.0, stance: 6.0 };
      arm = RELAX_ARM;
      off = V(0, 0, 0.05);
    } else {
      vals = READY;
      arm = READY_ARM;
      off = V(0, 0, 0);
    }
    for (const [n, v] of Object.entries(vals)) C.key(n, t, v);
    ARM7.forEach((n, j) => C.key(n, t, arm[j]));
    C.key("off", t, off);
    C.key("wt", t, V(0, 0, 0));
    C.key("gr", t, V(0, 0, 0));
    C.key("gl", t, V(0, 0, 0));
    C.key("lh", t, kind !== "relax" ? V(0.06, 0.27, -0.22) : V(0.02, 0.1, -0.42));
    C.key("lpole", t, V(-0.45, -0.25, -0.85));
    C.key("lpron", t, 55.0);
  }

  strokeKeys(st) {
    const { C } = this;
    const { T, R, tb, tc, tf, ampB: ab, ampF: af } = st;
    const yc = st.yaw,
      lc = st.lean;
    const yb = yc + T.tb,
      yf = yc + T.tf;
    const pel = (y) => READY.pel_yaw + 0.55 * (y - READY.tho_yaw);
    const ds = st.side - R.side[1];
    const [sb, sc, sf] = [R.side[0] * ab + ds, st.side, R.side[2] * af + 0.5 * ds];
    C.key("tho_yaw", tb, yb);
    C.key("tho_yaw", tc, yc, 1.3);
    C.key("tho_yaw", tf, yf);
    C.key("tho_lean", tb, lc + 5.0 * ab);
    C.key("tho_lean", tc, lc, 1.0);
    C.key("tho_lean", tf, lc - 6.0 * af);
    C.key("tho_side", tb, sb);
    C.key("tho_side", tc, sc, 1.0);
    C.key("tho_side", tf, sf);
    C.key("pel_yaw", tb - 0.03, pel(yb));
    C.key("pel_yaw", tc - 0.015, pel(yc), 1.3);
    C.key("pel_yaw", tf, pel(yf));
    C.key("pel_lean", tb - 0.03, pelLean(lc + 5.0 * ab) + 3.0);
    C.key("pel_lean", tc - 0.015, pelLean(lc), 1.0);
    C.key("pel_lean", tf, pelLean(lc - 6.0 * af) - 3.0);
    C.key("pel_side", tb - 0.03, 0.4 * sb);
    C.key("pel_side", tc - 0.015, 0.4 * sc, 1.0);
    C.key("pel_side", tf, 0.4 * sf);
    // the hips sink as the backswing loads the legs, deeper in a drive, and rise as they push
    // through it
    const d = st.off;
    const [sink, rise] = DRIVES.has(st.kind) && !st.serve ? [0.065, 0.03] : [0.03, 0.015];
    C.key("off", tb - 0.03, V(0.6 * d.x, 0.6 * d.y, d.z - sink * ab));
    C.key("off", tc, d, 1.0);
    C.key("off", tf, V(d.x, d.y, d.z + rise));
    // the weight: from the back foot to the front one through a forehand swing (the hips pass
    // the middle at contact, where the stroke was placed)
    const shift = st.wing === "fh" && !st.serve ? (DRIVES.has(st.kind) ? 0.06 : st.kind === "chop" || st.kind === "lob" ? 0.04 : 0) : 0;
    if (shift) {
      const r = st.stance[0] * DEG;
      const toFront = V(-Math.cos(r), Math.sin(r), 0); // from the right foot to the left
      C.key("wt", tb - 0.03, toFront.clone().multiplyScalar(-shift));
      C.key("wt", tc, V(0, 0, 0), 1.0);
      C.key("wt", tf, toFront.clone().multiplyScalar(shift));
    }
    for (const name of ["gr", "gl"]) {
      const g = R[name];
      const push = name === "gr" ? REACHING[st.kind] ?? 0 : 0;
      C.key(name, tb, V(g[0][0] * ab, g[0][1] * ab, 0));
      C.key(name, tc, V(g[1][0], g[1][1] + push, 0), 1.0);
      C.key(name, tf, V(g[2][0] * af, g[2][1] * af, 0));
    }
    C.key("stance", Math.max(st.b0 + 0.12, tb - 0.1), T.stance);
    C.key("stance", tf, T.stance);
    [tb, tc, tf].forEach((tt, k) => {
      const mode = k !== 1 ? "flat" : 1.0;
      C.key("lh", tt, vec(R.lh[k]), mode);
      C.key("lpole", tt, vec(R.lpole[k]), mode);
      C.key("lpron", tt, R.lpron[k], mode);
    });
  }

  planTrunk() {
    for (const st of this.strokes) this.place(st);
    this.trunkKeys();
  }

  /** The trunk's (and the free arm's, the feet's stance's) keys, from the strokes as placed. */
  trunkKeys() {
    const S = this.strokes;
    this.C = new Chan();
    this.readyKeys(this.start - 0.4, S.length && S[0].serve ? "serve" : "ready");
    S.forEach((st, k) => {
      const prevF = k ? S[k - 1].tf : -1e9;
      if (st.b0 - prevF > 0.25) this.readyKeys(st.b0, st.serve ? "serve" : "ready");
      if (st === this.clip?.st) this.readyKeys(st.tf);
      else this.strokeKeys(st);
      const nxt = k + 1 < S.length ? S[k + 1].b0 : 1e9;
      const tr = st.tf + 0.3;
      if (nxt - tr > 0.1) this.readyKeys(tr);
    });
    const tRelax = (this.tRelax = Math.max(S.length ? S[S.length - 1].tf + 0.75 : this.start, this.tLast + 1.0));
    if (tRelax < this.end + 0.3) {
      this.readyKeys(tRelax, "relax");
      this.readyKeys(Math.max(this.end, tRelax) + 0.5, "relax");
    } else this.readyKeys(this.end + 0.5);
    this.C.build();
  }

  trunk(t) {
    const C = this.C;
    const off = C.at("off", t).add(C.at("wt", t));
    // over the floor where the feet carry the hips, once that is planned; before, where the
    // simulation had them and each stroke wants them
    let h = this.hips(t);
    if (this.px) h = new Vector2(smoothAt(this.bgrid, this.px, t) - off.x, smoothAt(this.bgrid, this.py, t) - off.y);
    const z = PELVIS_Z + this.rig.sole + off.z + this.bounce(t) + (this.zfix ? this.zgrid.at(this.zfix, t) : 0);
    const cy = this.crossYaw(t);
    const ty = C.at("tho_yaw", t) + 0.3 * cy;
    const ang = { py: C.at("pel_yaw", t) + cy, pl: C.at("pel_lean", t), ps: C.at("pel_side", t), ty, tl: C.at("tho_lean", t), ts: C.at("tho_side", t) };
    const Dpel = bodyRot(ang.py, ang.pl, ang.ps);
    const Dtho = bodyRot(ty, ang.tl, ang.ts);
    return [V(h.x + off.x, h.y + off.y, z), Dpel, Dtho, bodyRot(ty, 0, 0), ang];
  }

  /** How far the hips turn into a crossover at t (deg, + right): open from just before the foot
   *  leaves until after it lands. */
  crossYaw(t) {
    let y = 0;
    for (const c of this.crosses ?? []) {
      const u = (t - (c.t0 - 0.1)) / (c.dur + 0.3);
      if (u > 0 && u < 1) y += c.dir * CROSS_YAW * Math.sin(Math.PI * u);
    }
    return y;
  }

  upper(t, head = true) {
    let [pelPos, Dpel, Dtho, Dyaw, ang] = this.trunk(t);
    const build = () => {
      const pose = new Pose(this.rig);
      let Dhead = Dtho;
      if (head) {
        // the head turns and nods to the ball, its eyes level however steeply it looks (a frame
        // turned from forward to the ball about the vertical tilted the head sideways under the toss)
        const fwd = this.hgrid.atV(this.hdir, t).normalize();
        const yawH = Math.atan2(fwd.x, fwd.y) / DEG,
          pitchH = clamp(Math.asin(clamp(fwd.z, -1, 1)) / DEG, -65, 45);
        Dhead = Dtho.clone().slerp(bodyRot(yawH, -pitchH, 0), 0.85);
        const lim = 72 * DEG;
        const rel = inv(Dtho).multiply(Dhead);
        const a = 2 * Math.acos(clamp(Math.abs(rel.w), 0, 1));
        if (a > lim) Dhead = Dtho.clone().slerp(Dhead, lim / a);
      }
      solveTrunk(pose, pelPos, Dpel, Dtho, Dhead);
      return pose;
    };
    let pose = build();
    // the trunk out of the table (the hips come down for the legs after the strokes are placed, and
    // the arm is planned from this): leaning less, the chest and the belly over it; the hips
    // further back, the belly's lowest part and the thighs of the legs on the floor
    const w = 1;
    const thighs = () => {
      let d = -1;
      if (this.steps)
        for (const s of ["L", "R"]) {
          const [p, h] = this.footAt(s, t);
          if (p.z < 0.005) d = Math.max(d, this.thighIn(s, pose.head(`upperleg01.${s}`), { p, h }));
        }
      return d;
    };
    for (let it = 0; it < 5; it++) {
      const [hi, lo] = trunkInParts(pose);
      lo.d = Math.max(lo.d, thighs());
      if (Math.max(hi.d, lo.d) <= 0.002) break;
      if (hi.d > 0.002) {
        const da = (w * (hi.d + 0.004)) / Math.max(0.15, hi.p.distanceTo(pelPos)) / DEG;
        ang.tl -= da;
        ang.pl -= 0.5 * da;
        Dtho = bodyRot(ang.ty, ang.tl, ang.ts);
        Dpel = bodyRot(ang.py, ang.pl, ang.ps);
      }
      if (lo.d > 0.002) {
        const q = new Vector2(pelPos.x, pelPos.y);
        const out = hipsInTable(q, 3)[1].sub(q).normalize();
        pelPos = pelPos.clone().add(V(out.x, out.y, 0).multiplyScalar(w * (lo.d + 0.004)));
      }
      pose = build();
    }
    if (head) aimEyes(pose, this.ballOwn(t));
    let g = this.C.at("gr", t);
    girdle(pose, "R", Dtho, g.x, g.y);
    g = this.C.at("gl", t);
    girdle(pose, "L", Dtho, g.x, g.y);
    return [pose, Dtho, Dyaw];
  }

  // -- feet. A stance for the feet at each moment they have to be in one: at the start (the
  //    serve's, or the ready stance), each stroke's from before its backswing (a short ball's lunge:
  //    just before contact) through its follow-through, the ready stance as the opponent meets each
  //    ball (both feet hop off the floor a little and land then: the split step), and the relaxed one
  //    after the point. Between two, the pattern of steps from one to the other.
  footKeys() {
    const S = this.strokes;
    const t0 = this.start - 0.4;
    const serve = S.length && S[0].serve ? S[0] : null;
    const ready = (t, yaw, half) => {
      const B = stanceFeet(this.comAt(t), yaw, half);
      return Object.assign(B, { yaw, half });
    };
    const free = serve === this.clip?.st ? this.clip.tA + 0.02 : serve ? serve.tf - 0.05 : t0;
    const keys = [{ by: t0, late: t0, free, B: serve ? serve.feet : ready(t0, READY.stance, 0.33) }];
    const evs = [];
    for (const to of this.opp)
      if (to >= this.start && to <= this.end && !S.some((st) => Math.abs(st.tc - to) < 0.3)) evs.push({ t: to, st: null });
    for (const st of S) if (!st.serve) evs.push({ t: st.tc, st });
    evs.sort((a, b) => a.t - b.t);
    for (const { t, st } of evs) {
      if (st) {
        // where the centre of mass is as the backswing ends, at contact and at the follow-through's end
        const need = [
          [this.comAt(st.tc), STROKE_IN],
          [this.comAt(st.tb - 0.03), -0.08],
          [this.comAt(st.tf), -0.08],
        ].map(([q, m]) => [[q.x, q.y], m]);
        // and where the hips are at contact, which the legs have to reach
        const [pel, Dpel, Dtho] = this.trunk(st.tc);
        const hj = {};
        this.upperShift(pel, Dpel, Dtho, hj);
        // (the feet down in time for the weight to come onto them before contact: short strokes
        // 0.3 s before it, the others 0.1 s before the backswing ends)
        keys.push({ by: SHORT.has(st.kind) ? st.tc - 0.3 : st.tb - 0.1, late: st.tc - 0.03, free: st.tf - 0.05, B: st.feet, need, legs: { pel, hj }, twist: TWIST, st });
      } else {
        const by = t - HOP_BEFORE;
        // where the simulation has the body as the opponent meets the ball, some way toward where
        // it plays that ball (players read the stroke as it comes)
        const next = evs.find((e) => e.st && e.t > t);
        let c = this.comAt(t);
        if (next) c = c.lerp(this.comAt(next.st.tc), LEAN_NEXT);
        // (and the point the body is moving to come to rest over, its capture point: the centre of
        // mass and its speed over the pendulum's ω)
        const v = this.comAt(t + 0.05).sub(this.comAt(t - 0.05)).multiplyScalar(10);
        c.addScaledVector(v, 1 / Math.sqrt(G / 0.9));
        const B = Object.assign(stanceFeet(c, READY.stance, 0.33), { yaw: READY.stance, half: 0.33 });
        // (and the hips then, which the legs have to reach from the ready stance)
        const [pel, Dpel, Dtho] = this.trunk(t);
        const hj = {};
        this.upperShift(pel, Dpel, Dtho, hj);
        keys.push({ by, late: by + 0.06, free: t + 0.03, B, need: [[[c.x, c.y], -READY_OUT]], legs: { pel, hj }, twist: READY_TWIST, hop: t });
      }
    }
    const tr = this.tRelax + 0.45;
    if (tr < this.end + 0.3) {
      const B = ready(tr, 6.0, 0.27);
      keys.push({ by: tr + 0.3, late: tr + 0.6, free: Infinity, B, need: [[[B.c.x, B.c.y], -0.03]], twist: READY_TWIST });
    }
    return keys;
  }

  /** Whether the leg on side s reaches the foot f ({p, h}) from the hips legs ({pel, hj}: the
   *  pelvis and the hip joints from it), the hips coming down by up to dip for it. */
  legReaches(s, f, legs, dip) {
    const top = 0.98 * this.rig.legL;
    const ank = this.rig.ankleOff[s].clone().applyQuaternion(qAxis(AZ, -(f.h - this.rig.heading[s]) * DEG));
    const h = Math.max(0, legs.pel.z + legs.hj[s].z - (this.rig.sole + ank.z) - dip);
    return Math.hypot(legs.pel.x + legs.hj[s].x - f.p.x - ank.x, legs.pel.y + legs.hj[s].y - f.p.y - ank.y) <= Math.sqrt(Math.max(0.04, top * top - h * h));
  }

  /** How deep the thigh on side s is in the table (m; 0 or less: clear), its leg from the hip joint
   *  hip to the foot f ({p, h}, on the floor), the knee where the leg's solver puts it, the thigh as
   *  round as the drawn body (in under the table it is free). The hips come down for a leg that
   *  would not reach its foot from there (Body.fixHips), and the thigh with them. */
  thighIn(s, hip, f) {
    const r = this.rig;
    const A = r.ankleOff[s].clone().applyQuaternion(qAxis(AZ, -(f.h - r.heading[s]) * DEG)).add(V(f.p.x, f.p.y, r.sole));
    const top = 0.975 * r.legL;
    const low = A.z + Math.sqrt(Math.max(0, top * top - (hip.x - A.x) ** 2 - (hip.y - A.y) ** 2));
    if (hip.z > low) hip = V(hip.x, hip.y, low);
    const pole = V(Math.sin((f.h - 11) * DEG), Math.cos((f.h - 11) * DEG), 0);
    const L1 = r.H.get(`lowerleg01.${s}`).distanceTo(r.H.get(`upperleg01.${s}`)),
      L2 = r.H.get(`foot.${s}`).distanceTo(r.H.get(`lowerleg01.${s}`));
    const [K] = twoBone(hip, A, L1, L2, pole);
    let d = -1;
    for (const u of [0.1, 0.3, 0.5, 0.7, 0.9]) d = Math.max(d, slabIn(hip.clone().lerp(K, u), THIGH_R[0] + (THIGH_R[1] - THIGH_R[0]) * u));
    return d;
  }

  /** Where the feet go next from where they are (A), for a stance like B (a stroke's, or the ready
   *  stance): nowhere while they hold the body there already (each point of need, [[x, y],
   *  margin], inside them by its margin, the stance as wide as one and turned less than twist from
   *  B's); else one foot, to the nearest place where they do; else both, to B. */
  stanceFor(A, B, need, twist, legs = null) {
    // each leg reaches its foot from the hips at contact (coming down a little for it, if it must)
    const reaches = (s, f) => !legs || (this.legReaches(s, f, legs, CONTACT_DIP) && this.thighIn(s, legs.pel.clone().add(legs.hj[s]), f) <= 0.004);
    const holds = (L, R) => {
      if (!reaches("L", L) || !reaches("R", R)) return false;
      const P = hull2(solePts(L.p, L.h, 0).concat(solePts(R.p, R.h, 0)));
      return need.every(([q, m]) => intoPoly(P, q, m)[1] <= 0);
    };
    const head = (s, y) => y + (s === "L" ? -12.0 : 18.0);
    const off = (y) => Math.abs(wrapPi((y - B.yaw) * DEG)) / DEG;
    // staying (the feet turning on their balls with the stance)
    const w0 = A.L.p.distanceTo(A.R.p),
      y0 = Math.atan2(-(A.R.p.y - A.L.p.y), A.R.p.x - A.L.p.x) / DEG;
    if (w0 >= WIDE[0] && w0 <= WIDE[1] && off(y0) <= twist) {
      const F = { L: { p: A.L.p.clone(), h: head("L", y0) }, R: { p: A.R.p.clone(), h: head("R", y0) } };
      if (holds(F.L, F.R)) return F;
    }
    // one foot: the stance's turn and width around the other, the nearest place that holds
    let best = null;
    for (const s of ["L", "R"]) {
      const o = s === "L" ? "R" : "L",
        po = A[o].p;
      for (let dy = -twist; dy <= twist + 1e-9; dy += 5) {
        const y = B.yaw + dy,
          r = y * DEG;
        const lat = new Vector2(Math.cos(r), -Math.sin(r));
        for (let w = 0.45; w <= 0.951; w += 0.05) {
          const ps = po.clone().addScaledVector(lat, s === "R" ? w : -w);
          const d = ps.distanceTo(A[s].p);
          if (d > MAX_STEP) continue;
          const cost = d + 0.4 * Math.abs(w - 2 * B.half) + 0.002 * Math.abs(dy);
          if (best && cost >= best.cost) continue;
          const F = { [s]: { p: ps, h: head(s, y) }, [o]: { p: po.clone(), h: head(o, y) } };
          if (holds(F.L, F.R)) best = { cost, F };
        }
      }
    }
    if (best) return best.F;
    return { L: { p: B.L.p.clone(), h: B.L.h }, R: { p: B.R.p.clone(), h: B.R.h } };
  }

  /** The steps from the stance the feet are in (A) to the next one (B), in order: which foot goes
   *  where, and how long after the step before it lands each leaves (gap; −: before). One foot
   *  that moves steps alone. Both, sideways: the near foot (on the side the move goes) and the far
   *  one after it, so soon in a chassé that both are off the floor a moment, or further the far one
   *  crossing in front of the near one first (the crossover); forwards, the foot that ends behind
   *  first and the one that ends in front last (into the ball); backwards, the front one first. A
   *  foot with further to go than a step takes more, the feet in turn. */
  pattern(A, B, c0 = null) {
    const go = (s, extra = {}) => ({ s, p1: B[s].p.clone(), h1: B[s].h, gap: 0.03, ...extra });
    const dL = A.L.p.distanceTo(B.L.p),
      dR = A.R.p.distanceTo(B.R.p);
    if (dL < 0.03 && dR < 0.03) return [];
    if (dL < 0.03) return [go("R", { gap: 0 })];
    if (dR < 0.03) return [go("L", { gap: 0 })];
    const mid = (F) => F.L.p.clone().add(F.R.p).multiplyScalar(0.5);
    const D = mid(B).sub(mid(A));
    // (the right foot is on the right of the left one, as the player faces the table: which side of
    // the other each is on)
    const lat = new Vector2(1, 0);
    const sideways = Math.abs(D.x) >= Math.abs(D.y);
    const dir = Math.sign(D.x) || 1;
    // the lead foot, the one nearer where the body goes (sideways: on that side; forwards: the
    // one in front, backwards the one behind), steps first: the other pushes the body off, and
    // the lead foot, landing, brakes it (as an inverted pendulum over each foot in turn)
    const ahead = (F) => (F.R.p.y > F.L.p.y ? "R" : "L");
    const lead = sideways ? (dir > 0 ? "R" : "L") : D.y > 0 ? ahead(A) : ahead(A) === "R" ? "L" : "R";
    const trail = lead === "R" ? "L" : "R";
    // but a foot with the weight on it cannot leave the floor at once: then the other goes first
    const u = c0 ? weightOn(A, c0) : 0.5;
    const loaded = (f) => (f === "R" ? u >= LOADED : u <= 1 - LOADED);
    const first = loaded(lead) ? trail : lead,
      other = first === "R" ? "L" : "R";
    const d = { L: dL, R: dR };
    const nf = Math.ceil(d[first] / MAX_STEP),
      no = Math.ceil(d[other] / MAX_STEP);
    if (nf === 1 && no === 1) {
      // the crossover: the far foot, its weight off, crosses in front of the near one, which goes
      // out behind it
      if (sideways && Math.abs(D.x) >= CROSSOVER && !loaded(trail)) {
        const over = A[lead].p.clone().add(new Vector2(dir * 0.14, 0.16)),
          h1 = A[trail].h + dir * CROSS_TURN;
        // (landing clear of it: further in front, if its heel would come down on the other's toes)
        for (let k = 0; k < 25 && feetGap({ p: over, h: h1 }, A[lead]) < PASS; k++) over.y += 0.01;
        const seq = [
          { s: trail, p1: over, h1, gap: 0, cross: true, bulge: CROSS_BULGE },
          go(lead, { gap: -0.02 }), // (round the one that crossed, as far as it takes)
        ];
        if (over.distanceTo(B[trail].p) > 0.15 || Math.abs(B[trail].h - A[trail].h) > SWIVEL) seq.push(go(trail));
        return seq;
      }
      // (unless the feet would be too far apart: then the other first, or more steps). The first
      // lands clear of the other, still down, on its own side of it: beside it, if its place in the
      // next stance is where the other is now or past it, and on to that once the other has gone
      const two = (f, o, gap) => {
        const p1 = besideOf(f, B[f], A[o], lat);
        const seq = [go(f, { gap: 0, p1 }), go(o, { gap })];
        if (p1.distanceTo(B[f].p) > 0.1) seq.push(go(f));
        return seq;
      };
      if (B[first].p.distanceTo(A[other].p) <= SPREAD) return two(first, other, sideways && Math.abs(D.x) >= CHASSE ? -0.04 : 0.03);
      if (!loaded(other) && B[other].p.distanceTo(A[first].p) <= SPREAD) return two(other, first, 0.03);
    }
    // a run: each foot's way in equal parts, the feet in turn from the first (which takes as many
    // as the other, or one more), as few steps as keep the feet no further apart than SPREAD; each
    // lands beside the other, on its own side, if its part of the way would take it onto the
    // other's place or past it (the feet go on side by side, a shuffle, not crossing at each step)
    const run = (f, nf) => {
      const o = f === "R" ? "L" : "R";
      const n = { [f]: Math.max(nf, Math.ceil(d[f] / RUN_STEP), Math.ceil(d[o] / RUN_STEP)) };
      n[o] = Math.max(Math.ceil(d[o] / RUN_STEP), n[f] - 1);
      const seq = [],
        k = { L: 0, R: 0 },
        at = { L: { p: A.L.p, h: A.L.h }, R: { p: A.R.p, h: A.R.h } };
      let spread = 0;
      for (let s = f; k.L < n.L || k.R < n.R; s = s === "R" ? "L" : "R") {
        if (k[s] >= n[s]) continue;
        k[s]++;
        const u = k[s] / n[s];
        const h = A[s].h + (B[s].h - A[s].h) * u;
        at[s] = { p: besideOf(s, { p: A[s].p.clone().lerp(B[s].p, u), h }, at[s === "R" ? "L" : "R"], lat), h };
        spread = Math.max(spread, at.L.p.distanceTo(at.R.p));
        seq.push({ s, p1: at[s].p, h1: h, gap: seq.length ? 0.01 : 0 });
      }
      // (and on to its place in the next stance, if it was left beside the other)
      for (const s of ["L", "R"]) if (at[s].p.distanceTo(B[s].p) > 0.03) seq.push({ s, p1: B[s].p.clone(), h1: B[s].h, gap: 0.01 });
      return { seq, spread };
    };
    const order = loaded(other) ? [first] : [first, other];
    for (let nf = 1; nf <= 4; nf++) {
      const fit = order.map((f) => run(f, nf)).filter((r) => r.spread <= SPREAD);
      if (fit.length) return fit.reduce((a, b) => (b.seq.length < a.seq.length ? b : a)).seq;
    }
    return run(first, 4).seq;
  }

  /** Puts a pattern's steps in time, from when the feet are free and the hips get going that way
   *  to when the next stance wants them set (quicker if that is too soon), and takes them. */
  timeSteps(seq, free, key, steps, cur, dry = false) {
    const from = [];
    const at = { L: { ...cur.L }, R: { ...cur.R } };
    for (const w of seq) {
      from.push(at[w.s]);
      at[w.s] = { p: w.p1, h: w.h1 };
    }
    const D = at.L.p.clone().add(at.R.p).sub(cur.L.p).sub(cur.R.p).multiplyScalar(0.5);
    const v = D.length() / Math.max(0.2, key.by - free);
    let d = seq.map((w, k) => stepDur(w.p1.distanceTo(from[k].p), Math.abs(w.h1 - from[k].h), v));
    const times = (s1) => {
      const ts = [];
      for (let k = 0; k < seq.length; k++) {
        let t = k ? ts[k - 1] + d[k - 1] + seq[k].gap : s1;
        for (let j = 0; j < k; j++) if (seq[j].s === seq[k].s) t = Math.max(t, ts[j] + d[j] + 0.02);
        ts.push(t);
      }
      return ts;
    };
    const span = () => {
      const ts = times(0);
      return Math.max(...ts.map((t, k) => t + d[k]));
    };
    // when the hips get going that way (the first foot leaves a little before; the weight has to
    // be off it first)
    // (a crossover starts with a push off the far foot, both still down)
    let go = free + (seq[0].cross ? 2.5 * PREP : PREP);
    // the weight moves off the first foot meanwhile, the sooner the less it had on it (the centre
    // of mass falling away from where the floor pushes it, as an inverted pendulum's)
    {
      const f = seq[0].s,
        o = f === "R" ? "L" : "R";
      const w = cur.L.p.distanceTo(cur.R.p);
      const u = weightOn(cur, this.comAt(free));
      const near = (f === "R" ? 1 - u : u) * w;
      go += clamp(Math.log(w / Math.max(0.05, near)) / Math.sqrt(G / 0.9) - 0.12, 0, SHIFT_MAX);
    }
    const earliest = go;
    let T = span();
    if (dry) return earliest + T; // when they would be done, at their own pace
    // as late as they can be, but each foot off before the hips are further than FOOT_LEFT from it
    // (a lunge's foot in under the table comes back as the body leaves it)
    let s1 = key.by - T;
    {
      const ts0 = times(0);
      for (const s of ["L", "R"]) {
        const k = seq.findIndex((w) => w.s === s);
        if (k < 0) continue;
        for (let t = free; t < s1 + ts0[k]; t += 0.02)
          if (this.comAt(t).distanceTo(cur[s].p) > FOOT_LEFT) {
            s1 = Math.min(s1, t - ts0[k]);
            break;
          }
      }
    }
    s1 = Math.max(earliest, s1);
    if (s1 + T > key.late) {
      const f = Math.max(0.5, (key.late - s1) / T);
      d = d.map((x) => Math.max(0.12, x * f));
      T = span();
    }
    const ts = times(s1);
    let last = free;
    seq.forEach((w, k) => {
      const p0 = cur[w.s].p.clone(),
        h0 = cur[w.s].h;
      const q = cur[w.s === "L" ? "R" : "L"];
      const len = p0.distanceTo(w.p1);
      const swivel = len < 0.08; // only turning: on the ball of the foot, not lifted
      // a foot that would pass near the other goes round it (the crossover's in front, as far as it
      // says or further, as far as it takes to clear it)
      const [a, b] = [{ p: p0, h: h0 }, { p: w.p1, h: w.h1 }];
      let bulge = passBy(w.s, a, b, q);
      if (w.bulge != null) {
        // (no wider than CROSS_WIDE: lifted higher, the foot passes over the other's toes)
        bulge = passBy(w.s, a, b, q, new Vector2(0, Math.sign(w.bulge)));
        bulge = new Vector2(0, Math.sign(w.bulge) * clamp(bulge ? bulge.length() : 0, Math.abs(w.bulge), CROSS_WIDE));
      }
      steps[w.s].push({
        t0: ts[k],
        dur: d[k],
        p0,
        p1: w.p1.clone(),
        h0,
        h1: w.h1,
        lift: swivel ? 0 : Math.min(0.07, 0.025 + 0.045 * len) + (w.cross ? 0.05 : 0),
        heel: swivel ? 10 : 15,
        bulge,
        cross: !!w.cross,
        why: w.cross ? "cross" : key.st ? "stroke" : key.hop != null ? "ready" : "relax",
      });
      if (w.cross) this.crosses.push({ t0: ts[k], dur: d[k], dir: w.s === "L" ? 1 : -1 });
      cur[w.s] = { p: w.p1.clone(), h: w.h1 };
      last = Math.max(last, ts[k] + d[k]);
    });
    return last;
  }

  /** The steps of the whole point, stance after stance. */
  planMoves(keys) {
    const steps = { L: [], R: [] };
    this.crosses = [];
    this.kept = [];
    const f0 = keys[0].B;
    const cur = { L: { p: f0.L.p.clone(), h: f0.L.h }, R: { p: f0.R.p.clone(), h: f0.R.h } };
    this.stance0 = { L: { p: cur.L.p.clone(), h: cur.L.h }, R: { p: cur.R.p.clone(), h: cur.R.h } };
    let free = keys[0].free;
    for (const key of keys.slice(1)) {
      // no time to get to a ready stance: the feet stay as they are
      const c0 = this.comAt(free);
      let F = null;
      if (key.st && !key.st.serve) {
        // played from where the feet are, if it can be with no more than a little more reach
        const w0 = cur.L.p.distanceTo(cur.R.p),
          y0 = Math.atan2(-(cur.R.p.y - cur.L.p.y), cur.R.p.x - cur.L.p.x) / DEG;
        if (w0 >= WIDE[0] && w0 <= WIDE[1] && Math.abs(wrapPi((y0 - key.B.yaw) * DEG)) / DEG <= key.twist) {
          const H = { L: { p: cur.L.p.clone(), h: y0 - 12.0 }, R: { p: cur.R.p.clone(), h: y0 + 18.0 } };
          if (this.place(key.st, null, H)) {
            this.trunkKeys();
            F = H;
          }
        }
      }
      // (but a lunge's foot in under the table, which the hips will be too far from then, comes
      // back however little time there is, and so do feet that left the hips lower than a lunge's
      // when they stayed: Body.recovery)
      const lunged = (H) => key.legs && ["L", "R"].some((s) => H[s].p.y > -TABLE.y && !this.legReaches(s, H[s], key.legs, LUNGE));
      const keep = !key.st && key.by - free <= 0.25 && !lunged(cur) && !this.recover?.has(key.by);
      if (keep) this.kept.push({ free, by: key.by });
      F ??= keep ? { L: { ...cur.L }, R: { ...cur.R } } : this.stanceFor(cur, key.B, key.need, key.twist, key.legs);
      if (!key.st) {
        // no further toward the ready stance than there is time for at the feet's own pace (by the
        // time the opponent meets the ball), but some way: the player is still on the way then
        const ends = (H) => {
          const q = this.pattern(cur, H, c0);
          return q.length ? this.timeSteps(q, free, key, null, cur, true) : free;
        };
        const towards = (f) => ({
          L: { p: cur.L.p.clone().lerp(F.L.p, f), h: cur.L.h + (F.L.h - cur.L.h) * f },
          R: { p: cur.R.p.clone().lerp(F.R.p, f), h: cur.R.h + (F.R.h - cur.R.h) * f },
        });
        const end = key.hop - 0.1;
        if (ends(F) > end) {
          // (and when no way is done in time, as far as the legs need to reach the hips then: the
          // player still on the move, with no split step)
          const reach = (H) => ["L", "R"].every((s) => this.legReaches(s, H[s], key.legs, LUNGE));
          const part = [0.25, 0.5, 0.75].map(towards);
          F = part.findLast((H) => ends(H) <= end && reach(H)) ?? part.find(reach) ?? F;
        }
      }
      key.feet = F;
      const seq = this.pattern(cur, F, c0);
      let last = seq.length ? this.timeSteps(seq, free, key, steps, cur) : free;
      // a foot that stays turns on its ball, as the hips turn
      for (const s of ["L", "R"])
        if (!seq.some((w) => w.s === s) && Math.abs(F[s].h - cur[s].h) > SWIVEL) {
          const t0 = Math.max(free + PREP, Math.min(key.by, last) - 0.2);
          steps[s].push({ t0, dur: 0.2, p0: cur[s].p.clone(), p1: cur[s].p.clone(), h0: cur[s].h, h1: F[s].h, lift: 0, heel: 10, bulge: null, cross: false, why: "turn" });
          cur[s] = { p: cur[s].p, h: F[s].h };
          last = Math.max(last, t0 + 0.2);
        }
      free = Math.max(key.free, last);
    }
    return steps;
  }

  planFeet() {
    for (const st of this.strokes) st.feet = Object.assign(stanceFeet(this.comAt(st.tc), st.stance[0], st.stance[1]), { yaw: st.stance[0], half: st.stance[1] });
    if (this.clip) this.clip.st.feet = this.clipFeet(this.clip.tA);
    const keys = this.footKeys();
    const steps = (this.steps = this.planMoves(keys));
    const busy = (a, b) => ["L", "R"].some((s) => steps[s].some((st) => st.t0 < b && st.t0 + st.dur > a));
    // the split steps: as the opponent meets each ball, unless a foot is on its way then
    this.hops = [];
    for (const k of keys)
      if (k.hop != null && !busy(k.hop - HOP_BEFORE + 0.02, k.hop + HOP_AFTER - 0.01))
        this.hops.push({ t0: k.hop - 0.13, dur: 0.15, lift: 0.02, land: k.hop + 0.02 });
    // the back foot turning on its ball through a forehand drive
    this.pivots = [];
    for (const st of this.strokes) {
      if (st.wing !== "fh" || !DRIVES.has(st.kind) || st.serve) continue;
      if (steps.R.some((s) => s.t0 < st.tf + 0.3 && s.t0 + s.dur > st.tb)) continue;
      this.pivots.push({ a: st.tc - 0.06, b: st.tc + 0.08, c: st.tf, d: st.tf + 0.3 });
    }
    const g = (this.fgrid = new Grid(this.start - 0.4, this.end + 0.6, 1 / 240));
    this.feet = { L: g.ts.map((t) => this.footSample("L", t)), R: g.ts.map((t) => this.footSample("R", t)) };
    this.planBalance();
    // a stroke the feet could not carry the body to is played from where they did: placed again,
    // its centre of mass where the balance has it at contact, and the balance planned again
    for (let round = 0; round < 2; round++) {
      const again = [];
      for (const st of this.strokes) if (st !== this.clip?.st && this.balanceOff(st) > 0.01) again.push([st, this.balanceAt(st.tc)]);
      if (!again.length) break;
      for (const [st, got] of again) this.place(st, got);
      this.trunkKeys();
      this.px = null;
      this.planBalance();
    }
    // and then those the balance still has elsewhere held there at contact, where the arm is
    // planned to meet the ball from: the player reaching, off balance a moment
    for (const st of this.strokes) st.hold = st !== this.clip?.st && this.balanceOff(st) > HOLD_OFF;
    this.px = null;
    this.planBalance(false, true);
    this.fixHips();
  }

  /** Where the balance has the centre of mass at t, as the hips' place over the floor (less the
   *  legs' share, over the hips'). */
  balanceAt(t) {
    const bg = this.bgrid;
    const [i, u] = bg.idx(t);
    const j = Math.min(i + 1, bg.n - 1);
    const ax = this.bal.A[i].x * (1 - u) + this.bal.A[j].x * u,
      ay = this.bal.A[i].y * (1 - u) + this.bal.A[j].y * u;
    return new Vector2((smoothAt(bg, this.bal.mx, t) - ax) / K_PEL, (smoothAt(bg, this.bal.my, t) - ay) / K_PEL);
  }

  /** How far from where the stroke wants the body at contact the balance has it. */
  balanceOff(st) {
    const px = this.px;
    this.px = null;
    const want = this.comAt(st.tc);
    this.px = px;
    return this.balanceAt(st.tc).distanceTo(want);
  }

  footSample(s, t) {
    let p = this.stance0[s].p,
      h = this.stance0[s].h,
      lift = 0,
      heel = 0;
    for (const st of this.steps[s]) {
      if (t < st.t0) break;
      const u = (t - st.t0) / st.dur;
      if (u >= 1) {
        p = st.p1;
        h = st.h1;
        continue;
      }
      const e = u * u * u * (10 - 15 * u + 6 * u * u); // minimum jerk
      p = st.p0.clone().lerp(st.p1, e);
      h = st.h0 + (st.h1 - st.h0) * e;
      lift = st.lift * Math.sin(Math.PI * u);
      heel = st.heel * Math.sin(Math.PI * Math.min(1.0, 1.25 * u));
      if (st.bulge) p = p.clone().addScaledVector(st.bulge, Math.sin(Math.PI * u)); // round the other foot
      break;
    }
    for (const hp of this.hops) {
      const u = (t - hp.t0) / hp.dur;
      if (u > 0 && u < 1) {
        lift += hp.lift * Math.sin(Math.PI * u);
        heel += 6.0 * Math.sin(Math.PI * u);
      }
    }
    if (s === "R")
      for (const pv of this.pivots) {
        const w = t < pv.a || t > pv.d ? 0 : t < pv.b ? smooth((t - pv.a) / (pv.b - pv.a)) : t < pv.c ? 1 : 1 - smooth((t - pv.c) / (pv.d - pv.c));
        heel += 25.0 * w;
        h -= 30.0 * w;
      }
    return [V(p.x, p.y, lift), h, heel];
  }

  /** The hips' bounce of the split steps: up a little in the hop, down as the legs take the landing. */
  bounce(t) {
    let z = 0;
    for (const hp of this.hops ?? []) {
      const u = (t - hp.t0) / hp.dur;
      if (u > 0 && u < 1) z += 0.012 * Math.sin(Math.PI * u);
      const v = (t - hp.land) / 0.28;
      if (v > 0 && v < 1) z -= 0.03 * Math.sin(Math.PI * v);
    }
    return z;
  }

  /** The centre of mass over the floor from the hips' place (the K_PEL share of it aside): the
   *  trunk, head and arms above them, leaning and turned as at pel/Dpel/Dtho, and the legs' upper
   *  part (their lower part goes with the feet). */
  upperShift(pel, Dpel, Dtho, hips = null) {
    const pose = new Pose(this.rig);
    solveTrunk(pose, pel, Dpel, Dtho, Dtho);
    girdle(pose, "R", Dtho, 0, 0);
    girdle(pose, "L", Dtho, 0, 0);
    return shiftOf(pose, pel, Dtho, hips);
  }

  /** Where the feet hold the body as the simulation has it at t: the hips' place over the floor
   *  moved by the trunk, head and arms over them (as much as they move its centre of mass, over
   *  the hips' share of it). */
  comAt(t) {
    const [pel, Dpel, Dtho] = this.trunk(t);
    return new Vector2(pel.x, pel.y).addScaledVector(this.upperShift(pel, Dpel, Dtho), 1 / K_PEL);
  }

  /** The hips' way over the floor: the centre of mass an inverted pendulum over the feet on the
   *  floor, its centre of pressure under them, as near the way the simulation moved the player
   *  (the hips' path and each stroke's place) as that allows and right where each stroke wants it
   *  at its contact. One least-squares problem along the point (its matrix banded, x and y apart,
   *  factored once), the centre of pressure kept inside the feet and each leg on the floor within
   *  reach of its hip by ADMM (Boyd et al. 2011): each of those split off, put back where it may
   *  be, and the least squares solved again, until none is out. First from the trunk's own pose
   *  (the arms held in front); with hold, a stroke the feet could not carry the body to in time
   *  (st.hold) kept where it is placed at contact, off balance a moment; then, once the arms are
   *  planned, from the whole pose's centre of mass and how fast it rises and falls, the hips kept
   *  at each contact where the arm was planned to meet the ball from. */
  planBalance(fromPoses = false, hold = false) {
    const g = (this.bgrid = new Grid(this.start - 0.4, this.end + 0.6, 1 / 60));
    const n = g.n,
      dt = g.dt;
    const O = [],
      A = [],
      zc = [],
      soles = [],
      aim = [],
      legs = [];
    const top = 0.98 * this.rig.legL;
    for (const t of g.ts) {
      const [pel, Dpel, Dtho] = this.trunk(t);
      const hj = {};
      let o = this.upperShift(pel, Dpel, Dtho, hj);
      const pts = [],
        an = new Vector2(),
        reach = [];
      for (const s of ["L", "R"]) {
        const [p, hd, heel] = this.footAt(s, t);
        const ank = this.rig.ankleOff[s].clone().applyQuaternion(qAxis(AZ, -(hd - this.rig.heading[s]) * DEG));
        an.x += 0.5 * (p.x + ank.x);
        an.y += 0.5 * (p.y + ank.y);
        if (p.z < 0.005) {
          pts.push(...solePts(p, hd, heel));
          if (this.onToes(s, t)) continue;
          // how far over the floor the hip joint may be from the ankle (at first the hips may come
          // down a little for it: Body.fixHips)
          const h = Math.max(0, pel.z + hj[s].z - (this.rig.sole + ank.z) - (fromPoses ? 0 : LUNGE));
          reach.push({ hx: hj[s].x, hy: hj[s].y, ax: p.x + ank.x, ay: p.y + ank.y, r: Math.sqrt(Math.max(0.04, top * top - h * h)) });
        }
      }
      an.multiplyScalar(LEGS * LEG_COM);
      if (fromPoses) {
        const c = centreOfMass(this.poseAt(t));
        o = new Vector2(c.x - K_PEL * pel.x - an.x, c.y - K_PEL * pel.y - an.y);
        zc.push(c.z);
      } else zc.push(pel.z + COM_UP);
      O.push(o);
      A.push(an);
      legs.push(reach);
      soles.push(pts.length ? hull2(pts) : null);
      aim.push(new Vector2(K_PEL * pel.x + o.x + an.x, K_PEL * pel.y + o.y + an.y));
    }
    // the pendulum's ω² = (g + z'') / z: a body rising fast is pushed harder, one dropping less
    const w2 = zc.map((z, i) => {
      const a = i > 1 && i + 2 < n ? (zc[i + 2] + zc[i - 2] - 2 * z) / (4 * dt * dt) : 0;
      return Math.max(6, G + a) / z; // (not as if the body fell freely: the legs push it as it leaves the floor or lands)
    });
    // how near the simulation's way each moment is kept: loosely, but at each stroke's contact
    // (and its backswing and follow-through) and at the start closely; once the arm is planned, at
    // contact where it was planned from
    const wt = new Float64Array(n).fill(1 / 0.12 ** 2);
    const pin = (i, sig, q = null) => {
      if (i < 0 || i >= n) return;
      wt[i] = Math.max(wt[i], 1 / sig ** 2);
      if (q) aim[i] = new Vector2(K_PEL * q.x + O[i].x + A[i].x, K_PEL * q.y + O[i].y + A[i].y);
    };
    const at = (t) => Math.round((t - g.t0) / dt);
    for (let i = 0; i < n && g.ts[i] < this.start; i++) wt[i] = 1 / 0.01 ** 2;
    // (a serve the clip plays: the centre of mass where the clip has it until it hands over;
    // nothing else asked of it there, where the clip is what is shown, so that it hands
    // over going where the clip goes and as fast: but from the frame it hands over at, on the way
    // from it as the feet let it be)
    const shown = this.clip ? this.clip.tA - dt + 1e-6 : -Infinity;
    if (this.clip) {
      const c = this.clip;
      for (let i = 0; i < n && g.ts[i] <= c.tA + 1e-6; i++) {
        const cc = this.clipCom(g.ts[i]);
        wt[i] = Math.max(wt[i], 1 / 0.0005 ** 2);
        aim[i] = new Vector2(cc.x, cc.y);
      }
    }
    for (const st of this.strokes) {
      if (st === this.clip?.st) continue;
      pin(at(st.tb - 0.03), 0.02);
      pin(at(st.tf), 0.025);
      const i0 = Math.floor((st.tc - g.t0) / dt);
      for (let i = i0 - 1; i <= i0 + 2; i++) pin(i, fromPoses || (hold && st.hold) ? 0.00002 : 0.003, fromPoses ? new Vector2(this.px[i], this.py[i]) : null);
    }
    // the centre of pressure at i, from x (or y) at i - 1, i, i + 1
    const cop = (i) => {
      const c = 1 / (w2[i] * dt * dt);
      return [-c, 1 + 2 * c, -c];
    };
    // The least squares: the way kept, the centre of pressure rather in the middle of the feet
    // than at their edge, nothing pushing the body sideways in the air, the jerk no more than
    // people's. Its x and its y are apart (the same matrix).
    const M = new Band(n, 3),
      fx = new Float64Array(n),
      fy = new Float64Array(n);
    const row = (i0, c, w, tx, ty) => {
      M.add(i0, c, w);
      for (let u = 0; u < c.length; u++) {
        fx[i0 + u] += w * c[u] * tx;
        fy[i0 + u] += w * c[u] * ty;
      }
    };
    for (let i = 0; i < n; i++) row(i, [1], wt[i], aim[i].x, aim[i].y);
    const pressed = []; // the frames with a foot on the floor
    // (at contact the arm's swing jolts the body, and the hips are held there: the two frames
    // whose centre of pressure only the held frames make are left to the swing)
    const held = new Set();
    if (fromPoses || hold)
      for (const st of this.strokes) {
        if (st === this.clip?.st) continue; // (the clip's own swing, past by the time it hands over)
        const i0 = Math.floor((st.tc - g.t0) / dt);
        if (st.hold) for (let i = i0 - 5; i <= i0 + 6; i++) held.add(i);
        else if (fromPoses) held.add(i0).add(i0 + 1);
      }
    for (let i = 1; i + 1 < n; i++) {
      if (held.has(i) || g.ts[i] <= shown) continue;
      if (soles[i]) {
        const P = soles[i];
        const cx = P.reduce((a, q) => a + q[0], 0) / P.length,
          cy = P.reduce((a, q) => a + q[1], 0) / P.length;
        row(i - 1, cop(i), 1 / 0.3 ** 2, cx, cy);
        pressed.push({ i, c: cop(i), P, z: [cx, cy], u: [0, 0] });
      } else row(i - 1, [1, -2, 1], 1 / (0.3 * dt * dt) ** 2, 0, 0);
    }
    for (let i = 1; i + 2 < n; i++) row(i - 1, [-1, 3, -3, 1], 1 / (50 * dt ** 3) ** 2, 0, 0);
    // The split parts (ADMM): each frame's centre of pressure, inside its feet MARGIN in, and the
    // hips seen from each leg on the floor, its hip joint within the leg's reach of the ankle (the
    // centre of mass over K_PEL less what does not move with the hips, from the ankle less the
    // hip joint's offset)
    const reach = [];
    for (let i = 0; i < n; i++)
      for (const R of g.ts[i] <= shown ? [] : legs[i]) {
        const cx = R.ax - R.hx + (O[i].x + A[i].x) / K_PEL,
          cy = R.ay - R.hy + (O[i].y + A[i].y) / K_PEL;
        reach.push({ i, cx, cy, r: R.r, z: [aim[i].x / K_PEL, aim[i].y / K_PEL], u: [0, 0] });
      }
    // and the hips HIPS_OFF clear of the table where they come near it (the same way), or as near
    // as a stroke has them at its contact about it
    const near = this.strokes.map((st) => {
      const [pel] = this.trunk(st.tc);
      return [st.tc, Math.min(HIPS_OFF, HIPS_OFF - hipsInTable(new Vector2(pel.x, pel.y))[0] - 0.005)];
    });
    const clear = [];
    for (let i = 0; i < n; i++) {
      if (g.ts[i] <= shown) continue;
      const ox = (O[i].x + A[i].x) / K_PEL,
        oy = (O[i].y + A[i].y) / K_PEL;
      if (hipsInTable(new Vector2(aim[i].x / K_PEL - ox, aim[i].y / K_PEL - oy))[0] <= -0.25) continue;
      let off = HIPS_OFF;
      for (const [tc, d] of near) off = Math.min(off, d + (HIPS_OFF - d) * smooth((Math.abs(g.ts[i] - tc) - 0.12) / 0.3));
      clear.push({ i, ox, oy, off: Math.max(0.05, off), z: [aim[i].x / K_PEL, aim[i].y / K_PEL], u: [0, 0] });
    }
    // each part's penalty (ADMM's ρ), in the matrix once
    const rhoC = 1 / 0.01 ** 2,
      rhoL = 1 / 0.01 ** 2;
    for (const F of pressed) M.add(F.i - 1, F.c, rhoC);
    for (const R of reach) M.add(R.i, [1 / K_PEL], rhoL);
    for (const Q of clear) M.add(Q.i, [1 / K_PEL], rhoL);
    M.factor();
    const toDisk = (q, R) => {
      const dx = q[0] - R.cx,
        dy = q[1] - R.cy,
        d = Math.hypot(dx, dy);
      return d <= R.r ? q : [R.cx + (dx * R.r) / d, R.cy + (dy * R.r) / d];
    };
    const ALPHA = 1.6; // over-relaxed
    let mx = null,
      my = null,
      best = null;
    this.balanceMiss = 0;
    for (let it = 0; it < 600; it++) {
      const rx = fx.slice(),
        ry = fy.slice();
      for (const F of pressed)
        for (let u = 0; u < 3; u++) {
          rx[F.i - 1 + u] += rhoC * F.c[u] * (F.z[0] - F.u[0]);
          ry[F.i - 1 + u] += rhoC * F.c[u] * (F.z[1] - F.u[1]);
        }
      for (const R of reach) {
        rx[R.i] += (rhoL / K_PEL) * (R.z[0] - R.u[0]);
        ry[R.i] += (rhoL / K_PEL) * (R.z[1] - R.u[1]);
      }
      for (const Q of clear) {
        rx[Q.i] += (rhoL / K_PEL) * (Q.z[0] - Q.u[0]);
        ry[Q.i] += (rhoL / K_PEL) * (Q.z[1] - Q.u[1]);
      }
      mx = M.solve(rx);
      my = M.solve(ry);
      let worst = 0;
      for (const F of pressed) {
        const [a, b, c] = F.c,
          j = F.i;
        const p = [a * mx[j - 1] + b * mx[j] + c * mx[j + 1], a * my[j - 1] + b * my[j] + c * my[j + 1]];
        const h = [ALPHA * p[0] + (1 - ALPHA) * F.z[0], ALPHA * p[1] + (1 - ALPHA) * F.z[1]];
        const [z] = intoPoly(F.P, [h[0] + F.u[0], h[1] + F.u[1]], MARGIN);
        F.u = [F.u[0] + h[0] - z[0], F.u[1] + h[1] - z[1]];
        F.z = z;
        worst = Math.max(worst, intoPoly(F.P, p, MARGIN)[1] - MARGIN);
      }
      for (const R of reach) {
        const p = [mx[R.i] / K_PEL, my[R.i] / K_PEL];
        const h = [ALPHA * p[0] + (1 - ALPHA) * R.z[0], ALPHA * p[1] + (1 - ALPHA) * R.z[1]];
        const z = toDisk([h[0] + R.u[0], h[1] + R.u[1]], R);
        R.u = [R.u[0] + h[0] - z[0], R.u[1] + h[1] - z[1]];
        R.z = z;
        worst = Math.max(worst, Math.hypot(p[0] - R.cx, p[1] - R.cy) - R.r);
      }
      // (the place clear of the table is not one convex set: put back without over-relaxing)
      for (const Q of clear) {
        const p = [mx[Q.i] / K_PEL, my[Q.i] / K_PEL];
        const v = [p[0] + Q.u[0], p[1] + Q.u[1]];
        const c = hipsInTable(new Vector2(v[0] - Q.ox, v[1] - Q.oy), Q.off)[1];
        Q.z = [c.x + Q.ox, c.y + Q.oy];
        Q.u = [v[0] - Q.z[0], v[1] - Q.z[1]];
        worst = Math.max(worst, hipsInTable(new Vector2(p[0] - Q.ox, p[1] - Q.oy), Q.off)[0]);
      }
      if (!best || worst < best.worst) best = { worst, mx, my };
      if (it > 20 && worst < 0.002) break;
    }
    ({ mx, my } = best);
    this.balanceMiss = best.worst;
    // (where it is missed most, for the checks)
    this.balanceWorst = null;
    for (const F of pressed) {
      const [a, b, c] = F.c,
        j = F.i;
      const o = intoPoly(F.P, [a * mx[j - 1] + b * mx[j] + c * mx[j + 1], a * my[j - 1] + b * my[j] + c * my[j + 1]], MARGIN)[1] - MARGIN;
      if (!this.balanceWorst || o > this.balanceWorst.o) this.balanceWorst = { o, t: g.ts[j], what: "pressure" };
    }
    for (const R of reach) {
      const o = Math.hypot(mx[R.i] / K_PEL - R.cx, my[R.i] / K_PEL - R.cy) - R.r;
      if (o > this.balanceWorst.o) this.balanceWorst = { o, t: g.ts[R.i], what: "leg" };
    }
    for (const Q of clear) {
      const o = hipsInTable(new Vector2(mx[Q.i] / K_PEL - Q.ox, my[Q.i] / K_PEL - Q.oy), Q.off)[0];
      if (!this.balanceWorst || o > this.balanceWorst.o) this.balanceWorst = { o, t: g.ts[Q.i], what: "table" };
    }
    this.bal = { O, A, soles, mx, my, w2 };
    this.px = Float64Array.from({ length: n }, (_, i) => (mx[i] - O[i].x - A[i].x) / K_PEL);
    this.py = Float64Array.from({ length: n }, (_, i) => (my[i] - O[i].y - A[i].y) / K_PEL);
  }

  /** The hips come down when a leg would not reach its foot on the floor (not for a foot rolling
   *  onto its toes to step, on its way, or just down on its heel, nor in a serve's clip). Again once the balance is
   *  planned from the whole pose: then kept as they were around each contact, where the arm was
   *  planned from them. */
  fixHips(again = false) {
    const g = this.fgrid;
    const before = this.zfix;
    this.zfix = null;
    const corr = g.ts.map((t, i) => {
      // (none while a serve's clip is what is shown: its own legs reach its own feet)
      if (this.clip && t <= this.clip.tA - g.dt + 1e-6) return 0;
      const [pelPos, Dpel] = this.trunk(t);
      let lim = 1e9;
      for (const s of ["L", "R"]) {
        if (this.onToes(s, t)) continue;
        const [p, hd] = this.feet[s][i];
        const Dfoot = qAxis(AZ, -(hd - this.rig.heading[s]) * DEG);
        const A = this.rig.ankleOff[s].clone().applyQuaternion(Dfoot).add(V(p.x, p.y, this.rig.sole + p.z));
        const hip = this.rig.hipOff[s].clone().applyQuaternion(Dpel).add(pelPos);
        const hor = Math.hypot(hip.x - A.x, hip.y - A.y);
        const top = 0.975 * this.rig.legL;
        lim = Math.min(lim, A.z + Math.sqrt(Math.max(0, top * top - hor * hor)) - (hip.z - pelPos.z));
      }
      return Math.min(0, lim - pelPos.z);
    });
    const half = Math.floor(0.07 / g.dt);
    this.zfix = blur(blur(erode(corr, half), half), Math.floor(0.1 / g.dt));
    this.zgrid = g;
    if (again && before)
      this.zfix = this.zfix.map((z, i) => {
        const d = Math.min(...this.strokes.map((st) => Math.abs(g.ts[i] - st.tc)));
        const w = clamp((d - 0.06) / 0.14, 0, 1);
        return w * z + (1 - w) * before[i];
      });
  }

  /** The ready stances kept for want of time (planMoves) after which the hips came down further
   *  than a lunge's for the legs to reach the feet before these stepped again: those the feet are
   *  to go after (the times they are wanted by), or null. */
  recovery() {
    if (!this.zfix || !this.kept?.length) return null;
    const by = new Set(this.recover);
    const g = this.zgrid;
    for (const [i, t] of g.ts.entries()) {
      if (this.zfix[i] >= -(LUNGE + 0.01)) continue;
      const k = this.kept.filter((k) => k.free <= t).at(-1);
      if (k && !["L", "R"].some((s) => this.steps[s].some((st) => st.t0 >= k.free && st.t0 < t))) by.add(k.by);
    }
    return by.size > (this.recover?.size ?? 0) ? by : null;
  }

  /** A foot about to step (rolling onto its toes), on its way or just down on its heel: its leg
   *  stretched, it does not hold the hips down. */
  onToes(s, t) {
    return this.steps[s].some((st) => t > st.t0 - 0.06 && t < st.t0 + st.dur + 0.03 && st.p0.distanceTo(st.p1) > 0.08);
  }

  footAt(s, t) {
    const [i, u] = this.fgrid.idx(t);
    const [p0, h0, e0] = this.feet[s][i],
      [p1, h1, e1] = this.feet[s][i + 1];
    return [p0.clone().lerp(p1, u), h0 + (h1 - h0) * u, e0 + (e1 - e0) * u];
  }

  // -- the right arm's keys, solved
  planArm() {
    const C = this.C;
    this.report = [];
    for (const st of this.strokes) {
      if (st === this.clip?.st) continue;
      const { T, R } = st;
      const grip = st.wing === "fh" ? this.rig.gripFh : this.rig.gripBh;
      const tight = st.kind === "loop";
      const [poseC, , DyC] = this.upper(st.tc, false);
      const Sc = poseC.head("upperarm01.R");
      const tipC = dirAE(...R.tip[1]).applyQuaternion(DyC);
      const byTable = Math.abs(st.P.x) < TABLE.x + 0.5 && Math.abs(st.P.y) < TABLE.y + 0.5 && st.P.z < TABLE.z1 + 0.4;
      const spec = {
        elbow: T.elbow,
        prior: T.prior,
        limits: R.limits,
        w_tip: tight ? 15 : 30,
        w_elbow: tight ? 10 : 15,
        elbow_pos: R.elbow_pos ? vec(R.elbow_pos[1]).applyQuaternion(DyC).add(Sc) : null,
        table: byTable,
      };
      if (st.wing === "bh") spec.w_prior = [20, 20, 8, 20];
      st.ss = st.P.clone().addScaledVector(st.face, -BALL_R);
      // a serve's tip at contact: the technique's (down in a pendulum, up in a tomahawk), square to the face
      if (st.serve) tipC.copy(squareTo(T.hint.clone().applyQuaternion(DyC), st.face));
      let [Xc, info] = solveKey(poseC, DyC, st.ss, st.face, tipC, spec, grip, STARTS);
      // a ball further than the arm reaches (the body kept out of the table) is met with the arm
      // stretched to it and the racket pointing at it, nearer its tip than the sweet spot
      st.atTip = 0;
      if (info.err > 0.015) {
        const tip2 = squareTo(st.ss.clone().sub(Sc), st.face);
        const d = Math.min(TIP_REACH, info.err);
        const [X2] = solveKey(poseC, DyC, st.ss.clone().addScaledVector(tip2, -d), st.face, tip2, { ...spec, w_tip: 10, w_elbow: 40 }, grip, STARTS);
        const [, rk2] = armPose(poseC.clone(), DyC, X2, grip);
        const at = (dd) => this.rig.sweet.clone().applyMatrix4(rk2).addScaledVector(col(rk2, 1), dd).distanceTo(st.ss);
        let dd = 0;
        for (let k = 1; k <= 12; k++) if (at((k * TIP_REACH) / 12) < at(dd)) dd = (k * TIP_REACH) / 12;
        if (at(dd) < info.err - 0.005) [Xc, info, st.atTip] = [X2, { ...info, err: at(dd) }, dd];
      }
      const cRel = st.ss.clone().sub(Sc).applyQuaternion(inv(DyC));
      const faC = ae(st.face.clone().applyQuaternion(inv(DyC)));
      const X = { c: Xc };
      for (const [key, k, tt, amp, dv] of [
        ["b", 0, st.tb, st.ampB, T.db],
        ["f", 2, st.tf, st.ampF, T.df],
      ]) {
        const [poseK, , DyK] = this.upper(tt, false);
        const Sk = poseK.head("upperarm01.R");
        const tgt = cRel.clone().add(dv).applyQuaternion(DyK).add(Sk);
        // over the table the racket swings back and through above it (a low ball there is brushed
        // from behind, not from under the table), and low beside it, out of under its edges (the
        // hand is up to a racket's length nearer the table than the racket's middle)
        if (Math.abs(tgt.x) < TABLE.x + 0.08 && Math.abs(tgt.y) < TABLE.y + 0.08) tgt.z = Math.max(tgt.z, TABLE.z1 + 0.1);
        else if (tgt.z < TABLE.z1 + 0.1) {
          const ox = Math.abs(tgt.x) - TABLE.x,
            oy = Math.abs(tgt.y) - TABLE.y;
          if (ox < BESIDE_EDGE && oy < BESIDE_EDGE) {
            if (ox >= oy) tgt.x = Math.sign(tgt.x) * (TABLE.x + BESIDE_EDGE);
            else tgt.y = Math.sign(tgt.y) * (TABLE.y + BESIDE_EDGE);
          }
        }
        const m = Math.min(1, amp);
        const fa = [faC[0] + (R.face[k][0] - R.face[1][0]) * m, clamp(faC[1] + (R.face[k][1] - R.face[1][1]) * m, -85, 85)];
        const prior = [0, 1, 2, 3].map((j) => T.prior[j] + (R.prior[k][j] - R.prior[1][j]) * m);
        const elbow = T.elbow + (R.elbow[k] - R.elbow[1]) * m;
        const sp = {
          elbow: clamp(elbow, 20, 130),
          prior,
          limits: R.limits,
          w_face: 20,
          w_tip: 35,
          w_elbow: 15,
          elbow_pos: R.elbow_pos ? vec(R.elbow_pos[k]).applyQuaternion(DyK).add(Sk) : null,
          table: byTable,
        };
        const [a0, e0] = ae(tgt.clone().sub(Sk).applyQuaternion(inv(DyK)));
        const [Xk] = solveKey(
          poseK,
          DyK,
          tgt,
          dirAE(...fa).applyQuaternion(DyK),
          dirAE(...R.tip[k]).applyQuaternion(DyK),
          sp,
          grip,
          STARTS_FEW,
          [[a0, e0, sp.elbow, ...Xc.slice(3)]],
        );
        X[key] = Xk;
      }
      ARM7.forEach((n, j) => {
        C.key(n, st.tb, X.b[j]);
        C.key(n, st.tc, X.c[j], 1.3);
        C.key(n, st.tf, X.f[j]);
      });
      // before the toss the racket waits beside the ball on the free hand, still
      if (st.serve && this.lift != null) {
        const th = st.b0;
        const [poseH, , DyH] = this.upper(th, false);
        const Sh = poseH.head("upperarm01.R");
        const tgt = this.ballOwn(this.lift).add(T.hold);
        const sp = { elbow: R.elbow[0], prior: R.prior[0], limits: R.limits, w_face: 30, w_tip: 40, w_elbow: 15, elbow_pos: null };
        const [a0, e0] = ae(tgt.clone().sub(Sh).applyQuaternion(inv(DyH)));
        const [Xh] = solveKey(poseH, DyH, tgt, st.face, dirAE(...R.tip[0]).applyQuaternion(DyH), sp, grip, STARTS_FEW, [[a0, e0, sp.elbow, ...X.b.slice(3)]]);
        X.h = Xh;
        ARM7.forEach((n, j) => {
          C.key(n, this.start - 0.4, Xh[j]);
          C.key(n, th, Xh[j]);
        });
      }
      st.X = X;
      st.dist = st.ss.distanceTo(Sc);
      st.zfixC = this.zgrid.at(this.zfix, st.tc);
      this.report.push({ n: st.n, kind: st.kind, wing: st.wing, err: info.err, face: info.face, reachMiss: st.reachMiss, off: st.off });
    }
    C.build();
  }

  // -- where the head looks: the ball, the direction smoothed both ways (the head turns at the
  //    speeds people turn it, a little ahead; the eyes take the rest)
  planHead(tau = 0.07) {
    const g = (this.hgrid = new Grid(this.start - 0.4, this.end + 0.6, 1 / 120));
    const ds = g.ts.map((t) => {
      const [pelPos, Dpel, Dtho] = this.trunk(t);
      const pose = new Pose(this.rig);
      solveTrunk(pose, pelPos, Dpel, Dtho, Dtho);
      const eye = V(0, 0.09, 0.1).applyQuaternion(Dtho).add(pose.head("head"));
      return this.ballOwn(t).sub(eye).normalize();
    });
    const a = g.dt / (tau + g.dt);
    const f = [ds[0].clone()];
    for (const d of ds.slice(1)) f.push(f[f.length - 1].clone().lerp(d, a));
    const b = [f[f.length - 1].clone()];
    for (let i = f.length - 2; i >= 0; i--) b.push(b[b.length - 1].clone().lerp(f[i], a));
    b.reverse();
    this.hdir = b.map((v) => v.normalize());
  }

  // -- the serve: the free hand holds the ball on its palm, then tosses it
  palm(pose) {
    for (const n of ["finger2-1.L", "finger3-1.L", "finger5-1.L"]) {
      const chain = [];
      let q = pose.rig.P.get(n);
      while (!pose.D.has(q)) {
        chain.push(q);
        q = pose.rig.P.get(q);
      }
      for (const c of chain.reverse()) pose.set(c, pose.D.get(pose.rig.P.get(c)));
    }
    const [W, K2, K3, K5] = ["wrist.L", "finger2-1.L", "finger3-1.L", "finger5-1.L"].map((n) => pose.head(n));
    const l = K3.clone().sub(W).normalize();
    let r = K2.clone().sub(K5);
    r = r.sub(l.clone().multiplyScalar(r.dot(l))).normalize();
    const n = l.clone().cross(r).normalize();
    return [W.clone().addScaledVector(K3.clone().sub(W), 0.6).addScaledVector(n, 0.022), n];
  }

  planHold() {
    this.hold = null;
    if (!this.server || this.toss == null || this.clip) return;
    // the ball rests still on the open palm until the hand lifts it
    const t = this.lift;
    const ball = this.ballOwn(t);
    let best = null;
    for (let pron = -90; pron <= 30; pron += 15) {
      const [pose, Dtho] = this.upper(t, false);
      const SL = pose.head("upperarm01.L");
      let h = ball.clone().sub(SL);
      h.z = 0;
      h = h.length() > 1e-6 ? h.normalize() : V(0, 1, 0);
      let W = ball.clone().sub(V(0, 0, 0.045)).addScaledVector(h, -0.06);
      const pole = V(-0.45, -0.25, -0.85).normalize().applyQuaternion(Dtho);
      let n = null;
      for (let it = 0; it < 3; it++) {
        const p = pose.clone();
        solveArm(p, "L", W, [pron, 0.0, 0.0], pole);
        this.fingers(p, 1);
        const [c, nn] = this.palm(p);
        n = nn;
        W = W.clone().add(ball.clone().sub(c.clone().addScaledVector(n, 0.02)));
      }
      if (!best || n.z > best[0]) best = [n.z, pron, W.clone(), pole];
    }
    this.hold = { pron: best[1], W: best[2], up: best[0] };
  }

  leftArm(pose, Dtho, Dyaw, t) {
    const C = this.C;
    let wl = C.at("lh", t).applyQuaternion(Dyaw).add(pose.head("upperarm01.L"));
    let pron = C.at("lpron", t);
    const pole = C.at("lpole", t).normalize().applyQuaternion(Dtho);
    let flat = 0;
    if (this.hold && t < this.toss + 0.4) {
      // the hand lifts the ball straight up, goes on a little after it has let it go and then out
      // of the way (the stroke's free-hand keys)
      const rise = this.ballOwn(clamp(t, this.lift, this.toss + 0.04)).sub(this.ballOwn(this.lift));
      const w = 1.0 - smooth((t - (this.toss + 0.04)) / 0.32);
      wl = wl.lerp(this.hold.W.clone().add(rise), w);
      pron = pron + (this.hold.pron - pron) * w;
      flat = 1.0 - smooth((t - (this.toss + 0.02)) / 0.25);
    }
    solveArm(pose, "L", wl, [pron, 10.0 * (1 - flat), 0.0], pole);
    this.fingers(pose, flat);
    // the free hand stays over the table, not in it (but while it holds the ball, behind the end line)
    if (flat) return this.measuring === 1 ? -1 : 0;
    const depth = () => [
      Math.max(
        intoTable(pose.head("wrist.L"), 0.03),
        intoTable(pose.head("wrist.L").lerp(pose.head("finger3-1.L"), 0.6), 0.025),
        // (the knuckles, and the last joint of each finger with its tip beyond it)
        ...["finger2-1.L", "finger4-1.L", "finger5-1.L"].map((n) => intoTable(pose.head(n), 0.016)),
        ...[1, 2, 3, 4, 5].map((f) => intoTable(pose.head(`finger${f}-3.L`), 0.026)),
      ),
      Math.max(
        intoTable(pose.head("lowerarm01.L"), 0.045),
        intoTable(pose.head("lowerarm01.L").lerp(pose.head("wrist.L"), 0.5), 0.035),
        intoTable(pose.head("upperarm01.L").lerp(pose.head("lowerarm01.L"), 0.5), 0.045),
      ),
    ];
    let [hand, arm] = depth();
    const clear = () => Math.max(hand, arm) <= 0.001;
    // a little in it, it rises (the elbow rises less than the hand lifting it), no higher than a
    // little under the shoulder; where it would have to rise further (the shoulders low over the
    // table, up to the face) it goes back instead, down behind the body off the table. How far back
    // and how high are planned over time (Body.planFreeHand), so that it moves smoothly
    const S = pose.head("upperarm01.L");
    const room = Math.max(0, S.z - 0.12 - wl.z);
    const wb = this.measuring === 1 || !this.lback ? 0 : this.lgrid.at(this.lback, t),
      up = this.measuring || !this.llift ? 0 : this.lgrid.at(this.llift, t);
    if (clear() && wb <= 0 && up <= 0) return this.measuring === 1 ? -room : 0;
    if (wb > 0) {
      // (back first, as high as it is, then down)
      const back = V(-0.05, -0.22, -0.36).applyQuaternion(Dyaw).add(S);
      back.y = Math.min(back.y, -TABLE.y - 0.08);
      wl.x += (back.x - wl.x) * wb;
      wl.y += (back.y - wl.y) * smooth(2 * wb);
      wl.z += (back.z - wl.z) * smooth(2 * wb - 1);
    }
    wl.z += up;
    const solve = () => {
      unsetBelow(pose, "upperarm01.L");
      solveArm(pose, "L", wl, [pron, 10.0, 0.0], pole);
      this.fingers(pose, 0);
      [hand, arm] = depth();
      return clear();
    };
    let lift = 0;
    if (!solve()) {
      // as little higher as takes it out (found by halving)
      const z0 = wl.z;
      let lo = 0,
        hi = 0.05;
      for (wl.z = z0 + hi; !solve() && hi < 0.8; wl.z = z0 + hi) [lo, hi] = [hi, 2 * hi];
      for (let i = 0; i < 8; i++) {
        const m = 0.5 * (lo + hi);
        wl.z = z0 + m;
        if (solve()) hi = m;
        else lo = m;
      }
      lift = hi + 0.003;
      wl.z = z0 + lift;
      solve();
    }
    return this.measuring === 1 ? lift - room : lift;
  }

  /** The free hand over time (leftArm): how far it goes back behind the body (0 to 1), where it
   *  would have to rise higher than a little under the shoulder to stay out of the table, and then
   *  how much higher it goes, each begun ahead of where it is wanted and eased, so that the arm
   *  swings back and forth and rises and comes down smoothly, never jumps. */
  planFreeHand() {
    this.lback = this.llift = null;
    const g = (this.lgrid = new Grid(this.start - 0.4, this.end + 0.6, 1 / 30));
    const sample = (mode) => {
      this.measuring = mode;
      const out = g.ts.map((t) => {
        const [pose, Dtho, Dyaw] = this.upper(t);
        return this.leftArm(pose, Dtho, Dyaw, t);
      });
      this.measuring = 0;
      return out;
    };
    const ease = (a, reach) => {
      const half = Math.round(reach / g.dt);
      const wide = a.map((_, i) => Math.max(...a.slice(Math.max(0, i - half), i + half + 1)));
      return blur(blur(wide, 3), 3);
    };
    const w = sample(1).map((e) => smooth(e / 0.08));
    if (w.some((x) => x > 0)) this.lback = ease(w, 0.17);
    const up = sample(2);
    if (up.some((x) => x > 0)) this.llift = ease(up, 0.1);
  }

  /** The free hand's fingers: relaxed, or (flat 1) straight and together under the ball, the
   *  thumb free, as the rules want the ball held. Set in every pose, so that they are baked. */
  fingers(pose, flat) {
    const rig = this.rig;
    const Dw = pose.D.get("wrist.L");
    for (let m = 1; m <= 4; m++) pose.set(`metacarpal${m}.L`, Dw);
    for (let f = 1; f <= 5; f++)
      for (let j = 1; j <= 3; j++) {
        const n = `finger${f}-${j}.L`;
        const curl = rig.fingers.get(n) ?? new Quaternion();
        const B = f === 1 || !flat ? curl : curl.clone().slerp(new Quaternion(), flat);
        const R = rig.R.get(n);
        pose.set(n, mul(pose.D.get(rig.P.get(n)), R, B, inv(R)));
      }
  }

  /** How far the racket arm is in the table at its deepest (m), and how far that point is from
   *  the shoulder across the floor. */
  armInTable(pose) {
    const rk = pose.matrix("wrist.R").multiply(pose.racketM ?? this.rig.gripFh);
    const pts = RIM.map((q) => [q.clone().applyMatrix4(rk), 0.004]);
    pts.push([V(0, 0, 0).applyMatrix4(rk), 0.012], [pose.head("wrist.R"), 0.035], [pose.head("lowerarm01.R"), 0.045]);
    pts.push([pose.head("lowerarm01.R").lerp(pose.head("wrist.R"), 0.5), 0.035]);
    const S = pose.head("upperarm01.R");
    pts.push([S.clone().lerp(pose.head("lowerarm01.R"), 0.5), 0.045]);
    let worst = [-1, 0.3];
    for (const [p, r] of pts) {
      const d = intoTable(p, r);
      if (d > worst[0]) worst = [d, Math.hypot(p.x - S.x, p.y - S.y)];
    }
    return worst;
  }

  // -- the whole body at t: the clip's serve, handing over to the planned motion
  poseAt(t) {
    const c = this.clip;
    if (!c || this.planning || t >= c.tB) return this.plannedPose(t);
    const pc = posedClip(this.rig, c.clip, c.fit, t, c.lift, this.ballOwn(t));
    return t <= c.tA ? pc : this.blendPoses(pc, this.plannedPose(t), smooth((t - c.tA) / (c.tB - c.tA)), t);
  }

  /** A foot as the body shows it at t ([place, its height over the floor in z], heading, heel; as
   *  footAt): the clip's in its serve, the planned one soon after it hands over (where the clip has
   *  it then: planFeet). */
  footShown(s, t) {
    const c = this.clip;
    const planned = this.footAt(s, t);
    if (!c || t >= c.tB) return planned;
    const f = c.clip.sample(t).feet[s];
    const b = c.fit.point(f.b, false);
    const shown = [V(b.x, b.y, b.z - this.rig.sole), c.fit.heading(f.h), f.lift];
    if (t <= c.tA) return shown;
    const w = smooth((t - c.tA) / CLIP_FEET);
    return [shown[0].lerp(planned[0], w), shown[1] + (planned[1] - shown[1]) * w, shown[2] + (planned[2] - shown[2]) * w];
  }

  /** The centre of mass of the clip's body at t (kept, by t). */
  clipCom(t) {
    const c = this.clip;
    c.coms ??= new Map();
    const key = Math.round(t * 1e4);
    if (!c.coms.has(key)) c.coms.set(key, centreOfMass(posedClip(this.rig, c.clip, c.fit, t, c.lift)));
    return c.coms.get(key);
  }

  /** The feet of the clip at t, as a stance (stanceFeet). */
  clipFeet(t) {
    const { clip, fit } = this.clip;
    const s = clip.sample(t);
    const out = {};
    for (const side of ["L", "R"]) {
      const b = fit.point(s.feet[side].b, false);
      out[side] = { p: new Vector2(b.x, b.y), h: fit.heading(s.feet[side].h) };
    }
    const yaw = 0.5 * (out.L.h + out.R.h - 6.0);
    const r = yaw * DEG;
    out.c = out.L.p.clone().add(out.R.p).multiplyScalar(0.5).addScaledVector(new Vector2(Math.sin(r), Math.cos(r)), -0.05);
    return Object.assign(out, { yaw, half: 0.5 * out.L.p.distanceTo(out.R.p) });
  }

  /** a and b (the clip's and the planned pose at t) blended, b by w: each bone turned between
   *  them, the hips between their places, the legs solved to the feet shown (footShown), each arm
   *  between theirs by where its hand is (blendArm), the eyes on the ball, the racket in the hand
   *  between its places. */
  blendPoses(a, b, w, t) {
    const c = this.clip;
    // the clip's body carried over the floor where the planned one's centre of mass goes, which
    // the clip's hands over to going its way (planBalance; after the contact the clip's own is the
    // capture's recovery, its feet sliding): the two bodies between theirs keep it there
    c.d0 ??= centreOfMass(this.plannedPose(c.tA)).sub(this.clipCom(c.tA));
    const ca = centreOfMass(a),
      cb = centreOfMass(b);
    const S = V(cb.x - ca.x - (1 - w) * c.d0.x, cb.y - ca.y - (1 - w) * c.d0.y, 0);
    const pose = new Pose(this.rig);
    for (const n of this.rig.order) {
      if (!a.D.has(n)) continue;
      const q = slerpQ(a.D.get(n), b.D.get(n), w);
      if (this.rig.P.get(n)) pose.set(n, q);
      else {
        pose.H.set(n, a.H.get(n).clone().add(S).lerp(b.H.get(n), w));
        pose.D.set(n, q.normalize());
      }
    }
    const s = c.clip.sample(t);
    const wf = smooth((t - c.tA) / CLIP_FEET);
    for (const side of ["L", "R"]) {
      const [p, hd, heel] = this.footShown(side, t);
      const hp = this.footAt(side, t)[1];
      const pole = c.fit.dir(s.feet[side].pole).lerp(V(Math.sin((hp - 11) * DEG), Math.cos((hp - 11) * DEG), 0), wf).normalize();
      unsetBelow(pose, `upperleg01.${side}`);
      solveLeg(pose, side, V(p.x, p.y, this.rig.sole + p.z), hd, heel, pole);
    }
    const lifted = (k) => (c[k] ? c.gridB.at(c[k], t) : 0);
    this.blendArm(pose, a, b, w, "L", lifted("liftB"));
    this.blendArm(pose, a, b, w, "R", lifted("liftBR"));
    aimEyes(pose, this.ballOwn(t));
    const [qa, pa] = a.racket ?? this.rig.gripQP,
      [qb, pb] = b.racket ?? this.rig.gripQP;
    pose.racket = [slerpQ(qa, qb, w), pa.clone().lerp(pb, w)];
    pose.racketM = new Matrix4().compose(pose.racket[1], pose.racket[0], V(1, 1, 1));
    return pose;
  }

  /** Arm s of a blend of a and b (b by w) between theirs by where the hand is from the shoulder
   *  and how it turns, not by its joints' turns (which swing it through what lies between), `lift`
   *  higher; its fingers between theirs. */
  blendArm(pose, a, b, w, s, lift = 0) {
    const rel = (p) => p.head(`wrist.${s}`).sub(p.head(`upperarm01.${s}`));
    const W = rel(a).lerp(rel(b), w).add(pose.head(`upperarm01.${s}`));
    W.z += lift;
    const bases = new Map();
    for (const n of this.rig.below(`wrist.${s}`)) if (a.D.has(n)) bases.set(n, slerpQ(a.basis(n)[0], b.basis(n)[0], w));
    const pole = armPole(a, s).lerp(armPole(b, s), w).normalize();
    unsetBelow(pose, `upperarm01.${s}`);
    solveArm(pose, s, W, slerpQ(a.D.get(`wrist.${s}`), b.D.get(`wrist.${s}`), w), pole);
    handFingers(pose, s, bases);
  }

  /** The racket arm of the clip's serve out of the table: how much higher the hand goes at each
   *  moment, begun ahead of where it is wanted and eased (as the free hand's, planFreeHand), none
   *  at the contact (behind the end line, where the racket is at the ball). */
  planClip() {
    const c = this.clip;
    const clip = c.clip;
    c.lift = null;
    const kB = Math.min(clip.n - 1, Math.ceil((c.tB - clip.t0) / clip.dt) + 1);
    const need = [];
    for (let k = 0; k < clip.n; k++) {
      let lift = 0;
      if (k <= kB) {
        const t = clip.frameTime(k);
        const pose = posedClip(this.rig, clip, c.fit, t);
        const s = clip.sample(t);
        const W = c.fit.wrist(s.arms.R.W, t),
          D = c.fit.rot(s.arms.R.D),
          pole = c.fit.dir(s.arms.R.pole);
        const inAt = (l) => {
          unsetBelow(pose, "upperarm01.R");
          solveArm(pose, "R", W.clone().add(V(0, 0, l)), D, pole);
          return this.armInTable(pose)[0] > 0.001;
        };
        if (this.armInTable(pose)[0] > 0.001) {
          // as little higher as takes it out (found by halving)
          let lo = 0,
            hi = 0.05;
          while (inAt(hi) && hi < 0.6) [lo, hi] = [hi, 2 * hi];
          for (let i = 0; i < 8; i++) {
            const m = 0.5 * (lo + hi);
            if (inAt(m)) lo = m;
            else hi = m;
          }
          lift = hi + 0.006;
        }
      }
      need.push(lift);
    }
    // (none at the contact, behind the end line, where the racket is at the ball)
    if (need.some((x) => x > 0)) c.lift = easedUp(need, 12, 3).map((x, k) => x * smooth((Math.abs(clip.t0 + k * clip.dt) - 0.006) / 0.03));
    // both hands handed over out of the table too (the racket arm's first, the free one's in the
    // racket arm's way)
    c.liftB = c.liftBR = null;
    const g = (c.gridB = new Grid(c.tA, c.tB, 1 / 60));
    const handed = (key, s, inTable) => {
      const need = g.ts.map((t) => {
        const a = posedClip(this.rig, clip, c.fit, t, c.lift),
          b = this.plannedPose(t);
        const w = smooth((t - c.tA) / (c.tB - c.tA));
        const pose = this.blendPoses(a, b, w, t);
        const inAt = (l) => {
          this.blendArm(pose, a, b, w, s, l);
          return inTable(pose) > 0.001;
        };
        if (inTable(pose) <= 0.001) return 0;
        let lo = 0,
          hi = 0.05;
        while (inAt(hi) && hi < 0.6) [lo, hi] = [hi, 2 * hi];
        for (let i = 0; i < 8; i++) {
          const m = 0.5 * (lo + hi);
          if (inAt(m)) lo = m;
          else hi = m;
        }
        return hi + 0.006;
      });
      // (none as it hands over, where the clip's own is; none at its end, where the planned
      // arm keeps itself out)
      if (need.some((x) => x > 0)) c[key] = easedUp(need, 6, 2).map((x, i) => x * smooth((g.ts[i] - c.tA) / 0.06) * smooth((c.tB - g.ts[i]) / 0.06));
    };
    handed("liftBR", "R", (pose) => this.armInTable(pose)[0]);
    handed("liftB", "L", freeArmIn);
  }

  /** The body at t as the planner has it (with the racket in the rally grip, the fingers round it). */
  plannedPose(t) {
    const [pose, Dtho, Dyaw] = this.upper(t);
    const X = ARM7.map((n) => this.C.at(n, t));
    armPose(pose, Dyaw, X, this.rig.gripFh);
    // the racket arm swings over the table, not into it: raised at the shoulder as far as it would
    // go in (but at a contact, where the racket is at the ball)
    const fromContact = this.strokes.reduce((m, st) => Math.min(m, Math.abs(t - st.tc)), 1e9);
    const w = smooth((fromContact - 0.006) / 0.03);
    for (let it = 0; w > 0 && it < 4; it++) {
      const [d, lever] = this.armInTable(pose);
      if (d <= 0.001) break;
      X[1] += (w * (d + 0.006)) / Math.max(0.2, lever) / DEG;
      unsetBelow(pose, "upperarm01.R");
      armPose(pose, Dyaw, X, this.rig.gripFh);
    }
    this.leftArm(pose, Dtho, Dyaw, t);
    for (const s of ["L", "R"]) {
      const [p, hd, heel] = this.footAt(s, t);
      const knee = V(Math.sin((hd - 11) * DEG), Math.cos((hd - 11) * DEG), 0);
      solveLeg(pose, s, V(p.x, p.y, this.rig.sole + p.z), hd, heel, knee);
    }
    handFingers(pose, "R", this.rig.fingers);
    return pose;
  }

  plan() {
    this.planning = true;
    this.zfix = null;
    this.px = null;
    this.planTrunk();
    this.planFeet();
    this.planArm();
    this.planHead();
    this.planHold();
    this.planFreeHand();
    // (and once more over the hips' height made for the legs to reach the feet from there, which
    // moves the centre of mass up and down)
    this.planBalance(true);
    this.fixHips(true);
    this.planBalance(true);
    this.planning = false;
    if (this.clip) this.planClip();
    return this;
  }

  /** How far the sweet spot is from where it should meet the ball at each contact (m), and the
   *  face from the way it should face (deg). */
  contactErrors() {
    return this.strokes.map((st) => {
      const pose = this.poseAt(st.tc);
      if (st === this.clip?.st) {
        const rk = pose.matrix("wrist.R").multiply(pose.racketM);
        const err = this.clip.clip.hit.clone().applyMatrix4(rk).distanceTo(st.P);
        return { n: st.n, kind: st.kind, wing: st.wing, tech: st.T.tech, err, atTip: 0, face: ang(col(rk, 2), st.face), clip: true };
      }
      const grip = st.wing === "fh" ? this.rig.gripFh : this.rig.gripBh;
      const rk = pose.matrix("wrist.R").multiply(grip);
      return {
        n: st.n,
        kind: st.kind,
        wing: st.wing,
        tech: st.serve ? st.T.tech : null,
        err: this.rig.sweet.clone().applyMatrix4(rk).addScaledVector(col(rk, 1), st.atTip ?? 0).distanceTo(st.ss),
        atTip: st.atTip ?? 0,
        face: ang(col(rk, 2), st.face),
      };
    });
  }
}

/** Both players of point k of a replay, planned. */
export function planPoint(rig, data, k) {
  const p = data.points[k];
  const ball = new BallTrack(p.ball);
  const tLast = Math.max(0, ...p.strokes.map((s) => s.t));
  const bodies = [0, 1].map((i) => {
    // (planned again, up to twice, with the feet going after the hips where staying left the hips
    // too low)
    let b = new Body(rig, i, data.players[i], p, ball, tLast).plan();
    for (let round = 0, by; round < 2 && (by = b.recovery()); round++) {
      b = new Body(rig, i, data.players[i], p, ball, tLast);
      b.recover = by;
      b.plan();
    }
    return b;
  });
  return { point: p, ball, bodies, start: p.start, end: p.end };
}
