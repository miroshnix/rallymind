"""The body fit cleaned up as one motion, the way motion capture is cleaned: every video frame is
solved together, so that
  * the joints move smoothly: each point's and each turn's second difference from one frame to the
    next is held small (a frame-by-frame fit jitters, mostly along the camera's line of sight, which
    the long lens hardly measures);
  * every joint stays inside a trained athlete's range (joints.py): the spine, neck, shoulder
    girdles, hips, knees, shoulders and elbows; an almost straight limb keeps its turn near neutral,
    since the image cannot say which way it bends;
  * the legs never go into each other, and the forearms stay out of the trunk;
  * a knee or ankle hidden behind the other leg, which Vision then puts onto the other leg's, counts
    for little in the image and stays behind that leg;
  * the free arm stays almost straight after the toss while it swings back behind the trunk, and
    bends only once it has come round (ARM_L_STRAIGHT): the video shows it straight as it turns away
    from the camera (both its halves shorten alike), and while the trunk hides it Vision puts its
    elbow and wrist onto the racket arm, so those frames' points are left out (ARM_L_HIDDEN) and the
    arm is kept where the camera cannot see it: farther than the trunk and inside its outline; bent,
    it then hangs beside the hip, not with the hand on the back (ARM_L_SIDE);
while Vision's 2D joints still hold the motion to the video, and everything fit3d.py and
fit_recovery.py know (bone lengths, the floor, planted feet, the table, the ball on the palm, the
racket at the ball) still holds.

  python3 -I scripts/mocap/clean3d.py WORK_DIR
reads WORK_DIR/fit3d.json as fit_recovery.py leaves it (kept as fit3d_recovered.json, which a
second run starts from again) and Vision's joints, and writes WORK_DIR/fit3d.json
"""
import json
import math
import multiprocessing
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools  # noqa: E402
import fit3d as F  # noqa: E402
import joints  # noqa: E402
from fit_report import LEG_R, segment_gap  # noqa: E402

# how large a point's second difference from frame to frame may be, m (1/120.55 s apart, 1 mm is
# an acceleration of 15 m/s^2): set so that the motion keeps what is slower than about 5 Hz in the
# trunk and 10 Hz in the limbs and loses the jitter above
SMOOTH = {"root": 0.0005, "hip_L": 0.0005, "hip_R": 0.0005, "spine03": 0.0005, "shoulder_L": 0.0006,
          "shoulder_R": 0.0006, "head_c": 0.0006, "nose": 0.0007, "knee_L": 0.0009, "knee_R": 0.0009,
          "ankle_L": 0.0015, "ankle_R": 0.0015, "elbow_L": 0.0012, "elbow_R": 0.0012,
          "wrist_L": 0.0016, "wrist_R": 0.0016}
SWING = range(108, 152)               # the racket arm's swing and follow-through: it may move fast here
SMOOTH_SWING = {"elbow_R": 0.003, "wrist_R": 0.0045, "shoulder_R": 0.001}
# the turns' second differences, radians: pelvis, thorax, head (each of three), the girdles' four
SMOOTH_TURN = np.radians([0.2] * 3 + [0.25] * 3 + [0.4] * 3 + [0.3] * 4)
SIG_LIMIT = 1.0                       # degrees past a joint's limit
SIG_STRAIGHT = 1.0                    # degrees under a limb's least bend
ELBOW_MIN, KNEE_MIN = 8.0, 4.0        # an arm or leg is never quite locked
SIG_NEUTRAL = 40.0                    # an almost straight limb's turn, degrees from neutral
SIG_TOUCH = 0.003                     # m of one body part inside another
SIG_BEHIND = 0.005
BEHIND = 0.09                         # a hidden knee or ankle is at least this much farther than the one in front of it
SIG_ANCHOR = 0.08                     # m: the cleanup may move a point this far from the fit it starts from
TRUNK_R, ARM_R = 0.10, 0.04           # the trunk as a capsule from the hips to the shoulders, the forearm's radius
HIDDEN_PX, HIDDEN_CONF, HIDDEN_GAP = 45.0, 0.65, 0.12
# the free arm after the toss: the most its elbow bends, degrees, from frame to frame (linear
# between), and the frames where the trunk hides it and Vision's left elbow and wrist are the racket
# arm's; over ARM_L_FREE the start fit's left arm (bent where it was straight) holds it only loosely
ARM_L_STRAIGHT = ((96, 12.0), (160, 12.0), (176, 30.0), (192, 60.0), (200, 150.0))
ARM_L_HIDDEN = range(138, 160)
ARM_L_FREE = range(116, 186)
SIG_ARM_L, SIG_ANCHOR_FREE = 2.0, 0.30
# which way it turns: away from the camera (the image cannot tell a straight arm turned toward the
# camera from one turned away), and while hidden, behind the trunk as the camera sees it
ARM_L_AWAY, AWAY_MIN = range(122, 160), 0.10
SIG_AWAY, TORSO_HALF, SIG_TORSO_PX = 0.01, 0.17, 10.0
# once it has come round and bends, it hangs beside his hip as the video shows it from behind him,
# not with the hand on his back: the camera there cannot tell the two apart (they differ along its
# ray), and the hand on the back takes the shoulder turned far in; the wrist is kept at most BACK_MAX
# behind the hips' centre, along the way the pelvis faces
ARM_L_SIDE, BACK_MAX, SIG_BACK = range(178, 10000), 0.05, 0.01
ANCHORED = ("root", "elbow_L", "wrist_L", "elbow_R", "wrist_R", "knee_L", "ankle_L", "knee_R", "ankle_R")
POINTS_SMOOTHED = list(SMOOTH)


def load(work):
    rec = os.path.join(work, "fit3d_recovered.json")
    cur = os.path.join(work, "fit3d.json")
    if "clean" not in json.load(open(cur)):
        shutil.copyfile(cur, rec)
    return json.load(open(rec))


def arm_l_most(k):
    """The most the free arm's elbow may bend in frame k, degrees (None: no bound)."""
    pts = ARM_L_STRAIGHT
    if k < pts[0][0] or k > pts[-1][0]:
        return None
    for (a, va), (b, vb) in zip(pts, pts[1:]):
        if a <= k <= b:
            return va + (vb - va) * (k - a) / (b - a)
    return None


def hidden_joints(b2):
    """[(frame, hidden point, the point in front of it)]: a leg's knee or ankle Vision put almost
    onto the other leg's, with less confidence than that one: it is behind the other leg."""
    out = []
    for k, b in enumerate(b2):
        for j, pt in (("leg_joint", "knee"), ("foot_joint", "ankle")):
            l, r = b.get("left_" + j), b.get("right_" + j)
            if not (l and r) or math.hypot(l[0] - r[0], l[1] - r[1]) > HIDDEN_PX:
                continue
            if l[2] < HIDDEN_CONF and r[2] - l[2] > HIDDEN_GAP:
                out.append((k, pt + "_L", pt + "_R"))
            elif r[2] < HIDDEN_CONF and l[2] - r[2] > HIDDEN_GAP:
                out.append((k, pt + "_R", pt + "_L"))
    return out


class Problem:
    def __init__(self, work):
        self.work = work
        self.rig = F.Rig(os.path.join(work, "rig_rest.json"))
        self.rest = joints.rest_points(self.rig.H)
        track = camtools.Track(os.path.join(work, "camera.json"))
        full = {f["i"]: f for f in json.load(open(os.path.join(work, "kp_full.json")))["frames"]}
        masked = {f["i"]: f for f in json.load(open(os.path.join(work, "kp_masked.json")))["frames"]}
        self.fit = load(work)
        n = self.n = self.fit["n"]
        b2 = [F.player_2d(full[i]) for i in range(n)]
        self.hidden = hidden_joints(b2)
        hid = {}
        for k, h, front in self.hidden:
            hid.setdefault(k, []).append((h, front))
        self.frames = []
        for i in range(n):
            obs = []
            for key, (pt, wt) in F.OBS2D.items():
                p = b2[i].get(key)
                if i in ARM_L_HIDDEN and pt in ("elbow_L", "wrist_L"):
                    continue
                if p and p[2] > 0.15:
                    w = wt * p[2] * (0.03 if any(h == pt for h, _ in hid.get(i, ())) else 1.0)
                    obs.append((pt, np.array(p[:2], float), w))
            dist = float(np.linalg.norm(track.C[i] - np.array([-0.9, -1.2, 0.7])))
            depth, dw = F.vision_depths(masked.get(i, {}), track.F[i] / dist)
            for h, _ in hid.get(i, ()):
                depth.pop(h, None)
            if i in ARM_L_FREE:
                depth.pop("elbow_L", None)
                depth.pop("wrist_L", None)
            fr = F.Frame(i, track, obs, depth, dw)
            fr.behind = hid.get(i, [])
            fr.anchor = {p: np.array(self.fit["frames"][i]["points"][p]) for p in ANCHORED}
            fr.anchor_sig = {p: SIG_ANCHOR_FREE if i in ARM_L_FREE and p in ("elbow_L", "wrist_L") else SIG_ANCHOR
                             for p in ANCHORED}
            fr.arm_l_most = arm_l_most(i)
            self.frames.append(fr)
        for s in "LR":
            for a, b, A in self.fit["planted"][s]:
                for i in range(a, b + 1):
                    self.frames[i].flat += ("ankle_" + s,)
                    self.frames[i].plant["ankle_" + s] = np.array(A)
        cpath = os.path.join(work, "contact.json")
        if os.path.exists(cpath):
            c = json.load(open(cpath))
            for i in (int(np.floor(c["frame"])), int(np.ceil(c["frame"]))):
                self.frames[i].reach.append(("wrist_R", np.array(c["point"]), c["reach"], 0.03))
        self.x = np.array([f["theta"] for f in self.fit["frames"]], float)
        # the smoothness rows' scale, frame by frame
        self.sig = np.array([[SMOOTH_SWING.get(p, SMOOTH[p]) if k in SWING else SMOOTH[p]
                              for p in POINTS_SMOOTHED for _ in range(3)] for k in range(n)])

    # ---- one frame -----------------------------------------------------------------------------
    def frame_residuals(self, k, th):
        fr, rig = self.frames[k], self.rig
        r = [F.residuals(rig, fr, th)]
        P = F.points(rig, th)
        u = F.unpack(th)
        a = joints.angles(P, u["Rp"], u["Rt"], u["Rh"], u["gir"], self.rest)
        lim = []
        for name, v in a.items():
            if "_w_" in name:
                continue
            base = name[:-2] if name.endswith(("_L", "_R")) else name
            if base in joints.LIMITS:
                lo, hi = joints.LIMITS[base]
                w = a[base + "_w_" + name[-1]] if base in ("hip_rot", "shoulder_rot") else 1.0
                lim.append(w * max(0.0, lo - v, v - hi) / SIG_LIMIT)
        if fr.arm_l_most is not None:
            lim.append(max(0.0, a["elbow_flex_L"] - fr.arm_l_most) / SIG_ARM_L)
        for s in "LR":
            lim.append(max(0.0, ELBOW_MIN - a["elbow_flex_" + s]) / SIG_STRAIGHT)
            lim.append(max(0.0, KNEE_MIN - a["knee_flex_" + s]) / SIG_STRAIGHT)
            lim.append((1.0 - a["shoulder_rot_w_" + s]) * a["shoulder_rot_" + s] / SIG_NEUTRAL)
            lim.append((1.0 - a["hip_rot_w_" + s]) * a["hip_rot_" + s] / SIG_NEUTRAL)
        r.append(np.array(lim))
        # the legs clear of each other, the forearms clear of the trunk
        seg = {"thigh_L": (P["hip_L"], P["knee_L"]), "shin_L": (P["knee_L"], P["ankle_L"]),
               "thigh_R": (P["hip_R"], P["knee_R"]), "shin_R": (P["knee_R"], P["ankle_R"])}
        touch = []
        for sa in ("thigh_L", "shin_L"):
            for sb in ("thigh_R", "shin_R"):
                d = segment_gap(*seg[sa], *seg[sb])[0]
                touch.append(max(0.0, LEG_R[sa[:-2]] + LEG_R[sb[:-2]] - d) / SIG_TOUCH)
        lo_t = P["mid_hips"] + 0.12 * (P["mid_shoulders"] - P["mid_hips"])
        for s in "LR":
            d = segment_gap(P["elbow_" + s], P["wrist_" + s], lo_t, P["mid_shoulders"])[0]
            touch.append(max(0.0, TRUNK_R + ARM_R - d) / SIG_TOUCH)
        r.append(np.array(touch))
        # a hidden joint behind the one in front of it
        beh = [max(0.0, (P[front] - fr.C) @ fr.w + BEHIND - (P[h] - fr.C) @ fr.w) / SIG_BEHIND for h, front in fr.behind]
        # the free arm turned away from the camera, and hidden behind the trunk while the trunk hides it
        if k in ARM_L_AWAY:
            beh.append(max(0.0, AWAY_MIN - (P["wrist_L"] - P["shoulder_L"]) @ fr.w) / SIG_AWAY)
        if k in ARM_L_HIDDEN:
            dt = (P["spine03"] - fr.C) @ fr.w
            a2, b2 = fr.project(P["mid_hips"]), fr.project(P["neck01"])
            r_px = TORSO_HALF * fr.f / dt
            for pt, extra in (("elbow_L", 0.0), ("wrist_L", 0.03)):
                beh.append(max(0.0, dt + extra - (P[pt] - fr.C) @ fr.w) / SIG_AWAY)
                q = fr.project(P[pt])
                t = min(1.0, max(0.0, (q - a2) @ (b2 - a2) / ((b2 - a2) @ (b2 - a2))))
                beh.append(max(0.0, np.linalg.norm(q - a2 - t * (b2 - a2)) - r_px) / SIG_TORSO_PX)
        if k in ARM_L_SIDE:
            fwd = u["Rp"] @ np.array([0.0, 1.0, 0.0])
            fwd[2] = 0.0
            fwd /= np.linalg.norm(fwd)
            beh.append(max(0.0, -(P["wrist_L"] - P["mid_hips"]) @ fwd - BACK_MAX) / SIG_BACK)
        r.append(np.array(beh))
        r.append(np.concatenate([(P[p] - fr.anchor[p]) / fr.anchor_sig[p] for p in ANCHORED]))
        return np.concatenate(r), P

    def frame_jacobian(self, k, th, irls=None):
        """The frame's residuals, their Jacobian, the smoothed points and theirs (with the turns)."""
        if irls is not None:
            self.frames[k].irls = irls
        r0, P0 = self.frame_residuals(k, th)
        g0 = np.concatenate([P0[p] for p in POINTS_SMOOTHED])
        J = np.empty((len(r0), 40))
        G = np.zeros((len(g0) + 13, 40))
        for j in range(40):
            t = th.copy()
            t[j] += 1e-6
            r1, P1 = self.frame_residuals(k, t)
            J[:, j] = (r1 - r0) / 1e-6
            G[:len(g0), j] = (np.concatenate([P1[p] for p in POINTS_SMOOTHED]) - g0) / 1e-6
        G[len(g0):, 3:16] = np.eye(13)
        return r0, J, np.concatenate([g0, th[3:16]]), G

    # ---- the whole motion -------------------------------------------------------------------------
    def smooth_rows(self, k, g):
        """The second difference centred on frame k, scaled, and each row's scale."""
        s = np.concatenate([1.0 / self.sig[k], 1.0 / SMOOTH_TURN])
        return (g[k - 1] - 2 * g[k] + g[k + 1]) * s, s

    def cost(self, x, irls):
        rs = [self.frame_residuals(k, x[k])[0] for k in range(self.n)]
        g = [np.concatenate([np.concatenate([F.points(self.rig, x[k])[p] for p in POINTS_SMOOTHED]), x[k][3:16]]) for k in range(self.n)]
        c_frames = sum(float(r @ r) for r in rs)
        c_smooth = sum(float(v @ v) for v in (self.smooth_rows(k, g)[0] for k in range(1, self.n - 1)))
        return c_frames + c_smooth, c_frames, c_smooth


def banded_solve(Ad, A1, A2, b):
    """Solve the symmetric positive block-banded system (diagonal blocks Ad[k], A1[k] = A[k, k+1],
    A2[k] = A[k, k+2]) for b, by block Cholesky."""
    n = len(Ad)
    L0, L1, L2 = [None] * n, [None] * n, [None] * n      # L[k,k], L[k,k-1], L[k,k-2]
    for k in range(n):
        if k >= 2:
            L2[k] = np.linalg.solve(L0[k - 2], A2[k - 2]).T
        if k >= 1:
            M = A1[k - 1].T.copy()
            if k >= 2:
                M -= L2[k] @ L1[k - 1].T
            L1[k] = np.linalg.solve(L0[k - 1], M.T).T
        S = Ad[k].copy()
        if k >= 1:
            S -= L1[k] @ L1[k].T
        if k >= 2:
            S -= L2[k] @ L2[k].T
        L0[k] = np.linalg.cholesky(S)
    y = [None] * n
    for k in range(n):
        v = b[k].copy()
        if k >= 1:
            v -= L1[k] @ y[k - 1]
        if k >= 2:
            v -= L2[k] @ y[k - 2]
        y[k] = np.linalg.solve(L0[k], v)
    x = [None] * n
    for k in range(n - 1, -1, -1):
        v = y[k].copy()
        if k + 1 < n:
            v -= L1[k + 1].T @ x[k + 1]
        if k + 2 < n:
            v -= L2[k + 2].T @ x[k + 2]
        x[k] = np.linalg.solve(L0[k].T, v)
    return np.array(x)


PROBLEM = None


def _jac(args):
    k, th, irls = args
    return PROBLEM.frame_jacobian(k, th, irls)


def _res(args):
    k, th, irls = args
    PROBLEM.frames[k].irls = irls
    r, P = PROBLEM.frame_residuals(k, th)
    return r, np.concatenate([np.concatenate([P[p] for p in POINTS_SMOOTHED]), th[3:16]])


def solve(pb, pool, iters=25, rounds=3):
    n = pb.n
    x = pb.x.copy()
    irls = [fr.irls.copy() for fr in pb.frames]
    for rnd in range(rounds):
        lam = 1e-3

        def evaluate(xx):
            out = pool.map(_res, [(k, xx[k], irls[k]) for k in range(n)])
            rs, g = [o[0] for o in out], [o[1] for o in out]
            c = sum(float(r @ r) for r in rs) + sum(float(v @ v) for v in (pb.smooth_rows(k, g)[0] for k in range(1, n - 1)))
            return c, rs, g
        cost, _, _ = evaluate(x)
        for it in range(iters):
            t0 = time.time()
            out = pool.map(_jac, [(k, x[k], irls[k]) for k in range(n)])
            Ad = [o[1].T @ o[1] for o in out]
            bvec = [o[1].T @ o[0] for o in out]
            A1 = [np.zeros((40, 40)) for _ in range(n)]
            A2 = [np.zeros((40, 40)) for _ in range(n)]
            g = [o[2] for o in out]
            G = [o[3] for o in out]
            for k in range(1, n - 1):
                s, sc = pb.smooth_rows(k, g)
                B = [c * (sc[:, None] * G[j]) for c, j in ((1.0, k - 1), (-2.0, k), (1.0, k + 1))]
                idx = (k - 1, k, k + 1)
                for a in range(3):
                    bvec[idx[a]] = bvec[idx[a]] + B[a].T @ s
                    for b_ in range(a, 3):
                        M = B[a].T @ B[b_]
                        if a == b_:
                            Ad[idx[a]] = Ad[idx[a]] + M
                        elif b_ - a == 1:
                            A1[idx[a]] = A1[idx[a]] + M
                        else:
                            A2[idx[a]] = A2[idx[a]] + M
            improved = False
            while lam < 1e8:
                Ads = [A + lam * np.diag(np.diag(A)) + 1e-9 * np.eye(40) for A in Ad]
                step = banded_solve(Ads, A1, A2, [-v for v in bvec])
                xn = x + step
                cn, _, _ = evaluate(xn)
                if cn < cost:
                    rel = (cost - cn) / cost
                    x, cost, lam = xn, cn, max(lam / 3, 1e-7)
                    improved = True
                    break
                lam *= 6
            print("  round %d step %2d: cost %.1f (%.1f s)%s" % (rnd + 1, it + 1, cost, time.time() - t0, "" if improved else ", no better step"), flush=True)
            if not improved or rel < 2e-5:
                break
        # the 2D joints' weights from how far they are off now
        for k, fr in enumerate(pb.frames):
            P = F.points(pb.rig, x[k])
            e = np.array([np.linalg.norm(fr.project(P[pt]) - uv) for pt, uv, _ in fr.obs])
            irls[k] = 1.0 / np.sqrt(np.sqrt(1.0 + (e / F.CAUCHY_PX) ** 2))
            fr.irls = irls[k]
    return x


def main():
    global PROBLEM
    work = sys.argv[1]
    pb = PROBLEM = Problem(work)
    print("hidden behind the other leg:", ", ".join("%d %s" % (k, h) for k, h, _ in pb.hidden) or "none")
    t0 = time.time()
    with multiprocessing.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        x = solve(pb, pool)
    print("solved in %.0f s" % (time.time() - t0))
    out = dict(pb.fit)
    frames = []
    for k in range(pb.n):
        P = F.points(pb.rig, x[k])
        fr = pb.frames[k]
        frames.append({"i": k, "theta": x[k].tolist(), "points": {p: np.round(v, 5).tolist() for p, v in P.items()},
                       "err2d": {pt: float(np.linalg.norm(fr.project(P[pt]) - uv)) for pt, uv, _ in fr.obs}})
    out["frames"] = frames
    out["clean"] = {"hidden": [(k, h, f) for k, h, f in pb.hidden],
                    "why": "every frame solved together: smooth, inside the joints' ranges, legs clear of each other, "
                           "the free arm straight while it swings back behind the trunk"}
    path = os.path.join(work, "fit3d.json")
    json.dump(out, open(path, "w"))
    print("wrote", path)


if __name__ == "__main__":
    main()
