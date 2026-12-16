"""The racket hand's turn in every frame: the hand's rotation from rest (as anim.py's solve_arm takes
it, D_hand), the racket gripped as the topspin project grips it (05_grip.py, dumped to
grip_rest.json) but turned about its handle by ROLL_DEG and in its own plane by YAW_DEG (Fan's
serving grip, GRIP: what fits the whole clip best), at the wrist the body fit found. It answers:

  * the black rubber's ellipse where racket_track.py found it (Fan's forehand, black, faces the
    camera until the backswing): its centre, its half axes and their angle;
  * the marks read off the frames by eye (racket_marks.json): the blade's tip, the ends of its
    head where it is edge-on, which rubber shows;
  * at contact the ball (ball3d.py) lies on the forehand rubber;
  * a wrist that bends no more than a wrist does, and turns smoothly from frame to frame;
  * the racket out of the table.

Fan serves with a pinch grip: his thumb along the forehand rubber and his forefinger on the
backhand pinch the blade at its throat (PINCH), the other fingers off the handle. Every turn of the
racket in his hand is about that pinch: the serving grip (ROLL_DEG about the handle, YAW_DEG in the
racket's plane), the pivot in his fingers in the forward swing (PIVOT degrees more between frames
FROM and TO: the contact frames cannot be met within a wrist's range otherwise), and the regrip after
the serve, back to the rally grip between frames R_FROM and R_TO (the video shows it there). Every
frame's turn is solved at last with all the others, the change of the racket's turn from frame to
frame held small, and the racket never goes into the table (the long lens cannot tell whether the
hanging blade is over the table or short of it).

  python3 -I scripts/mocap/racket3d.py VIDEO_DIR [ROLL_DEG] [OUT.json] [YAW_DEG] [PIVOT:FROM:TO] [R_FROM:R_TO]
writes VIDEO_DIR/work/racket3d.json
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402
from fit3d import rot, log, TABLE  # noqa: E402

# Fan's serving grip from the topspin grip, degrees, about the pinch: rolled about the handle, turned
# in the racket's plane, pivoting in his fingers by pivot[0] more between video frames pivot[1] and
# pivot[2], and turned back to the rally grip between frames regrip[0] and regrip[1]
GRIP = {"roll": 75.0, "yaw": -40.0, "pivot": (25.0, 130.0, 140.0), "regrip": (160.0, 188.0)}
HEAD_C, HW, HH, EXP = 0.178, 0.0755, 0.0790, 2.35
PINCH = np.array([0.0, 0.095, 0.0])     # where the thumb and forefinger pinch the blade (racket frame)
TIP = np.array([0, HEAD_C + HH, 0])
THROAT = np.array([0, HEAD_C - HH, 0])
CENTRE = np.array([0, HEAD_C, 0])
R_BALL = 0.020
RUBBER = 0.0069                 # the forehand rubber's face over the blade's middle plane
SIG_CONTACT, SWEET = 0.003, 0.05
SIG_TIP = 12.0          # px, a mark read by eye
SIG_ELL_C, SIG_ELL_AX = 6.0, 5.0
BLUR = 4.0              # px: racket_track.py's blob takes in the head's blurred edge
# the wrist's ranges, degrees: a forearm turns about 90 degrees each way from thumb up, a wrist bends
# about 75 forward and 70 back, 35 toward the little finger and 25 toward the thumb
LIMITS = {"pron": (-90.0, 90.0), "flex": (-70.0, 75.0), "dev": (-35.0, 25.0)}
SIG_LIMIT = 1.5         # degrees past a limit
FAST = range(118, 152)  # the swing and its follow-through: the racket turns fast here
# the whole sequence's last pass: how much the racket's turn per frame may change from one frame to
# the next, degrees, in the swing and elsewhere (a frame-by-frame fit jumps where a blade seen
# edge-on reads either way)
TURN_CHANGE = {"fast": 8.0, "slow": 1.5}
CLEAR, SIG_TABLE = 0.010, 0.003   # m: the racket stays this far out of the table (the rig reaches the fit to a few mm)


def grip_at(i, g):
    """The racket's turn in the fingers at video frame i (may be fractional): (roll, yaw), degrees."""
    def ss(a, b):
        t = min(1.0, max(0.0, (i - a) / (b - a)))
        return t * t * (3 - 2 * t)
    a, f0, f1 = g["pivot"]
    back = 1.0 - ss(*g["regrip"])
    return g["roll"] * back, (g["yaw"] + a * ss(f0, f1)) * back


def racket_points():
    """Points on the racket (its own frame): the head's outline on both rubbers and the handle's edges."""
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    c, s_ = np.cos(t), np.sin(t)
    x = HW * np.sign(c) * np.abs(c) ** (2 / EXP)
    y = HEAD_C + HH * np.sign(s_) * np.abs(s_) ** (2 / EXP)
    pts = [np.stack([x, y, np.full_like(x, z)], 1) for z in (-0.0075, 0.0075)]
    yy = np.linspace(0, 0.1, 11)
    for hx, hz in ((-0.0125, -0.0115), (0.0125, -0.0115), (-0.0125, 0.0115), (0.0125, 0.0115)):
        pts.append(np.stack([np.full_like(yy, hx), yy, np.full_like(yy, hz)], 1))
    return np.concatenate(pts)


RACKET_PTS = racket_points()


def racket_sdf(Q):
    """How far points (racket frame, rows) are from the racket's surface, negative inside: the blade
    with its rubbers (a slab inside the head's outline) and the handle (a box from the butt to the
    throat)."""
    s = ((np.abs(Q[:, 0]) / HW) ** EXP + (np.abs(Q[:, 1] - HEAD_C) / HH) ** EXP) ** (1.0 / EXP)
    d_in, d_z = (s - 1.0) * 0.077, np.abs(Q[:, 2]) - 0.0069
    blade = np.where((d_in <= 0) & (d_z <= 0), np.maximum(d_in, d_z),
                     np.hypot(np.maximum(d_in, 0.0), np.maximum(d_z, 0.0)))
    d = np.abs(Q - [0.0, 0.05, 0.0]) - [0.0125, 0.05, 0.0115]
    out = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    handle = np.where(out > 0, out, d.max(1))
    return np.minimum(blade, handle)


def table_depths(Pw):
    """How far each world point is inside the table (its top and what is under it), CLEAR included."""
    hx, hy, top = TABLE
    ins = np.minimum(np.minimum(hx + CLEAR - np.abs(Pw[:, 0]), hy + CLEAR - np.abs(Pw[:, 1])), top + CLEAR - Pw[:, 2])
    return np.maximum(ins, 0.0) * (Pw[:, 2] > 0.0)


def outline(n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = HW * np.sign(c) * np.abs(c) ** (2 / EXP)
    y = HH * np.sign(s) * np.abs(s) ** (2 / EXP)
    return np.stack([x, HEAD_C + y, np.zeros_like(x)], 1)


OUTLINE = outline()


def rot_frames(a0, b0, a1, b1):
    """The rotation taking the frame (a0, b0, a0 x b0) to (a1, b1, a1 x b1)."""
    def frame(a, b):
        a = a / np.linalg.norm(a)
        b = b - a * (a @ b)
        b /= np.linalg.norm(b)
        return np.stack([a, b, np.cross(a, b)], 1)
    return frame(a1, b1) @ frame(a0, b0).T


class Model:
    def __init__(self, grip):
        M = np.array(grip["racket_rest"])
        self.Rr, self.tr = M[:3, :3], M[:3, 3]
        self.W0 = np.array(grip["wrist"])
        # the pinch in the hand at rest, from the wrist: every turn of the racket in the fingers
        # (in_hand) leaves it where the topspin grip has the throat
        self.pc = self.Rr @ PINCH + self.tr - self.W0
        self.E0, self.S0 = np.array(grip["elbow"]), np.array(grip["shoulder"])
        self.fr0 = (self.W0 - self.E0) / np.linalg.norm(self.W0 - self.E0)
        ur = (self.E0 - self.S0) / np.linalg.norm(self.E0 - self.S0)
        self.hr0 = np.cross(ur, self.fr0)
        self.hr0 /= np.linalg.norm(self.hr0)
        self.tau0 = grip["neutral_tau"]["R"]
        w, x, y, z = grip["wrist_rot"]
        Rw = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                       [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                       [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        ex, ez = Rw[:, 0], Rw[:, 2]
        ey = np.cross(ez, ex)
        self.B = np.stack([ex, ey / np.linalg.norm(ey), ez], 1)   # the wrist's rest axes: x (deviation), y ~ forearm (twist), z (flexion)

    def hand_clear(self, hand, RC, near=0.03):
        """How far the racket held as RC keeps out of the hand's own volume (hand_rest.json: the palm,
        the thumb's base, the wrist), metres, negative where it goes in; the hand's points within
        `near` of the pinch are where the thumb and forefinger hold it, and do not count."""
        P, r = hand
        pw = self.W0 + self.pc
        keep = np.linalg.norm(P - pw, axis=1) > near
        Q = (P[keep] - pw) @ RC + PINCH          # RC.T @ (p - pinch), row by row
        return float((racket_sdf(Q) - r[keep]).min())

    def in_hand(self, roll_deg, yaw_deg):
        """The racket's turn at rest with the grip rolled about its handle by roll_deg and turned in its
        own plane by yaw_deg (the head further down the fingers or up toward the thumb)."""
        c, s_ = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        return self.Rr @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])

    def pts(self, D, W, X, RC):
        """Racket points X (its own frame) in the world for the hand turned by D (a 3x3) at wrist W,
        the racket held as RC (in_hand), turned about the pinch."""
        return W + (D @ (RC @ (X - PINCH).T + self.pc[:, None])).T

    def normal(self, D, RC):
        return D @ RC[:, 2]               # the forehand rubber's outward normal (Fan's black one)

    def wrist_angles(self, D, S, E, W):
        """The hand against the forearm as solve_arm builds it: D_hand = D_f0 @ twist(fr, tau) @
        flex(z, fl) @ dev(x, dv), with pronation = NEUTRAL_TAU - tau. Degrees (pron, flex, dev)."""
        f = (W - E) / np.linalg.norm(W - E)
        u = (E - S) / np.linalg.norm(E - S)
        h = np.cross(u, f)
        if np.linalg.norm(h) < 1e-6:
            h = self.hr0
        D_f0 = rot_frames(self.fr0, self.hr0, f, h)
        Q = D_f0.T @ D
        L = self.B.T @ Q @ self.B
        fl = math.asin(max(-1.0, min(1.0, L[1, 0])))
        dv = math.atan2(-L[1, 2], L[1, 1])
        tau = math.atan2(-L[2, 0], L[0, 0])
        return self.tau0 - math.degrees(tau), math.degrees(fl), math.degrees(dv)


def quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = np.zeros(4)
    q[1 + i] = s / 4
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def ellipse_of(P2):
    m = P2.mean(0)
    C = np.cov((P2 - m).T, bias=True)
    ev, evec = np.linalg.eigh(C)
    return m, math.sqrt(2 * max(ev[1], 1e-9)), math.sqrt(2 * max(ev[0], 1e-9)), evec[:, 1]


def whole_sequence(RV, frame_res, n, iters=12, pair=None):
    """Every frame's turn solved together: each frame's own terms, the change of the racket's turn
    per frame (its angular velocity, in the world) from one frame to the next held small, and
    `pair` = (k, rows(x_k, x_k+1)): terms on two frames together (the ball on the rubber between them)."""
    x = np.array(RV, float)

    def smooth_rows(x):
        R = [rot(v) for v in x]
        out = []
        for k in range(1, n - 1):
            sig = math.radians(TURN_CHANGE["fast" if k in FAST else "slow"])
            out.append((log(R[k + 1] @ R[k].T) - log(R[k] @ R[k - 1].T)) / sig)
        return out

    def cost(x):
        c = sum(float(r @ r) for r in (frame_res(i, x[i]) for i in range(n))) + sum(float(r @ r) for r in smooth_rows(x))
        if pair is not None:
            r = pair[1](x[pair[0]], x[pair[0] + 1])
            c += float(r @ r)
        return c
    c0 = cost(x)
    lam = 1e-3
    for _ in range(iters):
        A = np.zeros((3 * n, 3 * n))
        g = np.zeros(3 * n)
        for i in range(n):
            r0 = frame_res(i, x[i])
            J = np.empty((len(r0), 3))
            for j in range(3):
                d = np.zeros(3)
                d[j] = 1e-6
                J[:, j] = (frame_res(i, x[i] + d) - r0) / 1e-6
            A[3 * i:3 * i + 3, 3 * i:3 * i + 3] += J.T @ J
            g[3 * i:3 * i + 3] += J.T @ r0
        S0 = smooth_rows(x)
        for k in range(1, n - 1):
            sig = math.radians(TURN_CHANGE["fast" if k in FAST else "slow"])
            R = {m: rot(x[m]) for m in (k - 1, k, k + 1)}
            blocks = []
            for m in (k - 1, k, k + 1):
                Jm = np.empty((3, 3))
                for j in range(3):
                    d = np.zeros(3)
                    d[j] = 1e-6
                    Rm = dict(R)
                    Rm[m] = rot(x[m] + d)
                    v = (log(Rm[k + 1] @ Rm[k].T) - log(Rm[k] @ Rm[k - 1].T)) / sig
                    Jm[:, j] = (v - S0[k - 1]) / 1e-6
                blocks.append((m, Jm))
            for m, Jm in blocks:
                g[3 * m:3 * m + 3] += Jm.T @ S0[k - 1]
                for m2, Jm2 in blocks:
                    A[3 * m:3 * m + 3, 3 * m2:3 * m2 + 3] += Jm.T @ Jm2
        if pair is not None:
            k, rows = pair
            r0 = rows(x[k], x[k + 1])
            blocks = []
            for m in (k, k + 1):
                Jm = np.empty((len(r0), 3))
                for j in range(3):
                    d = np.zeros(3)
                    d[j] = 1e-6
                    xs = [x[k], x[k + 1]]
                    xs[m - k] = xs[m - k] + d
                    Jm[:, j] = (rows(*xs) - r0) / 1e-6
                blocks.append((m, Jm))
            for m, Jm in blocks:
                g[3 * m:3 * m + 3] += Jm.T @ r0
                for m2, Jm2 in blocks:
                    A[3 * m:3 * m + 3, 3 * m2:3 * m2 + 3] += Jm.T @ Jm2
        while lam < 1e8:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-9 * np.eye(3 * n), -g)
            xn = x + step.reshape(n, 3)
            cn = cost(xn)
            if cn < c0:
                done = (c0 - cn) / c0 < 1e-5
                x, c0, lam = xn, cn, max(lam / 3, 1e-7)
                break
            lam *= 6
        else:
            break
        if done:
            break
    print("whole sequence: cost %.0f" % c0, flush=True)
    return [v for v in x]


def main():
    video = sys.argv[1]
    roll = float(sys.argv[2]) if len(sys.argv) > 2 else GRIP["roll"]
    work = os.path.join(video, "work")
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(work, "racket3d.json")
    tr = ct.Track(os.path.join(work, "camera.json"))
    fit = json.load(open(os.path.join(work, "fit3d.json")))
    yaw = float(sys.argv[4]) if len(sys.argv) > 4 else GRIP["yaw"]
    pivot = [float(v) for v in sys.argv[5].split(":")] if len(sys.argv) > 5 else list(GRIP["pivot"])
    regrip = [float(v) for v in sys.argv[6].split(":")] if len(sys.argv) > 6 else list(GRIP["regrip"])
    g = {"roll": roll, "yaw": yaw, "pivot": pivot, "regrip": regrip}
    model = Model(json.load(open(os.path.join(work, "grip_rest.json"))))
    hand_path = os.path.join(work, "hand_rest.json")
    hand = None
    if os.path.exists(hand_path):
        hj = json.load(open(hand_path))
        hand = (np.array(hj["points"]), np.array(hj["radii"]))
    auto = json.load(open(os.path.join(work, "racket2d.json")))
    here = os.path.dirname(os.path.abspath(__file__))
    marks = json.load(open(os.path.join(here, "racket_marks.json")))["marks"]
    origins = json.load(open(os.path.join(work, "grid_origins.json")))
    ball = json.load(open(os.path.join(work, "ball3d.json")))
    n = len(fit["frames"])
    S = [np.array(f["points"]["shoulder_R"]) for f in fit["frames"]]
    E = [np.array(f["points"]["elbow_R"]) for f in fit["frames"]]
    W = [np.array(f["points"]["wrist_R"]) for f in fit["frames"]]

    def proj(i, X):
        return tr.project(i, np.atleast_2d(X))

    GRIPS = [grip_at(i, g) for i in range(n)]
    RC = [model.in_hand(*gr) for gr in GRIPS]

    # observations per frame
    obs = [dict() for _ in range(n)]
    for i in range(n):
        a = auto.get(str(i))
        if i <= 98 and a and not a.get("lost") and a["colour"] == "black" and a["a"] < 70 and a["n"] < 9000:
            obs[i]["ellipse"] = (np.array(a["c"]), a["a"] - BLUR, a["b"] - BLUR, math.radians(a["angle"]))
            obs[i]["face"] = "B"
    for m in marks:
        i = m["i"]
        uvW = proj(i, W[i])[0]
        if m["crop"] == "full":         # the whole frame's pixels
            o = np.zeros(2)
        elif m["crop"] == "grid":
            o = np.array(origins[str(i)], float)
        else:
            o = np.array([int(uvW[0]) + 30 - 160, int(uvW[1]) - 10 - 150], float)
        if "tip" in m:
            obs[i]["tip"] = o + np.array(m["tip"], float)
        if "line" in m:
            obs[i]["line"] = [o + np.array(p, float) for p in m["line"]]
        if "face" in m:
            obs[i]["face"] = m["face"]
            obs[i]["kmin"] = m.get("kmin", 0.25)
    fc = ball["contact_frame"]
    Pc = np.array(ball["p_contact"])
    # the rubber pushes the ball the way its velocity changed: the forehand's normal leans that way
    dv = np.array(ball["v_out"]) - np.array(ball["v_in"])
    push = dv / np.linalg.norm(dv)
    # the ball's 3D place at contact is only as good as the depths of the arm and the toss: the racket
    # answers to the image there (the ball lies on the forehand's side of the blade as seen), and the
    # ball is put on the rubber afterwards
    uv_ball = {int(k): np.array(v) for k, v in ball["track"].items()}
    for i in (int(math.floor(fc)), int(math.ceil(fc))):
        obs[i]["push"] = push
        obs[i]["ball_side"] = uv_ball[i]
    print("observed frames: ellipse %d, tip %d, line %d, contact %s" % (
        sum("ellipse" in o for o in obs), sum("tip" in o for o in obs), sum("line" in o for o in obs),
        [i for i in range(n) if "contact" in obs[i]]))

    def residuals(i, rv, nbr, parts=None):
        D = rot(rv)
        r = []

        def put(label, v):
            v = np.atleast_1d(np.asarray(v, float))
            r.extend(v)
            if parts is not None:
                parts[label] = parts.get(label, 0.0) + float(v @ v)

        o = obs[i]
        Rc = RC[i]
        to_cam = tr.C[i] - model.pts(D, W[i], CENTRE[None], Rc)[0]
        to_cam /= np.linalg.norm(to_cam)
        nf = model.normal(D, Rc)
        if "ellipse" in o:
            c, a, b, ang = o["ellipse"]
            P2 = proj(i, model.pts(D, W[i], OUTLINE, Rc))
            m, am, bm, v = ellipse_of(P2)
            put("ellipse centre", (m - c) / SIG_ELL_C)
            put("ellipse size", [(am - a) / SIG_ELL_AX, (bm - b) / SIG_ELL_AX])
            u = np.array([math.cos(ang), math.sin(ang)])
            cross = u[0] * v[1] - u[1] * v[0]
            # the long axis's angle counts as both ellipses are long: a round one's long axis can
            # swap to its short one under the slightest turn
            put("ellipse angle", cross * max(0.0, min(a - b, am - bm)) / 4.0)
        if "tip" in o:
            put("tip", (proj(i, model.pts(D, W[i], TIP[None], Rc))[0] - o["tip"]) / SIG_TIP)
        if "line" in o:
            ends = proj(i, model.pts(D, W[i], np.stack([THROAT, TIP]), Rc))
            p, q = o["line"]
            e1 = np.concatenate([ends[0] - p, ends[1] - q])
            e2 = np.concatenate([ends[0] - q, ends[1] - p])
            put("line", (e1 if e1 @ e1 < e2 @ e2 else e2) / SIG_TIP)
        if "face" in o:
            # Fan's forehand rubber is the black one (Hurricane), his backhand the red: black seen means
            # the forehand faces the camera
            k = nf @ to_cam
            kmin = o.get("kmin", 0.25)
            if o["face"] == "B":
                put("face", max(0.0, kmin - k) / 0.1)
            elif o["face"] == "R":
                put("face", max(0.0, k + kmin) / 0.1)
            else:
                put("face", k / 0.12)
        if "contact" in o:
            X, sig = o["contact"]
            ctr = model.pts(D, W[i], CENTRE[None], Rc)[0]
            d = (X - ctr) @ nf
            put("contact", (d - R_BALL - 0.004) / sig)            # on the forehand rubber
            inplane = (X - ctr) - d * nf
            put("contact", max(0.0, np.linalg.norm(inplane) - 0.05) / sig)
        if "push" in o:
            put("push", max(0.0, 0.4 - nf @ o["push"]) / 0.05)
        if "ball_side" in o:
            P2 = proj(i, model.pts(D, W[i], np.stack([CENTRE, CENTRE + np.array([0, 0, 0.05])]), Rc))
            # the forehand side as seen: the face's normal, carried into the image
            ctr3 = model.pts(D, W[i], CENTRE[None], Rc)[0]
            n2 = proj(i, ctr3 + 0.05 * nf)[0] - P2[0]
            ends = proj(i, model.pts(D, W[i], np.stack([THROAT, TIP]), Rc))
            ax = ends[1] - ends[0]
            ax /= np.linalg.norm(ax)
            side = o["ball_side"] - ends[0]
            side -= ax * (side @ ax)
            perp = n2 - ax * (n2 @ ax)
            # how far the ball's centre lies off the blade's line toward the forehand, against half
            # the ball's radius, both as seen; it counts as the blade is edge-on (|perp| / L, which
            # fades where the blade faces the camera and the image cannot tell its sides apart), and
            # changes smoothly as the ball crosses the blade's line
            ray = ctr3 - tr.C[i]
            e = np.cross(ray, [0.0, 0.0, 1.0])
            L = np.linalg.norm(proj(i, ctr3 + 0.05 * e / np.linalg.norm(e))[0] - P2[0])
            r_px = R_BALL / 0.05 * L
            put("ball side", max(0.0, 0.5 * r_px * np.linalg.norm(perp) - perp @ side) / L / 3.5)
        for name, v, (lo, hi) in zip(LIMITS, model.wrist_angles(D, S[i], E[i], W[i]), LIMITS.values()):
            put(name, max(0.0, lo - v, v - hi) / SIG_LIMIT)
        put("table", table_depths(model.pts(D, W[i], RACKET_PTS, Rc)) / SIG_TABLE)
        if nbr is not None:
            sig = math.radians(10 if i in FAST else 3)
            put("smooth", log(nbr.T @ D) / sig)
        return np.array(r)

    def solve(i, rv0, nbr, iters=30):
        x = np.array(rv0, float)
        rr = residuals(i, x, nbr)
        lam = 1e-2
        for _ in range(iters):
            J = np.empty((len(rr), 3))
            for k in range(3):
                d = np.zeros(3); d[k] = 1e-5
                J[:, k] = (residuals(i, x + d, nbr) - rr) / 1e-5
            A, g = J.T @ J, J.T @ rr
            while True:
                step = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-6 * np.eye(3)), -g)
                r2 = residuals(i, x + step, nbr)
                if r2 @ r2 < rr @ rr:
                    x, rr, lam = x + step, r2, lam * 0.3
                    break
                lam *= 10
                if lam > 1e8:
                    return x, rr
            if np.abs(step).max() < 1e-7:
                break
        return x, rr

    # every observed frame: its best few turns from a search over all turns, then the sequence of
    # them that turns least from frame to frame (the frames read are ambiguous: a blade seen edge-on
    # can face either way, a tip can point toward the camera or away)
    rng = np.random.default_rng(1)
    q = rng.normal(size=(600, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    samples = [2 * math.atan2(np.linalg.norm(v[1:]), v[0]) * v[1:] / max(1e-9, np.linalg.norm(v[1:])) for v in q]
    seen = [i for i in range(n) if obs[i]]
    cands = {}
    for i in seen:
        scored = sorted(((float(residuals(i, x, None) @ residuals(i, x, None)), k) for k, x in enumerate(samples)))[:14]
        found = []
        for _, k in scored:
            x, rr = solve(i, samples[k], None)
            c = float(rr @ rr)
            if all(np.linalg.norm(log(rot(x).T @ rot(y))) > math.radians(15) for y, _ in found):
                found.append((x, c))
        found.sort(key=lambda t: t[1])
        cands[i] = found[:6]
    # Viterbi over the observed frames
    cost = {seen[0]: [c for _, c in cands[seen[0]]]}
    back = {}
    for a_, b_ in zip(seen[:-1], seen[1:]):
        sig = math.radians(10 if any(k in FAST for k in range(a_, b_ + 1)) else 3) * math.sqrt(b_ - a_)
        cost[b_], back[b_] = [], []
        for x, c in cands[b_]:
            best = min(range(len(cands[a_])), key=lambda k: cost[a_][k] + (np.linalg.norm(log(rot(cands[a_][k][0]).T @ rot(x))) / sig) ** 2)
            cost[b_].append(cost[a_][best] + (np.linalg.norm(log(rot(cands[a_][best][0]).T @ rot(x))) / sig) ** 2 + c)
            back[b_].append(best)
    k = int(np.argmin(cost[seen[-1]]))
    pick = {}
    for j in range(len(seen) - 1, -1, -1):
        pick[seen[j]] = cands[seen[j]][k][0]
        if j > 0:
            k = back[seen[j]][k]
    RV = [None] * n
    for i in range(n):
        if i in pick:
            RV[i] = pick[i]
        else:
            a_ = max([j for j in seen if j < i], default=None)
            b_ = min([j for j in seen if j > i], default=None)
            if a_ is None or b_ is None:
                RV[i] = pick[a_ if b_ is None else b_]
            else:
                Ra = rot(pick[a_])
                RV[i] = log(Ra @ rot((i - a_) / (b_ - a_) * log(Ra.T @ rot(pick[b_]))))
    print("first pass done", flush=True)
    for sweep in range(8):
        order = range(n) if sweep % 2 == 0 else range(n - 1, -1, -1)
        for i in order:
            if 0 < i < n - 1:
                Ra, Rb = rot(RV[i - 1]), rot(RV[i + 1])
                mid = Ra @ rot(0.5 * log(Ra.T @ Rb))
            else:
                mid = rot(RV[i + 1 if i == 0 else i - 1])
            RV[i], _ = solve(i, RV[i], mid, iters=10)
    # the ball on the forehand rubber at the moment of contact (between two frames: the racket there is
    # the frames' turns and wrists in between, as ball3d.py takes it), where ball3d.py last put the
    # ball's flight; the ball's depth along the camera's ray is no surer than the racket's, so the two
    # fits are run in turn until they agree
    k0, a_c = int(math.floor(fc)), fc - math.floor(fc)
    RC_c = model.in_hand(*grip_at(fc, g))
    W_c = W[k0] + a_c * (W[k0 + 1] - W[k0])

    def on_rubber(x0, x1):
        D0 = rot(x0)
        D = D0 @ rot(a_c * log(D0.T @ rot(x1)))
        ctr = model.pts(D, W_c, CENTRE[None], RC_c)[0]
        nf = model.normal(D, RC_c)
        d = (Pc - ctr) @ nf
        return np.array([(d - R_BALL - RUBBER) / SIG_CONTACT,
                         max(0.0, np.linalg.norm((Pc - ctr) - d * nf) - SWEET) / SIG_CONTACT])
    RV = whole_sequence(RV, lambda i, x: residuals(i, x, None), n, pair=(k0, on_rubber))
    r_c = on_rubber(RV[k0], RV[k0 + 1]) * SIG_CONTACT
    print("the ball at contact (frame %.2f): %.1f mm off the forehand rubber, %.1f cm past the sweet spot's edge"
          % (fc, 1000 * r_c[0], 100 * r_c[1]))
    # report
    errs = []
    rows = []
    for i in range(n):
        D = rot(RV[i])
        pr, fl, dv = model.wrist_angles(D, S[i], E[i], W[i])
        tip = model.pts(D, W[i], TIP[None], RC[i])[0]
        ctr = model.pts(D, W[i], CENTRE[None], RC[i])[0]
        e = None
        if "tip" in obs[i]:
            e = float(np.linalg.norm(proj(i, tip)[0] - obs[i]["tip"]))
            errs.append(e)
        seen_here = {}
        o = obs[i]
        if "tip" in o:
            seen_here["tip"] = o["tip"].tolist()
        if "line" in o:
            seen_here["line"] = [p.tolist() for p in o["line"]]
        if "face" in o:
            seen_here["face"] = o["face"]
        if "ellipse" in o:
            c, a_, b_, ang = o["ellipse"]
            seen_here["ellipse"] = [c.tolist(), a_, b_, ang]
        rows.append({"i": i, "D": RV[i].tolist(), "roll": GRIPS[i][0], "yaw": GRIPS[i][1], "tip": tip.tolist(), "centre": ctr.tolist(), "normal": model.normal(D, RC[i]).tolist(),
                     "pron": pr, "flex": fl, "dev": dv, "tip_err_px": e, "seen": seen_here})
    print("tip marks: median miss %.1f px, worst %.1f px" % (np.median(errs), max(errs)))
    for i in [int(x) for x in os.environ.get("RACKET_DEBUG", "").split(",") if x]:
        parts = {}
        Ra, Rb = rot(RV[max(0, i - 1)]), rot(RV[min(n - 1, i + 1)])
        residuals(i, RV[i], Ra @ rot(0.5 * log(Ra.T @ Rb)), parts)
        print("  %3d" % i, ", ".join("%s %.1f" % (k, v) for k, v in parts.items() if v > 0.05) or "-",
              "| pron %+.0f flex %+.0f dev %+.0f" % model.wrist_angles(rot(RV[i]), S[i], E[i], W[i]))
    for i in (0, 50, 100, 110, 116, 120, 124, 128, 130, 132, 134, 136, 137, 138, 142, 150, 165, 180, 200, 216):
        r = rows[i]
        D = rot(RV[i])
        to_cam = tr.C[i] - np.array(r["centre"])
        print("  %3d tip miss %s, forehand faces the camera %+.2f, pronation %+4.0f flexion %+4.0f deviation %+4.0f, tip (%.2f, %.2f, %.2f)"
              % (i, "%4.1f px" % r["tip_err_px"] if r["tip_err_px"] is not None else "   -   ",
                 np.array(r["normal"]) @ to_cam / np.linalg.norm(to_cam), r["pron"], r["flex"], r["dev"], *r["tip"]))
    i0, i1 = int(math.floor(fc)), int(math.ceil(fc))
    for i in (i0, i1):
        D = rot(RV[i])
        ctr = model.pts(D, W[i], CENTRE[None], RC[i])[0]
        nf = model.normal(D, RC[i])
        d = (Pc - ctr) @ nf
        print("  contact frame %d: the ball %.1f cm off the forehand rubber's plane, %.1f cm from the head's centre along it; normal (%.2f, %.2f, %.2f)"
              % (i, 100 * (d - R_BALL), 100 * np.linalg.norm((Pc - ctr) - d * nf), *nf))
    # the whole fit's cost, by term and by phase, to compare grips
    total, phases = {}, {}
    for i in range(n):
        parts = {}
        if 0 < i < n - 1:
            Ra, Rb = rot(RV[i - 1]), rot(RV[i + 1])
            nb = Ra @ rot(0.5 * log(Ra.T @ Rb))
        else:
            nb = rot(RV[1 if i == 0 else n - 2])
        residuals(i, RV[i], nb, parts)
        ph = "hold" if i < 100 else "backswing" if i < 131 else "contact" if i < 141 else "after"
        for k_, v_ in parts.items():
            total[k_] = total.get(k_, 0.0) + v_
            phases[ph] = phases.get(ph, 0.0) + v_
    cost = sum(total.values())
    deep = max(float(table_depths(model.pts(rot(RV[i]), W[i], RACKET_PTS, RC[i])).max()) for i in range(n))
    print("deepest into the table (with %.0f mm clear): %.1f mm" % (1000 * CLEAR, 1000 * deep))
    in_hand = None
    if hand is not None:
        cl = [model.hand_clear(hand, RC[i]) for i in range(n)]
        k_ = int(np.argmin(cl))
        in_hand = cl[k_]
        print("the racket keeps %.1f mm out of the palm, the thumb's base and the wrist (least at frame %d)" % (1000 * in_hand, k_))
    print("roll %+.0f yaw %+.0f pivot %s regrip %s: cost %.0f | %s | %s" % (roll, yaw, pivot, regrip, cost, ", ".join("%s %.0f" % kv for kv in sorted(total.items(), key=lambda kv: -kv[1])),
                                              ", ".join("%s %.0f" % kv for kv in phases.items())))
    json.dump({"roll": roll, "yaw": yaw, "pivot": pivot, "regrip": regrip, "pinch": PINCH.tolist(), "hand_clear": in_hand, "cost": cost, "cost_terms": total, "cost_phases": phases, "frames": rows}, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
