"""The player's 3D motion in the real video: the topspin rig's skeleton fitted, frame by frame, to
Vision's 2D joints through the solved camera.

The trunk is the rig's own: the pelvis, five spine bones sharing the thorax's turn as anim.py's
solve_trunk shares it, the clavicles, the neck and the head. The limbs are free points held to the
rig's bone lengths, so the fitted motion goes onto the rig by anim.py's own IK unchanged. Depth,
which the long lens hardly shows, comes from Vision's 3D pose (each joint's depth from the hips,
scaled to the image), the floor under the feet, the feet staying put while planted, and smoothness
from one frame to the next.

  python3 -I scripts/mocap/fit3d.py WORK_DIR
reads WORK_DIR/{kp_full,kp_masked,camera,rig_rest}.json and writes WORK_DIR/fit3d.json
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools  # noqa: E402

SPINE = [("spine05", 0.12), ("spine04", 0.13), ("spine03", 0.17), ("spine02", 0.25), ("spine01", 0.33)]
NECK = [("neck01", 0.2), ("neck02", 0.3), ("neck03", 0.25), ("head", 0.25)]
# points on the head in the rig's rest pose (facing +Y): Vision's nose, eyes and ears, and its 3D
# pose's head centre and top
HEAD_PTS = {"nose": (0.0, 0.165, 1.585), "eye_L": (-0.032, 0.137, 1.617), "eye_R": (0.032, 0.137, 1.617),
            "ear_L": (-0.076, 0.035, 1.598), "ear_R": (0.076, 0.035, 1.598),
            "head_c": (0.0, 0.05, 1.63), "head_top": (0.0, 0.06, 1.735)}
LIMBS = ("elbow_L", "wrist_L", "elbow_R", "wrist_R", "knee_L", "ankle_L", "knee_R", "ankle_R")
# Vision's 2D joints -> the fitted points, with how much each counts
OBS2D = {"left_upLeg_joint": ("hip_L", 1.0), "right_upLeg_joint": ("hip_R", 1.0),
         "left_leg_joint": ("knee_L", 1.0), "right_leg_joint": ("knee_R", 1.0),
         "left_foot_joint": ("ankle_L", 1.0), "right_foot_joint": ("ankle_R", 1.0),
         "left_shoulder_1_joint": ("shoulder_L", 1.0), "right_shoulder_1_joint": ("shoulder_R", 1.0),
         "left_forearm_joint": ("elbow_L", 1.0), "right_forearm_joint": ("elbow_R", 1.0),
         "left_hand_joint": ("wrist_L", 1.0), "right_hand_joint": ("wrist_R", 1.0),
         "root": ("mid_hips", 0.5), "head_joint": ("nose", 0.5),
         "left_eye_joint": ("eye_L", 0.4), "right_eye_joint": ("eye_R", 0.4),
         "left_ear_joint": ("ear_L", 0.4), "right_ear_joint": ("ear_R", 0.4)}
# Vision's 3D joints -> the fitted points (their depth from the hips)
OBS3D = {"human_left_hip_3D": "hip_L", "human_right_hip_3D": "hip_R", "human_left_knee_3D": "knee_L",
         "human_right_knee_3D": "knee_R", "human_left_ankle_3D": "ankle_L", "human_right_ankle_3D": "ankle_R",
         "human_left_shoulder_3D": "shoulder_L", "human_right_shoulder_3D": "shoulder_R",
         "human_left_elbow_3D": "elbow_L", "human_right_elbow_3D": "elbow_R",
         "human_left_wrist_3D": "wrist_L", "human_right_wrist_3D": "wrist_R",
         "human_center_head_3D": "head_c", "human_top_head_3D": "head_top", "human_spine_3D": "spine03"}

SIG_PX = 4.0          # how far a 2D joint may be off, px
CAUCHY_PX = 12.0      # beyond this a 2D joint counts less and less
SIG_DEPTH = 0.12      # Vision's depth from the hips, m: it mainly says which way each bone points
DEPTH_W = {"ankle_L": 0.3, "ankle_R": 0.3, "knee_L": 0.5, "knee_R": 0.5}   # the floor knows the feet better
FLAT_Z = 0.091        # the ankle over a flat foot (the rig's rest)
SIG_FLAT = 0.02       # a planted foot is flat, give or take a heel lifting
SIG_BONE = 0.004      # the rig's bone lengths, m
ANKLE_Z = 0.085       # the ankle is never lower than over a flat foot
FOOT_UP = 0.16        # Fan never jumps: an ankle is no higher than over a heel lifted with the toes down;
SIG_UP = 0.015        # without this the depth of a foot that leaves its place floats along its ray
SIG_SMOOTH = {"arm": 0.03, "body": 0.012}   # second differences between frames, m
# after the follow-through Fan springs back from the table almost straight along the camera's line of
# sight, which the image cannot measure: there the trunk moves as smoothly as a body does, its depth
# carried from where his feet stand before to where they stand after
RECOVERY = range(168, 213)
SIG_SMOOTH_TRUNK = 0.003
TRUNK = ("root", "hip_L", "hip_R", "spine03", "shoulder_L", "shoulder_R", "head_c")
SIG_PLANT = 0.006     # a planted foot stays put, m
TABLE = (0.7625, 1.37, 0.76)
OFF_TABLE = ("wrist_L", "wrist_R", "elbow_L", "elbow_R", "shoulder_L", "shoulder_R", "head_c", "nose")
HOLD = range(0, 33)   # frames with the ball on the still palm: the fingers hide the table's edge, so
HOLD_Y = -1.40        # the hand is in front of it, behind the end line (and the rules want it there)


# --------------------------------------------------------------------------------------------
# rotations

def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def rot(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3) + skew(v)
    K = skew(v / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def log(R):
    c = min(1.0, max(-1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return w / 2
    if th > math.pi - 1e-5:
        A = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(A)))
        k = A[:, i] / math.sqrt(max(A[i, i], 1e-12))
        return k / np.linalg.norm(k) * th
    return w / (2 * math.sin(th)) * th


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# --------------------------------------------------------------------------------------------
# the rig

class Rig:
    def __init__(self, path):
        d = json.load(open(path))
        self.H = {n: np.array(b["head"], float) for n, b in d["bones"].items()}
        H = self.H
        self.L = {}
        for s in "LR":
            self.L[s] = dict(ua=np.linalg.norm(H["lowerarm01." + s] - H["upperarm01." + s]),
                             fa=np.linalg.norm(H["wrist." + s] - H["lowerarm01." + s]),
                             th=np.linalg.norm(H["lowerleg01." + s] - H["upperleg01." + s]),
                             sh=np.linalg.norm(H["foot." + s] - H["lowerleg01." + s]))
        self.head_pts = {k: np.array(v) for k, v in HEAD_PTS.items()}

    def trunk(self, pel, Rp, Rt, Rh, gir):
        """The trunk's points: the root bone's head at `pel`, the pelvis, thorax and head turned by
        Rp, Rt, Rh (world deltas from the rest pose), the girdles raised and pushed forward by
        gir = (elev L, protr L, elev R, protr R) radians, as anim.py poses them."""
        H = self.H
        out = {"root": pel}
        for s in "LR":
            out["hip_" + s] = pel + Rp @ (H["upperleg01." + s] - H["root"])
        out["mid_hips"] = 0.5 * (out["hip_L"] + out["hip_R"])
        q = log(Rp.T @ Rt)
        name, pos, R, c = "root", pel, Rp, 0.0
        for n, w in SPINE:
            pos = pos + R @ (H[n] - H[name])
            c += w
            name, R = n, Rp @ rot(c * q)
            out[n] = pos
        s01, R01 = pos, R
        for s, sgn in (("L", -1.0), ("R", 1.0)):
            e, p = gir[0:2] if s == "L" else gir[2:4]
            Dg = Rt @ Ry(-sgn * e) @ Rz(sgn * p)
            cl = s01 + R01 @ (H["clavicle." + s] - H["spine01"])
            sh = cl + Dg @ (H["shoulder01." + s] - H["clavicle." + s])
            out["shoulder_" + s] = sh + Dg @ (H["upperarm01." + s] - H["shoulder01." + s])
        out["mid_shoulders"] = 0.5 * (out["shoulder_L"] + out["shoulder_R"])
        q = log(Rt.T @ Rh)
        name, pos, R, c = "spine01", s01, R01, 0.0
        for n, w in NECK:
            pos = pos + R @ (H[n] - H[name])
            c += w
            name, R = n, Rt @ rot(c * q)
            out[n] = pos
        for k, p in self.head_pts.items():
            out[k] = pos + Rh @ (p - H["head"])
        return out


def unpack(th):
    return dict(pel=th[0:3], Rp=rot(th[3:6]), Rt=rot(th[6:9]), Rh=rot(th[9:12]), gir=th[12:16],
                **{n: th[16 + 3 * k:19 + 3 * k] for k, n in enumerate(LIMBS)})


def points(rig, th):
    u = unpack(th)
    P = rig.trunk(u["pel"], u["Rp"], u["Rt"], u["Rh"], u["gir"])
    for n in LIMBS:
        P[n] = u[n]
    return P


# --------------------------------------------------------------------------------------------
# what the video gives

def player_2d(frame):
    """The serving player among everyone Vision found: the one standing lowest in the frame."""
    people = [b for b in frame.get("body2d_all", []) if b.get("root")]
    return max(people, key=lambda b: b["root"][1]) if people else frame.get("body2d", {})


def vision_depths(frame, scale_px_m):
    """Each joint's depth from the hips along the camera's view (+ farther), metres, from Vision's
    3D pose: an affine camera fitted to its joints and their image points gives the view direction
    in the pose's own axes; the pose is taken as right up to its size, which the image sets."""
    J, I = frame.get("body3d") or {}, frame.get("body3d_img") or {}
    names = [n for n in J if n in I]
    if len(names) < 10:
        return {}, 0.0
    P = np.array([J[n] for n in names], float)
    uv = np.array([I[n] for n in names], float)
    A = np.c_[P, np.ones(len(P))]
    cu, *_ = np.linalg.lstsq(A, uv[:, 0], rcond=None)
    cv, *_ = np.linalg.lstsq(A, uv[:, 1], rcond=None)
    rms = float(np.sqrt(np.mean((np.c_[A @ cu, A @ cv] - uv) ** 2)))
    n = np.cross(cu[:3], cv[:3])
    n /= np.linalg.norm(n)
    size = 0.5 * (np.linalg.norm(cu[:3]) + np.linalg.norm(cv[:3]))     # px per metre of the pose
    root = P[names.index("human_root_3D")] if "human_root_3D" in names else P.mean(0)
    k = size / scale_px_m
    d = {OBS3D[nm]: float((p - root) @ n) * k for nm, p in zip(names, P) if nm in OBS3D}
    weight = 1.0 if rms < 12 else (0.4 if rms < 25 else 0.0)
    return d, weight


# --------------------------------------------------------------------------------------------
# the fit

class Frame:
    def __init__(self, i, track, obs, depth, dweight):
        self.i = i
        self.R, self.C, self.f = track.R[i], track.C[i], track.F[i]
        self.cx, self.cy = track.cx, track.cy
        self.w = self.R[2]
        self.obs = obs           # [(point, (u, v), weight)]
        self.depth = depth       # {point: metres from the hips}
        self.dweight = dweight
        self.irls = np.ones(len(obs))
        self.nbr = None          # {point: the mean of its neighbours' positions}
        self.plant = {}          # {"ankle_L": where it is planted}
        self.flat = ()           # the ankles over a planted foot
        self.hold = i in HOLD
        self.reach = []          # [(point, target, distance, sigma)]: the racket hand at the ball

    def project(self, X):
        Xc = self.R @ (X - self.C)
        return np.array([self.cx + self.f * Xc[0] / Xc[2], self.cy + self.f * Xc[1] / Xc[2]])

    def ray(self, uv):
        d = self.R.T @ np.array([(uv[0] - self.cx) / self.f, (uv[1] - self.cy) / self.f, 1.0])
        return self.C, d / np.linalg.norm(d)


SMOOTHED = {"root": "body", "hip_L": "body", "hip_R": "body", "knee_L": "body", "knee_R": "body",
            "ankle_L": "body", "ankle_R": "body", "spine03": "body", "shoulder_L": "body", "shoulder_R": "body",
            "head_c": "body", "elbow_L": "arm", "elbow_R": "arm", "wrist_L": "arm", "wrist_R": "arm"}


def residuals(rig, fr, th):
    P = points(rig, th)
    r = []
    for k, (pt, uv, wt) in enumerate(fr.obs):
        r.extend(math.sqrt(wt) * fr.irls[k] * (fr.project(P[pt]) - uv) / SIG_PX)
    if fr.dweight > 0:
        mid = P["mid_hips"]
        for pt, d in fr.depth.items():
            r.append(math.sqrt(fr.dweight * DEPTH_W.get(pt, 1.0)) * ((P[pt] - mid) @ fr.w - d) / SIG_DEPTH)
    for pt in fr.flat:
        r.append((P[pt][2] - FLAT_Z) / SIG_FLAT)
    # nothing goes into the table top: over it, 5 cm clear of it
    hx, hy, top = TABLE
    for pt in OFF_TABLE:
        x, y, z = P[pt]
        inside = min(hx + 0.03 - abs(x), hy + 0.03 - abs(y))
        if inside > 0 and top - 0.08 < z < top + 0.05:
            r.append(min(inside, top + 0.05 - z) / 0.01)
        else:
            r.append(0.0)
    if fr.hold:
        r.append(max(0.0, P["wrist_L"][1] - HOLD_Y) / 0.01)
    for pt, X, dist, sig in fr.reach:
        r.append((np.linalg.norm(P[pt] - X) - dist) / sig)
    for s in "LR":
        L = rig.L[s]
        r.append((np.linalg.norm(P["elbow_" + s] - P["shoulder_" + s]) - L["ua"]) / SIG_BONE)
        r.append((np.linalg.norm(P["wrist_" + s] - P["elbow_" + s]) - L["fa"]) / SIG_BONE)
        r.append((np.linalg.norm(P["knee_" + s] - P["hip_" + s]) - L["th"]) / SIG_BONE)
        r.append((np.linalg.norm(P["ankle_" + s] - P["knee_" + s]) - L["sh"]) / SIG_BONE)
        r.append(min(0.0, P["ankle_" + s][2] - ANKLE_Z) / 0.004)
        r.append(max(0.0, P["ankle_" + s][2] - FOOT_UP) / SIG_UP)
    # the girdles stay near rest, the thorax and head turn freely but not wildly from what carries them
    r.extend(th[12:16] / math.radians(20))
    u = unpack(th)
    r.append(np.linalg.norm(log(u["Rp"].T @ u["Rt"])) / math.radians(70))
    r.append(np.linalg.norm(log(u["Rt"].T @ u["Rh"])) / math.radians(60))
    if fr.nbr:
        for pt, m in fr.nbr.items():
            sig = SIG_SMOOTH_TRUNK if fr.i in RECOVERY and pt in TRUNK else SIG_SMOOTH[SMOOTHED[pt]]
            r.extend((P[pt] - m) / sig)
    for pt, A in fr.plant.items():
        r.extend((P[pt] - A) / SIG_PLANT)
    return np.array(r)


def lm(fun, x0, iters=30, lam=1e-3):
    x = np.array(x0, float)
    r = fun(x)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            dx = np.zeros_like(x)
            dx[j] = 1e-6
            J[:, j] = (fun(x + dx) - r) / 1e-6
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * (np.diag(np.diag(A)) + 1e-6 * np.eye(len(x))), -g)
            xn = x + step
            rn = fun(xn)
            cn = rn @ rn
            if cn < cost:
                x, r, cost = xn, rn, cn
                lam = max(lam / 3, 1e-9)
                break
            lam *= 5
            if lam > 1e9:
                return x, r
        if np.linalg.norm(step) < 1e-7:
            break
    return x, r


def solve_frame(rig, fr, th0, outer=3):
    th = th0
    for _ in range(outer):
        th, _ = lm(lambda x: residuals(rig, fr, x), th)
        P = points(rig, th)
        e = np.array([np.linalg.norm(fr.project(P[pt]) - uv) for pt, uv, _ in fr.obs])
        fr.irls = 1.0 / np.sqrt(np.sqrt(1.0 + (e / CAUCHY_PX) ** 2))
    return th


def kabsch(Q, T):
    """R, t with T ~ R Q + t."""
    qc, tc = Q.mean(0), T.mean(0)
    U, _, Vt = np.linalg.svd((Q - qc).T @ (T - tc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, tc - R @ qc


def initial(rig, fr):
    """A first guess for one frame: every joint on its ray, as deep as Vision's pose puts it from
    the hips, the hips as deep as the ankles over the floor make them; the trunk turned onto it."""
    uv = {pt: np.array(u) for pt, u, w in fr.obs}
    deep = []
    for s in "LR":
        a = "ankle_" + s
        if a in uv and a in fr.depth:
            C, d = fr.ray(uv[a])
            A = C + d * (0.091 - C[2]) / d[2]
            deep.append((A - C) @ fr.w - fr.depth[a])
    mid_depth = float(np.mean(deep)) if deep else 13.5

    def at(pt):
        C, d = fr.ray(uv[pt])
        return C + d * (mid_depth + fr.depth.get(pt, 0.0)) / (d @ fr.w)
    names = [n for n in ("hip_L", "hip_R", "shoulder_L", "shoulder_R") if n in uv]
    H = rig.H
    rest = {"hip_L": H["upperleg01.L"], "hip_R": H["upperleg01.R"], "shoulder_L": H["upperarm01.L"], "shoulder_R": H["upperarm01.R"]}
    R, t = kabsch(np.array([rest[n] - H["root"] for n in names]), np.array([at(n) for n in names]))
    rv = log(R)
    th = np.concatenate([t, rv, rv, rv, np.zeros(4)] + [at(n) if n in uv else t for n in LIMBS])
    return th


def planted(track, frames2d, side, n):
    """Frames where the foot stands still: its ankle moves under 2.5 px a frame in the image, the
    camera's own turning taken out, for at least six frames in a row (gaps of four closed)."""
    key = "%s_foot_joint" % ("left" if side == "L" else "right")
    uv = np.full((n, 2), np.nan)
    for i in range(n):
        b = frames2d[i]
        if key in b and b[key][2] > 0.2:
            uv[i] = b[key][:2]
    still = np.zeros(n, bool)
    for i in range(1, n - 1):
        if np.isnan(uv[i - 1:i + 2]).any():
            continue
        C, d = track.ray(i, uv[i])
        A = C + d * (0.09 - C[2]) / d[2]          # where it would be on the floor
        cam = track.project(i + 1, A)[0] - track.project(i - 1, A)[0]
        v = (uv[i + 1] - uv[i - 1] - cam) / 2
        still[i] = np.linalg.norm(v) < 2.5
    for i in range(1, n):          # close gaps of up to four frames where the foot came back to its place
        if not still[i] and still[i - 1]:
            j = i
            while j < n and not still[j]:
                j += 1
            if j < n and j - i <= 4 and np.linalg.norm(uv[j] - uv[i - 1]) < 8:
                still[i:j] = True
    out, i = [], 0
    while i < n:
        if still[i]:
            j = i
            while j + 1 < n and still[j + 1]:
                j += 1
            if j - i + 1 >= 6:
                floor = []
                for k in range(i, j + 1):
                    C, d = track.ray(k, uv[k])
                    floor.append(C + d * (FLAT_Z - C[2]) / d[2])
                out.append((i, j, np.median(floor, axis=0)))
            i = j + 1
        else:
            i += 1
    return out


def main():
    work = sys.argv[1]
    rig = Rig(os.path.join(work, "rig_rest.json"))
    track = camtools.Track(os.path.join(work, "camera.json"))
    full = {f["i"]: f for f in json.load(open(os.path.join(work, "kp_full.json")))["frames"]}
    masked = {f["i"]: f for f in json.load(open(os.path.join(work, "kp_masked.json")))["frames"]}
    n = len(track.R)
    b2 = [player_2d(full[i]) for i in range(n)]
    frames = []
    for i in range(n):
        obs = []
        for k, (pt, wt) in OBS2D.items():
            p = b2[i].get(k)
            if p and p[2] > 0.15:
                obs.append((pt, np.array(p[:2], float), wt * p[2]))
        dist = float(np.linalg.norm(track.C[i] - np.array([-0.9, -1.2, 0.7])))   # the player, near the table's corner
        depth, dw = vision_depths(masked.get(i, {}), track.F[i] / dist)
        frames.append(Frame(i, track, obs, depth, dw))
    print("Vision 3D usable in %d of %d frames" % (sum(f.dweight > 0 for f in frames), n))
    phases = {s: planted(track, b2, s, n) for s in "LR"}
    for s in "LR":
        print("%s foot planted: %s" % (s, ", ".join("%d-%d at (%.2f, %.2f)" % (a, b, A[0], A[1]) for a, b, A in phases[s])), flush=True)
        for a, b, A in phases[s]:
            for i in range(a, b + 1):
                frames[i].flat += ("ankle_" + s,)
                frames[i].plant["ankle_" + s] = A      # where the image puts it on the floor
    # at contact the ball is on the racket, a racket's length from the right wrist (ball3d.py found
    # where; Vision's depths alone leave the arm a third of a metre off)
    cpath = os.path.join(work, "contact.json")
    if os.path.exists(cpath):
        c = json.load(open(cpath))
        X = np.array(c["point"])
        for i in (int(np.floor(c["frame"])), int(np.ceil(c["frame"]))):
            frames[i].reach.append(("wrist_R", X, c["reach"], 0.03))
        print("contact at frame %.1f: the right wrist %.2f m from (%.2f, %.2f, %.2f)" % (c["frame"], c["reach"], *X), flush=True)
    # a first pass, each frame from the one before
    TH = [None] * n
    th = solve_frame(rig, frames[0], initial(rig, frames[0]))
    TH[0] = th
    for i in range(1, n):
        TH[i] = solve_frame(rig, frames[i], TH[i - 1], outer=2)
    print("first pass done", flush=True)
    # then smoothness and planted feet, a few sweeps both ways
    for sweep in range(4):
        order = range(n) if sweep % 2 == 0 else range(n - 1, -1, -1)
        for i in order:
            if 0 < i < n - 1:
                Pa, Pb = points(rig, TH[i - 1]), points(rig, TH[i + 1])
                frames[i].nbr = {pt: 0.5 * (Pa[pt] + Pb[pt]) for pt in SMOOTHED}
            TH[i] = solve_frame(rig, frames[i], TH[i], outer=1)
        P = [points(rig, t) for t in TH]
        err = [np.median([np.linalg.norm(fr.project(P[i][pt]) - uv) for pt, uv, _ in fr.obs]) for i, fr in enumerate(frames)]
        bone = max(abs(np.linalg.norm(P[i]["wrist_R"] - P[i]["elbow_R"]) - rig.L["R"]["fa"]) for i in range(n))
        print("sweep %d: median 2D error %.1f px (worst frame %.1f), worst forearm length error %.1f mm"
              % (sweep + 1, np.median(err), max(err), bone * 1000), flush=True)
    P = [points(rig, t) for t in TH]
    out = {"fps_video": 30000 / 1001, "n": n, "bones": {s: rig.L[s] for s in "LR"},
           "planted": {s: [(a, b, A.tolist()) for a, b, A in phases[s]] for s in "LR"},
           "frames": [{"i": i, "theta": TH[i].tolist(),
                       "points": {k: np.round(v, 5).tolist() for k, v in P[i].items()},
                       "err2d": {pt: float(np.linalg.norm(frames[i].project(P[i][pt]) - uv)) for pt, uv, _ in frames[i].obs}}
                      for i in range(n)]}
    path = os.path.join(work, "fit3d.json")
    json.dump(out, open(path, "w"))
    print("wrote", path)


if __name__ == "__main__":
    main()
