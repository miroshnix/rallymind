# The mocap serve: Fan Zhendong's backspin pendulum serve from a slow-motion broadcast clip
# (VyIjroz-kPM), put on the topspin project's player one video frame at a time. The numbers are the
# video's own: the body fit (scripts/mocap/fit3d.py: the trunk's turns, the girdles and the limbs'
# joints in the table's frame), the racket hand's turn (racket3d.py: the serving grip's roll, and the
# racket's pivot in his fingers through the swing) and the ball (ball3d.py, ball_anim.py). This file poses the rig from them with the topspin's
# solvers (anim.py), keys it, and renders the checks.
#   Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
#       --python scripts/mocap_serve.py -- <mode>
#   build     pose some frames and print how well the rig meets the fit
#   compare   every video frame from the video's own camera (Workbench, the table and the player on
#             a transparent background) into renders/preview/mocap/compare/
#   sheet     stills of some video frames from four cameras: renders/preview/mocap/sheet.png
#   check_legs   how close the rig's legs come to each other in every video frame
#   views     the clip alone, real time and 4x slower, from four cameras
#   final [rt,slow] [cameras]  the whole sequence (the serve, the ready stance, the third ball), real
#             time ("rt") and 4x slower ("slow"), from four cameras into
#             renders/preview/mocap/<speed>_<camera>/, and the ball's touches and bounces for the
#             soundtrack into renders/preview/mocap/events.json (scripts/mocap_preview.sh runs it)
#   final_sheet [t,t,..]  stills of the whole sequence at those serve times from four cameras
#   check_handover [t0,t1]  without rendering: how exactly the handover rebuilds the poses it starts
#             and ends with, and the largest jumps in the joints' speeds every 1/240 s
#   check_table  without rendering: whether any point of the racket goes into the table, every 1/240 s
#   arm_l [from to]  the free arm every second video frame: its bend, its turns and how much of the
#             palm the camera sees
#   fit_free_hand  fits the free hand's turn to Vision's points of it into
#             video/real/fan_backspin/work/free_hand.json (any mode does it when that file is missing)
#   export_web  the serve for the browser simulator: every video frame's solver inputs, fingers,
#             racket and ball into simulator/viewer/app/assets/serve_pendulum.json
import bpy, os, sys, json, math, time
SERVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVE_KIND = "mocap"
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "build"
T_RUN = time.time()
exec(open(os.path.join(SERVE, "scripts", "common.py"), encoding="utf-8").read(), globals())

VIDEO = os.path.join(SERVE, "video", "real", "fan_backspin")
WORK = os.path.join(VIDEO, "work")
PREV = os.path.join(RENDERS, "preview", "mocap")


def _load(name):
    return json.load(open(os.path.join(WORK, name)))


FIT, RK, BA, B3, CAMJ = (_load(n) for n in ("fit3d.json", "racket3d.json", "ball_anim.json", "ball3d.json", "camera.json"))
NV = len(FIT["frames"])
DT = BA["dt"]                  # real seconds per video frame (the clip is about 4x slower than life)
KC = BA["contact_frame"]       # the video frame of contact (fractional)
K_REL = BA["release_frame"]    # the ball leaves the palm
# the racket in his fingers, frame by frame (racket3d.py): the pinch grip (rolled about the handle and
# turned in the racket's plane), pivoting in the pinch through the swing and turned back to the rally
# grip after the serve (the regrip), every turn about the pinch, where his thumb and forefinger hold it
GRIPS = [(fr.get("roll", RK["roll"]), fr.get("yaw", RK.get("yaw", 0.0))) for fr in RK["frames"]]
PINCH = Vector(RK.get("pinch", (0.0, 0.0, 0.0)))
R_FROM, R_TO = RK.get("regrip", (NV, NV))


def grip_of(kf):
    """The grip (roll, yaw), degrees, at (fractional) video frame kf."""
    k = min(max(int(math.floor(kf)), 0), len(GRIPS) - 2)
    a = min(max(kf - k, 0.0), 1.0)
    return tuple(g0 + a * (g1 - g0) for g0, g1 in zip(GRIPS[k], GRIPS[k + 1]))
LIMBS = ("elbow_L", "wrist_L", "elbow_R", "wrist_R", "knee_L", "ankle_L", "knee_R", "ankle_R")
TIP_LOCAL, CENTRE_LOCAL = Vector((0, 0.257, 0)), Vector((0, 0.178, 0))
RUBBER_Z = 0.0069              # the forehand rubber's face over the blade's middle plane (local +z)


def t_of(k):
    return (k - KC) * DT


def k_of(t):
    return KC + t / DT


def smooth01(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def qv(r):
    """A rotation vector (axis times angle) as a quaternion."""
    r = Vector(r)
    a = r.length
    return Quaternion() if a < 1e-12 else Quaternion(r / a, a)


# --- the video's numbers, one entry per video frame -------------------------------------------
IN = []
for f, r in zip(FIT["frames"], RK["frames"]):
    assert f["i"] == r["i"]
    th = f["theta"]
    IN.append(dict(pel=Vector(th[0:3]), Dp=qv(th[3:6]), Dt=qv(th[6:9]), Dh=qv(th[9:12]), gir=list(th[12:16]),
                   hand=qv(r["D"]), **{n: Vector(f["points"][n]) for n in LIMBS + ("hip_L", "hip_R")}))
POLE_BENT = (12.0, 25.0)          # degrees: a limb bent less than the first says nothing of which way it
#                                    bends, one bent more than the second says it outright


def _bend_poles():
    """Which way each elbow and knee bends, frame by frame (the joint's offset from the line between
    its limb's ends). Where a limb is almost straight the image cannot say, and the joint's own
    offset turns about the limb from frame to frame; the rig's arm or leg would spin about itself.
    There the way it bends is carried along with the limb from the bent frames before and after
    (turned with the limb's line as it swings), and turns from the one to the other over the
    straight stretch, the frames counting as they are bent."""
    n = len(IN)
    for top, mid, end, key in (("shoulder_L", "elbow_L", "wrist_L", "pole_arm_L"), ("shoulder_R", "elbow_R", "wrist_R", "pole_arm_R"),
                               ("hip_L", "knee_L", "ankle_L", "pole_leg_L"), ("hip_R", "knee_R", "ankle_R", "pole_leg_R")):
        line, off, wt = [], [], []
        for f in FIT["frames"]:
            S, E, W = (Vector(f["points"][x]) for x in (top, mid, end))
            w = (W - S).normalized()
            o = (E - S) - w * (E - S).dot(w)
            line.append(w)
            off.append(o.normalized() if o.length > 1e-9 else Vector((0.0, 0.0, 0.0)))
            wt.append(smooth01((math.degrees((E - S).angle(W - E, 0.0)) - POLE_BENT[0]) / (POLE_BENT[1] - POLE_BENT[0])))

        def carried(order):
            out, b, prev = [None] * n, None, None
            for k in order:
                if b is None:
                    b = off[k].copy()
                else:
                    b = line[prev].rotation_difference(line[k]) @ b
                    b = b * (1.0 - wt[k]) + off[k] * wt[k]
                b = b - line[k] * b.dot(line[k])
                b.normalize()
                out[k], prev = b.copy(), k
            return out
        fw, bw = carried(range(n)), carried(range(n - 1, -1, -1))
        bent = [k for k in range(n) if wt[k] >= 0.5]
        for k in range(n):
            before = [j for j in bent if j <= k]
            after = [j for j in bent if j >= k]
            if not before or not after:
                v = bw[k] if not before else fw[k]
            else:
                d0, d1 = k - before[-1], after[0] - k
                t = d0 / (d0 + d1) if d0 + d1 else 0.0
                a = math.atan2(fw[k].cross(bw[k]).dot(line[k]), fw[k].dot(bw[k]))
                v = Quaternion(line[k], t * a) @ fw[k]
            IN[k][key] = v


_bend_poles()


def blend(A, B, a):
    out = {}
    for n, v in A.items():
        w = B[n]
        if isinstance(v, Quaternion):
            out[n] = v.slerp(-w if v.dot(w) < 0 else w, a)
        elif isinstance(v, Vector):
            out[n] = v.lerp(w, a)
        elif isinstance(v, (list, tuple)):
            out[n] = [x + a * (y - x) for x, y in zip(v, w)]
        else:
            out[n] = v + a * (w - v)
    return out


def _cr(p0, p1, p2, p3, t):
    """Uniform Catmull-Rom from p1 (t = 0) to p2 (t = 1)."""
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t)


def _log(q):
    """A unit quaternion as its rotation vector (the shorter way round)."""
    if q.w < 0:
        q = -q
    axis, ang = q.to_axis_angle()
    return Vector(axis) * ang


def _qcr(q0, q1, q2, q3, t):
    """Catmull-Rom between unit quaternions q1 and q2, in the rotation vectors around q1."""
    inv = q1.inverted()
    r0, r2, r3 = (_log(inv @ q) for q in (q0, q2, q3))
    return q1 @ qv(_cr(r0, Vector(), r2, r3, t))


def _beyond(a, b):
    """One step on past b, the way from a to b went."""
    if isinstance(b, Quaternion):
        d = b @ a.inverted()
        return (d if d.w >= 0 else -d) @ b
    if isinstance(b, (list, tuple)):
        return [2 * y - x for x, y in zip(a, b)]
    return 2 * b - a


def at(seq, kf):
    """The entry of a per-frame list at a fractional video frame: Catmull-Rom through the frames, so
    the motion keeps its speed from one video frame to the next (a straight line between frames
    turns its speed at every frame, which the slowed clips show)."""
    kf = min(max(kf, 0.0), len(seq) - 1.0)
    k = min(int(math.floor(kf)), len(seq) - 2)
    t = kf - k
    A, B = seq[k], seq[k + 1]
    # past either end the motion goes on as it went (a frame repeated there would halve its speed
    # into the clip's last frame)
    P = seq[k - 1] if k > 0 else None
    N = seq[k + 2] if k + 2 < len(seq) else None
    out = {}
    for n, v in A.items():
        p2 = B[n]
        p0 = P[n] if P is not None else _beyond(p2, v)
        p3 = N[n] if N is not None else _beyond(v, p2)
        if isinstance(v, Quaternion):
            out[n] = _qcr(p0, v, p2, p3, t)
        elif isinstance(v, Vector):
            out[n] = _cr(p0, v, p2, p3, t)
        elif isinstance(v, (list, tuple)):
            out[n] = [_cr(a0, a1, a2, a3, t) for a0, a1, a2, a3 in zip(p0, v, p2, p3)]
        else:
            out[n] = _cr(p0, v, p2, p3, t)
    return out


# --- the video's camera -----------------------------------------------------------------------
def _rodrigues(rv):
    r = Vector(rv)
    a = r.length
    return Matrix.Identity(3) if a < 1e-12 else Matrix.Rotation(a, 3, r / a)


VCAM = [(_rodrigues(fr["rvec"]), Vector(fr["center"]), fr.get("focal_px", CAMJ.get("focal_px"))) for fr in CAMJ["frames"]]


def project(k, X):
    R, C, f = VCAM[k]
    q = R @ (Vector(X) - C)
    return Vector((CAMJ["cx"] + f * q.x / q.z, CAMJ["cy"] + f * q.y / q.z))


# --- the ball: on the palm until the release, then the fitted flight ---------------------------
BT = BA["t"]
BP = [Vector(p) for p in BA["p"]]
BW = [Vector(w) for w in BA["w"]]


def _search(t):
    lo, hi = 0, len(BT) - 1
    if t <= BT[0]:
        return 0, 0.0
    if t >= BT[-1]:
        return hi - 1, 1.0
    while hi - lo > 1:
        m = (lo + hi) // 2
        if BT[m] <= t:
            lo = m
        else:
            hi = m
    return lo, (t - BT[lo]) / (BT[hi] - BT[lo])


def flight(t):
    i, a = _search(t)
    return BP[i].lerp(BP[i + 1], a)


def spin(t):
    i, a = _search(t)
    return BW[i].lerp(BW[i + 1], a)


# the free hand's axes at rest (as serve.py has them): long (wrist to the middle knuckle), palm normal
_W, _K2, _K3, _K5 = (rest.H[n] for n in ("wrist.L", "finger2-1.L", "finger3-1.L", "finger5-1.L"))
L_LONG0 = (_K3 - _W).normalized()
_r = _K2 - _K5
L_PALM0 = L_LONG0.cross((_r - L_LONG0 * _r.dot(L_LONG0)).normalized()).normalized()
PALM_OUT = 0.035                          # the ball's centre off the palm
SIG_HOLD_PX = 3.0
HOLD_BLEND = 8                            # frames before the release over which the ball meets its flight
FREE_BLEND = 16                           # frames after the release over which the hand turns from the hold to the fitted turn


def hand_rot_L(long_dir, palm_dir):
    return rot_frames(L_LONG0, L_PALM0, long_dir.normalized(), palm_dir.normalized())


def hold_axes(psi, beta, gamma):
    """The hand's long axis turned psi about the vertical and tipped beta up; its palm as near
    upward as that allows, rolled gamma about the long axis."""
    lg = Vector((math.cos(beta) * math.cos(psi), math.cos(beta) * math.sin(psi), math.sin(beta)))
    pm = (Vector((0, 0, 1)) - lg * lg.z).normalized()
    pm = pm * math.cos(gamma) + lg.cross(pm) * math.sin(gamma)
    return lg, pm


def solve_hold():
    """The free hand while it holds the ball, palm up (the rules want an open palm): turned about
    the vertical, tipped and rolled a little, and the ball as far along the hand as puts it where
    the video shows it (Fan holds it near the base of his fingers), the hand going on from the
    forearm as far as that allows."""
    ps = np.radians(np.arange(0, 360, 2.0))
    bs = np.radians(np.arange(-45, 46, 3.0))
    gs = np.radians(np.arange(-30, 31, 10.0))
    al = np.arange(0.05, 0.1151, 0.01)
    P, B, G, A = np.meshgrid(ps, bs, gs, al, indexing="ij")
    lg = np.stack([np.cos(B) * np.cos(P), np.cos(B) * np.sin(P), np.sin(B)], -1)
    pm0 = np.array([0, 0, 1.0]) - lg * lg[..., 2:3]
    pm0 /= np.linalg.norm(pm0, axis=-1, keepdims=True)
    pm = pm0 * np.cos(G)[..., None] + np.cross(lg, pm0) * np.sin(G)[..., None]
    off = A[..., None] * lg + PALM_OUT * pm
    raw = []
    for k in range(0, K_REL + 1):
        u = IN[k]
        W, E = np.array(u["wrist_L"]), np.array(u["elbow_L"])
        yaw_fa = math.atan2(W[1] - E[1], W[0] - E[0])
        R, C, f = VCAM[k]
        R = np.array(R)
        X = (W + off - np.array(C)) @ R.T
        uv = np.stack([CAMJ["cx"] + f * X[..., 0] / X[..., 2], CAMJ["cy"] + f * X[..., 1] / X[..., 2]], -1)
        d = np.linalg.norm(uv - np.array(B3["track"][str(k)]), axis=-1)
        dpsi = (P - yaw_fa + np.pi) % (2 * np.pi) - np.pi
        e = ((d / SIG_HOLD_PX) ** 2 + (np.degrees(B) / 25) ** 2 + (np.degrees(dpsi) / 45) ** 2
             + (np.degrees(G) / 15) ** 2 + ((A - 0.085) / 0.015) ** 2)
        i = np.unravel_index(np.argmin(e), e.shape)
        raw.append(tuple(float(x) for x in (P[i], B[i], G[i], A[i])))
    psi = [raw[0][0]]
    for r in raw[1:]:              # unwrap
        psi.append(psi[-1] + ((r[0] - psi[-1] + math.pi) % (2 * math.pi) - math.pi))
    out = []
    for k in range(len(raw)):
        lo, hi = max(0, k - 3), min(len(raw), k + 4)
        out.append(dict(psi=sum(psi[lo:hi]) / (hi - lo), beta=sum(r[1] for r in raw[lo:hi]) / (hi - lo),
                        gamma=sum(r[2] for r in raw[lo:hi]) / (hi - lo), along=sum(r[3] for r in raw[lo:hi]) / (hi - lo)))
    for k in range(0, len(raw), 6):
        h = out[k]
        lg, pm = hold_axes(h["psi"], h["beta"], h["gamma"])
        miss = (project(k, IN[k]["wrist_L"] + h["along"] * lg + PALM_OUT * pm) - Vector(B3["track"][str(k)])).length
        print("hold %3d: hand yaw %6.1f, tip %5.1f, roll %5.1f deg, the ball %.1f cm along the hand; %.1f px off the video"
              % (k, math.degrees(h["psi"]), math.degrees(h["beta"]), math.degrees(h["gamma"]), 100 * h["along"], miss))
    return out


HOLD = solve_hold()


def hold_rot(kf):
    h = at(HOLD, min(kf, K_REL))
    return hand_rot_L(*hold_axes(h["psi"], h["beta"], h["gamma"])), h["along"]


# --- the feet: where each knee points, how far each heel is up ---------------------------------
LIFT_MAX = 35.0


def _lift_for(s, az):
    rel = rest.H["foot." + s] - rest.ball[s]
    need = az - SOLE

    def zr(th):
        return (Quaternion((1, 0, 0), -math.radians(th)) @ rel).z
    if need <= zr(0.0) + 0.002:
        return 0.0
    if zr(LIFT_MAX) <= need:
        return LIFT_MAX
    lo, hi = 0.0, LIFT_MAX
    for _ in range(30):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if zr(m) < need else (lo, m)
    return 0.5 * (lo + hi)


def solve_feet():
    """Per video frame and foot: its heading, where its knee points off the hip-to-ankle line (the
    knee goes over the toes), one heading for the whole of each still stretch the fit found; and its
    heel's lift, from the ankle's height with the ball of the foot on the floor."""
    out = {}
    for s in "LR":
        vec = []
        for k in range(NV):
            u = IN[k]
            Hp, K, A = u["hip_" + s], u["knee_" + s], u["ankle_" + s]
            w = (A - Hp).normalized()
            perp = (K - Hp) - w * (K - Hp).dot(w)
            perp.z = 0.0
            vec.append(perp)
        heading = []
        for k in range(NV):
            lo, hi = max(0, k - 6), min(NV, k + 7)
            v = sum(vec[lo:hi], Vector())
            heading.append(math.degrees(math.atan2(v.x, v.y)))
        for i, j, _ in FIT["planted"][s]:
            v = sum(vec[i:j + 1], Vector())
            h = math.degrees(math.atan2(v.x, v.y))
            for k in range(i, j + 1):
                heading[k] = h
            # ease into and out of the still stretch
            for k in range(max(0, i - 6), i):
                heading[k] = heading[k] + smooth01((k - i + 7) / 7) * ((h - heading[k] + 180) % 360 - 180)
            for k in range(j + 1, min(NV, j + 7)):
                heading[k] = h + smooth01((k - j) / 7) * ((heading[k] - h + 180) % 360 - 180)
        lift = [_lift_for(s, IN[k]["ankle_" + s].z) for k in range(NV)]
        lift = [sum(lift[max(0, k - 2):k + 3]) / len(lift[max(0, k - 2):k + 3]) for k in range(NV)]
        out[s] = [dict(heading=h, lift=l) for h, l in zip(heading, lift)]
    return out


FEET = solve_feet()


# --- one pose ---------------------------------------------------------------------------------
# the free hand open and flat, as the video shows it from the toss on (the ball on the open palm, the
# fingers straight and together, the thumb free): the rig's rest hand is curled (its knuckles bent
# 19-28 deg, the fingers spread), so each finger is straightened into the palm's plane (4 deg toward
# the palm at the knuckle, 6 and 4 at the next joints) and turned to its neighbour, tips about 2 cm
# apart; fitted on the rig by hand, the side turns of the index and little finger at their 25 deg bound
FLAT_FINGERS_L = {
    "finger1-1.L": fq(x=4), "finger1-2.L": fq(x=4), "finger1-3.L": fq(x=4),
    "finger2-1.L": fq(x=-2, z=-25), "finger2-2.L": fq(x=-6), "finger2-3.L": fq(x=-4),
    "finger3-1.L": fq(x=-17), "finger3-2.L": fq(x=-1), "finger3-3.L": fq(x=-4),
    "finger4-1.L": fq(x=-20, z=14), "finger4-2.L": fq(x=-2), "finger4-3.L": fq(x=-3),
    "finger5-1.L": fq(x=-17, z=25), "finger5-2.L": fq(x=-5), "finger5-3.L": fq(x=7),
}
assert set(FLAT_FINGERS_L) == set(RELAXED_FINGERS_L)
# it stays so while the straight arm swings back behind him, and relaxes only once the arm bends:
# halfway to the topspin's relaxed hand by video frame FINGERS_EASED[1]; the handover takes it the
# rest of the way
FINGERS_EASED = (160.0, 200.0)


def fingers_L(kf):
    f = 0.5 * smooth01((kf - FINGERS_EASED[0]) / (FINGERS_EASED[1] - FINGERS_EASED[0]))
    return {n: FLAT_FINGERS_L[n].slerp(RELAXED_FINGERS_L[n], f) for n in RELAXED_FINGERS_L}


# the racket hand: Fan's pinch (scripts/pinch_grip.py fits it to the racket as racket3d.py holds it)
# until the regrip, where the three fingers off the handle open while the racket turns back in the
# pinch, then close round the handle in the rally grip, as the thumb and forefinger move to theirs
PINCH_FINGERS = {n: Quaternion(q) for n, q in
                 json.load(open(os.path.join(SERVE, "scripts", "mocap", "pinch_fingers.json")))["fingers"].items()}
OFF_HANDLE = ("finger3", "finger4", "finger5")
OPEN_R = {n: fq(x=5 if n.endswith("-3.R") else 10) for n in GRIP_FINGERS if n.startswith(OFF_HANDLE)}


def fingers_R(kf):
    s = (kf - R_FROM) / (R_TO - R_FROM)
    if s <= 0.0:
        return dict(PINCH_FINGERS)
    if s >= 1.0:
        return dict(GRIP_FINGERS)
    out = {}
    for n, q in GRIP_FINGERS.items():
        p = PINCH_FINGERS.get(n, q)
        if n in OPEN_R:
            out[n] = p.slerp(OPEN_R[n], smooth01(2 * s)) if s < 0.5 else OPEN_R[n].slerp(q, smooth01(2 * s - 1))
        else:
            out[n] = p.slerp(q, smooth01(s))
    return out


def hand_fingers(kf):
    return {**fingers_L(kf), **fingers_R(kf)}


# the free hand's turn after the toss, as the video shows it: Vision sees the free hand's 21 points (its
# wrist, knuckles, finger joints, tips and thumb) while the arm is up and again once it has come round
# beside his hip, and the hand's turn against its forearm (pronation, flexion, deviation) is fitted to
# them frame by frame, the hand as fingers_L has it then (open and flat, later half relaxed) turned
# about the wrist the arm fit puts where the video has it; while the trunk hides the arm the turn goes
# from one fit to the other, and after the last it is kept for the handover. The fit is kept in
# work/free_hand.json (mode fit_free_hand redoes it)
FREE_JSON = os.path.join(WORK, "free_hand.json")
VISION_L = {"VNHLKWRI": ("wrist.L", 0),
            "VNHLKTCMC": ("finger1-1.L", 0), "VNHLKTMP": ("finger1-2.L", 0), "VNHLKTIP": ("finger1-3.L", 0),
            "VNHLKTTIP": ("finger1-3.L", 1)}
for _c, _f in zip("IMRP", "2345"):
    VISION_L.update({"VNHLK%sMCP" % _c: ("finger%s-1.L" % _f, 0), "VNHLK%sPIP" % _c: ("finger%s-2.L" % _f, 0),
                     "VNHLK%sDIP" % _c: ("finger%s-3.L" % _f, 0), "VNHLK%sTIP" % _c: ("finger%s-3.L" % _f, 1)})
THUMB_W = 0.5                             # the thumb's points count half: Fan's thumb is freer than the rig's
FREE_FIT = ((K_REL + 12, 124), (161, 188))   # video frames Vision sees the free hand sharp in (from 189 it mixes its sides up)
FREE_GRID = (np.arange(-90.0, 90.1, 2.5), np.arange(-60.0, 60.1, 2.5), np.arange(-35.0, 30.1, 2.5))   # within the joints' ranges
SIG_FLEX, SIG_DEV, PRIOR_PX2 = 40.0, 30.0, 20.0   # the wrist prefers neutral: this costs PRIOR_PX2 px^2 at 1 sigma
SMOOTH_PX2 = 0.3                          # px^2 per deg^2 off the mean of the neighbouring frames' turns


def _free_hand_fit():
    """Fits the free hand's turn against its forearm to Vision's points of it, every video frame where
    it sees the hand (scaled by a hand size fitted once), smoothed across frames by iterated
    conditional modes on the grid FREE_GRID; returns per-frame (pronation, flexion, deviation)."""
    kp = json.load(open(os.path.join(WORK, "kp_full.json")))["frames"]
    rig = rest.rig
    saved = {pb.name: (pb.rotation_quaternion.copy(), pb.location.copy()) for pb in rig.pose.bones}
    keys = list(VISION_L)
    Mw = rig.matrix_world
    offsets = {}

    def hand_offsets(kf):
        """The hand's points about its wrist at rest, its fingers as fingers_L has them at kf."""
        key = round(0.5 * smooth01((kf - FINGERS_EASED[0]) / (FINGERS_EASED[1] - FINGERS_EASED[0])), 3)
        if key not in offsets:
            for pb in rig.pose.bones:
                pb.rotation_quaternion, pb.location = Quaternion(), Vector()
            for n, q in fingers_L(kf).items():
                rig.pose.bones[n].rotation_quaternion = q
            bpy.context.view_layer.update()
            P0 = {q: Mw @ (rig.pose.bones[b].tail if e else rig.pose.bones[b].head) for q, (b, e) in VISION_L.items()}
            offsets[key] = np.array([list(P0[q] - P0["VNHLKWRI"]) for q in keys[1:]])   # (20, 3), rest world
        return offsets[key]
    wscale = np.array([THUMB_W if k.startswith("VNHLKT") else 1.0 for k in keys[1:]])
    m = rest.R["wrist.L"].to_matrix()
    fr = (rest.H["wrist.L"] - rest.H["lowerarm01.L"]).normalized()
    axes = [np.array(list(v)) for v in (fr, m.col[2], m.col[0])]

    def rots(axis, deg):
        a = np.radians(deg)[:, None, None]
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)

    prs, fls, dvs = FREE_GRID
    A, B, C = rots(axes[0], prs), rots(axes[1], -fls), rots(axes[2], dvs)
    G = np.einsum("aij,bjk,ckl->abcil", A, B, C).reshape(-1, 3, 3)         # D_hand0^-1 D_hand on the grid
    prior = (PRIOR_PX2 * ((fls[None, :, None] / SIG_FLEX) ** 2 + (dvs[None, None, :] / SIG_DEV) ** 2)
             * np.ones((len(prs), 1, 1))).reshape(-1)
    frames = []
    for k in [k for a, b in FREE_FIT for k in range(a, b + 1)]:
        lh = kp[k]["body2d"].get("left_hand_joint")
        best = None
        for h in kp[k]["hands"]:
            P = h["points"]
            w = P.get("VNHLKWRI")
            if not (w and lh and w[2] > 0.2) or math.hypot(w[0] - lh[0], w[1] - lh[1]) > 50:
                continue
            good = [q for q in keys[1:] if q in P and P[q][2] > 0.2]
            if len(good) >= 15 and (best is None or len(good) > best[0]):
                best = (len(good), P)
        if best is None:
            continue
        P = best[1]
        Wt = np.array([P[q][2] if q in P and P[q][2] > 0.2 else 0.0 for q in keys[1:]]) * wscale
        Wt = Wt / Wt.sum()
        V = np.array([[P[q][0], P[q][1]] if q in P else [0.0, 0.0] for q in keys[1:]])
        V = V - (Wt[:, None] * V).sum(0)       # the hand's shape about its centre: where the rig and
        #                                        Vision put the wrist joint does not count
        u = IN[k]
        pose = Pose(rest)
        solve_trunk(pose, u["pel"], u["Dp"], u["Dt"], u["Dh"])
        g = u["gir"]
        girdle(pose, "L", u["Dt"], math.degrees(g[0]), math.degrees(g[1]))
        solve_arm(pose, "L", u["wrist_L"], (0.0, 0.0, 0.0), u["pole_arm_L"])
        R0 = np.array(pose.D["wrist.L"].to_matrix())
        W = np.array(list(pose.head("wrist.L")))
        Rc, Cc, f = VCAM[k]
        frames.append(dict(k=k, V=V, Wt=Wt, R0=R0, W=W, Rc=np.array(Rc), Cc=np.array(list(Cc)), f=f, O=hand_offsets(k)))
    for pb in rig.pose.bones:
        pb.rotation_quaternion, pb.location = saved[pb.name]
    bpy.context.view_layer.update()

    def costs(fd, scale):
        GO = np.einsum("gij,pj->gpi", G, fd["O"])                          # (grid, 20, 3)
        X = fd["W"] + scale * np.einsum("ij,gpj->gpi", fd["R0"], GO)        # world
        q = np.einsum("ij,gpj->gpi", fd["Rc"], X - fd["Cc"])
        px = fd["f"] * q[..., :2] / q[..., 2:3]
        px = px - (fd["Wt"][None, :, None] * px).sum(1, keepdims=True)
        return (((px - fd["V"]) ** 2).sum(-1) * fd["Wt"]).sum(-1)          # weighted mean px^2

    # the hand's size against the rig's, once for all frames, on every third frame
    sc_best = None
    for scale in np.arange(0.60, 1.201, 0.025):
        tot = sum(float((costs(fd, scale) + prior).min()) for fd in frames[::3])
        if sc_best is None or tot < sc_best[0]:
            sc_best = (tot, scale)
    scale = sc_best[1]
    T = np.array([costs(fd, scale) + prior for fd in frames])               # (frames, grid)
    shape = (len(prs), len(fls), len(dvs))
    ang = np.stack(np.meshgrid(prs, fls, dvs, indexing="ij"), -1).reshape(-1, 3)
    x = ang[T.argmin(1)]
    raw = x.copy()
    ks = np.array([fd["k"] for fd in frames])
    for _ in range(30):
        moved = 0
        for i in range(len(frames)):
            nb = [j for j in (i - 1, i + 1) if 0 <= j < len(frames) and abs(ks[j] - ks[i]) <= 3]
            if not nb:
                continue
            mean = x[nb].mean(0)
            j = int((T[i] + SMOOTH_PX2 * ((ang - mean) ** 2).sum(-1)).argmin())
            moved += int(np.any(ang[j] != x[i]))
            x[i] = ang[j]
        if not moved:
            break
    # off the grid: a light smoothing over time (Gaussian, 1.5 frames)
    xs = x.copy()
    for i in range(len(frames)):
        wsum, acc = 0.0, np.zeros(3)
        for j in range(len(frames)):
            d = ks[j] - ks[i]
            if abs(d) <= 4:
                w = math.exp(-0.5 * (d / 1.5) ** 2)
                wsum += w
                acc += w * x[j]
        xs[i] = acc / wsum
    rms = [math.sqrt(float(T[i].reshape(-1)[int(np.abs(ang - xs[i]).sum(-1).argmin())] - prior[int(np.abs(ang - xs[i]).sum(-1).argmin())]))
           for i in range(len(frames))]
    for i, k in enumerate(ks):
        print("free hand frame %3d: raw %s smoothed %s, rms miss %.1f px" % (k, tuple(int(v) for v in raw[i]), tuple(round(float(v)) for v in xs[i]), rms[i]))
    print("free hand: fitted to Vision's points in %d frames (%d-%d), hand %.2f of the rig's; "
          "rms miss median %.1f px, worst %.1f px" % (len(frames), ks[0], ks[-1], scale, float(np.median(rms)), max(rms)))
    out = [None] * NV
    for i, k in enumerate(ks):
        out[int(k)] = [round(float(v), 2) for v in xs[i]]
    first, last = int(ks[0]), int(ks[-1])
    for k in range(NV):     # held before the first and after the last fitted frame, filled between
        if out[k] is None:
            lo = max([j for j in range(k) if out[j] is not None], default=None)
            hi = min([j for j in range(k + 1, NV) if out[j] is not None], default=None)
            if lo is None:
                out[k] = list(out[hi])
            elif hi is None:
                out[k] = list(out[lo])
            else:
                a = (k - lo) / (hi - lo)
                out[k] = [round(p + a * (q - p), 2) for p, q in zip(out[lo], out[hi])]
    json.dump(dict(note="the free hand against its forearm per video frame: pronation, flexion, deviation (deg), "
                        "fitted to Vision's hand points by mocap_serve.py fit_free_hand",
                   first=first, last=last, scale=round(float(scale), 3), rms_px=[round(v, 1) for v in rms],
                   raw=[[float(v) for v in r] for r in raw], frames=out), open(FREE_JSON, "w"), indent=0)
    return out


if MODE == "fit_free_hand" or not os.path.exists(FREE_JSON):
    _free_hand_fit()
_FJ = json.load(open(FREE_JSON))
FREE_TURN = _FJ["frames"]


def free_hand(kf):
    """The free hand against its forearm after the toss: (pronation, flexion, deviation), degrees."""
    k = min(max(kf, 0.0), NV - 1.0)
    i = min(int(math.floor(k)), NV - 2)
    return tuple(a + (k - i) * (b - a) for a, b in zip(FREE_TURN[i], FREE_TURN[i + 1]))


def solve_video(kf):
    """The rig at a (fractional) video frame, and where the ball is then."""
    u = at(IN, kf)
    pose = Pose(rest)
    solve_trunk(pose, u["pel"], u["Dp"], u["Dt"], u["Dh"])
    g = u["gir"]
    girdle(pose, "L", u["Dt"], math.degrees(g[0]), math.degrees(g[1]))
    girdle(pose, "R", u["Dt"], math.degrees(g[2]), math.degrees(g[3]))
    ra = solve_arm(pose, "R", u["wrist_R"], u["hand"], u["pole_arm_R"])
    pole_L = u["pole_arm_L"]
    la = solve_arm(pose, "L", u["wrist_L"], free_hand(kf), pole_L)
    f = smooth01((kf - K_REL) / FREE_BLEND)
    if f < 1.0:
        q_free, (q_hold, _) = pose.D["wrist.L"].copy(), hold_rot(kf)
        la = solve_arm(pose, "L", u["wrist_L"], q_hold.slerp(-q_free if q_hold.dot(q_free) < 0 else q_free, f), pole_L)
    legs = {}
    for s in "LR":
        ft = at(FEET[s], kf)
        D_foot = Quaternion((0, 0, 1), -math.radians(ft["heading"] - rest.heading[s])) @ Quaternion((1, 0, 0), -math.radians(ft["lift"]))
        bp = u["ankle_" + s] - D_foot @ (rest.H["foot." + s] - rest.ball[s])
        bp.z = max(bp.z, SOLE)
        legs[s] = solve_leg(pose, s, bp, ft["heading"], ft["lift"], u["pole_leg_" + s])
    # the ball: on the palm (meeting its flight's start over the last frames), then flying
    if kf < K_REL:
        q, along = pose.D["wrist.L"], hold_rot(kf)[1]
        on_palm = pose.head("wrist.L") + along * (q @ L_LONG0) + PALM_OUT * (q @ L_PALM0)
        if kf > K_REL - HOLD_BLEND:
            q_rel, along = hold_rot(K_REL)
            W_rel = IN[K_REL]["wrist_L"]
            palm_rel = W_rel + along * (q_rel @ L_LONG0) + PALM_OUT * (q_rel @ L_PALM0)
            on_palm = on_palm + smooth01((kf - K_REL + HOLD_BLEND) / HOLD_BLEND) * (flight(BA["t_release"]) - palm_rel)
        ball = on_palm
    else:
        ball = flight(t_of(kf))
    aim_eyes(pose, ball)
    return pose, ball, dict(ra=ra, la=la, legs=legs, u=u)


def racket_frame():
    bpy.context.view_layer.update()
    return bpy.data.objects["Racket"].matrix_world.copy()


# --- the racket for Fan: his serving grip and his rubbers --------------------------------------
def grip_basis(roll, yaw):
    """The racket in the hand (its matrix_basis): the rally grip rolled about the handle by roll and
    turned in the racket's plane by yaw, degrees, both about the pinch."""
    return (GRIP_BASIS0 @ Matrix.Translation(PINCH) @ Matrix.Rotation(math.radians(roll), 4, "Y")
            @ Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Translation(-PINCH))


def set_grip(roll, yaw, keyframe=None):
    racket = bpy.data.objects["Racket"]
    racket.rotation_mode = "QUATERNION"
    loc, rq, _ = grip_basis(roll, yaw).decompose()
    racket.location, racket.rotation_quaternion = loc, rq
    if keyframe is not None:
        racket.keyframe_insert("location", frame=keyframe)
        racket.keyframe_insert("rotation_quaternion", frame=keyframe)


def fan_racket():
    for pb in rest.rig.pose.bones:                 # the grip is set on the rig at rest
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    bpy.context.view_layer.update()
    racket = bpy.data.objects["Racket"]
    racket.matrix_world = RACKET_REST              # the rally grip, as the topspin rig holds it
    bpy.context.view_layer.update()
    global GRIP_BASIS0
    GRIP_BASIS0 = racket.matrix_basis.copy()
    set_grip(*GRIPS[0])
    # Fan plays black on the forehand (DHS Hurricane), red on the backhand
    fh, bh = bpy.data.objects["Racket FH Rubber"], bpy.data.objects["Racket BH Rubber"]
    m_fh, m_bh = fh.material_slots[0].material, bh.material_slots[0].material
    fh.material_slots[0].material, bh.material_slots[0].material = m_bh, m_fh
    print("racket: the pinch grip rolled %.0f deg about the handle and turned %.0f deg in its plane, pivoting to %.0f deg "
          "in the pinch through the swing, back in the rally grip by video frame %.0f; forehand %s, backhand %s"
          % (GRIPS[0][0], GRIPS[0][1], GRIPS[int(R_FROM) - 1][1], R_TO, fh.material_slots[0].material.name, bh.material_slots[0].material.name))


fan_racket()
for n, q in GRIP_FINGERS.items():
    rest.rig.pose.bones[n].rotation_quaternion = q


# --- baking -----------------------------------------------------------------------------------
def bake_video(name, kfs):
    """Key the rig (action `name`), the ball ("Ball " + name) and the racket's grip ("Grip " + name)
    at Blender frames 1.. for the fractional video frames kfs."""
    rig = rest.rig
    new_action(rig, name)
    ball = bpy.data.objects["Ball"]
    new_action(ball, "Ball " + name)
    new_action(bpy.data.objects["Racket"], "Grip " + name)
    ball.rotation_mode = "QUATERNION"
    ball.hide_render = ball.hide_viewport = False
    q, t_prev = Quaternion(), None
    for f, kf in enumerate(kfs, 1):
        pose, b, _ = solve_video(kf)
        apply_pose(pose, keyframe=f, extra=hand_fingers(kf))
        t = t_of(kf)
        if t_prev is not None and t > 0:
            w = spin(t)
            if w.length > 1e-6:
                q = Quaternion(w.normalized(), w.length * (t - max(t_prev, 0.0))) @ q
        ball.location = b
        ball.rotation_quaternion = q
        ball.keyframe_insert("location", frame=f)
        ball.keyframe_insert("rotation_quaternion", frame=f)
        set_grip(*grip_of(kf), keyframe=f)
        t_prev = t
    print("baked %s: %d frames" % (name, len(kfs)))
    return len(kfs)


# --- after the clip: the ready stance and the third ball ---------------------------------------
# The topspin project's forehand topspin (06_stroke.py, 08_ball.py) follows the serve: the receiver
# plays the serve back from where its ball is at T_OPP (a flick, with the topspin the stroke was
# made against), the video hands Fan over to the stroke's ready stance over HANDOVER (his feet step
# to the stance's), and his racket turns back in his fingers from the serving grip to the rally
# grip while he recovers. Serve time: seconds from the serve's contact.
T_OPP = 0.72                      # the receiver's hit
HANDOVER = (0.52, 0.88)            # serve time: from the video's stance to the stroke's
STEPS = {"L": (0.0, 0.6), "R": (0.4, 1.0)}   # each foot's step, as parts of the handover: first the left,
#                                                 standing wide and almost straight when the video ends
LEG_BENT = 0.985                  # in the handover a leg reaches no further than this much of its length
T_VEND = t_of(NV - 1)
TOP_T0 = -0.40                    # the topspin's own start (its time: from the opponent's hit)


_s = open(os.path.join(TOPSPIN, "scripts", "08_ball.py"), encoding="utf-8").read()
exec(_s[_s.index("def make_look"):], globals())      # the gaze over the topspin (after common.py's cut)


def setup_third_ball():
    global OPP_HIT, TBALL, LOOK_FN, HEAD_DIR_FN
    OPP_HIT = flight(T_OPP).copy()
    print("third ball: the receiver plays the serve back at %.2f s from (%.2f, %.2f, %.2f)" % (T_OPP, *OPP_HIT))
    solve_contact(rest)
    shape_contact(rest, verbose=False)
    TBALL = plan_ball()
    LOOK_FN = make_look(TBALL, hold=0.06, post=0.16)
    HEAD_DIR_FN = make_head_dir(rest, LOOK_FN, tau=0.07)


def _hinges():
    """The rest pose's hinge axes of the elbows and knees, as anim.py's solve_arm and solve_leg take
    them: each limb's second bone (upperarm02, upperleg02) turns its hinge where the limb bends."""
    r, out = rest, {}
    for s in "LR":
        ur = (r.H["lowerarm01." + s] - r.H["upperarm01." + s]).normalized()
        fr = (r.H["wrist." + s] - r.H["lowerarm01." + s]).normalized()
        out["arm_" + s] = ur.cross(fr).normalized()
        ur = (r.H["lowerleg01." + s] - r.H["upperleg01." + s]).normalized()
        x = r.X["upperleg02." + s]
        out["leg_" + s] = (x - ur * x.dot(ur)).normalized()
    return out


HINGE0 = _hinges()


def _angle(rad):
    return (rad + math.pi) % (2 * math.pi) - math.pi


def targets_of(pose):
    """What pose_from needs, read back from a solved pose. The elbows and knees are kept as their
    hinge axes, which stay across the limb however straight it is (a point to aim the joint at
    lies almost on the limb's line when it is straight, and the joint flips round it)."""
    T = dict(pel=pose.H["root"].copy(), Dp=pose.D["root"].copy(), Dt=pose.D["spine01"].copy(), Dh=pose.D["head"].copy())
    for s in "LR":
        T["clav_" + s] = pose.D["clavicle." + s].copy()
        T["wrist_" + s] = pose.head("wrist." + s).copy()
        T["elbow_" + s] = pose.D["upperarm02." + s] @ HINGE0["arm_" + s]
        T["hand_" + s] = pose.D["wrist." + s].copy()
        T["ankle_" + s] = pose.head("foot." + s).copy()
        T["knee_" + s] = pose.D["upperleg02." + s] @ HINGE0["leg_" + s]
        T["foot_" + s] = pose.D["foot." + s].copy()
        T["toes_" + s] = pose.D[rest.rig.data.bones["foot." + s].children[0].name].copy()
    return T


def pose_from(T):
    """A pose from its targets: the trunk's turns, the girdles, the wrists and ankles, the elbows'
    and knees' hinges, and how the hands and feet are turned."""
    pose = Pose(rest)
    solve_trunk(pose, T["pel"], T["Dp"], T["Dt"], T["Dh"])
    for s in "LR":
        pose.set("clavicle." + s, T["clav_" + s])
        pose.set("shoulder01." + s, T["clav_" + s])
    for s in "LR":
        S, W = pose.head("upperarm01." + s), T["wrist_" + s]
        solve_arm(pose, s, W, T["hand_" + s], (W - S).normalized().cross(T["elbow_" + s].normalized()))
    for s in "LR":
        D_yaw, D_foot = T["toes_" + s], T["foot_" + s]
        a = _angle(2 * math.atan2(D_yaw.z, D_yaw.w))
        q = D_yaw.inverted() @ D_foot
        lift = -math.degrees(_angle(2 * math.atan2(q.x, q.w)))
        D_f = Quaternion((0, 0, 1), a) @ Quaternion((1, 0, 0), -math.radians(lift))
        A = T["ankle_" + s]
        bp = A - D_f @ (rest.H["foot." + s] - rest.ball[s])
        w = (A - pose.head("upperleg01." + s)).normalized()
        solve_leg(pose, s, bp, rest.heading[s] - math.degrees(a), lift, w.cross(T["knee_" + s].normalized()))
    return pose


LEG = {s: (rest.H["lowerleg01." + s] - rest.H["upperleg01." + s]).length + (rest.H["foot." + s] - rest.H["lowerleg01." + s]).length
       for s in "LR"}


def keep_legs_bent(T, soft=0.01):
    """Lower the pelvis as far as it takes for both legs to reach their ankles a little bent (a
    straight leg's knee jumps as it straightens): eased in over `soft` metres."""
    pose = Pose(rest)
    solve_trunk(pose, T["pel"], T["Dp"], T["Dt"], T["Dh"])
    need = -1.0
    for s in "LR":
        H, A = pose.head("upperleg01." + s), T["ankle_" + s]
        L, dxy = LEG[s] * LEG_BENT, (H - A).xy.length
        need = max(need, (H.z - A.z) - math.sqrt(max(L * L - dxy * dxy, 0.0)))
    dz = 0.0 if need < -soft else (need + soft) ** 2 / (4 * soft) if need < soft else need
    T["pel"] = T["pel"] - Vector((0, 0, min(dz, 0.2)))
    return T


RUN_ON = 0.03    # s: past the clip's end its last motion runs on, dying away with this time constant
RUN_ON_KEYS = ("pel", "Dp", "Dt", "Dh", "clav_L", "clav_R", "wrist_L", "wrist_R", "elbow_L", "elbow_R", "hand_L", "hand_R")


def video_targets(t, pv):
    """The video's targets at serve time t (pv: its pose then). Past the clip's end the body's last
    motion runs on and dies away, so that the handover does not stop it dead; the feet go as their
    steps take them."""
    T = targets_of(pv)
    if t <= T_VEND:
        return T
    T0 = targets_of(solve_video(NV - 2)[0])
    g = RUN_ON / DT * (1.0 - math.exp(-(t - T_VEND) / RUN_ON))
    for n in RUN_ON_KEYS:
        a, b = T0[n], T[n]
        if isinstance(b, Quaternion):
            d = b @ a.inverted()
            if d.w < 0:
                d = -d
            ax, ang = d.to_axis_angle()
            T[n] = Quaternion(ax, ang * g) @ b
        else:
            T[n] = b + (b - a) * g
    return T


def handover(Tv, Tt, w):
    """The video's targets going over to the stroke's: everything by w, each foot over its own part
    of it, lifted on the way when it has somewhere to go."""
    T = blend(Tv, Tt, w)
    for s, (lo, hi) in STEPS.items():
        u = smooth01((w - lo) / (hi - lo))
        a, b = Tv["ankle_" + s], Tt["ankle_" + s]
        p = a.lerp(b, u)
        p.z += min(0.06, 0.3 * (b - a).xy.length) * 4 * u * (1 - u)
        T["ankle_" + s] = p
        for n in ("foot_", "toes_"):
            qa, qb = Tv[n + s], Tt[n + s]
            T[n + s] = qa.slerp(-qb if qa.dot(qb) < 0 else qb, u)
    return keep_legs_bent(T)


def ball_full(t, pose_ball):
    """The ball at serve time t: the video's (on the palm, then the serve) until the receiver's hit,
    then the topspin's."""
    if t < T_OPP:
        return pose_ball
    return sample(TBALL["rec"], t - T_OPP)


def spin_full(t):
    if t < T_OPP:
        return spin(t) if t > 0 else Vector()
    rec = TBALL["rec"]
    tt = t - T_OPP
    lo, hi = 0, len(rec) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        lo, hi = (m, hi) if rec[m][0] <= tt else (lo, m)
    return rec[lo][3]


def solve_full(t):
    """The rig and the ball at serve time t, the grip (roll, yaw) and the fingers: the pinch grip,
    pivoted and turned back to the rally grip as in the video (racket3d.py), and the free hand's
    fingers taken to the topspin's relaxed ones over the handover."""
    kv = k_of(min(t, T_VEND))
    grip = grip_of(kv)
    w = smooth01((t - HANDOVER[0]) / (HANDOVER[1] - HANDOVER[0]))
    if w <= 0.0:
        pose, b, _ = solve_video(k_of(t))
        return pose, ball_full(t, b), grip, hand_fingers(k_of(t))
    fg = hand_fingers(kv)
    fg.update({n: fg[n].slerp(q, w) for n, q in RELAXED_FINGERS_L.items()})
    pt, _, _ = solve_at(rest, max(TOP_T0, t - T_OPP))
    if w >= 1.0:
        return pt, ball_full(t, None), grip, fg
    pv, b, _ = solve_video(kv)
    pose = pose_from(handover(video_targets(t, pv), targets_of(pt), w))
    ball = ball_full(t, flight(t))
    aim_eyes(pose, ball)
    return pose, ball, grip, fg


def ball_events(t0, t1):
    """Every racket touch and bounce between serve times t0 and t1, for the soundtrack
    (scripts/mocap/soundtrack.py sounds them as the simulator does): the serve's from the video's
    flight, the receiver's hit and the third ball's from the topspin's record."""
    def vel(t, h=0.002):
        return (flight(t + h) - flight(t - h)) / (2 * h)
    ev = [dict(t=0.0, what="racket", kind="serve", vin=vel(-0.004).length, speed=vel(0.004).length, pos=list(flight(0.0)))]
    for name, t, x, y, z in BA["events"]:
        if name == "bounce" and t < T_OPP:
            ev.append(dict(t=t, what="bounce", v=list(vel(t - 0.004)), pos=[x, y, z]))
    rec = TBALL["rec"]
    ev.append(dict(t=T_OPP, what="racket", kind="flick", vin=vel(T_OPP - 0.004).length, speed=rec[0][2].length,
                   pos=list(rec[0][1])))
    for i in range(1, len(rec)):
        (ta, pa, va, _), (tb, pb, vb, _) = rec[i - 1], rec[i]
        if va.z < 0 <= vb.z and pb.z < 0.85:
            ev.append(dict(t=T_OPP + tb, what="bounce" if pb.z > 0.5 else "floor", v=list(va), pos=list(pb)))
        elif (vb - va).length > 3.0:
            ev.append(dict(t=T_OPP + tb, what="racket", kind="loop", vin=va.length, speed=vb.length, pos=list(pb)))
    ev = sorted((e for e in ev if t0 <= e["t"] <= t1), key=lambda e: e["t"])
    for e in ev:
        print("sound at %.3f s: %s%s" % (e["t"], e["what"], " (%s)" % e["kind"] if "kind" in e else ""))
    return ev


def bake_full(name, t0, t1, rate):
    """Key the whole sequence (the clip, the handover, the third ball) at `rate` samples a second,
    Blender frame 1 = t0: the rig, the ball ("Ball " + name) and the racket's grip ("Grip " + name)."""
    rig = rest.rig
    new_action(rig, name)
    ball = bpy.data.objects["Ball"]
    new_action(ball, "Ball " + name)
    ball.rotation_mode = "QUATERNION"
    ball.hide_render = ball.hide_viewport = False
    racket = bpy.data.objects["Racket"]
    new_action(racket, "Grip " + name)
    racket.rotation_mode = "QUATERNION"
    n = int(round((t1 - t0) * rate)) + 1
    q = Quaternion()
    for f in range(1, n + 1):
        t = t0 + (f - 1) / rate
        pose, b, grip, fingers = solve_full(t)
        apply_pose(pose, keyframe=f, extra=fingers)
        w = spin_full(t)
        if f > 1 and w.length > 1e-6:
            q = Quaternion(w.normalized(), w.length / rate) @ q
        ball.location = b
        ball.rotation_quaternion = q
        ball.keyframe_insert("location", frame=f)
        ball.keyframe_insert("rotation_quaternion", frame=f)
        set_grip(*grip, keyframe=f)
    print("baked %s: %d frames from %.3f s" % (name, n, t0))
    return n


def video_camera():
    """The broadcast camera as calibrated, keyed at Blender frame k + 1 for video frame k."""
    cam = bpy.data.objects.get("Video Cam")
    if cam is None:
        cam = bpy.data.objects.new("Video Cam", bpy.data.cameras.new("Video Cam"))
        bpy.context.scene.collection.objects.link(cam)
    new_action(cam, "Video Cam")
    cd = cam.data
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 36.0
    cd.clip_start, cd.clip_end = 1.0, 60.0
    cd.animation_data_create()
    cd.animation_data.action = None
    new_action(cd, "Video Lens")
    cam.rotation_mode = "QUATERNION"
    flip = Matrix.Diagonal((1.0, -1.0, -1.0))
    prev = None
    for k, (R, C, f) in enumerate(VCAM):
        q = (R.transposed() @ flip).to_quaternion()
        if prev is not None and q.dot(prev) < 0:
            q = -q
        prev = q
        cam.location = C
        cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=k + 1)
        cam.keyframe_insert("rotation_quaternion", frame=k + 1)
        cd.lens = f * 36.0 / CAMJ["height"]
        cd.keyframe_insert("lens", frame=k + 1)
    return cam


# --- the look (Workbench, as preview.py, with Fan's colours) ----------------------------------
COLORS = {
    "Player.body": (0.86, 0.69, 0.58, 1), "Player.high-poly": (0.10, 0.07, 0.05, 1),
    "Player.namuhekam_male_polo_shirt": (0.95, 0.42, 0.10, 1), "Player.short02": (0.06, 0.06, 0.08, 1),
    "Player.elvs_male_swim_shorts1": (0.06, 0.06, 0.08, 1), "Player.punkduck_tennis_shoes": (0.95, 0.95, 0.95, 1),
    "Racket FH Rubber": (0.04, 0.04, 0.04, 1), "Racket BH Rubber": (0.85, 0.06, 0.06, 1),
    "Racket Blade": (0.80, 0.62, 0.38, 1), "Racket Handle": (0.80, 0.62, 0.38, 1),
    "Ball": (1.0, 1.0, 1.0, 1), "Net": (0.92, 0.92, 0.92, 1), "Net Tape": (1, 1, 1, 1),
    "Court Floor": (0.55, 0.24, 0.20, 1), "Outer Floor": (0.36, 0.20, 0.18, 1),
}
ENV = ("Court Floor", "Outer Floor", "Surround", "Panel", "Diag", "SS Path", "Ball Path", "Serve SS Path", "Serve Ball Path")


def wb_look(transparent=False):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_cavity = True
    sh.cavity_type = "WORLD"
    sh.show_object_outline = True
    sh.object_outline_color = (0.08, 0.08, 0.08)
    sh.show_shadows = not transparent
    sh.shadow_intensity = 0.35
    sc.display.render_aa = "8"
    sc.render.film_transparent = transparent
    sc.render.use_motion_blur = False
    if sc.world:
        sc.world.color = (0.90, 0.91, 0.93)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    for ob in bpy.data.objects:
        if ob.type in ("MESH", "CURVE"):
            name = ob.name
            if name in COLORS:
                ob.color = COLORS[name]
            elif name.startswith("Table Top"):
                ob.color = (0.10, 0.24, 0.48, 1)
            elif "Line" in name:
                ob.color = (1, 1, 1, 1)
            elif name.startswith("Surround"):
                ob.color = (0.12, 0.16, 0.30, 1)
            elif name.startswith(("Leg", "Foot", "Wheel", "Apron", "Brace", "Cross", "Net Post", "Net Clamp")):
                ob.color = (0.20, 0.20, 0.22, 1)
            for md in ob.modifiers if ob.type == "MESH" else ():
                if md.type == "SUBSURF":
                    md.render_levels = min(md.render_levels, 1)
            ob.hide_render = transparent and name.startswith(ENV)
        if ob.name in ("Player.eyebrow001", "Player.eyelashes02", "Player.teeth_base", "Player.tongue01"):
            ob.hide_render = True
    lc = bpy.context.view_layer.layer_collection.children.get("Diagnostics")
    if lc:
        lc.exclude = True


def render_frames(out_dir, cam, f0, f1, res):
    sc = bpy.context.scene
    sc.camera = cam
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = res[0], res[1], 100
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    sc.frame_start, sc.frame_end = f0, f1
    r.filepath = os.path.join(out_dir, "f_")
    r.use_overwrite = True
    bpy.ops.render.render(animation=True)


# four cameras around the server, framing both where he serves (the backhand corner, facing the
# right sideline) and where he plays the third ball (the topspin's stance behind the middle)
AIM = Vector((-0.70, -1.78, 0.85))
VIEWS = {"side": ((3.0, -4.0, 1.2), 46.0, "Спереди-справа"), "back": ((-1.0, -6.6, 1.5), 55.0, "Сзади"),
         "front": ((-0.2, 4.8, 1.9), 72.0, "Со стороны соперника"), "top": ((-0.70, -1.90, 6.8), 68.0, "Сверху")}


def view_camera(name, res):
    loc, lens, _ = VIEWS[name]
    cam = bpy.data.objects.get("MV " + name)
    if cam is None:
        cam = bpy.data.objects.new("MV " + name, bpy.data.cameras.new("MV " + name))
        bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    look_at(cam, AIM)
    cam.data.lens = lens
    cam.data.sensor_fit = "AUTO"
    return cam


def report(frames):
    rk = {fr["i"]: fr for fr in RK["frames"]}
    for k in frames:
        pose, ball, rep = solve_video(k)
        apply_pose(pose, extra=hand_fingers(k))
        set_grip(*grip_of(k))
        M = racket_frame()
        u = rep["u"]
        tip = M @ TIP_LOCAL
        print("frame %3d (%+.3f s): arm R miss %.1f mm (elbow %.0f deg, rig elbow %.1f cm off the fit's), "
              "arm L miss %.1f mm, legs miss %.1f/%.1f mm (knees %.0f/%.0f), tip %.1f mm off racket3d's"
              % (k, t_of(k), 1000 * rep["ra"]["err"], rep["ra"]["elbow_flex"],
                 100 * (pose.head("lowerarm01.R") - u["elbow_R"]).length, 1000 * rep["la"]["err"],
                 1000 * rep["legs"]["L"]["err"], 1000 * rep["legs"]["R"]["err"],
                 rep["legs"]["L"]["knee_flex"], rep["legs"]["R"]["knee_flex"],
                 1000 * (tip - Vector(rk[k]["tip"])).length))
    # the ball on the racket at contact
    pose, ball, rep = solve_video(KC)
    apply_pose(pose, extra=hand_fingers(KC))
    set_grip(*grip_of(KC))
    M = racket_frame()
    loc = M.inverted() @ ball
    print("contact (video frame %.2f): the ball's centre in the racket's frame (%.1f, %.1f, %.1f) mm; "
          "off the forehand rubber %.1f mm, %.1f cm from the head's centre"
          % (KC, *(1000 * loc), 1000 * (loc.z - RUBBER_Z - 0.020), 100 * (loc - CENTRE_LOCAL).xy.length))


if MODE == "build":
    report([0, 15, 30, 50, 70, 90, 100, 110, 120, 128, 134, 136, 137, 140, 145, 150, 160, 170, 180, 190, 200, 216])
    print("build: %.1f s" % (time.time() - T_RUN))

if MODE == "compare":
    bake_video("Mocap Video", list(range(NV)))
    cam = video_camera()
    wb_look(transparent=True)
    render_frames(os.path.join(PREV, "compare"), cam, 1, NV, (540, 960))
    safe_save()
    print("compare: %d frames, %.1f s" % (NV, time.time() - T_RUN))

if MODE == "sheet":
    bake_video("Mocap Video", list(range(NV)))
    wb_look()
    keys = [int(x) for x in args[1].split(",")] if len(args) > 1 else [0, 30, 70, 100, 120, 130, 137, 150, 170]
    files = []
    sc = bpy.context.scene
    for name in ("side", "back", "front", "top"):
        cam = view_camera(name, (480, 480))
        sc.camera = cam
        for k in keys:
            sc.frame_set(k + 1)
            p = os.path.join(PREV, "keys", "%s_%03d.png" % (name, k))
            r = sc.render
            r.resolution_x, r.resolution_y, r.resolution_percentage = 480, 480, 100
            r.filepath = p
            bpy.ops.render.render(write_still=True)
            files.append(p)
    compose(os.path.join(PREV, "sheet.png"), files, len(keys))
    print("sheet: %.1f s" % (time.time() - T_RUN))

if MODE == "check_handover":
    # how fast each joint moves through the handover, every 1/240 s: a jump at the handover's edges,
    # the video's end or the receiver's hit shows as a spike in speed or turn
    setup_third_ball()
    JOINTS = ("root", "spine05", "head", "upperarm01.R", "lowerarm01.R", "wrist.R", "lowerarm01.L", "wrist.L",
              "lowerleg01.L", "foot.L", "lowerleg01.R", "foot.R")
    t0c, t1c = (float(x) for x in args[1].split(",")) if len(args) > 1 else (0.40, 1.00)
    def rebuilt(p):
        q = pose_from(targets_of(p))
        return max((q.head(n) - p.head(n)).length for n in q.D if n in p.D)
    for k in (197, 205, 212, 216):
        print("rebuilt video frame %d: %.2f mm at most" % (k, 1000 * rebuilt(solve_video(k)[0])))
    for tt in (-0.2, 0.0, 0.16):
        print("rebuilt topspin at %.2f s: %.2f mm at most" % (tt, 1000 * rebuilt(solve_at(rest, tt)[0])))
    def knee_jumps(label, poses):
        for s_ in "LR":
            K = [p.head("lowerleg01." + s_).copy() for _, p in poses]
            v = [(K[i] - K[i - 1]).length * 240 for i in range(1, len(K))]
            worst = sorted(((abs(v[i] - v[i - 1]), poses[i + 1][0], v[i - 1], v[i]) for i in range(1, len(v))), reverse=True)[:3]
            print("%s knee %s: largest speed jumps %s" % (label, s_, ", ".join("at %.3f %.1f -> %.1f m/s" % (t, a_, b_) for _, t, a_, b_ in worst)))
    knee_jumps("video", [(t_of(196) + i / 240, solve_video(k_of(t_of(196) + i / 240))[0]) for i in range(int((T_VEND - t_of(196)) * 240))])
    knee_jumps("topspin (its own time)", [(-0.25 + i / 240, solve_at(rest, -0.25 + i / 240)[0]) for i in range(int(0.45 * 240))])
    rows, prev = [], None
    for i in range(int(round(t0c * 240)), int(round(t1c * 240)) + 1):
        t = i / 240
        pose, b, _, _ = solve_full(t)
        P = {n: pose.head(n).copy() for n in JOINTS}
        Q = pose.D["wrist.R"].copy()
        if prev:
            sp = {n: (P[n] - prev[0][n]).length * 240 for n in JOINTS}
            turn = math.degrees(prev[1].rotation_difference(Q).angle) * 240
            rows.append((t, sp, turn))
        prev = (P, Q)
    jumps = []
    for (ta, sa, wa), (tb, sb, wb) in zip(rows, rows[1:]):
        for n in JOINTS:
            jumps.append((abs(sb[n] - sa[n]), tb, n, sa[n], sb[n]))
        jumps.append((abs(wb - wa) / 100, tb, "hand turn (deg/s / 100)", wa / 100, wb / 100))
    jumps.sort(reverse=True)
    for d, t, n, a_, b_ in jumps[:12]:
        print("t %.3f: %s speed %.2f -> %.2f m/s" % (t, n, a_, b_))
    for t, sp, turn in rows[::12]:
        print("t %.3f: root %.2f wrist.R %.2f foot.L %.2f foot.R %.2f m/s, hand turns %.0f deg/s"
              % (t, sp["root"], sp["wrist.R"], sp["foot.L"], sp["foot.R"], turn))

def racket_points():
    """Points on the racket in its own frame (origin at the butt, +y up the handle, +z the forehand
    normal): the head's outline on both rubbers' faces and the handle's four edges."""
    out = []
    for j in range(32):
        a = 2 * math.pi * j / 32
        c, s = math.cos(a), math.sin(a)
        x = 0.0755 * math.copysign(abs(c) ** (2 / 2.35), c)
        y = 0.178 + 0.079 * math.copysign(abs(s) ** (2 / 2.35), s)
        for z in (-0.0075, 0.0075):
            out.append(Vector((x, y, z)))
    for i in range(11):
        y = 0.1 * i / 10
        for x, z in ((-0.0125, -0.0115), (0.0125, -0.0115), (-0.0125, 0.0115), (0.0125, 0.0115)):
            out.append(Vector((x, y, z)))
    return out


def table_depth(M, pts):
    """How deep the racket (matrix_world M) is in the table: its deepest point under the top within the
    top's outline (m, 0 if none), and the point's height over the floor."""
    tz = globals().get("TABLE_Z", 0.76)
    worst, z = 0.0, None
    for p in pts:
        q = M @ p
        if abs(q.x) < 0.7625 and abs(q.y) < 1.37 and q.z < tz:
            d = min(tz - q.z, 0.7625 - abs(q.x), 1.37 - abs(q.y))
            if d > worst:
                worst, z = d, q.z
    return worst, z


if MODE == "check_table":
    # every 1/240 s of the whole sequence: is any of the racket under the table's top?
    setup_third_ball()
    PTS = racket_points()
    t0c, t1c = (float(x) for x in args[1].split(",")) if len(args) > 1 else (t_of(0), 2.17)
    hits = []
    for i in range(int(math.ceil(t0c * 240)), int(math.floor(t1c * 240)) + 1):
        t = i / 240
        pose, b, grip, fingers = solve_full(t)
        apply_pose(pose, extra=fingers)
        set_grip(*grip)
        d, z = table_depth(racket_frame(), PTS)
        if d > 0:
            hits.append((t, d, z))
    if not hits:
        print("check_table: the racket stays out of the table from %.3f to %.3f s" % (t0c, t1c))
    runs = []
    for t, d, z in hits:
        if runs and t - runs[-1][1] < 1.5 / 240:
            runs[-1][1] = t
            if d > runs[-1][2]:
                runs[-1][2:] = [d, t]
        else:
            runs.append([t, t, d, t])
    for a, b_, d, tw in runs:
        print("check_table: the racket is in the table from %.3f to %.3f s (video frames %.0f-%.0f), %.1f cm deep at %.3f s"
              % (a, b_, k_of(a), k_of(b_), 100 * d, tw))

if MODE == "arm_l":
    # the free arm frame by frame: how it bends and turns (for checking the swing back behind him)
    prev = None
    for k in range(int(args[1]) if len(args) > 1 else 100, int(args[2]) if len(args) > 2 else 200, 2):
        pose, _, rep = solve_video(k)
        la = rep["la"]
        q = pose.D["upperarm01.L"]
        turn = 0.0 if prev is None else math.degrees(prev.rotation_difference(q).angle)
        prev = q.copy()
        W = pose.head("wrist.L")
        palm = (pose.D["wrist.L"] @ L_PALM0).dot((VCAM[min(k, NV - 1)][1] - W).normalized())
        print("frame %3d: elbow %5.1f, forearm turn %6.1f, upper arm twist %6.1f, wrist bend %5.1f, upper arm turned %5.1f deg since 2 frames; "
              "palm to the camera %+.2f, hand angles %s"
              % (k, la["elbow_flex"], la["pron"], la["upper_twist"], la["wrist_swing"], turn, palm, tuple(round(v) for v in free_hand(k))))


if MODE == "check_legs":
    # the rig's legs, frame by frame: how close the thighs and the shins come (capsules as fit_report.py
    # takes them: thigh 6.8 cm, shin 4.7 cm thick) and how far each knee is from the fit's
    R_LEG = {"thigh": 0.068, "shin": 0.047}

    def seg_gap(a0, a1, b0, b1):
        """The least distance between segments a0-a1 and b0-b1."""
        best = min((p - q).length for p, q in ((a0, b0), (a0, b1), (a1, b0), (a1, b1)))
        da, db = a1 - a0, b1 - b0
        for i in range(21):
            p = a0 + da * (i / 20)
            t = max(0.0, min(1.0, (p - b0).dot(db) / max(db.length_squared, 1e-12)))
            best = min(best, (p - (b0 + db * t)).length)
        return best
    worst = []
    for k in range(NV):
        pose, _, rep = solve_video(k)
        u = rep["u"]
        H, K, A = ({s_: pose.head(n + "." + s_) for s_ in "LR"} for n in ("upperleg01", "lowerleg01", "foot"))
        gaps = {"thigh": seg_gap(H["L"], K["L"], H["R"], K["R"]) - 2 * R_LEG["thigh"],
                "shin": seg_gap(K["L"], A["L"], K["R"], A["R"]) - 2 * R_LEG["shin"],
                "thigh-shin": min(seg_gap(H["L"], K["L"], K["R"], A["R"]), seg_gap(H["R"], K["R"], K["L"], A["L"])) - R_LEG["thigh"] - R_LEG["shin"]}
        knee = {s_: (K[s_] - u["knee_" + s_]).length for s_ in "LR"}
        g = min(gaps.values())
        worst.append((g, k))
        if k % 10 == 0 or g < 0.0:
            print("frame %3d: %s; knees %.1f/%.1f cm off the fit's" % (k, ", ".join("%s %+.1f cm" % (n, 100 * v) for n, v in gaps.items()),
                                                                     100 * knee["L"], 100 * knee["R"]))
    worst.sort()
    print("closest: " + ", ".join("frame %d %+.1f cm" % (k, 100 * g) for g, k in worst[:6]))
    # and how far each limb bone turns from one video frame to the next: a limb spinning about itself
    # (where it is almost straight) shows here, not in its joints' places
    BONES = ("upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L", "upperarm01.R", "upperarm02.R",
             "lowerarm01.R", "lowerarm02.R", "wrist.R", "upperleg01.L", "upperleg02.L", "lowerleg01.L",
             "upperleg01.R", "upperleg02.R", "lowerleg01.R", "spine03", "neck01", "head")
    prev, turns = None, []
    for k in range(NV):
        pose = solve_video(k)[0]
        D = {n: pose.D[n].copy() for n in BONES if n in pose.D}
        if prev:
            for n in D:
                if n in prev:
                    a_ = math.degrees(prev[n].rotation_difference(D[n]).angle)
                    turns.append((min(a_, 360.0 - a_), k, n))
        prev = D
    turns.sort(reverse=True)
    print("largest turns from one video frame to the next: " + ", ".join("%s at %d %.0f deg" % (n, k, a_) for a_, k, n in turns[:14]))

if MODE in ("final", "final_sheet"):
    setup_third_ball()
    T1 = T_OPP + T_END
    wb_look()
    if MODE == "final_sheet":
        times = [float(x) for x in args[1].split(",")] if len(args) > 1 else [0.3, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.34, 1.5, 1.8]
        bake_full("Mocap Full", times[0], times[-1], 240)
        sc = bpy.context.scene
        files = []
        for name in ("side", "back", "front", "top"):
            sc.camera = view_camera(name, (480, 480))
            for t in times:
                sc.frame_set(int(round((t - times[0]) * 240)) + 1)
                pth = os.path.join(PREV, "keys", "full_%s_%04d.png" % (name, int(round(t * 1000)) + 2000))
                r = sc.render
                r.resolution_x, r.resolution_y, r.resolution_percentage = 480, 480, 100
                r.filepath = pth
                bpy.ops.render.render(write_still=True)
                files.append(pth)
        compose(os.path.join(PREV, "full_sheet.png"), files, len(times))
        print("full sheet: %.1f s" % (time.time() - T_RUN))
    else:
        parts = args[1].split(",") if len(args) > 1 else ["rt", "slow"]
        cams = args[2].split(",") if len(args) > 2 else list(VIEWS)
        t0 = t_of(0)
        with open(os.path.join(PREV, "events.json"), "w") as fh:
            json.dump({"t0": t0, "t1": T1, "t_video_end": T_VEND, "events": ball_events(t0, T1)}, fh, indent=1)
        for part in parts:
            rate = 60 if part == "rt" else 240
            n = bake_full("Mocap " + part, t0, T1, rate)
            for name in cams:
                render_frames(os.path.join(PREV, "%s_%s" % (part, name)), view_camera(name, (640, 480)), 1, n, (640, 480))
        print("final: %.1f s" % (time.time() - T_RUN))

if MODE == "views":
    t0, t1 = t_of(0), t_of(NV - 1)
    n_rt = int((t1 - t0) * 60) + 1
    n_sl = int((t1 - t0) * 240) + 1
    wb_look()
    for part, n, rate in (("rt", n_rt, 60), ("slow", n_sl, 240)):
        bake_video("Mocap " + part, [k_of(t0 + i / rate) for i in range(n)])
        for name in VIEWS:
            render_frames(os.path.join(PREV, "%s_%s" % (part, name)), view_camera(name, (640, 480)), 1, n, (640, 480))
    safe_save()
    print("views: %d + %d frames, %.1f s" % (n_rt, n_sl, time.time() - T_RUN))

if MODE == "export_web":
    # the serve for the browser simulator (simulator/viewer/app/assets/serve_pendulum.json): every
    # video frame, what the solvers pose the rig from (the trunk's turns and the pelvis, the girdles,
    # each wrist's place and turn with its elbow's pole, each foot's ball, heading and lift with its
    # knee's pole), both hands' fingers, the racket in the wrist's frame and the ball, so that the
    # browser's solvers (motion.js, anim.py's port) pose the same rig, moved to where the simulation
    # meets the ball. Some frames' poses come along for checking that they do.
    ASSETS = os.path.join(os.path.dirname(SERVE), "simulator", "viewer", "app", "assets")
    RJ = json.load(open(os.path.join(ASSETS, "rig.json")))
    def turned(a, b):
        d = a.rotation_difference(b).angle
        return math.degrees(min(d, 2 * math.pi - d))
    worst = max(turned(Matrix([b["m"][i * 4:i * 4 + 4] for i in range(4)]).to_quaternion(), rest.R[b["name"]]) for b in RJ["bones"])
    off = max((Vector([b["m"][3], b["m"][7], b["m"][11]]) - rest.H[b["name"]]).length for b in RJ["bones"])
    print("rest pose against the browser's rig.json: bones turned %.4f deg, moved %.5f m at the most" % (worst, off))
    rig = rest.rig

    def r4(v, n=5):
        return [round(x, n) for x in v]

    def qw(q):
        return r4((q.w, q.x, q.y, q.z))

    racket = bpy.data.objects["Racket"]
    sweet_local = Vector(RJ["sweet"])
    F = {k: [] for k in ("pel", "Dp", "Dt", "Dh", "gir", "wristR", "handR", "poleR", "wristL", "handL", "poleL",
                         "footL", "kneeL", "footR", "kneeR", "racket", "ball", "palm")}
    FING = {n: [] for n in list(GRIP_FINGERS) + list(RELAXED_FINGERS_L)}
    CHECK = {}
    check_at = (0, 15, 30, 60, 100, 128, 136, 137, 150, 170, 188, 200, NV - 1)
    miss = []
    for k in range(NV):
        pose, ball, rep = solve_video(k)
        u = rep["u"]
        F["pel"].append(r4(u["pel"]))
        F["Dp"].append(qw(u["Dp"]))
        F["Dt"].append(qw(u["Dt"]))
        F["Dh"].append(qw(u["Dh"]))
        F["gir"].append(r4([math.degrees(g) for g in u["gir"]], 3))
        for s in "RL":
            F["wrist" + s].append(r4(u["wrist_" + s]))
            F["hand" + s].append(qw(pose.D["wrist." + s]))
            F["pole" + s].append(r4(u["pole_arm_" + s]))
            miss.append((pose.head("wrist." + s) - u["wrist_" + s]).length)
        for s in "LR":
            ft = at(FEET[s], k)
            D_foot = Quaternion((0, 0, 1), -math.radians(ft["heading"] - rest.heading[s])) @ Quaternion((1, 0, 0), -math.radians(ft["lift"]))
            bp = u["ankle_" + s] - D_foot @ (rest.H["foot." + s] - rest.ball[s])
            bp.z = max(bp.z, SOLE)
            F["foot" + s].append(r4(list(bp) + [ft["heading"], ft["lift"]], 4))
            F["knee" + s].append(r4(u["pole_leg_" + s]))
        for n, q in hand_fingers(k).items():
            FING[n].append(qw(q))
        F["ball"].append(r4(ball))
        # the ball on the palm, in the free wrist's frame, until the release
        F["palm"].append(r4(pose.D["wrist.L"].inverted() @ (ball - pose.head("wrist.L"))) if k <= K_REL else None)
        if k in check_at:
            CHECK[str(k)] = dict(root=r4(pose.H["root"]), D={n: qw(q) for n, q in pose.D.items()})
    # the racket in the wrist's frame: the grip as the frame has it, the rig at rest (the racket
    # follows the wrist rigidly, so its place in the wrist's frame is the same in every pose)
    for pb in rig.pose.bones:
        pb.rotation_quaternion, pb.location = Quaternion(), Vector()
    for k in range(NV):
        set_grip(*grip_of(k))
        G = rest.M["wrist.R"].inverted() @ racket_frame()
        loc, q, _ = G.decompose()
        F["racket"].append(qw(q) + r4(loc))
    G_rally = Matrix([RJ["grip_fh"][i * 4:i * 4 + 4] for i in range(4)])
    G_end = rest.M["wrist.R"].inverted() @ racket_frame()
    print("the racket after the regrip against the browser's rally grip: %.3f deg, %.2f mm; its scale %s"
          % (turned(G_end.to_quaternion(), G_rally.to_quaternion()), 1000 * (G_end.translation - G_rally.translation).length,
             tuple(round(x, 5) for x in G_end.to_scale())))
    # at contact: the ball and the sweet spot
    pc, bc, _ = solve_video(KC)
    set_grip(*grip_of(KC))
    Gc = rest.M["wrist.R"].inverted() @ racket_frame()
    Mw = Matrix.Translation(pc.head("wrist.R")) @ (pc.D["wrist.R"] @ rest.R["wrist.R"]).to_matrix().to_4x4()
    ss = Mw @ Gc @ sweet_local
    face = (Mw @ Gc).to_3x3().normalized() @ Vector((0, 0, 1))
    hit = (Mw @ Gc).inverted() @ bc                 # the ball's centre at contact in the racket's frame
    out = dict(
        note=("Fan Zhendong's pendulum backspin serve (youtube VyIjroz-kPM), the solvers' inputs every video frame "
              "in the player's own frame (a right-hander at the near end facing +y, the table's centre on the floor "
              "at the origin), as serve/scripts/mocap_serve.py solve_video poses the rig: quaternions w, x, y, z; "
              "girdles in degrees (elevation and protraction, left then right); feet: the ball of the foot, heading and "
              "lift (deg); racket: its turn and place in the right wrist's frame; palm: the ball in the left wrist's "
              "frame until the release; time 0 is the contact"),
        dt=DT, t0=t_of(0), n=NV, t_release=t_of(K_REL), t_regrip=[t_of(R_FROM), t_of(R_TO)],
        contact=r4(bc), sweet=r4(ss), face=r4(face.normalized()), hit=r4(hit), v_out=r4(B3["v_out"]), v_release=r4(B3["v_release"]),
        frames=F, fingers=FING, check=CHECK)
    path = os.path.join(ASSETS, "serve_pendulum.json")
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("wrote %s, %d KB; the wrists %.1f mm off their places at the most; at contact the sweet spot %.1f mm from the ball"
          % (path, os.path.getsize(path) // 1024, 1000 * max(miss), 1000 * (ss - bc).length))
