# Points from the simulator played by two players in Blender: the scene, the player and the
# racket of the topspin animations (~/Documents/TableTennisTopspin), driven by a ttsim replay
# (`ttsim replay A B -o x.json`, `ttsim lost ... --replay x.json`), rendered point by point.
#
#   blender -b <TableTennisTopspin.blend> --python replay_bl.py -- REPLAY.json OUT_DIR \
#       [--points 1,3-4] [--res 1280x720] [--samples 24] [--frames A-B] [--save FILE.blend]
#       [--check | --stills | --overlay]
#
# OUT_DIR/pNN/f_####.png are the frames of point NN, OUT_DIR/pNN/overlay.json what encode.py
# writes over them (render_replay.sh runs both). --check plans the points and prints how close
# each contact is, --stills renders two views of every contact, --overlay writes only the
# overlays, --frames renders only those frames of each point.
#
# The simulation gives the hips' path, every stroke's contact point, its kind and wing, and the
# ball. Each player is posed in their own frame (a right-hander at the near end, as the
# simulator's frames): the far player is the same pose turned half a turn, a left-hander its
# mirror image, through an empty the rig hangs from. The poses are those of the topspin
# animations: every stroke is three key poses of the arm (end of the backswing, contact, end of
# the follow-through), each solved by the same optimizer (sweet spot on its point, the face as
# the stroke wants it, the joints within their ranges and near the stroke's usual angles), with
# the trunk turning, leaning and the hips bending to bring the shoulder where the stroke needs it;
# the anatomy is interpolated between the keys. The feet step when the hips move away from them,
# the head and eyes follow the ball, the free hand holds and tosses the ball for the serve.
# Nothing is saved into the topspin project: the frames go to OUT_DIR.
import bpy, sys, os, json, math, time, bisect, copy
from mathutils import Vector, Matrix, Quaternion

T_RUN = time.time()
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(ARGS) < 2:
    raise SystemExit("usage: blender -b TableTennisTopspin.blend --python replay_bl.py -- REPLAY.json OUT_DIR [options]")


def opt(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


REPLAY, OUT = os.path.abspath(ARGS[0]), os.path.abspath(ARGS[1])
PROJECT = os.path.dirname(bpy.data.filepath)
exec(open(os.path.join(PROJECT, "scripts", "anim.py")).read(), globals())
_src = open(os.path.join(PROJECT, "scripts", "05_grip.py")).read()
exec(_src[_src.index("def fq("):_src.index("def apply_fingers(")], globals())   # the grip's finger poses

PELVIS_Z = 0.815          # the hips' height in the ready stance (root bone over the floor)
BALL_R = 0.02
ARM7 = ("az", "el", "elbow", "swivel", "pron", "flex", "dev")
READY_ARM = (-8.0, -38.0, 90.0, 0.0, 20.0, 5.0, -5.0)      # racket in front of the belly
SERVE_HOLD_ARM = (40.0, -72.0, 55.0, 10.0, 20.0, 0.0, -10.0)  # racket by the right thigh
RELAX_ARM = (-5.0, -62.0, 70.0, 10.0, 15.0, 5.0, -5.0)
FH_LIMITS = ((-60, 110), (-80, 85), (-65, 70), (-32, 20))   # swivel, pronation, flexion, deviation
BH_LIMITS = ((-60, 120), (-72, 60), (-65, 75), (-32, 20))
READY = dict(pel_yaw=12.0, pel_lean=27.0, pel_side=0.0, tho_yaw=12.0, tho_lean=36.0, tho_side=0.0, stance=10.0)
REACHING = {"push": 12.0, "flick": 12.0}   # the right shoulder pushed forward at contact (deg)


def pel_lean(tho_lean):
    """The hips tip forward with the thorax: a deep lean bends at the hips, not only the spine."""
    return clamp(27.0 + 0.45 * (tho_lean - 36.0), 10.0, 45.0)


# ----------------------------------------------------------------------------- small helpers
def clamp(x, a, b):
    return a if x < a else b if x > b else x


def smooth(u):
    u = clamp(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def dir_ae(az, el):
    az, el = math.radians(az), math.radians(el)
    return Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)))


def ae(v):
    v = v.normalized()
    return math.degrees(math.atan2(v.x, v.y)), math.degrees(math.asin(clamp(v.z, -1.0, 1.0)))


def ang(u, v):
    return math.degrees(math.acos(clamp(u.normalized().dot(v.normalized()), -1.0, 1.0)))


def clone(p0):
    p = Pose(p0.rest)
    p.D, p.H = dict(p0.D), dict(p0.H)
    return p


def V3(t):
    return Vector(t)


# ----------------------------------------------------------------------------- the strokes
# Measured from the topspin animations, relative to the right shoulder in the heading frame
# (horizontal, turned with the thorax; x right, y forward, z up): the sweet spot at contact,
# the backswing and the follow-through as offsets from it, the face and the tip (azimuth from
# forward to the right, elevation), elbow flexion and the hand's priors at the three keys.
REF = {
    "fh": dict(face=((-36.5, -40.7), (-36.2, -35.6), (-67.4, -35.0)), tip=((64.8, -12.8), (27.0, 32.2), (-115.8, 43.5)),
               elbow=(46.0, 59.1, 100.8), prior=((15, 40, -20, -20), (23.8, 24.6, -8.0, -16.1), (7.3, 59.3, 10.1, 0.1)),
               db=(-0.10, -0.30, -0.38), df=(-0.67, -0.09, 0.32), elbow_pos=None,
               gr=((-3, -8), (2, 0), (10, 12)), gl=((3, 10), (0, 0), (2, -10)), side=(11, 4, -6),
               lh=((0.24, 0.30, -0.08), (0.02, 0.22, -0.20), (-0.16, 0.02, -0.30)),
               lpole=((-0.60, -0.10, -0.80), (-0.50, -0.30, -0.80), (-0.35, -0.55, -0.75)), lpron=(75.0, 60.0, 40.0),
               limits=FH_LIMITS),
    "bh": dict(face=((-15.0, -62.0), (23.4, -35.5), (15.0, -20.0)), tip=((-100.0, 0.0), (-54.0, 28.0), (60.0, 38.0)),
               elbow=(96.0, 72.0, 66.0), prior=((40, -50, 45, -20), (40, -55, 14, -12), (40, -45, -25, 0)),
               db=(-0.03, -0.40, -0.20), df=(0.61, 0.07, 0.24),
               elbow_pos=((0.04, 0.07, -0.24), (0.05, 0.14, -0.21), (0.10, 0.22, -0.10)),
               gr=((-2, 12), (3, 8), (8, 6)), gl=((0, -4), (0, 0), (2, 4)), side=(1, -1, -3),
               lh=((-0.12, 0.30, -0.09), (-0.18, 0.27, -0.07), (-0.22, 0.20, -0.10)),
               lpole=((-0.55, -0.20, -0.80), (-0.55, -0.25, -0.80), (-0.60, -0.30, -0.75)), lpron=(60.0, 52.0, 45.0),
               limits=BH_LIMITS),
}


def K(c, db, df, face, elbow, prior, yaw, tb, tf, lean, fwd, fol, stance):
    return dict(c=Vector(c), db=Vector(db), df=Vector(df), face=face, elbow=elbow, prior=prior, yaw=yaw,
                tb=tb, tf=tf, lean=lean, fwd=fwd, fol=fol, stance=stance)


# Each kind: the contact it is played at (from the right shoulder, heading frame), its backswing
# and follow-through, the face's tilt at contact (deg, + open, - closed), the elbow's flexion, the
# hand's priors, the thorax's yaw at contact (deg, + right) and how far it turns back and through,
# its forward lean, the forward swing and the follow-through (s), the stance's yaw (+ right foot
# back). The topspins are the animations'; the rest are set around them.
KIND = {
    ("loop", "fh"): K((0.40, 0.40, -0.16), (-0.10, -0.30, -0.38), (-0.67, -0.09, 0.32), -36, 59, (24, 25, -8, -16), 23, 51, -53, 34, 0.13, 0.18, 25),
    ("drive", "fh"): K((0.38, 0.42, -0.14), (-0.05, -0.30, -0.18), (-0.50, 0.02, 0.26), -25, 70, (20, 20, -5, -15), 20, 35, -35, 33, 0.11, 0.14, 20),
    ("smash", "fh"): K((0.35, 0.40, 0.05), (0.08, -0.38, 0.12), (-0.55, 0.12, -0.20), -10, 80, (20, 25, -5, -10), 20, 50, -50, 26, 0.12, 0.18, 25),
    ("block", "fh"): K((0.32, 0.46, -0.16), (0.02, -0.10, -0.03), (-0.10, 0.12, 0.04), -20, 90, (15, 15, 0, -10), 12, 10, -10, 34, 0.06, 0.08, 12),
    ("flick", "fh"): K((0.28, 0.50, -0.25), (0.06, -0.14, -0.08), (-0.22, 0.12, 0.18), -10, 85, (20, 10, -25, -10), 10, 15, -20, 42, 0.08, 0.12, -25),
    ("push", "fh"): K((0.25, 0.50, -0.30), (0.05, -0.16, 0.08), (-0.06, 0.20, -0.07), 45, 100, (20, -35, 0, -10), 8, 10, -10, 45, 0.10, 0.12, -25),
    ("chop", "fh"): K((0.30, 0.18, -0.45), (0.06, -0.14, 0.42), (-0.36, 0.12, -0.30), 50, 105, (30, -45, 10, -10), 20, 40, -25, 30, 0.14, 0.16, 45),
    ("lob", "fh"): K((0.35, 0.22, -0.40), (0.05, -0.15, -0.40), (-0.28, 0.10, 0.55), 12, 70, (20, -10, -5, -15), 25, 35, -40, 18, 0.14, 0.16, 35),
    ("serve", "fh"): K((0.35, 0.32, -0.30), (0.12, -0.22, 0.15), (-0.25, 0.22, -0.06), 35, 90, (20, -20, 0, -10), 45, 25, -30, 30, 0.12, 0.20, 45),
    ("loop", "bh"): K((-0.30, 0.38, -0.12), (-0.03, -0.40, -0.20), (0.61, 0.07, 0.24), -35, 72, (40, -55, 14, -12), -6, -12, 16, 35, 0.13, 0.14, 0),
    ("drive", "bh"): K((-0.28, 0.40, -0.12), (-0.03, -0.30, -0.10), (0.45, 0.10, 0.18), -25, 80, (40, -45, 10, -12), -6, -10, 14, 34, 0.11, 0.12, 0),
    ("smash", "bh"): K((-0.25, 0.40, 0.0), (-0.05, -0.30, 0.05), (0.45, 0.15, -0.02), -12, 75, (40, -40, 5, -12), -6, -12, 16, 28, 0.12, 0.14, 0),
    ("block", "bh"): K((-0.20, 0.45, -0.12), (0.0, -0.10, -0.02), (0.08, 0.12, 0.03), -20, 85, (35, -35, 5, -12), -4, -4, 4, 34, 0.06, 0.08, 0),
    ("flick", "bh"): K((-0.18, 0.48, -0.22), (-0.08, -0.14, -0.04), (0.25, 0.10, 0.16), -10, 90, (40, -50, 30, -12), -4, -8, 10, 42, 0.08, 0.12, -15),
    ("push", "bh"): K((-0.15, 0.48, -0.28), (-0.04, -0.16, 0.06), (0.08, 0.20, -0.07), 45, 100, (35, 30, 0, -12), -2, -6, 6, 45, 0.10, 0.12, -15),
    ("chop", "bh"): K((-0.28, 0.18, -0.40), (0.0, -0.12, 0.40), (0.30, 0.12, -0.32), 50, 95, (40, 40, -5, -12), -30, -25, 20, 30, 0.14, 0.16, -35),
    ("lob", "bh"): K((-0.28, 0.20, -0.38), (-0.02, -0.15, -0.38), (0.25, 0.10, 0.50), 12, 75, (40, 0, 0, -12), -15, -15, 20, 18, 0.14, 0.16, -20),
    ("serve", "bh"): K((-0.25, 0.30, -0.30), (-0.15, -0.15, 0.05), (0.30, 0.15, -0.06), 30, 95, (40, 20, 10, -12), -10, -15, 15, 30, 0.12, 0.20, -10),
}


# ----------------------------------------------------------------------------- the scene
sc = bpy.context.scene
rest = setup_rig()
RACKET = bpy.data.objects["Racket"]
GRIP_FH = rest.M["wrist.R"].inverted() @ RACKET.matrix_world        # the racket in the wrist's frame
GRIP_BH = GRIP_FH @ Matrix.Diagonal((-1.0, 1.0, -1.0, 1.0))          # +Z out of the backhand rubber
SWEET = bpy.data.objects["Racket Sweet Spot"].matrix_basis.translation.copy()
ARM_L = ((rest.H["lowerarm01.R"] - rest.H["upperarm01.R"]).length, (rest.H["wrist.R"] - rest.H["lowerarm01.R"]).length)
LEG_L = (rest.H["lowerleg01.L"] - rest.H["upperleg01.L"]).length + (rest.H["foot.L"] - rest.H["lowerleg01.L"]).length
HIP_OFF = {s: rest.H[f"upperleg01.{s}"] - rest.H["root"] for s in ("L", "R")}
ANKLE_OFF = {s: rest.H[f"foot.{s}"] - rest.ball[s] for s in ("L", "R")}
for o in ("SS Path", "Ball Path"):
    if o in bpy.data.objects:
        bpy.data.objects[o].hide_render = True


def red_polo():
    m = bpy.data.materials["Polo Azure"].copy()
    m.name = "Polo Red"
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    src = bsdf.inputs["Base Color"].links[0].from_socket
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    nt.links.new(src, hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    hsv.inputs["Hue"].default_value = 0.87
    hsv.inputs["Saturation"].default_value = 1.15
    hsv.inputs["Value"].default_value = 0.95
    return m


def duplicate_player():
    """A second player: a linked copy of the rig, its meshes and its racket, in a red shirt."""
    rig = rest.rig
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in [rig] + list(rig.children_recursive):
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.duplicate(linked=True)
    rig_b = bpy.context.view_layer.objects.active
    rig_b.name = "Player B"
    for o in rig_b.children_recursive:
        for m in getattr(o, "modifiers", []):
            if m.type == "ARMATURE" and m.object != rig_b:
                m.object = rig_b
    shirt = next(o for o in rig_b.children if "polo_shirt" in o.name)
    shirt.material_slots[0].link = "OBJECT"
    shirt.material_slots[0].material = red_polo()
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    return rig_b


def hang(name, rig):
    e = bpy.data.objects.new(name, None)
    sc.collection.objects.link(e)
    rig.parent = e
    rig.matrix_parent_inverse = Matrix.Identity(4)
    return e


RIG_B = duplicate_player()
ANCHORS = [hang("Anchor A", rest.rig), hang("Anchor B", RIG_B)]
REST = [rest, copy.copy(rest)]
REST[1].rig = RIG_B
BALL = bpy.data.objects["Ball"]


def key_fingers(rig, f):
    for name, q in list(GRIP_FINGERS.items()) + list(RELAXED_FINGERS_L.items()):
        pb = rig.pose.bones[name]
        pb.rotation_quaternion = q
        pb.keyframe_insert("rotation_quaternion", frame=f, group=name)


# ----------------------------------------------------------------------------- pose pieces
def reach_of(elbow):
    L1, L2 = ARM_L
    return math.sqrt(L1 * L1 + L2 * L2 + 2 * L1 * L2 * math.cos(math.radians(elbow)))


def arm_pose(pose, D_yaw, X, grip=GRIP_FH):
    """The right arm from the wrist's place around the shoulder (heading frame: azimuth,
    elevation, elbow flexion) and the hand (swivel, pronation, flexion, deviation)."""
    az, el, elbow, swivel, pron, flex, dev = X
    S = pose.head("upperarm01.R")
    W = S + D_yaw @ (reach_of(elbow) * dir_ae(az, el))
    axis = (W - S).normalized()
    e1 = Vector((0, 0, -1))
    e1 = e1 - axis * e1.dot(axis)
    e1 = e1.normalized() if e1.length > 1e-6 else Vector((0, 1, 0))
    sw = math.radians(swivel)
    pole = math.cos(sw) * e1 + math.sin(sw) * e1.cross(axis)
    info = solve_arm(pose, "R", W, (pron, flex, dev), pole)
    return info, pose.matrix("wrist.R") @ grip


STARTS = [(daz, dl, dsw, dpr) for daz, dl in ((0, 0), (25, 0), (-25, 0), (0, 20)) for dsw in (0, -40, 40) for dpr in (0, 30)]
STARTS_FEW = [(0, 0, 0, 0), (25, 0, 0, 0), (-25, 0, 0, 0), (0, 0, -40, 0), (0, 0, 40, 0), (0, 20, 0, 30)]


def solve_key(pose0, D_yaw, target, face, tip, spec, grip, starts, extra=()):
    """Arm parameters that put the sweet spot on target with the face and the tip as given (own
    frame), the elbow near its flexion (and place), the hand within its limits, near its priors."""
    S = pose0.head("upperarm01.R")
    prior, w_prior = spec["prior"], spec.get("w_prior", (20.0, 20.0, 20.0, 20.0))
    w_face, w_tip, w_elbow = spec.get("w_face", 1.5), spec.get("w_tip", 15.0), spec.get("w_elbow", 8.0)
    limits, elbow_pos = spec["limits"], spec.get("elbow_pos")

    def evaluate(X):
        pose = clone(pose0)
        info, rk = arm_pose(pose, D_yaw, X, grip)
        return info, rk, rk @ SWEET

    def cost(X):
        info, rk, ss = evaluate(X)
        c = ((ss - target).length / 0.003) ** 2
        c += (ang(rk.col[2].xyz, face) / w_face) ** 2 + (ang(rk.col[1].xyz, tip) / w_tip) ** 2
        c += ((X[2] - spec["elbow"]) / w_elbow) ** 2
        c += 2.0 * (max(0.0, 5.0 - X[2]) ** 2 + max(0.0, X[2] - 150.0) ** 2)
        if elbow_pos is not None:
            c += ((info["E"] - elbow_pos).length / 0.03) ** 2
        for i, (lo, hi) in enumerate(limits):
            v = X[3 + i]
            c += 2.0 * (max(0.0, lo - v) ** 2 + max(0.0, v - hi) ** 2)
            c += ((v - prior[i]) / w_prior[i]) ** 2
        return c

    d = D_yaw.inverted() @ (target - S)
    az0, el0 = ae(d)
    begin = [[az0 + daz, el0 + dl, spec["elbow"], prior[0] + dsw, prior[1] + dpr, prior[2], prior[3]]
             for daz, dl, dsw, dpr in starts] + [list(x) for x in extra]
    best = None
    for X in begin:
        c0 = cost(X)
        for k in range(7):
            st = 8.0 / 2 ** k
            imp = True
            while imp:
                imp = False
                for i in range(7):
                    for sg in (1, -1):
                        Y = list(X)
                        Y[i] += sg * st
                        cy = cost(Y)
                        if cy < c0 - 1e-9:
                            X, c0, imp = Y, cy, True
        if best is None or c0 < best[1]:
            best = (X, c0)
    info, rk, ss = evaluate(best[0])
    return best[0], dict(err=(ss - target).length, face=ang(rk.col[2].xyz, face), cost=best[1])


def aim_eyes(pose, target, limit=35.0):
    """Both eyeballs (and the face bones they hang from) turned to look at target."""
    D_head = pose.D["head"]
    fwd = D_head @ Vector((0, 1, 0))
    for s in ("L", "R"):
        n = f"eye.{s}"
        chain, p = [], pose.rest.P[n]
        while p not in pose.D:
            chain.append(p)
            p = pose.rest.P[p]
        for c in reversed(chain):
            pose.set(c, pose.D[pose.rest.P[c]])
        want = (target - pose.head(n)).normalized()
        q = fwd.rotation_difference(want)
        if q.angle > math.radians(limit):
            q = Quaternion(q.axis, math.radians(limit))
        pose.set(n, q @ D_head)


# ----------------------------------------------------------------------------- data over time
class Chan:
    """Curves through keys: (t, value, mode), mode "flat" (the motion stops there) or a number
    (it passes through at that many times the Catmull-Rom speed). Values: floats or Vectors."""

    def __init__(self):
        self.raw, self.keys = {}, {}

    def key(self, name, t, v, mode="flat"):
        self.raw.setdefault(name, []).append((t, v, mode))

    def build(self):
        for name, ks in self.raw.items():
            ks = sorted(ks, key=lambda k: k[0])
            merged = []
            for k in ks:
                if merged and k[0] - merged[-1][0] < 0.008:
                    merged[-1] = k
                else:
                    merged.append(k)
            out = []
            for i, (t, v, mode) in enumerate(merged):
                tan = v * 0
                if not isinstance(mode, str) and 0 < i < len(merged) - 1:
                    (t0, v0, _), (t1, v1, _) = merged[i - 1], merged[i + 1]
                    tan = (v1 - v0) / (t1 - t0) * mode
                out.append((t, v, tan))
            self.keys[name] = out

    def at(self, name, t):
        return spline(self.keys[name], t)


class Grid:
    def __init__(self, t0, t1, dt):
        self.t0, self.dt = t0, dt
        self.n = int(math.ceil((t1 - t0) / dt)) + 1
        self.ts = [t0 + i * dt for i in range(self.n)]

    def at(self, arr, t):
        x = (t - self.t0) / self.dt
        i = int(clamp(math.floor(x), 0, self.n - 2))
        u = clamp(x - i, 0.0, 1.0)
        return arr[i] * (1 - u) + arr[i + 1] * u


class BallTrack:
    def __init__(self, flat):
        self.t = flat[0::4]
        self.p = [Vector((flat[i + 1], flat[i + 2], flat[i + 3])) for i in range(0, len(flat), 4)]

    def at(self, t):
        i = bisect.bisect_right(self.t, t) - 1
        if i < 0:
            return self.p[0].copy()
        if i >= len(self.t) - 1:
            return self.p[-1].copy()
        u = (t - self.t[i]) / max(1e-9, self.t[i + 1] - self.t[i])
        return self.p[i].lerp(self.p[i + 1], u)


def blur(arr, half):
    """Box blur over 2*half+1 samples (floats)."""
    n, out = len(arr), []
    acc = [0.0]
    for v in arr:
        acc.append(acc[-1] + v)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        out.append((acc[b] - acc[a]) / (b - a))
    return out


def erode(arr, half):
    n = len(arr)
    return [min(arr[max(0, i - half):min(n, i + half + 1)]) for i in range(n)]


# ----------------------------------------------------------------------------- one player
class Player:
    def __init__(self, i, info, point, ball, t_last):
        self.i, self.name, self.left = i, info["name"], bool(info["left"])
        self.far = i == 1
        self.sx = (-1 if self.far else 1) * (-1 if self.left else 1)
        self.sy = -1 if self.far else 1
        self.rest = REST[i]
        self.ball = ball
        self.start, self.end = point["start"], point["end"]
        self.toss = point.get("toss")
        self.t_last = t_last
        flat, step = point["bodies"][i], point["body_step"]
        self.hxy = [Vector((self.sx * flat[k], self.sy * flat[k + 1])) for k in range(0, len(flat), 2)]
        if len(self.hxy) < 2:
            self.hxy = [Vector((-0.30, -2.30))] * 2
        self.hstep = step
        self.C = Chan()
        self.zfix = None
        self.server = False
        self.strokes = self.read_strokes(point)

    # frames
    def own(self, v):
        return Vector((self.sx * v[0], self.sy * v[1], v[2]))

    def hips(self, t):
        x = (t - self.start) / self.hstep
        i = int(clamp(math.floor(x), 0, len(self.hxy) - 2))
        u = clamp(x - i, 0.0, 1.0)
        return self.hxy[i].lerp(self.hxy[i + 1], u)

    def ball_own(self, t):
        return self.own(self.ball.at(t))

    def read_strokes(self, point):
        out, prev_t = [], -1e9
        for s in point["strokes"]:
            if s["by"] != self.i or s["outcome"] == "no_shot":
                continue
            kind = s["kind"]
            T = dict(KIND[(kind, s["wing"])])
            st = dict(t=s["t"], kind=kind, wing=s["wing"], n=s["n"], T=T, R=REF[s["wing"]], top=s["top"],
                      serve=s["n"] == 1, miss=None, out=None)
            if s["at"] is not None:
                st["P"] = self.own(s["at"])
                st["out"] = self.own(s["out"]) if s["out"] else None
            else:
                # a stroke that never met the ball: swung at it (whiff) or reached for it (missed)
                if s["t"] <= prev_t + 0.2:
                    continue
                P = self.ball_own(s["t"])
                if (P.xy - self.hips(s["t"])).length > 1.6:
                    continue
                st["P"] = P - Vector((0, 0, 0.07)) if s["outcome"] == "whiff" else P
                st["miss"] = s["outcome"]
            if st["serve"]:
                self.server = True
                face_el = 55.0 if s["top"] < 0 else 30.0     # open, more so under a backspin serve
            else:
                face_el = T["face"]
            az = math.degrees(math.atan2(st["out"].x, st["out"].y)) if st["out"] else 0.0
            st["face"] = dir_ae(az, face_el)
            st["tb"], st["tc"], st["tf"] = s["t"] - T["fwd"], s["t"], s["t"] + T["fol"]
            if st["serve"] and self.toss is not None:
                st["b0"] = self.toss + 0.08
            else:
                st["b0"] = s["t"] - max(s["prep"], T["fwd"] + 0.15)
            st["amp_b"] = T["db"].length / Vector(st["R"]["db"]).length
            st["amp_f"] = T["df"].length / Vector(st["R"]["df"]).length
            out.append(st)
            prev_t = s["t"]
        return out

    # -- trunk: where the hips go and how the trunk turns and leans to bring the shoulder to the
    #    place the stroke wants it, with the contact at the stroke's usual spot from the shoulder
    def place(self, st):
        T, P, tc = st["T"], st["P"], st["tc"]
        H = self.hips(tc)
        side_c = st["R"]["side"][1]
        gr = (st["R"]["gr"][1][0], st["R"]["gr"][1][1] + REACHING.get(st["kind"], 0.0))
        z_hi = 0.08 if P.z < 1.5 else 0.08 + min(0.30, P.z - 1.5)
        reach = min(0.62, T["c"].length) - 0.02

        def shoulder(X):
            dx, dy, dz, dyaw, dlean, dside = X
            yaw = T["yaw"] + dyaw
            D_tho = body_rot(yaw, T["lean"] + dlean, side_c + dside)
            D_pel = body_rot(READY["pel_yaw"] + 0.55 * (yaw - READY["tho_yaw"]), pel_lean(T["lean"] + dlean), 0.4 * (side_c + dside))
            pose = Pose(self.rest)
            solve_trunk(pose, Vector((H.x + dx, H.y + dy, PELVIS_Z + SOLE + dz)), D_pel, D_tho, D_tho)
            girdle(pose, "R", D_tho, gr[0], gr[1])
            return pose.head("upperarm01.R"), body_rot(yaw, 0.0, 0.0)

        def cost(X):
            S, D_yaw = shoulder(X)
            c = ((S + D_yaw @ T["c"] - P).length / 0.05) ** 2
            c += (max(0.0, (P - S).length - reach) / 0.004) ** 2           # within the arm's easy reach
            # lower hips cost more than a deeper lean: a low ball is met bent over, not kneeling
            c += (X[0] ** 2 + X[1] ** 2) / 0.15 ** 2 + (X[2] / 0.11) ** 2 + (X[3] / 25.0) ** 2 + (X[4] / 16.0) ** 2 + (X[5] / 10.0) ** 2
            c += (max(0.0, abs(side_c + X[5]) - 25.0) / 2.0) ** 2
            c += 50.0 * (max(0.0, -0.32 - X[2]) ** 2 + max(0.0, X[2] - z_hi) ** 2) / 0.01
            lean = T["lean"] + X[4]
            c += (max(0.0, 2.0 - lean) ** 2 + max(0.0, lean - 75.0) ** 2) / 4.0
            c += 50.0 * max(0.0, (H.y + X[1]) - (-1.42)) ** 2 / 0.01     # the hips stay off the table
            return c

        steps = (0.08, 0.08, 0.08, 8.0, 8.0, 8.0)
        best = None
        for X in ([0.0] * 6, [0, 0, 0, 0, 15.0, 0], [0, 0, 0, 0, 30.0, 0], [0, 0, 0, 20.0, 0, 0], [0, 0, 0, -20.0, 0, 0],
                  [0, 0, -0.1, 0, 15.0, 0], [0, 0, -0.1, 0, 0, 12.0]):
            c0 = cost(X)
            for k in range(6):
                imp = True
                while imp:
                    imp = False
                    for i in range(6):
                        for sg in (1, -1):
                            Y = list(X)
                            Y[i] += sg * steps[i] / 2 ** k
                            cy = cost(Y)
                            if cy < c0 - 1e-9:
                                X, c0, imp = Y, cy, True
            if best is None or c0 < best[1]:
                best = (X, c0)
        X = best[0]
        st["off"] = Vector((X[0], X[1], X[2]))
        st["yaw"], st["lean"], st["side"] = T["yaw"] + X[3], T["lean"] + X[4], side_c + X[5]
        S, D_yaw = shoulder(X)
        st["reach_miss"] = max(0.0, (P - S).length - reach)

    # -- the keys of the trunk, the free arm, the feet's stance
    def ready_keys(self, t, kind="ready"):
        C = self.C
        if kind == "serve":
            T = self.strokes[0]["T"]
            vals = dict(pel_yaw=READY["pel_yaw"] + 0.55 * (T["yaw"] - READY["tho_yaw"]), pel_lean=24.0, pel_side=0.0,
                        tho_yaw=T["yaw"], tho_lean=30.0, tho_side=0.0, stance=T["stance"])
            arm, off = SERVE_HOLD_ARM, Vector((0, 0, -0.03))
        elif kind == "relax":
            vals = dict(pel_yaw=6.0, pel_lean=12.0, pel_side=0.0, tho_yaw=6.0, tho_lean=16.0, tho_side=0.0, stance=6.0)
            arm, off = RELAX_ARM, Vector((0, 0, 0.05))
        else:
            vals, arm, off = READY, READY_ARM, Vector((0, 0, 0))
        for n, v in vals.items():
            C.key(n, t, float(v))
        for n, v in zip(ARM7, arm):
            C.key(n, t, float(v))
        C.key("off", t, off)
        C.key("gr", t, Vector((0, 0, 0)))
        C.key("gl", t, Vector((0, 0, 0)))
        C.key("lh", t, Vector((0.06, 0.27, -0.22)) if kind != "relax" else Vector((0.02, 0.10, -0.42)))
        C.key("lpole", t, Vector((-0.45, -0.25, -0.85)))
        C.key("lpron", t, 55.0)

    def stroke_keys(self, st):
        C, T, R = self.C, st["T"], st["R"]
        tb, tc, tf = st["tb"], st["tc"], st["tf"]
        ab, af = st["amp_b"], st["amp_f"]
        yc, lc = st["yaw"], st["lean"]
        yb, yf = yc + T["tb"], yc + T["tf"]
        pel = lambda y: READY["pel_yaw"] + 0.55 * (y - READY["tho_yaw"])
        ds = st["side"] - R["side"][1]
        sb, sc_, sf = (R["side"][0] * ab + ds, st["side"], R["side"][2] * af + 0.5 * ds)
        C.key("tho_yaw", tb, yb)
        C.key("tho_yaw", tc, yc, 1.3)
        C.key("tho_yaw", tf, yf)
        C.key("tho_lean", tb, lc + 5.0 * ab)
        C.key("tho_lean", tc, lc, 1.0)
        C.key("tho_lean", tf, lc - 6.0 * af)
        C.key("tho_side", tb, sb)
        C.key("tho_side", tc, sc_, 1.0)
        C.key("tho_side", tf, sf)
        C.key("pel_yaw", tb - 0.03, pel(yb))
        C.key("pel_yaw", tc - 0.015, pel(yc), 1.3)
        C.key("pel_yaw", tf, pel(yf))
        C.key("pel_lean", tb - 0.03, pel_lean(lc + 5.0 * ab) + 3.0)
        C.key("pel_lean", tc - 0.015, pel_lean(lc), 1.0)
        C.key("pel_lean", tf, pel_lean(lc - 6.0 * af) - 3.0)
        C.key("pel_side", tb - 0.03, 0.4 * sb)
        C.key("pel_side", tc - 0.015, 0.4 * sc_, 1.0)
        C.key("pel_side", tf, 0.4 * sf)
        d = st["off"]
        C.key("off", tb - 0.03, Vector((0.6 * d.x, 0.6 * d.y, d.z - 0.03 * ab)))
        C.key("off", tc, d.copy(), 1.0)
        C.key("off", tf, Vector((d.x, d.y, d.z + 0.015)))
        for name in ("gr", "gl"):
            g = R[name]
            push = REACHING.get(st["kind"], 0.0) if name == "gr" else 0.0
            C.key(name, tb, Vector((g[0][0] * ab, g[0][1] * ab, 0)))
            C.key(name, tc, Vector((g[1][0], g[1][1] + push, 0)), 1.0)
            C.key(name, tf, Vector((g[2][0] * af, g[2][1] * af, 0)))
        C.key("stance", max(st["b0"] + 0.12, tb - 0.10), float(T["stance"]))
        C.key("stance", tf, float(T["stance"]))
        for k, tt in enumerate((tb, tc, tf)):
            C.key("lh", tt, Vector(R["lh"][k]), "flat" if k != 1 else 1.0)
            C.key("lpole", tt, Vector(R["lpole"][k]), "flat" if k != 1 else 1.0)
            C.key("lpron", tt, R["lpron"][k], "flat" if k != 1 else 1.0)

    def plan_trunk(self):
        S = self.strokes
        for st in S:
            self.place(st)
        first = "serve" if (S and S[0]["serve"]) else "ready"
        self.ready_keys(self.start - 0.4, first)
        for k, st in enumerate(S):
            prev_f = S[k - 1]["tf"] if k else -1e9
            if st["b0"] - prev_f > 0.25:
                self.ready_keys(st["b0"], "serve" if st["serve"] else "ready")
            self.stroke_keys(st)
            nxt = S[k + 1]["b0"] if k + 1 < len(S) else 1e9
            tr = st["tf"] + 0.30
            if nxt - tr > 0.10:
                self.ready_keys(tr)
        t_relax = max((S[-1]["tf"] + 0.75) if S else self.start, self.t_last + 1.0)
        if t_relax < self.end + 0.3:
            self.ready_keys(t_relax, "relax")
            self.ready_keys(max(self.end, t_relax) + 0.5, "relax")
        else:
            self.ready_keys(self.end + 0.5)
        self.C.build()

    def trunk(self, t):
        C = self.C
        off = C.at("off", t)
        h = self.hips(t)
        z = PELVIS_Z + SOLE + off.z + (self.zgrid.at(self.zfix, t) if self.zfix else 0.0)
        ty = C.at("tho_yaw", t)
        D_pel = body_rot(C.at("pel_yaw", t), C.at("pel_lean", t), C.at("pel_side", t))
        D_tho = body_rot(ty, C.at("tho_lean", t), C.at("tho_side", t))
        return Vector((h.x + off.x, h.y + off.y, z)), D_pel, D_tho, body_rot(ty, 0.0, 0.0)

    def upper(self, t, head=True):
        pel_pos, D_pel, D_tho, D_yaw = self.trunk(t)
        pose = Pose(self.rest)
        D_head = D_tho
        if head:
            fwd, up = self.hgrid.at(self.hdir, t).normalized(), Vector((0, 0, 1))
            D_head = D_tho.slerp(rot_frames(Vector((0, 1, 0)), up, fwd, up), 0.85)
            lim = math.radians(72.0)
            rel = D_tho.rotation_difference(D_head)
            if rel.angle > lim:
                D_head = D_tho.slerp(D_head, lim / rel.angle)
        solve_trunk(pose, pel_pos, D_pel, D_tho, D_head)
        if head:
            aim_eyes(pose, self.ball_own(t))
        g = self.C.at("gr", t)
        girdle(pose, "R", D_tho, g.x, g.y)
        g = self.C.at("gl", t)
        girdle(pose, "L", D_tho, g.x, g.y)
        return pose, D_tho, D_yaw

    # -- feet: each stays planted until the stance it should be in has moved away from it, then
    #    steps (one foot at a time) to where that stance will be when it lands
    def plan_feet(self):
        C = self.C
        g = self.fgrid = Grid(self.start - 0.4, self.end + 0.6, 1.0 / 240)
        ideal = []
        for t in g.ts:
            off, h, st = C.at("off", t), self.hips(t), C.at("stance", t)
            c = Vector((h.x + off.x, h.y + off.y))
            r = math.radians(st)
            fwd, lat = Vector((math.sin(r), math.cos(r))), Vector((math.cos(r), -math.sin(r)))
            ctr = c + 0.05 * fwd
            ideal.append({"L": (ctr - 0.33 * lat, st - 12.0), "R": (ctr + 0.33 * lat, st + 18.0)})
        swings = [s for s in self.strokes if s["kind"] in ("loop", "drive", "smash", "chop", "lob")]
        locked = [any(s["tb"] <= t <= s["tc"] + 0.03 for s in swings) for t in g.ts]   # set for the big swings
        look = int(0.10 / g.dt)
        state = {s: dict(p=ideal[0][s][0].copy(), h=ideal[0][s][1], step=None) for s in ("L", "R")}
        self.feet = {s: [] for s in ("L", "R")}
        for i, t in enumerate(g.ts):
            j = min(g.n - 1, i + look)
            order = sorted(("L", "R"), key=lambda s: -(ideal[j][s][0] - state[s]["p"]).length)
            for s in order:
                f, o = state[s], state["R" if s == "L" else "L"]
                if f["step"]:
                    continue
                d = (ideal[j][s][0] - f["p"]).length
                dh = abs(ideal[j][s][1] - f["h"])
                if not (d > 0.09 or dh > 20.0) or (locked[i] and d < 0.25):
                    continue
                # a shuffle: the other foot may be in the air if it is past half its step, or if
                # this one is far behind
                if o["step"] and (t - o["step"]["t0"]) / o["step"]["dur"] < 0.55 and d < 0.35:
                    continue
                dur = clamp(0.10 + 0.25 * d, 0.12, 0.22)
                k = min(g.n - 1, i + int((dur + 0.04) / g.dt))
                f["step"] = dict(t0=t, dur=dur, p0=f["p"].copy(), p1=ideal[k][s][0].copy(), h0=f["h"], h1=ideal[k][s][1],
                                 lift=min(0.08, 0.035 + 0.12 * d))
            for s in ("L", "R"):
                f = state[s]
                lift, heel = 0.0, 0.0
                if f["step"]:
                    stp = f["step"]
                    u = (t - stp["t0"]) / stp["dur"]
                    if u >= 1.0:
                        f["p"], f["h"], f["step"] = stp["p1"], stp["h1"], None
                    else:
                        e = smooth(u)
                        f["p"] = stp["p0"].lerp(stp["p1"], e)
                        f["h"] = stp["h0"] + (stp["h1"] - stp["h0"]) * e
                        lift = stp["lift"] * math.sin(math.pi * u)
                        heel = 18.0 * math.sin(math.pi * min(1.0, u * 1.3))
                self.feet[s].append((Vector((f["p"].x, f["p"].y, lift)), f["h"], heel))
        # the hips come down when a leg would not reach its foot
        corr = []
        for i, t in enumerate(g.ts):
            pel_pos, D_pel, _, _ = self.trunk(t)
            lim = 1e9
            for s in ("L", "R"):
                p, hd, heel = self.feet[s][i]
                D_foot = Quaternion((0, 0, 1), -math.radians(hd - self.rest.heading[s]))
                A = Vector((p.x, p.y, SOLE + p.z)) + D_foot @ ANKLE_OFF[s]
                hip = pel_pos + D_pel @ HIP_OFF[s]
                hor = (hip.xy - A.xy).length
                top = 0.985 * LEG_L
                zmax = A.z + math.sqrt(max(0.0, top * top - hor * hor)) - (hip.z - pel_pos.z)
                lim = min(lim, zmax)
            corr.append(min(0.0, lim - pel_pos.z))
        half = int(0.07 / g.dt)
        self.zfix = blur(erode(corr, half), half)
        self.zgrid = g

    def foot_at(self, s, t):
        g = self.fgrid
        x = (t - g.t0) / g.dt
        i = int(clamp(math.floor(x), 0, g.n - 2))
        u = clamp(x - i, 0.0, 1.0)
        (p0, h0, e0), (p1, h1, e1) = self.feet[s][i], self.feet[s][i + 1]
        return p0.lerp(p1, u), h0 + (h1 - h0) * u, e0 + (e1 - e0) * u

    # -- the right arm's keys, solved
    def plan_arm(self):
        C = self.C
        self.report = []
        for st in self.strokes:
            T, R = st["T"], st["R"]
            grip = GRIP_FH if st["wing"] == "fh" else GRIP_BH
            limits = R["limits"]
            tight = st["kind"] == "loop"
            pose_c, _, Dy_c = self.upper(st["tc"], head=False)
            S_c = pose_c.head("upperarm01.R")
            tip_c = Dy_c @ dir_ae(*R["tip"][1])
            spec = dict(elbow=T["elbow"], prior=T["prior"], limits=limits, w_tip=15.0 if tight else 30.0, w_elbow=10.0 if tight else 15.0,
                        elbow_pos=(S_c + Dy_c @ Vector(R["elbow_pos"][1])) if R["elbow_pos"] else None)
            if st["wing"] == "bh":
                spec["w_prior"] = (20.0, 20.0, 8.0, 20.0)
            st["ss"] = st["P"] - BALL_R * st["face"]
            Xc, info = solve_key(pose_c, Dy_c, st["ss"], st["face"], tip_c, spec, grip, STARTS)
            c_rel = Dy_c.inverted() @ (st["ss"] - S_c)
            fa_c = ae(Dy_c.inverted() @ st["face"])
            X = {"c": Xc}
            for key, k, tt, amp, dv in (("b", 0, st["tb"], st["amp_b"], T["db"]), ("f", 2, st["tf"], st["amp_f"], T["df"])):
                pose_k, _, Dy_k = self.upper(tt, head=False)
                S_k = pose_k.head("upperarm01.R")
                tgt = S_k + Dy_k @ (c_rel + dv)
                fa = (fa_c[0] + (R["face"][k][0] - R["face"][1][0]) * min(1.0, amp),
                      clamp(fa_c[1] + (R["face"][k][1] - R["face"][1][1]) * min(1.0, amp), -85.0, 85.0))
                prior = tuple(T["prior"][j] + (R["prior"][k][j] - R["prior"][1][j]) * min(1.0, amp) for j in range(4))
                elbow = T["elbow"] + (R["elbow"][k] - R["elbow"][1]) * min(1.0, amp)
                sp = dict(elbow=clamp(elbow, 20.0, 130.0), prior=prior, limits=limits, w_face=20.0, w_tip=35.0, w_elbow=15.0,
                          elbow_pos=(S_k + Dy_k @ Vector(R["elbow_pos"][k])) if R["elbow_pos"] else None)
                Xk, _ = solve_key(pose_k, Dy_k, tgt, Dy_k @ dir_ae(*fa), Dy_k @ dir_ae(*R["tip"][k]), sp, grip, STARTS_FEW,
                                  extra=[[ae(Dy_k.inverted() @ (tgt - S_k))[0], ae(Dy_k.inverted() @ (tgt - S_k))[1], sp["elbow"]] + list(Xc[3:])])
                X[key] = Xk
            for n, j in zip(ARM7, range(7)):
                C.key(n, st["tb"], X["b"][j])
                C.key(n, st["tc"], X["c"][j], 1.3)
                C.key(n, st["tf"], X["f"][j])
            st["X"] = X
            self.report.append((st["n"], st["kind"], st["wing"], info["err"], info["face"], st["reach_miss"], st["off"]))
            st["dist"] = (st["ss"] - S_c).length
            st["zfix"] = self.zgrid.at(self.zfix, st["tc"])
        C.build()

    # -- where the head looks: the ball, the direction smoothed both ways (the head turns at the
    #    speeds people turn it, a little ahead; the eyes take the rest)
    def plan_head(self, tau=0.07):
        g = self.hgrid = Grid(self.start - 0.4, self.end + 0.6, 1.0 / 120)
        ds = []
        for t in g.ts:
            pel_pos, D_pel, D_tho, D_yaw = self.trunk(t)
            pose = Pose(self.rest)
            solve_trunk(pose, pel_pos, D_pel, D_tho, D_tho)
            eye = pose.head("head") + D_tho @ Vector((0, 0.09, 0.10))
            ds.append((self.ball_own(t) - eye).normalized())
        a = g.dt / (tau + g.dt)
        f = [ds[0].copy()]
        for d in ds[1:]:
            f.append(f[-1] + (d - f[-1]) * a)
        b = [f[-1].copy()]
        for d in reversed(f[:-1]):
            b.append(b[-1] + (d - b[-1]) * a)
        b.reverse()
        self.hdir = [v.normalized() for v in b]

    # -- the serve: the free hand holds the ball on its palm, then tosses it
    def palm(self, pose):
        for n in ("finger2-1.L", "finger3-1.L", "finger5-1.L"):
            chain, q = [], pose.rest.P[n]
            while q not in pose.D:
                chain.append(q)
                q = pose.rest.P[q]
            for c in reversed(chain):
                pose.set(c, pose.D[pose.rest.P[c]])
        W, K2, K3, K5 = (pose.head(n) for n in ("wrist.L", "finger2-1.L", "finger3-1.L", "finger5-1.L"))
        l = (K3 - W).normalized()
        r = K2 - K5
        r = (r - l * r.dot(l)).normalized()
        n = l.cross(r).normalized()
        return W + 0.6 * (K3 - W) + 0.022 * n, n

    def plan_hold(self):
        if not self.server or self.toss is None:
            self.hold = None
            return
        t = self.toss
        ball = self.ball_own(t)
        best = None
        for pron in range(-90, 31, 15):
            pose, D_tho, D_yaw = self.upper(t, head=False)
            SL = pose.head("upperarm01.L")
            h = (ball - SL)
            h.z = 0
            h = h.normalized() if h.length > 1e-6 else Vector((0, 1, 0))
            W = ball - Vector((0, 0, 0.045)) - 0.06 * h
            pole = D_tho @ Vector((-0.45, -0.25, -0.85)).normalized()
            for _ in range(3):
                p = clone(pose)
                solve_arm(p, "L", W, (float(pron), 10.0, 0.0), pole)
                c, n = self.palm(p)
                W = W + (ball - (c + 0.02 * n))
            if best is None or n.z > best[0]:
                best = (n.z, float(pron), W.copy(), pole)
        self.hold = dict(pron=best[1], W=best[2], up=best[0])

    def left_arm(self, pose, D_tho, D_yaw, t):
        C = self.C
        wl = pose.head("upperarm01.L") + D_yaw @ C.at("lh", t)
        pron, pole = C.at("lpron", t), D_tho @ C.at("lpole", t).normalized()
        if self.hold and t < self.toss + 0.35:
            rise = self.ball_own(min(t, self.toss + 0.05)) - self.ball_own(self.toss)
            w = 1.0 - smooth((t - (self.toss + 0.05)) / 0.30)
            wl = wl.lerp(self.hold["W"] + rise, w)
            pron = pron + (self.hold["pron"] - pron) * w
        solve_arm(pose, "L", wl, (pron, 10.0, 0.0), pole)

    # -- the whole body at t
    def pose_at(self, t):
        pose, D_tho, D_yaw = self.upper(t)
        X = tuple(self.C.at(n, t) for n in ARM7)
        arm_pose(pose, D_yaw, X)
        self.left_arm(pose, D_tho, D_yaw, t)
        for s in ("L", "R"):
            p, hd, heel = self.foot_at(s, t)
            knee = Vector((math.sin(math.radians(hd - 11)), math.cos(math.radians(hd - 11)), 0.0))
            solve_leg(pose, s, Vector((p.x, p.y, SOLE + p.z)), hd, heel, knee)
        return pose

    def plan(self):
        self.zfix = None
        self.plan_trunk()
        self.plan_feet()
        self.plan_arm()
        self.plan_head()
        self.plan_hold()

    def contact_errors(self):
        out = []
        for st in self.strokes:
            pose = self.pose_at(st["tc"])
            grip = GRIP_FH if st["wing"] == "fh" else GRIP_BH
            rk = pose.matrix("wrist.R") @ grip
            out.append(((rk @ SWEET - st["ss"]).length, ang(rk.col[2].xyz, st["face"])))
        return out


# ----------------------------------------------------------------------------- camera, render
def look_at(cam, eye, target):
    cam.location = eye
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (target - eye).to_track_quat("-Z", "Y")


def tv_camera(points):
    """Behind and above the near end, framing from the near player's feet to the far one's head."""
    ys_a, ys_b = [], []
    for p in points:
        a, b = p["bodies"][0], p["bodies"][1]
        ys_a += a[1::2]
        ys_b += b[1::2]
    y_near = min(ys_a + [-2.3]) - 0.30
    y_far = max(ys_b + [2.3]) + 0.30
    eye = Vector((0.0, -9.2, 3.7))
    lo = math.atan2(eye.z - 0.0, y_near - eye.y)          # down to the near feet
    hi = math.atan2(eye.z - 1.95, y_far - eye.y)          # down to the far head
    pitch = 0.5 * (lo + hi)
    fov = (lo - hi) * 1.06
    cd = bpy.data.cameras.new("Cam TV")
    cam = bpy.data.objects.new("Cam TV", cd)
    sc.collection.objects.link(cam)
    cd.sensor_fit = "VERTICAL"
    cd.sensor_height = 24.0
    cd.lens = 12.0 / math.tan(0.5 * fov)
    cd.clip_end = 60.0
    look_at(cam, eye, eye + Vector((0.0, math.cos(pitch), -math.sin(pitch))))
    return cam


def check_camera():
    cd = bpy.data.cameras.new("Cam Check")
    cam = bpy.data.objects.new("Cam Check", cd)
    sc.collection.objects.link(cam)
    cd.lens = 40.0
    return cam


def render_setup(res, samples):
    w, h = (int(x) for x in res.lower().split("x"))
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.fps = FPS
    r.image_settings.file_format = "PNG"
    r.use_motion_blur = True
    r.motion_blur_shutter = 0.5
    if hasattr(sc.eevee, "motion_blur_steps"):
        sc.eevee.motion_blur_steps = 1
    sc.eevee.taa_render_samples = samples
    r.use_overwrite = True


def key_ball(track, start, n):
    if BALL.animation_data:
        BALL.animation_data_clear()
    BALL.hide_render = BALL.hide_viewport = False      # keyed hidden in the topspin scene
    BALL.rotation_mode = "XYZ"
    for f in range(1, n + 1):
        BALL.location = track.at(start + (f - 1) / FPS)
        BALL.keyframe_insert("location", frame=f)


def parse_points(spec, n):
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a) - 1, int(b)))
        else:
            out.append(int(part) - 1)
    return [k for k in out if 0 <= k < n]


def caption(text):
    """A stroke's caption from the simulator's line: who, what, and the ball it played; the outcome
    when it was an error. "A: флик справа (мяч короткий, ...): 9,0 м/с, верхнее 42 об/с → в стол"
    -> "A: флик справа" over "9,0 м/с, верхнее 42 об/с"."""
    name, rest = text.split(": ", 1) if ": " in text else ("", text)
    head = rest.split(" (")[0].split(": ")[0]
    ball = rest.split("): ", 1)[1] if "): " in rest else (rest.split(": ", 1)[1] if ": " in rest else "")
    ball, _, outcome = ball.partition(" → ")
    if not outcome and "→ " in rest:
        outcome = rest.rsplit("→ ", 1)[1]
    line = f"{name}: {head}" if name else head
    if outcome and outcome != "в стол":
        line += f" → {outcome}"
    parts = [p for p in ball.split(", ") if "над сеткой" not in p]
    return line + ("\n" + ", ".join(parts) if parts else "")


def write_overlay(k, p, nframes):
    """What encode.py writes over the point's frames: the score, the captions, the result."""
    d = os.path.join(OUT, "p%02d" % (k + 1))
    os.makedirs(d, exist_ok=True)
    strokes = sorted(p["strokes"], key=lambda s: s["t"])
    caps = []
    for j, st in enumerate(strokes):
        a = max(0.0, st["t"] - p["start"] - 0.25)
        b = (strokes[j + 1]["t"] - p["start"] - 0.30) if j + 1 < len(strokes) else a + 1.5
        caps.append([a, max(a + 0.4, b), caption(st["text"])])
    t_result = (strokes[-1]["t"] - p["start"] + 0.8) if strokes else 0.0
    if caps:
        caps[-1][1] = min(caps[-1][1], t_result - 0.05)
    o = dict(fps=FPS, frames=nframes, width=sc.render.resolution_x, height=sc.render.resolution_y,
             names=[pl["name"] for pl in data["players"]], score=p["score"], games=p["games"], server=p["server"],
             winner=p["winner"], label=p["label"], result=p["result"], captions=caps, t_result=t_result)
    with open(os.path.join(d, "overlay.json"), "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------- run
data = json.load(open(REPLAY))
if data.get("format") != "ttsim-replay":
    raise SystemExit("not a ttsim replay: " + REPLAY)
chosen = parse_points(opt("--points"), len(data["points"]))
players = data["players"]
for i, a in enumerate(ANCHORS):
    far, left = i == 1, bool(players[i]["left"])
    sx = (-1 if far else 1) * (-1 if left else 1)
    a.matrix_world = Matrix.Diagonal((sx, -1 if far else 1, 1, 1))
CAM = tv_camera([data["points"][k] for k in chosen])
CHECK = check_camera()
sc.camera = CAM
render_setup(opt("--res", "1280x720"), int(opt("--samples", "24")))
os.makedirs(OUT, exist_ok=True)
summary = []
for k in chosen:
    p = data["points"][k]
    ball = BallTrack(p["ball"])
    t_last = max([s["t"] for s in p["strokes"]] + [0.0])
    t0 = time.time()
    pls = [Player(i, players[i], p, ball, t_last) for i in range(2)]
    for pl in pls:
        pl.plan()
    t_plan = time.time() - t0
    nframes = int(round((p["end"] - p["start"]) * FPS)) + 1
    print("POINT %d: %s | %d frames, planned in %.1f s" % (k + 1, p["label"], nframes, t_plan))
    worst = 0.0
    for pl in pls:
        errs = pl.contact_errors()
        for (n, kind, wing, e, fe, miss, off), (e2, f2) in zip(pl.report, errs):
            worst = max(worst, e2)
            st = next(x for x in pl.strokes if x["n"] == n)
            print("  %s stroke %d %s %s: sweet spot off the ball %.1f mm (solve %.1f), face off %.0f deg, shoulder miss %.2f m, hips (%.2f, %.2f, %.2f), lean %.0f yaw %.0f reach %.2f zfix %.2f, arm %s"
                  % (pl.name, n, kind, wing, e2 * 1000, e * 1000, f2, miss, off.x, off.y, off.z, st["lean"], st["yaw"], st["dist"], st["zfix"],
                     tuple(round(x) for x in st["X"]["c"])))
        if pl.hold:
            print("  %s serve: palm up %.2f, pronation %.0f" % (pl.name, pl.hold["up"], pl.hold["pron"]))
    summary.append((k + 1, nframes, worst))
    if "--check" in ARGS:
        continue
    write_overlay(k, p, nframes)
    if "--overlay" in ARGS:
        continue
    t0 = time.time()
    for pl in pls:
        rig = pl.rest.rig
        if rig.animation_data:
            rig.animation_data_clear()
        key_fingers(rig, 1)
    for f in range(1, nframes + 1):
        t = p["start"] + (f - 1) / FPS
        for pl in pls:
            apply_pose(pl.pose_at(t), keyframe=f)
    key_ball(ball, p["start"], nframes)
    sc.frame_start, sc.frame_end = 1, nframes
    print("  baked in %.1f s" % (time.time() - t0))
    if "--probe" in ARGS:
        spots = [next(o for o in pl.rest.rig.children_recursive if o.name.startswith("Racket Sweet Spot")) for pl in pls]
        for pl in pls:
            for st in pl.strokes:
                f = 1 + int(round((st["tc"] - p["start"]) * FPS))
                sc.frame_set(f)
                bw, sw = BALL.matrix_world.translation, spots[pl.i].matrix_world.translation
                print("  PROBE %s %d %s frame %d: ball (%.3f, %.3f, %.3f) sweet spot (%.3f, %.3f, %.3f) apart %.3f m, ball hidden %s"
                      % (pl.name, st["n"], st["kind"], f, *bw, *sw, (bw - sw).length, BALL.hide_render))
        continue
    if "--ballshot" in ARGS:
        pl = pls[0]
        st = pl.strokes[1]
        f = 1 + int(round((st["tc"] - p["start"]) * FPS)) - 6
        sc.frame_set(f)
        bw = BALL.matrix_world.translation.copy()
        look_at(CHECK, bw + Vector((1.2, 0.1, 0.2)), bw)
        sc.camera = CHECK
        for blur in (True, False):
            sc.render.use_motion_blur = blur
            sc.render.filepath = os.path.join(OUT, "ballshot_blur%d.png" % blur)
            bpy.ops.render.render(write_still=True)
        print("BALLSHOT", tuple(bw), BALL.visible_get(), BALL.data.materials[0].name, [s.material.name for s in BALL.material_slots])
        sc.render.use_motion_blur = True
        sc.camera = CAM
        continue
    if "--stills" in ARGS:
        d = os.path.join(OUT, "stills")
        os.makedirs(d, exist_ok=True)
        for pl in pls:
            for st in pl.strokes:
                f = 1 + int(round((st["tc"] - p["start"]) * FPS))
                sc.frame_set(f)
                Pw = pl.own(st["P"])
                w = 1.0 if st["wing"] == "fh" else -1.0
                look_at(CHECK, Pw + pl.own((2.2 * w, 0.25, 0.30)), Pw + pl.own((-0.35 * w, -0.25, -0.10)))
                for cam, tag in ((CAM, "tv"), (CHECK, "close")):
                    sc.camera = cam
                    sc.render.filepath = os.path.join(d, "p%02d_s%02d_%s_%s.png" % (k + 1, st["n"], st["kind"], tag))
                    bpy.ops.render.render(write_still=True)
        sc.camera = CAM
        continue
    if opt("--frames"):
        a, b = (int(x) for x in opt("--frames").split("-"))
        sc.frame_start, sc.frame_end = max(1, a), min(nframes, b)
    sc.render.filepath = os.path.join(OUT, "p%02d" % (k + 1), "f_")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    done = sc.frame_end - sc.frame_start + 1
    print("  rendered %d frames in %.1f s (%.2f s a frame)" % (done, time.time() - t0, (time.time() - t0) / done))
if opt("--save"):
    path = os.path.abspath(opt("--save"))
    if os.path.abspath(path) == os.path.abspath(bpy.data.filepath):
        raise SystemExit("will not save over the topspin project")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
for k, n, w in summary:
    print("SUMMARY point %d: %d frames, worst contact %.1f mm" % (k, n, w * 1000))
print("DONE in %.1f s" % (time.time() - T_RUN))
