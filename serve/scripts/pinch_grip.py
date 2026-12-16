# Fan's serving grip, finger by finger: the pinch. His thumb lies along the forehand rubber (the black
# one), pointing up the blade from its throat, and his forefinger presses the backhand rubber opposite
# it; the other three fingers come off the handle and curl into the palm, clear of the racket however
# it turns in the pinch through the swing. The racket is held as racket3d.py fitted it to the video
# (its roll, its yaw and the pivot, about the pinch); the fingers are fitted to it by coordinate
# descent over each digit's joints, in the hand's rest frame, as the topspin project's grip_opt.py
# fits the rally grip.
#   Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
#       --python scripts/pinch_grip.py -- fit     fit them into scripts/mocap/pinch_fingers.json
#   ... -- look     close-ups of the hand at rest with the racket held so, and in the rally grip,
#                   into renders/preview/mocap/pinch_<view>.png
#   ... -- export_hand  the hand's own volume at rest (the palm, the thumb's base, the wrist and the
#                   forearm's end, as spheres) into video/real/fan_backspin/work/hand_rest.json: racket3d.py
#                   keeps the racket out of it
#   ... -- feasible  a table of how far the racket keeps out of that volume, by the grip's roll and yaw
import bpy, os, sys, json, math, random
SERVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVE_KIND = "mocap"
os.environ.setdefault("SERVE_TAG", "_pinch")
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "fit"
exec(open(os.path.join(SERVE, "scripts", "common.py"), encoding="utf-8").read(), globals())
from mathutils import Vector, Matrix, Quaternion

WORK = os.path.join(SERVE, "video", "real", "fan_backspin", "work")
OUT = os.path.join(SERVE, "scripts", "mocap", "pinch_fingers.json")
RK = json.load(open(os.path.join(WORK, "racket3d.json")))
PINCH = Vector(RK["pinch"])
rig = rest.rig
MW = rig.matrix_world.copy()
TAIL = {b.name: MW @ b.tail_local for b in rig.data.bones}

# the racket (its own frame: the butt at the origin, +y up the handle, +z the forehand's normal)
HEAD_C, HW, HH, EXP = 0.178, 0.0755, 0.0790, 2.35
SKIN = 0.0069                    # the rubber's face over the blade's middle plane
HANDLE = (0.0125, 0.0115)        # the handle's half width and half thickness
FINGER_R = 0.008                 # a finger's surface off its bone's line


def held(roll, yaw):
    """The racket's matrix at rest with the grip turned (roll about the handle, yaw in its plane,
    degrees) about the pinch, as racket3d.py has it."""
    return (RACKET_REST @ Matrix.Translation(PINCH) @ Matrix.Rotation(math.radians(roll), 4, "Y")
            @ Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Translation(-PINCH))


def racket_dist(q):
    """How far a point (racket frame) is from the racket's surface, negative inside."""
    # the blade and its rubbers: a slab inside the head's outline
    s = ((abs(q.x) / HW) ** EXP + (abs(q.y - HEAD_C) / HH) ** EXP) ** (1.0 / EXP)
    d_in, d_z = (s - 1.0) * 0.077, abs(q.z) - SKIN
    blade = max(d_in, d_z) if d_in <= 0 and d_z <= 0 else math.hypot(max(d_in, 0.0), max(d_z, 0.0))
    # the handle: a box from the butt to the throat
    dx, dy, dz = abs(q.x) - HANDLE[0], abs(q.y - 0.05) - 0.05, abs(q.z) - HANDLE[1]
    out = math.sqrt(max(dx, 0) ** 2 + max(dy, 0) ** 2 + max(dz, 0) ** 2)
    handle = out if out > 0 else max(dx, dy, dz)
    return min(blade, handle)


def on_face(q):
    """How far inside the head's outline a point lies, in the blade's plane (positive inside)."""
    s = ((abs(q.x) / HW) ** EXP + (abs(q.y - HEAD_C) / HH) ** EXP) ** (1.0 / EXP)
    return (1.0 - s) * 0.077


def fk(bases, names):
    D = {"wrist.R": Quaternion()}
    H = {"wrist.R": rest.H["wrist.R"]}
    pts = {}
    for n in names:
        p = rest.P[n]
        R = rest.R[n]
        D[n] = D[p] @ R @ bases.get(n, Quaternion()) @ R.inverted()
        H[n] = H[p] + D[p] @ (rest.H[n] - rest.H[p])
        vec = D[n] @ (TAIL[n] - rest.H[n])
        pts[n] = [H[n] + vec * s for s in (0.33, 0.66, 1.0)]
    return pts, H


CHAINS = {
    "thumb": ["finger1-1.R", "finger1-2.R", "finger1-3.R"],
    "index": ["metacarpal1.R", "finger2-1.R", "finger2-2.R", "finger2-3.R"],
    "middle": ["metacarpal2.R", "finger3-1.R", "finger3-2.R", "finger3-3.R"],
    "ring": ["metacarpal3.R", "finger4-1.R", "finger4-2.R", "finger4-3.R"],
    "pinky": ["metacarpal4.R", "finger5-1.R", "finger5-2.R", "finger5-3.R"],
}
BOUNDS = {
    # the thumb's base twists no further than the topspin's rally grip has it (more crumples its skin)
    "thumb": [(-80, 80), (-80, 80), (-60, 60), (-30, 70), (-20, 20), (-10, 80)],
    "index": [(10, 85), (-15, 15), (20, 100), (0, 70)],      # curled behind the blade, never bent back
}
INDEX_CURL = (45.0, 60.0, 30.0)
for d in ("middle", "ring", "pinky"):
    BOUNDS[d] = [(0, 100), (-15, 15), (0, 110), (0, 80)]
# the three fingers off the handle curl as a loose fist does
TUCK = (75.0, 85.0, 45.0)


def params_to_bases(digit, P):
    c = CHAINS[digit]
    if digit == "thumb":
        return {c[0]: fq(x=P[0], z=P[1], y=P[2]), c[1]: fq(x=P[3], z=P[4]), c[2]: fq(x=P[5])}
    return {c[1]: fq(x=P[0], z=P[1]), c[2]: fq(x=P[2]), c[3]: fq(x=P[3])}


# the grips the fingers hold: the serve's, frame by frame until the regrip starts
SERVE_GRIPS = sorted({(round(f["roll"], 1), round(f["yaw"], 1)) for f in RK["frames"] if f["i"] < RK["regrip"][0]})
SAMPLES = [SERVE_GRIPS[int(round(j * (len(SERVE_GRIPS) - 1) / 4))] for j in range(5)]
HOLD = (RK["roll"], RK["yaw"])
INV = {g: held(*g).inverted() for g in SAMPLES + [HOLD]}
THUMB_TIP = {}


def cost(digit, P, parts=None):
    pts, _ = fk(params_to_bases(digit, P), CHAINS[digit])
    ch = CHAINS[digit]
    c = {}

    def add(k, v):
        c[k] = c.get(k, 0.0) + v

    if digit == "thumb":
        inv = INV[HOLD]
        for n in ch:
            for p in pts[n]:
                d = racket_dist(inv @ p)
                if d < FINGER_R - 0.001:
                    add("into the racket", 20 * (FINGER_R - 0.001 - d) ** 2)
        # its last two bones lie along the forehand rubber, the pad on it
        for n in ch[1:]:
            for p in pts[n]:
                q = inv @ p
                add("on the forehand", (q.z - SKIN - FINGER_R) ** 2 * (1.0 if n == ch[2] else 0.3))
                add("over the face", 4 * max(0.0, 0.004 - on_face(q)) ** 2)
        tip = inv @ pts[ch[2]][-1]
        base = inv @ pts[ch[2]][0]
        add("tip up the blade", 0.3 * max(0.0, 0.115 - tip.y) ** 2 + 0.3 * max(0.0, tip.y - 0.145) ** 2 + 0.06 * tip.x ** 2)
        along = (tip - base)
        along.z = 0.0
        if along.length > 1e-6:
            add("pointing at the head", 2e-4 * (1.0 - along.normalized().y))
    elif digit == "index":
        # curled behind the blade, its last bone's pad on the backhand rubber near the throat, the
        # blade held between it and the thumb
        inv = INV[HOLD]
        for n in ch[1:]:
            for p in pts[n]:
                d = racket_dist(inv @ p)
                if d < FINGER_R - 0.001:
                    add("into the racket", 20 * (FINGER_R - 0.001 - d) ** 2)
        pad = inv @ pts[ch[3]][1]
        add("on the backhand", (pad.z + SKIN + FINGER_R) ** 2)
        add("over the face", 4 * max(0.0, 0.006 - on_face(pad)) ** 2)
        add("near the throat", 0.3 * max(0.0, 0.105 - pad.y) ** 2 + 0.3 * max(0.0, pad.y - 0.15) ** 2)
        add("natural", 1e-7 * ((P[0] - INDEX_CURL[0]) ** 2 + (P[2] - INDEX_CURL[1]) ** 2 + (P[3] - INDEX_CURL[2]) ** 2 + P[1] ** 2))
    else:
        # clear of the racket through the whole swing, curled into the palm
        for g in SAMPLES:
            inv = INV[g]
            for n in ch[1:]:
                for p in pts[n]:
                    d = racket_dist(inv @ p)
                    if d < FINGER_R + 0.008:
                        add("near the racket", 50 * (FINGER_R + 0.008 - d) ** 2)
        add("tucked", 2e-7 * ((P[0] - TUCK[0]) ** 2 + (P[2] - TUCK[1]) ** 2 + (P[3] - TUCK[2]) ** 2) + 1e-7 * P[1] ** 2)
    if parts is not None:
        parts.update(c)
    return sum(c.values())


def optimise(digit, start):
    P = list(start)
    b = BOUNDS[digit]
    best = cost(digit, P)
    for step in (16, 8, 4, 2, 1, 0.5):
        improved = True
        while improved:
            improved = False
            for i in range(len(P)):
                for sgn in (1, -1):
                    Q = list(P)
                    Q[i] = min(max(Q[i] + sgn * step, b[i][0]), b[i][1])
                    cq = cost(digit, Q)
                    if cq < best - 1e-12:
                        P, best, improved = Q, cq, True
    return P, best


def palm_clear():
    """How far the racket keeps out of the palm, the thumb's base and the wrist at the serve's grips
    (as racket3d.py measures it: the hand within 3 cm of the pinch holds it)."""
    pw = RACKET_REST @ PINCH
    pts = [(p, r) for p, r in hand_points() if (p - pw).length > 0.03]
    return [min(racket_dist(INV[g] @ p) - r for p, r in pts) for g in SAMPLES]


def fit():
    random.seed(5)
    starts = {
        "thumb": [[random.uniform(-70, 70), random.uniform(-70, 70), random.uniform(-55, 55), random.uniform(0, 50), 0, random.uniform(0, 50)] for _ in range(32)],
        "index": [[45, 0, 60, 30], [30, 0, 40, 20], [60, -10, 70, 40], [20, 10, 50, 30], [75, 0, 80, 40], [35, 10, 90, 50]],
    }
    for d in ("middle", "ring", "pinky"):
        starts[d] = [[75, 0, 85, 45], [90, 0, 100, 60], [55, 0, 70, 40], [30, 0, 40, 20]]
    found = {}
    for d in ("thumb", "index", "middle", "ring", "pinky"):
        P, c = min((optimise(d, s) for s in starts[d]), key=lambda r: r[1])
        found[d] = P
        parts = {}
        cost(d, P, parts)
        if d == "thumb":
            pts, _ = fk(params_to_bases(d, P), CHAINS[d])
            THUMB_TIP["q"] = INV[HOLD] @ pts[CHAINS[d][2]][-1]
        print("%-6s %s  cost %.2e  (%s)" % (d, [round(x, 1) for x in P], c, ", ".join("%s %.1e" % kv for kv in parts.items() if kv[1] > 1e-9)))
    fingers = {}
    for d, P in found.items():
        fingers.update(params_to_bases(d, P))
    fingers["metacarpal3.R"] = fq(x=4)
    fingers["metacarpal4.R"] = fq(x=8)
    # how it holds: the thumb's and forefinger's tips on the racket, the others' clearance
    pts_all = {}
    for d in CHAINS:
        pts, _ = fk(fingers, CHAINS[d])
        pts_all.update(pts)
    inv = INV[HOLD]
    for n in ("finger1-3.R", "finger2-3.R"):
        q = inv @ pts_all[n][-1]
        print("  %s tip at (%.1f, %.1f, %.1f) cm in the racket's frame, %.1f mm off its surface"
              % (n, 100 * q.x, 100 * q.y, 100 * q.z, 1000 * (racket_dist(q) - FINGER_R)))
    for d in ("middle", "ring", "pinky"):
        m = min(racket_dist(INV[g] @ p) for g in SAMPLES for n in CHAINS[d][1:] for p in pts_all[n]) - FINGER_R
        print("  %s: %.1f mm clear of the racket through the swing" % (d, 1000 * m))
    print("  the racket out of the palm, the thumb's base and the wrist at the serve's grips (mm):", ", ".join("%.1f" % (1000 * x) for x in palm_clear()))
    json.dump({"why": "Fan's pinch: thumb on the forehand rubber, forefinger on the backhand, the others curled clear",
               "grip": {"roll": RK["roll"], "yaw": RK["yaw"], "pinch": list(PINCH)},
               "fingers": {n: list(q) for n, q in fingers.items()}}, open(OUT, "w"), indent=1)
    print("wrote", OUT)
    return fingers


def look():
    fingers = {n: Quaternion(q) for n, q in json.load(open(OUT))["fingers"].items()}
    for pb in rig.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = 700
    scene.render.film_transparent = False
    cam = bpy.data.objects.get("Pinch Cam") or bpy.data.objects.new("Pinch Cam", bpy.data.cameras.new("Pinch Cam"))
    if cam.name not in scene.collection.objects:
        scene.collection.objects.link(cam)
    cam.data.lens = 85
    scene.camera = cam
    racket = bpy.data.objects["Racket"]
    W = rest.H["wrist.R"]
    l = (rest.H["finger3-1.R"] - W).normalized()
    r = rest.H["finger2-1.R"] - rest.H["finger5-1.R"]
    r = (r - l * r.dot(l)).normalized()
    p = r.cross(l).normalized()
    ctr = W + 0.09 * l
    views = {"palm": p, "back": -p, "thumb": r, "little": -r}
    out = []
    for grip_name, fing, g in (("pinch", fingers, HOLD), ("pinch_contact", fingers, SAMPLES[-1]), ("rally", GRIP_FINGERS, (0.0, 0.0))):
        for n, q in GRIP_FINGERS.items():
            rig.pose.bones[n].rotation_quaternion = fing.get(n, q)
        racket.matrix_world = held(*g)
        bpy.context.view_layer.update()
        for vn, d in views.items():
            cam.location = ctr + 0.45 * (d + 0.25 * l).normalized()
            look_at(cam, ctr)
            path = os.path.join(RENDERS, "preview", "mocap", "pinch_%s_%s.png" % (grip_name, vn))
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
            out.append(path)
    compose(os.path.join(RENDERS, "preview", "mocap", "pinch_sheet.png"), out, 4)
    print("wrote", os.path.join(RENDERS, "preview", "mocap", "pinch_sheet.png"))


def hand_points():
    """The hand's own volume at rest, as (point, radius): the palm over its four bones, the thumb's
    base (its metacarpal and the ball of the thumb) and the wrist."""
    out = []
    for n in ("metacarpal1.R", "metacarpal2.R", "metacarpal3.R", "metacarpal4.R"):
        for s_ in (0.15, 0.4, 0.65, 0.9):
            out.append((rest.H[n] + (TAIL[n] - rest.H[n]) * s_, 0.014))
    for s_ in (0.2, 0.5, 0.8):
        out.append((rest.H["finger1-1.R"] + (TAIL["finger1-1.R"] - rest.H["finger1-1.R"]) * s_, 0.013))
    out.append((rest.H["wrist.R"], 0.025))
    return out


HAND_PTS = hand_points()


def hand_clear(M):
    inv = M.inverted()
    return min(racket_dist(inv @ p) - r for p, r in HAND_PTS)


def feasible():
    yaws = list(range(-180, 180, 15))
    print("the racket's clearance from the palm, the thumb's base and the wrist, mm, by the grip turned about the pinch")
    print("roll\\yaw " + " ".join("%5d" % y for y in yaws))
    for roll in range(-165, 181, 15):
        row = [1000 * hand_clear(held(roll, y)) for y in yaws]
        print("%8d " % roll + " ".join("%5.0f" % v for v in row))


def export_hand():
    """The hand's own volume for racket3d.py, at rest (as grip_rest.json has the racket): points and
    radii over the palm, the thumb's base, the wrist and the forearm's end. The fingers are left
    out (they move out of the racket's way)."""
    pts = [(list(p), r) for p, r in HAND_PTS]
    E = rest.H["lowerarm01.R"]
    W = rest.H["wrist.R"]
    for s_ in (0.06, 0.12):
        pts.append((list(W + (E - W).normalized() * s_), 0.03))
    path = os.path.join(WORK, "hand_rest.json")
    json.dump({"why": "the right hand's palm, thumb base, wrist and forearm end at rest: no racket goes through them",
               "points": [p for p, _ in pts], "radii": [r for _, r in pts]}, open(path, "w"), indent=1)
    print("wrote", path, len(pts), "points")


if MODE == "export_hand":
    export_hand()
elif MODE == "feasible":
    feasible()
elif MODE == "fit":
    fit()
elif MODE == "look":
    look()
