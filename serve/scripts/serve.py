# Three short serves from the backhand corner, right-handed (the left-hander is the mirror image,
# preview.py), shaped after slow-motion footage of Fan Zhendong, Ma Long and Xu Xin (README,
# «Откуда движения»):
#   pendulum  forehand pendulum, side-on: while the ball rises the racket comes up in front of
#             the chest, drops by the hip and swings out to the right, the arm long, at shoulder
#             height; while it falls the elbow bends and the racket comes in from the side, tip
#             down, across the ball from right to left: side and backspin;
#   reverse   reverse pendulum, the chest more open: the racket goes up at once to a high elbow,
#             hanging tip down beside the head, then comes down from above in front of the face
#             and across the ball from left to right: the other side spin, and backspin;
#   backspin  plain backspin, side-on: the racket drops by the hip, goes back and up behind the
#             shoulder, then comes down and forward under the ball, the face open, and keeps
#             falling after it.
# In all three the server is bent low over the corner with both hands together, rises with the
# toss (the free arm goes up toward the net), and bends deep into the stroke while the free arm
# comes down and out of the way; the ball is met low behind the end line and bounces twice on
# the other side. Built on the topspin project's body model and solver (common.py): only the
# data, the toss and the free hand are new. Times in seconds; t = 0 is the ball leaving the palm.
# SERVE_KIND (set by run.py before this file runs) picks the serve.
import bpy, math
from mathutils import Vector, Quaternion, Matrix

KIND = globals().get("SERVE_KIND", "pendulum")

# --- the common timeline and places -------------------------------------------------------------
T_START, T_TOSS0, T_C, T_FT = -0.62, -0.17, 0.72, 0.84
T_END = T_C + 1.0
PELVIS_Z = 0.80
END_LINE = -1.37
TABLE_HALF = (0.7625, 1.37)
READY_YAW = 30.0
READY_C = Vector((-0.92, -1.98))        # pelvis over the floor in the ready stance afterwards
TOSS_UP = 0.22          # the palm lifts the ball 22 cm before letting it go
TOSS_BACK, TOSS_LEFT = 0.04, 0.01   # the ball rests this much nearer the body and left of where it is met
TOSS_Z = 0.875          # the ball's centre on the still palm, 11.5 cm over the table


def fwd_of(yaw):
    a = math.radians(yaw)
    return Vector((math.sin(a), math.cos(a)))


def lat_of(yaw):
    a = math.radians(yaw)
    return Vector((math.cos(a), -math.sin(a)))


def stance(center, yaw, half=0.36, stagger=0.0):
    lat, fwd = lat_of(yaw), fwd_of(yaw)
    return center - half * lat - stagger * fwd, center + half * lat + stagger * fwd


def v3(p, z=0.0):
    return Vector((p.x, p.y, z))


def body_pt(base, yaw, left, fwd, z):
    """A point `left` to the left of and `fwd` in front of `base` turned `yaw`, at height z."""
    return v3(base - left * lat_of(yaw) + fwd * fwd_of(yaw), z)


# --- the three serves ---------------------------------------------------------------------------
# THORAX rows: (t, yaw right, lean forward, side bend with the right shoulder down), absolute.
# PEL rows: (t, offset from BASE (x, y, z), yaw, lean, side, share of the way to the ready stance).
# ARM rows: (t, key name or ("abs", wrist, hand), stops there). A named key is solved: its sweet
#   spot `ss` from `at`: the right shoulder ("shoulder", heading frame), the ball on the palm
#   ("rest", heading frame) or the ball at contact ("ball", world); `face` (where the forehand
#   rubber looks) and `tip` as (azimuth from forward to the right, elevation), in the heading
#   frame or, for "ball" keys, the world; the elbow's flexion and, optionally, its place
#   (`elbow_pos`, from the shoulder, heading frame); priors for (swivel, pronation, palmar
#   flexion, radial deviation). The contact's face and the follow-through's place come from the
#   ball (tune_face, CONTACT).
# PALM rows: where the free hand's palm goes after the release: ("rel", along the toss, m),
#   ("lsh", right, forward, up) from the left shoulder in the heading frame, or ("body", left,
#   forward, height) from the serve stance.
READY = ("abs", (-8.0, -38.0, 90.0), (0.0, 20.0, 5.0, -5.0))
WIDE = ((-60, 175), (-80, 85), (-65, 70), (-32, 20))     # swivel up to an elbow straight up


def hold_key(fwd):
    """Low, by the ball on the palm: both hands together over the end line."""
    return dict(at="rest", ss=(0.13, fwd, -0.04), face=(-90.0, 0.0), tip=(20.0, -50.0), elbow=95.0,
                prior=(10.0, 10.0, 0.0, -10.0), w_face=25.0, w_tip=25.0)


KINDS = {
    "pendulum": dict(
        title="обычный маятник",
        C_BALL=(-0.62, -1.52, 0.92), STANCE_YAW=64.0, HALF=0.37, CONTACT_MID=(0.00, 0.44),
        THORAX=[(T_START, 62, 40, 0), (T_TOSS0, 62, 40, 0), (0.00, 63, 31, 0), (0.20, 70, 22, 2),
                (0.36, 77, 23, 4), (0.46, 76, 26, 3), (0.60, 66, 38, 1), (T_C, 58, 46, 0), (T_FT, 54, 48, -2),
                (T_C + 0.32, 40, 44, 0), (T_C + 0.58, 30, 38, 0), (T_END, 30, 38, 0)],
        PEL=[(T_START, (0, 0, 0), 62, 26, 0, 0), (T_TOSS0, (0, 0, 0), 62, 26, 0, 0),
             (0.00, (0.004, 0.002, 0.015), 63, 22, 0, 0), (0.20, (-0.010, -0.010, 0.020), 66, 18, 0, 0),
             (0.40, (-0.015, -0.015, 0.000), 69, 20, 2, 0), (0.60, (0.012, 0.010, -0.050), 63, 27, 1, 0),
             (T_C, (0.030, 0.020, -0.085), 58, 31, 0, 0), (T_FT, (0.030, 0.020, -0.080), 55, 31, -1, 0),
             (T_C + 0.34, (0, 0, -0.035), 40, 28, 0, 0.6), (T_C + 0.58, (0, 0, 0), 30, 26, 0, 1.0),
             (T_END, (0, 0, 0), 30, 26, 0, 1.0)],
        R_GIRDLE=[(T_START, (0, 0)), (0.40, (10, -8)), (T_C, (2, 4)), (T_FT, (2, 6)), (T_C + 0.4, (0, 0)),
                  (T_END, (0, 0))],
        ARM=[(T_START, "hold", True), (T_TOSS0, "hold", True), (0.10, "drop", False), (0.40, "long", False),
             (0.48, "long2", False), (0.62, "swing", False), (T_C, "contact", False), (T_FT, "follow", True),
             (T_C + 0.5, READY, True), (T_END, READY, True)],
        KEYS=dict(
            hold=hold_key(-0.02),
            drop=dict(at="shoulder", ss=(0.16, 0.02, -0.60), face=(90, 0), tip=(180, -50), elbow=25,
                      prior=(0, 0, 0, -10)),
            long=dict(at="shoulder", ss=(0.56, -0.04, 0.02), face=(-20, 0), tip=(110, 5), elbow=25,
                      prior=(40, 0, 0, 0)),
            long2=dict(at="shoulder", ss=(0.56, -0.08, 0.06), face=(-20, 0), tip=(115, 8), elbow=28,
                       prior=(40, 0, 0, 0)),
            # the elbow bends and the racket comes in from the side, its head hanging back and down
            swing=dict(at="shoulder", ss=(0.30, 0.12, -0.30), face=None, tip=(150, -50), elbow=95,
                       prior=(-10, -35, -40, 0), w_prior=(20, 20, 25, 25), w_tip=12.0),
            contact=dict(tip=None, elbow=95.0, prior=(55.0, -40.0, -10.0, -5.0), w_tip=30.0, w_face=1.5,
                         w_prior=(25.0, 25.0, 20.0, 15.0), w_ss=0.003),
            follow=dict(d=(-0.12, 0.00, -0.02), face=(-10.0, 50.0), tip=(60.0, -40.0), elbow=100.0,
                        prior=(50.0, -50.0, 0.0, -10.0), w_tip=40.0, w_face=20.0, w_ss=0.01),
        ),
        CONTACT=dict(face=(33.6, 36.8), vel=(8.12, -13.2, -36.7)),
        SCORE=dict(b2=(0.42, -0.25), b1=-1.15, clear=0.04, spin=(38.0, -25.0), v0=(8.0, -13.0, -37.0),
                   f0=(33.0, 37.0)),
        PALM=[(0.08, "rel", 0.12), (0.24, "lsh", (-0.24, 0.26, 0.28)), (0.48, "lsh", (-0.32, 0.24, 0.16)),
              (T_C, "lsh", (-0.30, 0.02, -0.30))],
        POSES=[(T_START + 0.10, "ready"), (-0.05, "toss"), (0.10, "drop"), (0.44, "long"), (0.62, "swing"),
               (T_C, "contact"), (T_FT, "follow"), (T_END - 0.10, "again")],
    ),
    "reverse": dict(
        title="обратный маятник",
        C_BALL=(-0.60, -1.52, 0.92), STANCE_YAW=42.0, HALF=0.36, CONTACT_MID=(-0.04, 0.38),
        THORAX=[(T_START, 44, 40, 0), (T_TOSS0, 44, 40, 0), (0.00, 46, 31, 0), (0.20, 48, 21, -3),
                (0.46, 46, 23, -3), (0.60, 32, 38, 0), (T_C, 18, 46, 2), (T_FT, 13, 48, 3),
                (T_C + 0.32, 22, 44, 0), (T_C + 0.58, 30, 38, 0), (T_END, 30, 38, 0)],
        PEL=[(T_START, (0, 0, 0), 43, 26, 0, 0), (T_TOSS0, (0, 0, 0), 43, 26, 0, 0),
             (0.00, (0.004, 0.002, 0.015), 44, 22, 0, 0), (0.20, (0.0, -0.005, 0.025), 45, 18, -1, 0),
             (0.46, (0.0, -0.005, 0.015), 44, 19, -1, 0), (0.60, (0.012, 0.010, -0.045), 38, 27, 0, 0),
             (T_C, (0.025, 0.020, -0.080), 32, 31, 1, 0), (T_FT, (0.025, 0.020, -0.075), 29, 31, 1, 0),
             (T_C + 0.34, (0, 0, -0.035), 30, 28, 0, 0.6), (T_C + 0.58, (0, 0, 0), 30, 26, 0, 1.0),
             (T_END, (0, 0, 0), 30, 26, 0, 1.0)],
        R_GIRDLE=[(T_START, (0, 0)), (0.20, (14, 2)), (0.46, (14, 2)), (T_C, (4, 6)), (T_FT, (2, 6)),
                  (T_C + 0.4, (0, 0)), (T_END, (0, 0))],
        ARM=[(T_START, "hold", True), (T_TOSS0, "hold", True), (0.30, "high", False), (0.58, "down", False),
             (T_C, "contact", False), (T_FT, "follow", True), (T_C + 0.6, READY, True), (T_END, READY, True)],
        KEYS=dict(
            # the elbow goes up while the ball does, the racket hanging by the face; then across to the left
            # and down through the ball, the elbow kept high
            hold=hold_key(-0.02),
            high=dict(at="shoulder", ss=(0.02, 0.20, -0.12), elbow_pos=(0.08, 0.12, 0.24), face=(-60, 0),
                      tip=(10, -75), elbow=135, prior=(140, 30, 0, 0), limits=WIDE),
            down=dict(at="ball", ss=(-0.22, -0.10, 0.34), face=(-40, 10), tip=(-60, -65), elbow=110,
                      prior=(165, 60, 0, 0), limits=WIDE),
            contact=dict(tip=None, elbow=100.0, prior=(90.0, 20.0, -10.0, 0.0), w_tip=30.0, w_face=1.5,
                         w_prior=(25.0, 25.0, 20.0, 15.0), limits=WIDE, w_ss=0.003),
            follow=dict(d=(0.14, 0.06, -0.06), face=(10.0, 40.0), tip=(-60.0, -50.0), elbow=100.0,
                        prior=(150.0, 60.0, 0.0, 0.0), w_tip=40.0, w_face=20.0, limits=WIDE, w_ss=0.01),
        ),
        CONTACT=dict(face=(-33.0, 37.0), vel=(8.0, 14.0, -37.0)),
        SCORE=dict(b2=(0.42, -0.12), b1=-1.15, clear=0.04, spin=(32.0, 25.0), v0=(8.0, 14.0, -37.0),
                   f0=(-33.0, 37.0)),
        PALM=[(0.08, "rel", 0.12), (0.24, "lsh", (-0.24, 0.26, 0.28)), (0.48, "lsh", (-0.32, 0.22, 0.16)),
              (T_C, "lsh", (-0.30, 0.00, -0.30))],
        POSES=[(T_START + 0.10, "ready"), (-0.05, "toss"), (0.10, "rise"), (0.34, "high"), (0.58, "down"),
               (T_C, "contact"), (T_FT, "follow"), (T_END - 0.10, "again")],
    ),
    "backspin": dict(
        title="подача с нижним вращением",
        C_BALL=(-0.60, -1.52, 0.92), STANCE_YAW=56.0, HALF=0.38, CONTACT_MID=(0.06, 0.38),
        THORAX=[(T_START, 55, 40, 0), (T_TOSS0, 55, 40, 0), (0.00, 56, 31, 0), (0.20, 62, 23, 2),
                (0.38, 72, 23, 5), (0.46, 72, 25, 5), (0.60, 60, 38, 2), (T_C, 49, 46, 0), (T_FT, 46, 49, -2),
                (T_C + 0.32, 36, 44, 0), (T_C + 0.58, 30, 38, 0), (T_END, 30, 38, 0)],
        PEL=[(T_START, (0, 0, 0), 53, 26, 0, 0), (T_TOSS0, (0, 0, 0), 53, 26, 0, 0),
             (0.00, (0.004, 0.002, 0.015), 54, 22, 0, 0), (0.20, (-0.008, -0.008, 0.020), 56, 18, 0, 0),
             (0.40, (-0.015, -0.015, 0.005), 62, 20, 2, 0), (0.60, (0.012, 0.012, -0.050), 55, 27, 1, 0),
             (T_C, (0.030, 0.025, -0.085), 48, 31, 0, 0), (T_FT, (0.032, 0.028, -0.080), 45, 31, -1, 0),
             (T_C + 0.34, (0, 0, -0.035), 38, 28, 0, 0.6), (T_C + 0.58, (0, 0, 0), 30, 26, 0, 1.0),
             (T_END, (0, 0, 0), 30, 26, 0, 1.0)],
        R_GIRDLE=[(T_START, (0, 0)), (0.40, (8, -10)), (T_C, (2, 4)), (T_FT, (2, 8)), (T_C + 0.4, (0, 0)),
                  (T_END, (0, 0))],
        ARM=[(T_START, "hold", True), (T_TOSS0, "hold", True), (0.08, "drop", False), (0.36, "back", False),
             (0.44, "back2", False), (T_C, "contact", False), (T_FT, "follow", True), (T_C + 0.5, READY, True),
             (T_END, READY, True)],
        KEYS=dict(
            hold=hold_key(-0.02),
            drop=dict(at="shoulder", ss=(0.22, 0.12, -0.50), face=(60, 20), tip=(170, -40), elbow=40,
                      prior=(0, 0, 0, -10)),
            back=dict(at="shoulder", ss=(0.26, -0.20, 0.12), face=(0, 70), tip=(150, 25), elbow=100,
                      elbow_pos=(0.26, -0.06, -0.08), prior=(90, -30, 0, 0)),
            back2=dict(at="shoulder", ss=(0.27, -0.22, 0.14), face=(0, 70), tip=(150, 30), elbow=100,
                       elbow_pos=(0.27, -0.08, -0.06), prior=(90, -30, 0, 0)),
            contact=dict(tip=None, elbow=95.0, prior=(50.0, -45.0, 0.0, 0.0), w_tip=30.0, w_face=1.5,
                         w_prior=(25.0, 25.0, 20.0, 15.0), w_ss=0.003),
            follow=dict(d=(-0.20, 0.06, 0.04), face=(0.0, 60.0), tip=(80.0, -10.0), elbow=90.0,
                        prior=(45.0, -50.0, 0.0, 0.0), w_tip=40.0, w_face=20.0, w_ss=0.01),
        ),
        CONTACT=dict(face=(0.0, 50.0), vel=(7.5, -3.0, -38.0)),
        SCORE=dict(b2=(0.40, -0.20), b1=-1.15, clear=0.04, spin=(40.0, 0.0), v0=(7.5, -3.0, -38.0),
                   f0=(0.0, 50.0)),
        PALM=[(0.08, "rel", 0.12), (0.24, "lsh", (-0.24, 0.28, 0.28)), (0.48, "lsh", (-0.32, 0.24, 0.16)),
              (T_C, "lsh", (-0.30, 0.02, -0.28))],
        POSES=[(T_START + 0.10, "ready"), (-0.05, "toss"), (0.08, "drop"), (0.40, "back"), (0.60, "down"),
               (T_C, "contact"), (T_FT, "follow"), (T_END - 0.10, "again")],
    ),
}


def step(p0, p1, t0, t1, h=0.045):
    m = (p0 + p1) / 2
    return [(t0, v3(p0), "flat"), ((t0 + t1) / 2, v3(m, h)), (t1, v3(p1), "flat")]


def layout():
    """Everything placed from BASE: the pelvis's path, the feet, the toss, the free hand's path."""
    global PELVIS, FL0, FR0, FL1, FR1, R_POS, L_POS, P_REST, P_REL, V_REL
    RO = READY_C - BASE
    PELVIS = [(t, (o[0] + f * RO.x, o[1] + f * RO.y, o[2]), yaw, lean, side) for t, o, yaw, lean, side, f in PEL]
    FL0, FR0 = stance(BASE + 0.055 * fwd_of(STANCE_YAW), STANCE_YAW, HALF)
    FL1, FR1 = stance(READY_C + 0.055 * fwd_of(READY_YAW), READY_YAW, 0.35)
    R_POS = [(T_START, v3(FR0), "flat")] + step(FR0, FR1, T_C + 0.10, T_C + 0.28) + [(T_END, v3(FR1), "flat")]
    L_POS = [(T_START, v3(FL0), "flat")] + step(FL0, FL1, T_C + 0.24, T_C + 0.42) + [(T_END, v3(FL1), "flat")]
    # the toss: the ball rests in front of the body (always behind the end line); the palm lifts
    # it TOSS_UP and lets it go with the velocity that drops it through C_BALL at T_C
    rest_pt = body_pt(C_BALL.xy, STANCE_YAW, TOSS_LEFT, -TOSS_BACK, TOSS_Z)
    rest_pt.y = min(rest_pt.y, END_LINE - 0.08)
    P_REL = rest_pt + Vector((0, 0, TOSS_UP))

    def f(v):
        p, _, _ = fly(P_REL, v, Vector(), 0.0, T_C, bounce=False)
        return p - C_BALL
    V_REL, err = solve3(f, (C_BALL - P_REL) / T_C + Vector((0, 0, 0.5 * 9.81 * T_C)))
    P_REST = P_REL - Vector((V_REL.x, V_REL.y, 0.0)) * 0.07 - Vector((0, 0, TOSS_UP))
    palm_keys()
    return err


def palm_ball(t):
    """The ball's centre while it lies on the palm (t <= 0): still, then up to the release."""
    if t <= T_TOSS0:
        return P_REST.copy()
    h = -T_TOSS0
    s = min(1.0, (t - T_TOSS0) / h)
    return P_REST + (-2 * s ** 3 + 3 * s ** 2) * (P_REL - P_REST) + (s ** 3 - s ** 2) * h * V_REL


# --- the free hand after the release: where a ball on its palm would be (world). The palm goes on
#     up a little with the ball, then the arm rises toward the net (beside the ball's line, out of
#     the space between the ball and the net), comes down and out to the left as the racket swings,
#     and in front for the ready stance.
def palm_keys():
    global L_PALM
    L_PALM = [(0.0, P_REL.copy(), V_REL.copy())]
    for t, how, p in PALM:
        if how == "rel":
            L_PALM.append((t, P_REL + V_REL.normalized() * p))
        elif how == "lsh":       # from the left shoulder, in the heading frame (right, forward, up)
            pose0, D_tho, D_yaw = upper_body(rest, t)
            L_PALM.append((t, pose0.head("upperarm01.L") + D_yaw @ Vector(p)))
        else:
            L_PALM.append((t, body_pt(BASE, STANCE_YAW, *p)))
    L_PALM += [
        (T_C + 0.25, body_pt(READY_C, READY_YAW, 0.24, 0.26, 0.96)),
        (T_C + 0.50, body_pt(READY_C, READY_YAW, 0.18, 0.32, 0.97)),
        (T_END, body_pt(READY_C, READY_YAW, 0.18, 0.32, 0.97), "flat"),
    ]


def palm_at(t):
    return palm_ball(t) if t <= 0.0 else spline(L_PALM, t)


# left hand axes at rest: long (wrist to the middle knuckle), radial, palm normal
_W, _K2, _K3, _K5 = (rest.H[n] for n in ("wrist.L", "finger2-1.L", "finger3-1.L", "finger5-1.L"))
L_LONG0 = (_K3 - _W).normalized()
_r = _K2 - _K5
L_RAD0 = (_r - L_LONG0 * _r.dot(L_LONG0)).normalized()
L_PALM0 = L_LONG0.cross(L_RAD0).normalized()
PALM_ALONG, PALM_OUT = 0.055, 0.035      # ball centre from the wrist: along the hand, off the palm


def hand_rot_L(long_dir, palm_dir):
    return rot_frames(L_LONG0, L_PALM0, long_dir.normalized(), palm_dir.normalized())


def _dirs(yaw, down, palm):
    f = fwd_of(yaw)
    return Vector((f.x, f.y, 0.0)) * math.cos(math.radians(down)) + Vector((0, 0, -math.sin(math.radians(down)))), palm


def free_hand_rots():
    global L_ROT, L_POLE
    left = -v3(lat_of(STANCE_YAW))
    q_toss = hand_rot_L(*_dirs(STANCE_YAW + 5, 6, Vector((0, 0, 1))))
    # raised toward the net, the fingers up and forward, the palm toward the ball
    q_up = hand_rot_L(left + Vector((0, 0, 0.9)), v3(fwd_of(STANCE_YAW)) - 0.3 * left)
    q_hang = hand_rot_L(*_dirs(STANCE_YAW - 10, 55, v3(lat_of(STANCE_YAW)) + Vector((0, 0, -0.3))))
    q_ready = hand_rot_L(*_dirs(READY_YAW, 25, v3(lat_of(READY_YAW)) * 0.6 + Vector((0, 0, -1))))
    L_ROT = [(T_START, q_toss), (0.04, q_toss), (0.24, q_up), (0.50, q_up), (T_C, q_hang), (T_C + 0.40, q_ready),
             (T_END, q_ready)]
    # the left elbow's pole (thorax frame): down and out while the arm is raised, then down and back
    L_POLE = [(T_START, (-0.45, -0.20, -0.85)), (0.24, (-0.75, 0.0, -0.65)), (0.50, (-0.75, 0.0, -0.65)),
              (T_C, (-0.55, -0.30, -0.75)), (T_END, (-0.45, -0.25, -0.85))]


def use(kind):
    """Make `kind` the serve the functions below build."""
    global KIND, TITLE, C_BALL, STANCE_YAW, HALF, CONTACT_MID, THORAX, PEL, R_GIRDLE, R_ARM, KEYS
    global CONTACT, SCORE, PALM, POSES, BASE, L_HEAD, R_HEAD, L_LIFT, R_LIFT, L_GIRDLE
    K = KINDS[kind]
    KIND, TITLE = kind, K["title"]
    C_BALL = Vector(K["C_BALL"])
    STANCE_YAW, HALF, CONTACT_MID = K["STANCE_YAW"], K["HALF"], K["CONTACT_MID"]
    THORAX, PEL, R_GIRDLE, R_ARM, KEYS = K["THORAX"], K["PEL"], K["R_GIRDLE"], K["ARM"], K["KEYS"]
    CONTACT = dict(K["CONTACT"], t=T_C, ss=None)
    SCORE, PALM, POSES = K["SCORE"], K["PALM"], K["POSES"]
    BASE = Vector((C_BALL.x - 0.62, C_BALL.y - 0.38))      # a first guess; place() moves it
    l0, r0 = STANCE_YAW - 36.0, STANCE_YAW + 32.0          # the feet point out of the stance's heading
    L_HEAD = [(T_START, l0), (T_C + 0.24, l0), (T_C + 0.42, 12.0), (T_END, 12.0)]
    R_HEAD = [(T_START, r0), (T_C + 0.10, r0), (T_C + 0.28, 52.0), (T_END, 52.0)]
    L_LIFT = [(T_START, 0.0), (T_C + 0.18, 0.0), (T_C + 0.24, 12.0), (T_C + 0.34, 6.0), (T_C + 0.39, 0.0), (T_END, 0.0)]
    R_LIFT = [(T_START, 0.0), (0.50, 0.0), (T_C, 10.0), (T_C + 0.04, 14.0), (T_C + 0.10, 8.0), (T_C + 0.20, 0.0),
              (T_END, 0.0)]
    L_GIRDLE = [(T_START, (0, 4)), (0.0, (8, 8)), (0.24, (14, 4)), (0.50, (12, 2)), (T_C, (2, 0)), (T_END, (0, 0))]
    free_hand_rots()


def smooth01(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def qkeys(keys, t):
    if t <= keys[0][0]:
        return keys[0][1].copy()
    for (t0, q0), (t1, q1) in zip(keys, keys[1:]):
        if t <= t1:
            return q0.slerp(q1, smooth01((t - t0) / (t1 - t0)))
    return keys[-1][1].copy()


# fingers of the free hand: straight and together while it holds the ball (the rules ask an open
# palm), relaxed after the toss
FLAT_FINGERS_L = {n: (fq(x=4) if n.startswith("finger1") else fq(x=2)) for n in RELAXED_FINGERS_L}


def fingers_L(t):
    f = smooth01((t - 0.05) / 0.25)
    return {n: FLAT_FINGERS_L[n].slerp(RELAXED_FINGERS_L[n], f) for n in RELAXED_FINGERS_L}


# --- right arm ----------------------------------------------------------------------------------
R_SOLVED = {}
R_RATES = {}
LIMITS = ((-60, 120), (-80, 85), (-65, 70), (-32, 20))   # swivel, pron, flex, dev
EL_FLOOR = -76.0    # the lowest the wrist goes under the shoulder in a key (degrees)
ARM7 = ARM_NAMES + HAND_NAMES


def solve_key(t, spec, target, face, tip, verbose=True, label=""):
    """Arm parameters that put the sweet spot at `target` (world) with the forehand facing `face`
    and the tip pointing `tip` (world unit vectors; None leaves one free)."""
    pose0, D_tho, D_yaw = upper_body(rest, t)
    S = pose0.head("upperarm01.R")
    prior = spec["prior"]
    w_prior = spec.get("w_prior", (20.0, 20.0, 20.0, 20.0))
    w_elbow = spec.get("w_elbow", 8.0)
    w_tip = spec.get("w_tip", 15.0)
    w_face = spec.get("w_face", 15.0)
    w_ss = spec.get("w_ss", 0.015)
    limits = spec.get("limits", LIMITS)
    elbow_pos = (S + D_yaw @ Vector(spec["elbow_pos"])) if spec.get("elbow_pos") else None

    def evaluate(X):
        pose = clone(pose0)
        info, rk = right_arm(pose, D_yaw, X[:3], X[3:])
        return info, rk, rk @ SWEET_LOCAL

    def cost(X):
        info, rk, ss = evaluate(X)
        c = ((ss - target).length / w_ss) ** 2
        if face is not None:
            c += (ang(rk.col[2].xyz, face) / w_face) ** 2
        if tip is not None:
            c += (ang(rk.col[1].xyz, tip) / w_tip) ** 2
        c += ((X[2] - spec["elbow"]) / w_elbow) ** 2
        c += 2.0 * max(0.0, EL_FLOOR - X[1]) ** 2     # an arm hanging straight down has no swivel to keep
        if elbow_pos is not None:
            c += ((info["E"] - elbow_pos).length / 0.03) ** 2
        for i, (lo, hi) in enumerate(limits):
            v = X[3 + i]
            c += 2.0 * (max(0.0, lo - v) ** 2 + max(0.0, v - hi) ** 2)
            c += ((v - prior[i]) / w_prior[i]) ** 2
        return c

    d = D_yaw.inverted() @ (target - S)
    az0, el0 = math.degrees(math.atan2(d.x, d.y)), math.degrees(math.asin(max(-1, min(1, d.normalized().z))))
    best = None
    starts = [(daz, dl, dsw, dpr) for daz, dl in ((0, 0), (25, 0), (-25, 0), (0, 20))
              for dsw in (0, -40, 40) for dpr in (0, 30)]
    for daz, dl, dsw, dpr in starts:
        X = [az0 + daz, el0 + dl, spec["elbow"], prior[0] + dsw, prior[1] + dpr, prior[2], prior[3]]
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
    X = best[0]
    R_SOLVED[t] = (tuple(X[:3]), tuple(X[3:]))
    info, rk, ss = evaluate(X)
    if verbose:
        el_err = (info["E"] - elbow_pos).length * 1000 if elbow_pos is not None else 0.0
        print("%-8s t=%.3f: wrist az %.1f el %.1f elbow %.1f" % ((label, t) + tuple(X[:3])),
              "| swivel %.1f pron %.1f flex %.1f dev %.1f" % tuple(X[3:]),
              "| SS err %.1f mm, face err %.1f, tip err %.1f deg, elbow err %.0f mm, cost %.2f"
              % ((ss - target).length * 1000, ang(rk.col[2].xyz, face) if face is not None else 0.0,
                 ang(rk.col[1].xyz, tip) if tip is not None else 0.0, el_err, best[1]))
    return X, rk


def contact_tip(n, S):
    """Where the racket's tip points at contact: across the face and the stroke (the blade sweeps
    sideways, as a pendulum does, never along its own length), down if it can, else away from
    the shoulder."""
    v = dir_ae(*CONTACT["vel"][1:])
    tip = n.cross(v).normalized()
    if abs(tip.z) > 0.2:
        return tip if tip.z < 0 else -tip
    return tip if tip.dot(C_BALL - S) > 0 else -tip


def solve_named(t, name, verbose=True):
    spec = KEYS[name]
    pose0, D_tho, D_yaw = upper_body(rest, t)
    if name == "contact":
        n = dir_ae(*CONTACT["face"])
        CONTACT["ss"] = tuple(C_BALL - R_BALL * n)
        tip = dir_ae(*spec["tip"]) if spec.get("tip") else contact_tip(n, pose0.head("upperarm01.R"))
        return solve_key(t, spec, Vector(CONTACT["ss"]), n, tip, verbose, name)
    if name == "follow":
        target = Vector(CONTACT["ss"]) + Vector(spec["d"])
        return solve_key(t, spec, target, dir_ae(*spec["face"]), dir_ae(*spec["tip"]), verbose, name)
    at = spec.get("at", "shoulder")
    if at == "ball":
        target = C_BALL + Vector(spec["ss"])
        conv = lambda d: d
    else:
        origin = pose0.head("upperarm01.R") if at == "shoulder" else P_REST
        target = origin + D_yaw @ Vector(spec["ss"])
        conv = lambda d: D_yaw @ d
    face = conv(dir_ae(*spec["face"])) if spec.get("face") else None
    tip = conv(dir_ae(*spec["tip"])) if spec.get("tip") else None
    return solve_key(t, spec, target, face, tip, verbose, name)


def solve_keys(verbose=True):
    for t, spec, flat in R_ARM:
        if isinstance(spec, str):
            solve_named(t, spec, verbose)


def arm_rows():
    rows = []
    for t, spec, flat in R_ARM:
        if isinstance(spec, str):
            w, P = R_SOLVED[t]
        else:
            w, P = tuple(spec[1]), tuple(spec[2])
        rows.append((t, w, P, flat))
    return rows


def arm_at(t):
    rows = arm_rows()

    def keys(i, part, name):
        out = []
        for tt, w, P, flat in rows:
            v = float((w if part == 1 else P)[i])
            if tt == CONTACT["t"] and name in R_RATES:
                out.append((tt, v, R_RATES[name]))
            elif flat:
                out.append((tt, v, "flat"))
            else:
                out.append((tt, v))
        return out
    w = tuple(spline(keys(i, 1, n), t) for i, n in enumerate(ARM_NAMES))
    w = (w[0], max(w[1], EL_FLOOR - 8.0), w[2])    # a spline dipping through straight down would flip the elbow
    P = tuple(spline(keys(i, 2, n), t) for i, n in enumerate(HAND_NAMES))
    return w, P


def contact_velocity(rest_=None, h=1 / 2400):
    t = CONTACT["t"]
    a, _ = ss_at(rest, t - h)
    b, _ = ss_at(rest, t + h)
    return (b - a) / (2 * h)


SHAPE = dict(az=400.0, el=400.0, elbow=400.0, pron=900.0, flex=900.0, dev=900.0)   # deg/s


def shape_contact(iters=15, verbose=True):
    """Rates at contact of the seven arm parameters (but the swivel) so the sweet spot moves as
    CONTACT["vel"] says, changed from the keys' own rates as little as possible (each in units of
    SHAPE: the wrist and forearm move freely, a pendulum's speed is mostly theirs)."""
    sp, vaz, vel = CONTACT["vel"]
    v_t = sp * dir_ae(vaz, vel)
    shape = KINDS[KIND].get("SHAPE", SHAPE)
    names = list(shape)
    sig = [shape[n] for n in names]
    R_RATES.clear()
    rows = arm_rows()
    i = [r[0] for r in rows].index(CONTACT["t"])
    dt = rows[i + 1][0] - rows[i - 1][0]
    allv = lambda r: tuple(r[1]) + tuple(r[2])
    u0 = [(allv(rows[i + 1])[ARM7.index(n)] - allv(rows[i - 1])[ARM7.index(n)]) / dt for n in names]
    u = list(u0)
    for k in range(iters):
        R_RATES.update(dict(zip(names, u)))
        v = contact_velocity()
        err = v_t - v
        if err.length < 0.02:
            break
        J = []
        for j in range(len(names)):
            du = list(u)
            du[j] += 50.0
            R_RATES.update(dict(zip(names, du)))
            J.append((contact_velocity() - v) / 50.0)
        R_RATES.update(dict(zip(names, u)))
        # the least change (in units of sig) that removes the error: x = W J^T (J W J^T)^-1 err
        Wd = [s * s for s in sig]
        M = Matrix([[sum(J[j][a] * Wd[j] * J[j][b] for j in range(len(names))) for b in range(3)] for a in range(3)])
        y = M.inverted() @ err
        u = [u[j] + Wd[j] * J[j].dot(y) for j in range(len(names))]
    R_RATES.update(dict(zip(names, u)))
    if verbose:
        v = contact_velocity()
        print("contact velocity %.2f m/s az %.1f el %.1f (wanted %.2f az %.1f el %.1f) | rates %s" % (
            v.length, math.degrees(math.atan2(v.x, v.y)), math.degrees(math.asin(v.normalized().z)), sp, vaz, vel,
            " ".join("%s %.0f" % (n, x) for n, x in zip(names, u))))


# --- legs ---------------------------------------------------------------------------------------
def legs(pose, t):
    pl, pr = spline(L_POS, t), spline(R_POS, t)
    hl, hr = sp_num(L_HEAD, t), sp_num(R_HEAD, t)
    kl = Vector((math.sin(math.radians(hl + 5)), math.cos(math.radians(hl + 5)), 0.0))
    kr = Vector((math.sin(math.radians(hr - 10)), math.cos(math.radians(hr - 10)), 0.0))
    ll = solve_leg(pose, "L", Vector((pl.x, pl.y, SOLE + pl.z)), hl, sp_num(L_LIFT, t), kl)
    rl = solve_leg(pose, "R", Vector((pr.x, pr.y, SOLE + pr.z)), hr, sp_num(R_LIFT, t), kr)
    return ll, rl


def left_arm(pose, t, D_tho):
    q = qkeys(L_ROT, t)
    long_dir, palm_dir = q @ L_LONG0, q @ L_PALM0
    W = palm_at(t) - PALM_ALONG * long_dir - PALM_OUT * palm_dir
    pole = D_tho @ sp_vec(L_POLE, t).normalized()
    return solve_arm(pose, "L", W, q, pole)


def solve_at(rest_, t, report=False):
    pose, D_tho, D_yaw = upper_body(rest, t)
    w, P = arm_at(t)
    ra, rk = right_arm(pose, D_yaw, w, P)
    ss = rk @ SWEET_LOCAL
    la = left_arm(pose, t, D_tho)
    ll, rl = legs(pose, t)
    if report:
        n, a = rk.col[2].xyz.normalized(), rk.col[1].xyz.normalized()
        E = ra["E"]
        print(f"t={t:+.3f} R elbow {ra['elbow_flex']:5.1f} at z {E.z:.2f} wr {w[0]:6.1f} {w[1]:6.1f} hand {P[0]:6.1f} {P[1]:6.1f} {P[2]:6.1f} {P[3]:6.1f}"
              f" | L elbow {la['elbow_flex']:5.1f} err {la['err'] * 1000:4.1f} | knee L {ll['knee_flex']:5.1f} R {rl['knee_flex']:5.1f}"
              f" leg err {max(ll['err'], rl['err']) * 1000:4.1f}"
              f" | SS ({ss.x:+.2f},{ss.y:+.2f},{ss.z:.2f}) tip az {math.degrees(math.atan2(a.x, a.y)):5.0f} el {math.degrees(math.asin(a.z)):4.0f}"
              f" face az {math.degrees(math.atan2(n.x, n.y)):5.0f} el {math.degrees(math.asin(n.z)):4.0f}"
              f" | head z {pose.head('head').z:.2f} shoulder z {pose.head('upperarm01.R').z:.2f}")
    return pose, ss, rk


def ss_at(rest_, t):
    pose, D_tho, D_yaw = upper_body(rest, t)
    w, P = arm_at(t)
    info, rk = right_arm(pose, D_yaw, w, P)
    return rk @ SWEET_LOCAL, D_yaw


def place(verbose=True):
    """Move BASE so the ball at contact is CONTACT_MID in front of the middle of the shoulders,
    where both hands reach it: the free hand tosses from there, the racket meets it there."""
    global BASE
    for k in range(3):
        layout()
        pose0, D_tho, D_yaw = upper_body(rest, T_C)
        S = (pose0.head("upperarm01.R") + pose0.head("upperarm01.L")) / 2
        want = C_BALL - D_yaw @ Vector((CONTACT_MID[0], CONTACT_MID[1], 0.0))
        BASE = BASE + Vector((want.x - S.x, want.y - S.y))
    err = layout()
    if verbose:
        sh = upper_body(rest, T_C)[0].head("upperarm01.R")
        print("placed: pelvis over (%.3f, %.3f); right shoulder at contact (%.3f, %.3f, %.3f); feet L (%.2f, %.2f) R (%.2f, %.2f)"
              % (BASE.x, BASE.y, *sh, FL0.x, FL0.y, FR0.x, FR0.y))
        print("toss: ball resting at (%.3f, %.3f, %.3f), %.0f cm behind the end line; release v (%.3f, %.3f, %.3f), "
              "%.0f cm over the release; drifts %.0f cm to contact (err %.2f mm)"
              % (*P_REST, 100 * (END_LINE - P_REST.y), *V_REL, 100 * V_REL.z ** 2 / 19.62,
                 100 * (C_BALL - P_REST).xy.length, err * 1000))


# --- the racket and the table ------------------------------------------------------------------
_BLADE = []


def blade_points():
    """Points of the blade in the racket's frame (a sample of the mesh), for the table check."""
    if not _BLADE:
        b, s = bpy.data.objects["Racket Blade"], bpy.data.objects["Racket Sweet Spot"]
        M = b.matrix_parent_inverse @ b.matrix_basis if b.parent == s.parent else None
        if M is None:
            return []
        vs = [M @ v.co for v in b.data.vertices]
        _BLADE.extend(vs[::max(1, len(vs) // 300)])
    return _BLADE


def table_clash(t0=None, t1=None, h=1 / 240):
    """The deepest the blade goes into the table between t0 and t1 (m) and when."""
    t0 = T_C - 0.15 if t0 is None else t0
    t1 = T_FT + 0.15 if t1 is None else t1
    worst, when = 0.0, None
    t = t0
    pts = blade_points()
    while t <= t1:
        pose, D_tho, D_yaw = upper_body(rest, t)
        w, P = arm_at(t)
        info, rk = right_arm(pose, D_yaw, w, P)
        for p in pts:
            q = rk @ p
            if abs(q.x) < TABLE_HALF[0] and abs(q.y) < TABLE_HALF[1] and q.z < TABLE_Z:
                d = min(TABLE_Z - q.z, TABLE_HALF[0] - abs(q.x), TABLE_HALF[1] - abs(q.y))
                if d > worst:
                    worst, when = d, t
        t += h
    return worst, when


# --- the ball -----------------------------------------------------------------------------------
def racket_state(t=None, h=1 / 2400):
    t = CONTACT["t"] if t is None else t
    pose, ss, rk = solve_at(rest, t)
    a, _ = ss_at(rest, t - h)
    b, _ = ss_at(rest, t + h)
    return ss, rk.col[2].xyz.normalized(), (b - a) / (2 * h)


def ball_in():
    p, v, _ = fly(P_REL, V_REL, Vector(), 0.0, T_C, bounce=False)
    return p, v


def serve_flight(v_in, n, v_r, dt=None):
    global DT
    v_out, w_out = racket_impact(v_in, Vector(), v_r, n)
    ev = []
    old = DT
    if dt:
        DT = dt
    fly(C_BALL.copy(), v_out, w_out, T_C, T_C + 1.6, events=ev)
    DT = old
    return v_out, w_out, ev


def serve_score(v_in, n, x, verbose=False):
    """How good the serve from face n and racket velocity x = (speed, az, el) is (smaller is
    better): short, its second bounce where SCORE puts it, low over the net, with SCORE's spin."""
    s, a, be = x
    v_out, w_out, ev = serve_flight(v_in, n, s * dir_ae(a, be), dt=1 / 1200)
    b = [e for e in ev if e[0] == "bounce"]
    net = [e for e in ev if e[0] == "net"]
    s0, a0, e0 = SCORE["v0"]
    c = ((s - s0) / 2.5) ** 2 + ((a - a0) / 25) ** 2 + ((be - e0) / 15) ** 2
    if not net:
        return 1e4 + c + 100 * (len(b) == 0)
    clear = net[0][2].z - R_BALL - NET_TOP
    if not b or b[0][2].y > 0:
        return 3e3 + c + 1e3 * (b[0][2].y if b else 1.0)
    if clear < 0:
        return 2e3 + c - 1e4 * clear
    if len(b) < 2 or b[1][2].y < 0:
        return 1e3 + c
    b1, b2 = b[0][2], b[1][2]
    c += ((b2.y - SCORE["b2"][0]) / 0.05) ** 2 + ((b2.x - SCORE["b2"][1]) / 0.06) ** 2
    c += ((clear - SCORE["clear"]) / 0.012) ** 2 + ((b1.y - SCORE["b1"]) / 0.15) ** 2
    c += (max(0.0, -1.27 - b1.y) / 0.01) ** 2      # never by the edge: the ball would miss the table
    c += (max(0.0, b[2][2].y - 1.25) / 0.05) ** 2 if len(b) >= 3 else 400.0
    w = w_out / (2 * math.pi)
    c += ((w.x - SCORE["spin"][0]) / 10) ** 2 + ((w.z - SCORE["spin"][1]) / 10) ** 2
    if verbose:
        print("  bounces", [(round(e[2].x, 2), round(e[2].y, 2), round(e[1] - T_C, 3)) for e in b[:3]],
              "net clear %.3f" % clear, "spin rps", tuple(round(c_, 1) for c_ in w), "out %.2f m/s" % v_out.length)
    return c


def nelder(f, x0, steps, iters=400, tol=1e-4):
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (steps[j] if j == i else 0) for j in range(n)] for i in range(n)]
    vals = [f(p) for p in pts]
    for it in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[j] + 2 * (cen[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (pts[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = f(pts[i])
        if max(vals) - min(vals) < tol:
            break
    i = min(range(n + 1), key=lambda i: vals[i])
    return pts[i], vals[i]


def tune_face(verbose=True):
    """The face and the racket's velocity that make SCORE's serve from this toss, the face near
    SCORE's (the arm then reaches for this face; aim_serve() refits the velocity to the face it
    reaches)."""
    p, v_in = ball_in()
    f0 = SCORE["f0"]

    def f(x):
        return serve_score(v_in, dir_ae(x[3], x[4]), x[:3]) + ((x[3] - f0[0]) / 25) ** 2 + ((x[4] - f0[1]) / 15) ** 2
    best = None
    for x0 in (list(CONTACT["vel"]) + list(CONTACT["face"]), list(SCORE["v0"]) + list(f0)):
        x, val = nelder(f, x0, [0.8, 8.0, 6.0, 8.0, 6.0], iters=600)
        if best is None or val < best[1]:
            best = (x, val)
    x = best[0]
    CONTACT["vel"], CONTACT["face"] = tuple(x[:3]), tuple(x[3:])
    if verbose:
        print("tune: face az %.1f el %.1f, racket %.2f m/s az %.1f el %.1f (cost %.1f)" % (x[3], x[4], *x[:3], best[1]))
        serve_score(v_in, dir_ae(x[3], x[4]), x[:3], verbose=True)


def aim_serve(verbose=True):
    """The racket velocity that makes the best serve with the face the arm actually reaches."""
    ss, n, v_r = racket_state()
    p, v_in = ball_in()
    best = None
    for x0 in (list(CONTACT["vel"]), list(SCORE["v0"])):
        x, val = nelder(lambda x: serve_score(v_in, n, x), x0, [0.8, 8.0, 6.0])
        if best is None or val < best[1]:
            best = (x, val)
    CONTACT["vel"] = tuple(best[0])
    if verbose:
        print("aim: face az %.1f el %.1f -> racket %.2f m/s az %.1f el %.1f (cost %.1f)"
              % (math.degrees(math.atan2(n.x, n.y)), math.degrees(math.asin(n.z)), *best[0], best[1]))
        serve_score(v_in, n, best[0], verbose=True)


def plan_ball(verbose=True):
    """The whole ball: on the palm, the toss, the racket's impact (from the solved stroke), the
    serve's flight with its bounces."""
    rec = []
    t = T_START
    while t < 0.0:
        p = palm_ball(t)
        rec.append((t, p, (palm_ball(t + 1e-3) - palm_ball(t - 1e-3)) / 2e-3, Vector()))
        t += 1 / 600
    rec_toss = []
    p_c, v_in, _ = fly(P_REL, V_REL, Vector(), 0.0, T_C, bounce=False, record=rec_toss)
    ss, n, v_r = racket_state()
    v_out, w_out = racket_impact(v_in, Vector(), v_r, n)
    rec_out, ev = [], []
    fly(p_c, v_out, w_out, T_C, T_END + 0.05, record=rec_out, events=ev)
    info = dict(rec=rec + rec_toss + rec_out, c=p_c, v_in=v_in, v_out=v_out, w_out=w_out, ev=ev, n=n, v_r=v_r,
                gap=(p_c - (ss + R_BALL * n)).length)
    if verbose:
        print("contact: ball (%.3f, %.3f, %.3f), racket gap %.1f mm, racket %.2f m/s az %.1f el %.1f, face az %.1f el %.1f"
              % (*p_c, info["gap"] * 1000, v_r.length, math.degrees(math.atan2(v_r.x, v_r.y)),
                 math.degrees(math.asin(v_r.normalized().z)), math.degrees(math.atan2(n.x, n.y)), math.degrees(math.asin(n.z))))
        print("serve: %.2f m/s el %.1f, spin (%.1f, %.1f, %.1f) rps = %.1f rps" % (
            v_out.length, math.degrees(math.asin(v_out.normalized().z)), *(w_out / (2 * math.pi)), w_out.length / (2 * math.pi)))
        for e in ev:
            extra = ""
            if e[0] == "net":
                extra = " clears the net by %.1f cm" % (100 * (e[2].z - R_BALL - NET_TOP))
            print("  %-6s t+%.3f at (%.2f, %.2f, %.3f)%s" % (e[0], e[1] - T_C, e[2].x, e[2].y, e[2].z, extra))
    return info


def make_serve_look(info, lag=0.03, tau=0.05):
    """Where the eyes go: the ball on the palm, the ball in the air with a short lag, held on the
    contact point through contact, then after the serve."""
    rec, c = info["rec"], info["c"]

    def raw(t):
        if t < T_C - 0.08:
            return sample(rec, max(T_START, t - lag))
        if t < T_C + 0.05:
            return c.copy()
        f = smooth01((t - (T_C + 0.05)) / 0.15)
        return c.lerp(sample(rec, t - lag), f)

    h = 1 / 240
    ts, ps = [], []
    t = T_START - 0.2
    y = raw(T_START)
    while t <= T_END + 0.05:
        y = y + (raw(max(T_START, t)) - y) * (h / (tau + h))
        ts.append(t)
        ps.append(y.copy())
        t += h

    def look(t):
        i = max(0, min(len(ts) - 2, int((t - ts[0]) / h)))
        f = (t - ts[i]) / h
        return ps[i].lerp(ps[i + 1], max(0.0, min(1.0, f)))
    return look


# --- baking -------------------------------------------------------------------------------------
def frame_of(t, fps=FPS, t0=None):
    return int(round((t - (T_START if t0 is None else t0)) * fps)) + 1


def bake_serve(name, t0, t1, fps=FPS):
    """Bake the serve from t0 to t1 into the rig's action `name`, frame 1 = t0."""
    rig = rest.rig
    new_action(rig, name)
    n = int(round((t1 - t0) * fps)) + 1
    track = {}
    for f in range(1, n + 1):
        t = t0 + (f - 1) / fps
        pose, ss, rk = solve_at(rest, t)
        apply_pose(pose, keyframe=f, extra=fingers_L(t))
        track[f] = (ss.copy(), rk.copy())
    for name_, q in GRIP_FINGERS.items():
        pb = rig.pose.bones[name_]
        pb.rotation_quaternion = q
        pb.keyframe_insert("rotation_quaternion", frame=1, group=name_)
    return n, track


def key_ball(info, name, t0, t1, fps=FPS):
    ball = bpy.data.objects["Ball"]
    new_action(ball, name)
    ball.rotation_mode = "QUATERNION"
    ball.hide_render = ball.hide_viewport = False
    rec = info["rec"]
    n = int(round((t1 - t0) * fps)) + 1
    dt = 1.0 / fps
    q = Quaternion()
    for f in range(1, n + 1):
        t = t0 + (f - 1) * dt
        ball.location = sample(rec, t)
        ball.keyframe_insert("location", frame=f)
        if t > T_C:
            w = info["w_out"] * math.exp(-SPIN_DECAY * (t - T_C))
            q = Quaternion(w.normalized(), w.length * dt) @ q
        ball.rotation_quaternion = q
        ball.keyframe_insert("rotation_quaternion", frame=f)
    return n


LOOK = []
REPORT_T = (T_START, T_TOSS0, 0.0, 0.10, 0.22, 0.32, 0.40, 0.50, 0.56, 0.61, 0.66, T_C, 0.78, T_FT, 1.0, 1.3, T_END)


def build(verbose=True, tune=True):
    global LOOK_FN, HEAD_DIR_FN, BALL
    LOOK_FN = HEAD_DIR_FN = None
    LOOK[:] = [(T_START, tuple(C_BALL)), (T_END, (0.0, 1.5, 0.9))]
    print("serve:", KIND)
    place(verbose)
    LOOK[:] = [(T_START, tuple(P_REST)), (0.3, tuple(C_BALL + Vector((0, 0, 0.5)))), (T_C, tuple(C_BALL)),
               (T_END, (0.0, 1.5, 0.9))]
    if tune:
        tune_face(verbose)
    for p in range(2):
        # second pass: the head and eyes follow the ball, so the trunk and the keys change a little
        solve_keys(verbose)
        R_RATES.clear()
        aim_serve(verbose)
        shape_contact(verbose=verbose)
        BALL = plan_ball(verbose=verbose and p == 1)
        if p == 0:
            LOOK_FN = make_serve_look(BALL)
            HEAD_DIR_FN = make_head_dir(rest, LOOK_FN, tau=0.07)
    if verbose:
        for t in REPORT_T:
            solve_at(rest, t, report=True)
        d, when = table_clash()
        print("table: the blade goes %.1f cm into the table%s" % (100 * d, " at t=%.3f" % when if when else ""))
    return BALL


use(KIND)
