"""The body's joint angles from the fitted points and the trunk's turns, as a physiotherapist
measures them, and how far a trained athlete can go in each.

The rig's rest pose faces +Y with +X to its right and +Z up. The trunk's turns Rp, Rt, Rh (pelvis,
thorax, head) are world turns from that rest pose, as fit3d.py has them; the limbs are points.

  spine    the thorax against the pelvis: forward bend, side bend (to the right +) and twist
           (to the left +), the bends read off where the thorax's up axis leans, the twist about it
  neck     the head against the thorax, the same way
  girdle   the shoulder girdle raised and pushed forward (fit3d's own two angles a side)
  hip      the thigh in the pelvis: flexion (forward +) in the body's side plane, then abduction (out
           of it, away from the body +), and its turn (outward +) read off the way the knee points
  knee     flexion
  shoulder the upper arm in the thorax: elevation from hanging down and the plane it rises in (to the
           side 0, forward 90, across the body 180, backward -90), and its turn (outward +) read off
           the way the forearm points, against the forearm pointing forward with the arm raised to
           the side and carried by the shortest turn to where the arm is
  elbow    flexion

Angles are degrees. `LIMITS` are the ranges; `violations` measures how far a pose is outside them.
"""
import math

import numpy as np

# (low, high) degrees: a trained, supple athlete's ranges, a little generous
LIMITS = {
    "spine_flex": (-30.0, 80.0), "spine_side": (-40.0, 40.0), "spine_twist": (-50.0, 50.0),
    "neck_flex": (-60.0, 55.0), "neck_side": (-45.0, 45.0), "neck_twist": (-85.0, 85.0),
    "girdle_elev": (-8.0, 32.0), "girdle_protr": (-20.0, 25.0),
    "hip_flex": (-30.0, 125.0), "hip_abd": (-30.0, 60.0), "hip_rot": (-45.0, 55.0),
    "knee_flex": (0.0, 150.0),
    "shoulder_rot": (-90.0, 110.0),
    "elbow_flex": (0.0, 150.0),
}
SIDES = ("L", "R")


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _signed(a, b, axis):
    """The angle (degrees) turning a onto b about axis, both taken square to the axis."""
    a = a - axis * (a @ axis)
    b = b - axis * (b @ axis)
    return math.degrees(math.atan2(np.cross(a, b) @ axis, a @ b))


def _shortest(a, b):
    """The shortest turn taking unit vector a onto unit vector b (a 3x3)."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        return None
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def bend_twist(R):
    """A turn of a body part against the one carrying it (both facing +Y, +Z up): forward bend,
    side bend to the right, and twist to the left about the part's own up axis (degrees)."""
    z = R[:, 2]
    flex = math.degrees(math.atan2(z[1], z[2]))
    side = math.degrees(math.atan2(z[0], math.hypot(z[1], z[2])))
    # the twist: what is left once the up axis is brought back up by the shortest turn
    S = _shortest(z, np.array([0.0, 0.0, 1.0]))
    y = (S @ R)[:, 1] if S is not None else R[:, 1]
    twist = math.degrees(math.atan2(-y[0], y[1]))
    return flex, side, twist


def angles(P, Rp, Rt, Rh, gir, rest):
    """Every joint angle of one pose. P: the fitted points; Rp, Rt, Rh: 3x3 turns; gir: the four
    girdle angles (radians); rest: the rest pose's points (as `rest_points` gives)."""
    out = {}
    out["spine_flex"], out["spine_side"], out["spine_twist"] = bend_twist(Rp.T @ Rt)
    out["neck_flex"], out["neck_side"], out["neck_twist"] = bend_twist(Rt.T @ Rh)
    for k, s in enumerate(SIDES):
        out["girdle_elev_" + s] = math.degrees(gir[2 * k])
        out["girdle_protr_" + s] = math.degrees(gir[2 * k + 1])
        out_ax = np.array([-1.0 if s == "L" else 1.0, 0.0, 0.0])
        # the hip
        d = _unit(Rp.T @ (P["knee_" + s] - P["hip_" + s]))
        out["hip_flex_" + s] = math.degrees(math.atan2(d[1], -d[2]))
        out["hip_abd_" + s] = math.degrees(math.asin(max(-1.0, min(1.0, d @ out_ax))))
        sh = _unit(Rp.T @ (P["ankle_" + s] - P["knee_" + s]))
        knee = math.degrees(math.acos(max(-1.0, min(1.0, d @ sh))))
        out["knee_flex_" + s] = knee
        # where the knee points: square to the thigh, away from the shin's line
        kf = -(sh - d * (sh @ d))
        d0 = _unit(rest["knee_" + s] - rest["hip_" + s])
        S = _shortest(d0, d)
        n0 = S @ np.array([0.0, 1.0, 0.0]) if S is not None else np.array([0.0, 1.0, 0.0])
        rot = _signed(n0, kf, d) if np.linalg.norm(kf) > 1e-6 else 0.0
        out["hip_rot_" + s] = rot if s == "R" else -rot
        out["hip_rot_w_" + s] = min(1.0, max(0.0, (knee - 8.0) / 15.0))    # how much the knee's bend says it
        # the shoulder
        u = _unit(Rt.T @ (P["elbow_" + s] - P["shoulder_" + s]))
        f = _unit(Rt.T @ (P["wrist_" + s] - P["elbow_" + s]))
        out["shoulder_elev_" + s] = math.degrees(math.acos(max(-1.0, min(1.0, -u[2]))))
        out["shoulder_plane_" + s] = math.degrees(math.atan2(u[1], u @ out_ax))
        el = math.degrees(math.acos(max(-1.0, min(1.0, u @ f))))
        out["elbow_flex_" + s] = el
        S = _shortest(out_ax, u)
        n0 = S @ np.array([0.0, 1.0, 0.0]) if S is not None else np.array([0.0, 1.0, 0.0])
        rot = _signed(n0, f, u) if el > 1e-3 else 0.0
        out["shoulder_rot_" + s] = rot if s == "R" else -rot
        out["shoulder_rot_w_" + s] = min(1.0, max(0.0, (el - 10.0) / 20.0))
    return out


def violations(a):
    """{angle name: degrees outside its range} for the angles outside, weighted where the angle is
    only half meaningful (a turn read off a limb that is almost straight)."""
    out = {}
    for name, v in a.items():
        if name.endswith(("_w_L", "_w_R")):
            continue
        base = name[:-2] if name.endswith(("_L", "_R")) else name
        if base not in LIMITS:
            continue
        lo, hi = LIMITS[base]
        over = max(0.0, lo - v, v - hi)
        w = a.get(base + "_w_" + name[-1], 1.0) if base in ("hip_rot", "shoulder_rot") else 1.0
        if over * w > 0:
            out[name] = over * w
    return out


def rest_points(H):
    """The rest pose's limb points from the rig's bone heads."""
    return {"hip_L": H["upperleg01.L"], "hip_R": H["upperleg01.R"], "knee_L": H["lowerleg01.L"],
            "knee_R": H["lowerleg01.R"], "ankle_L": H["foot.L"], "ankle_R": H["foot.R"]}
