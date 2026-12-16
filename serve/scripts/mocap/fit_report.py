"""How plausible a body fit is as a human motion: joints outside their ranges (joints.py), legs
going through each other, and how much the joints jitter from one video frame to the next.

  python3 -I scripts/mocap/fit_report.py WORK_DIR [FIT.json]     (default fit3d.json)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools  # noqa: E402
import joints  # noqa: E402
from fit3d import Rig, rot  # noqa: E402

FPS = 120.55
# the legs as capsules: radius of the thigh and of the shin, m (the rig's mesh, a little thinner)
LEG_R = {"thigh": 0.068, "shin": 0.047}


def segment_gap(p1, q1, p2, q2):
    """The distance between two segments and the closest points on them."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = min(1.0, max(0.0, (b * f - c * e) / den)) if den > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0:
        t, s = 0.0, min(1.0, max(0.0, -c / a))
    elif t > 1:
        t, s = 1.0, min(1.0, max(0.0, (b - c) / a))
    c1, c2 = p1 + d1 * s, p2 + d2 * t
    return float(np.linalg.norm(c1 - c2)), c1, c2


def leg_overlap(P):
    """How deep the legs go into each other (m, 0 when clear), and which parts."""
    seg = {"thigh_L": (P["hip_L"], P["knee_L"]), "shin_L": (P["knee_L"], P["ankle_L"]),
           "thigh_R": (P["hip_R"], P["knee_R"]), "shin_R": (P["knee_R"], P["ankle_R"])}
    worst = (0.0, "")
    for a in ("thigh_L", "shin_L"):
        for b in ("thigh_R", "shin_R"):
            d = segment_gap(*seg[a], *seg[b])[0]
            over = LEG_R[a[:-2]] + LEG_R[b[:-2]] - d
            if over > worst[0]:
                worst = (over, a + "/" + b)
    return worst


def gsmooth(x, sig):
    r = int(3 * sig) + 1
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2)
    w /= w.sum()
    xp = np.concatenate([2 * x[:1] - x[r:0:-1], x, 2 * x[-1:] - x[-2:-r - 2:-1]])
    return np.array([np.convolve(xp[:, j], w, mode="valid") for j in range(x.shape[1])]).T


def main():
    work = sys.argv[1]
    fit = json.load(open(os.path.join(work, sys.argv[2] if len(sys.argv) > 2 else "fit3d.json")))
    rig = Rig(os.path.join(work, "rig_rest.json"))
    rest = joints.rest_points(rig.H)
    track = camtools.Track(os.path.join(work, "camera.json"))
    n = fit["n"]
    A = []
    for k in range(n):
        th = np.array(fit["frames"][k]["theta"])
        P = {p: np.array(v) for p, v in fit["frames"][k]["points"].items()}
        A.append(joints.angles(P, rot(th[3:6]), rot(th[6:9]), rot(th[9:12]), th[12:16], rest))
    print("joint ranges over the clip (limits in brackets), frames outside them, the worst:")
    for name in A[0]:
        if "_w_" in name:
            continue
        v = np.array([a[name] for a in A])
        base = name[:-2] if name.endswith(("_L", "_R")) else name
        lim = joints.LIMITS.get(base)
        if lim:
            out = [(k, joints.violations(A[k]).get(name, 0.0)) for k in range(n)]
            bad = [o for o in out if o[1] > 0.5]
            worst = max(out, key=lambda o: o[1])
            print("  %-16s %6.0f .. %4.0f  [%4.0f, %4.0f]  %3d frames out%s"
                  % (name, v.min(), v.max(), lim[0], lim[1], len(bad), ", worst %.0f deg at %d" % (worst[1], worst[0]) if bad else ""))
        else:
            print("  %-16s %6.0f .. %4.0f" % (name, v.min(), v.max()))
    ov = [leg_overlap({p: np.array(v) for p, v in fit["frames"][k]["points"].items()}) for k in range(n)]
    bad = [(k, o) for k, o in enumerate(ov) if o[0] > 0.005]
    print("legs into each other: %d frames%s" % (len(bad), (", worst %.1f cm (%s) at %d" % (100 * max(bad, key=lambda x: x[1][0])[1][0],
          max(bad, key=lambda x: x[1][0])[1][1], max(bad, key=lambda x: x[1][0])[0])) if bad else ""))
    print("jitter (the motion less its 20 ms smoothing), mm rms / max:")
    line = []
    for pt in ("root", "head_c", "shoulder_R", "elbow_R", "wrist_R", "elbow_L", "wrist_L", "knee_L", "ankle_L", "knee_R", "ankle_R"):
        X = np.array([fit["frames"][k]["points"][pt] for k in range(n)])
        hf = X - gsmooth(X, 2.4)
        line.append("%s %.1f/%.0f" % (pt, 1000 * np.sqrt((hf ** 2).sum(1).mean()), 1000 * np.linalg.norm(hf, axis=1).max()))
    print("  " + ", ".join(line))
    for name, sl in (("pelvis", slice(3, 6)), ("thorax", slice(6, 9)), ("head", slice(9, 12))):
        R = [rot(np.array(fit["frames"][k]["theta"][sl])) for k in range(n)]
        d2 = [math.degrees(math.acos(max(-1.0, min(1.0, (np.trace((R[k].T @ R[k + 1]) @ (R[k - 1].T @ R[k]).T) - 1) / 2))))
              for k in range(1, n - 1)]
        print("  %s turn from frame to frame changes by %.2f deg (median), %.1f (95%%), %.1f at most" % (name, np.median(d2), np.percentile(d2, 95), max(d2)))
    errs = [v for f in fit["frames"] for v in f.get("err2d", {}).values()]
    if errs:
        print("2D: joints off Vision's by %.1f px (median), %.1f (90%%)" % (np.median(errs), np.percentile(errs, 90)))
    _ = track


if __name__ == "__main__":
    main()
