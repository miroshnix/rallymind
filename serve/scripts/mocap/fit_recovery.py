"""After the follow-through Fan springs back from the table almost straight along the camera's line of
sight, which the image measures only through how big he looks: there the body fit's depth jumps by
tens of centimetres between frames (fit3d.py solves the frames one at a time, so its smoothing
reaches a few frames only). This puts the depth right without moving anything in the image, every
joint moved along its own ray:

  * the pelvis's distance from the camera goes smoothly (a cubic between the slopes the fit has
    there) from frame K0, where his left foot still stands, to frame K1, where both feet stand again;
  * after K_HOLD, where he stands still in the image, it keeps the depth it had;
  * a foot standing when the depth starts to move stays where it stood; each foot stands on the
    floor from the frame its ankle stops moving in the image (FEET), where
    it stands taken over a few frames, and the step before it goes low over the floor, the ankle's
    height eased from where the step starts. The left
    foot's step is drawn straight from where it stood to where it stands (a minimum-jerk path): its
    ankle crosses the right one in the image there and the joints found jump. The right foot's
    follows the image, easing over its last frames into where it stands;
  * the right foot's swing is smoothed over five frames;
  * each knee goes back onto its own ray, at the depth where the thigh and the shin have their
    lengths from the hip and the ankle, smoothed over a few frames.

  python3 -I scripts/mocap/fit_recovery.py WORK_DIR
rewrites WORK_DIR/fit3d.json (the fit as fit3d.py wrote it is kept as fit3d_raw.json; run it again
and it starts from that)
"""
import json
import math
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402

K0, K1 = 170, 206
K_HOLD = 210
SLOPE_SPAN = 4
FLAT_Z = 0.091                # the ankle over a flat foot
# per foot: the step (its first frame, the frame it stands from), how high it goes in between, and
# whether it follows the image ("ray") or goes straight from where it stood ("straight")
FEET = {"L": ((175, 194), 0.03, "straight"), "R": ((186, 198), 0.0, "ray")}
STAND_SPAN = 4                # where a foot stands: the mean over this many frames on each side
LAND = 6                      # a step that follows the image eases over its last frames into where it stands
SWING = {"R": (141, 191)}     # a foot swinging through these frames is smoothed over five (the image's joints jitter)
LIMBS = ("elbow_L", "wrist_L", "elbow_R", "wrist_R", "knee_L", "ankle_L", "knee_R", "ankle_R")


def along(C, X, ds):
    """X moved ds metres further from the camera along its ray."""
    X = np.asarray(X, float)
    r = np.linalg.norm(X - C)
    return C + (X - C) * (r + ds) / r


def set_point(f, name, X):
    f["points"][name] = np.round(X, 5).tolist()
    if name in LIMBS:
        j = 16 + 3 * LIMBS.index(name)
        f["theta"][j:j + 3] = list(map(float, X))


def shift(f, C, ds):
    """The whole body ds metres further along the rays: the image stays as it is."""
    for name, X in list(f["points"].items()):
        f["points"][name] = np.round(along(C, X, ds), 5).tolist()
    th = np.array(f["theta"])
    th[0:3] = along(C, th[0:3], ds)
    for j in range(16, len(th), 3):
        th[j:j + 3] = along(C, th[j:j + 3], ds)
    f["theta"] = th.tolist()


def main():
    work = sys.argv[1]
    path, raw = os.path.join(work, "fit3d.json"), os.path.join(work, "fit3d_raw.json")
    if "recovery" not in json.load(open(path)):      # fit3d.py has written it afresh
        shutil.copy(path, raw)
    fit = json.load(open(raw))
    tr = ct.Track(os.path.join(work, "camera.json"))
    F = fit["frames"]
    last = len(F) - 1
    d = np.array([np.linalg.norm(np.array(f["points"]["root"]) - tr.C[i]) for i, f in enumerate(F)])

    # the pelvis's depth through the spring back
    v0 = np.polyfit(np.arange(K0 - SLOPE_SPAN, K0 + 1), d[K0 - SLOPE_SPAN:K0 + 1], 1)[0]
    v1 = np.polyfit(np.arange(K1, K1 + SLOPE_SPAN + 1), d[K1:K1 + SLOPE_SPAN + 1], 1)[0]
    n = K1 - K0
    for k in range(K0, K1 + 1):
        s = (k - K0) / n
        h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        want = h00 * d[K0] + h10 * n * v0 + h01 * d[K1] + h11 * n * v1
        shift(F[k], tr.C[k], want - d[k])
        if k % 6 == 0:
            print("frame %3d: pelvis %.2f m from the camera (fit %.2f, moved %+.2f m)" % (k, want, d[k], want - d[k]))

    # standing still at the end
    v = np.polyfit(np.arange(K_HOLD - SLOPE_SPAN, K_HOLD + 1), d[K_HOLD - SLOPE_SPAN:K_HOLD + 1], 1)[0]
    for k in range(K_HOLD + 1, last + 1):
        want = d[K_HOLD] + v * (k - K_HOLD)
        shift(F[k], tr.C[k], want - d[k])
        print("frame %3d: pelvis kept %.2f m from the camera (fit %.2f, moved %+.2f m)" % (k, want, d[k], want - d[k]))

    # the feet: where one stood when the depth began to move it, it stays; a low step, then on the floor
    for side, ((a, b), lift, mode) in FEET.items():
        an, kn = "ankle_" + side, "knee_" + side
        for i, j, spot in fit["planted"][side]:
            for k in range(max(i, K0), min(j, a) + 1):
                f, C = F[k], tr.C[k]
                A, A2 = np.array(f["points"][an]), np.array(spot, float)
                set_point(f, an, A2)
                set_point(f, kn, np.array(f["points"][kn]) + (A2 - A))
        za = F[a]["points"][an][2]
        hit = {}                                   # where each frame's ray meets the floor
        for k in range(b, last + 1):
            C, A = tr.C[k], np.array(F[k]["points"][an])
            hit[k] = C + (A - C) * (FLAT_Z - C[2]) / (A[2] - C[2])
        stand = {k: np.mean([hit[j] for j in range(max(b, k - STAND_SPAN), min(last, k + STAND_SPAN) + 1)], axis=0)
                 for k in hit}
        start = np.array(F[a]["points"][an])
        if mode == "ray":                          # where the image puts the ankle LAND frames before it stands
            def on_ray(k):
                C, A = tr.C[k], np.array(F[k]["points"][an])
                u = (k - a) / (b - a)
                z = za + (FLAT_Z - za) * u + lift * math.sin(math.pi * u)
                return C + (A - C) * (z - C[2]) / (A[2] - C[2])
            P0 = on_ray(b - LAND)
            V0 = (on_ray(b - LAND + 1) - on_ray(b - LAND - 1)) / 2
        stood = []
        for k in range(a + 1, last + 1):
            f, C = F[k], tr.C[k]
            A = np.array(f["points"][an])
            if k >= b:
                A2 = stand[k]
                stood.append(A2)
            else:
                u = (k - a) / (b - a)
                z = za + (FLAT_Z - za) * u + lift * math.sin(math.pi * u)
                if mode == "straight":
                    m = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
                    A2 = start + (stand[b] - start) * m
                    A2[2] = z
                elif k > b - LAND:
                    s_ = (k - b + LAND) / LAND
                    A2 = ((2 * s_ ** 3 - 3 * s_ ** 2 + 1) * P0 + (s_ ** 3 - 2 * s_ ** 2 + s_) * LAND * V0
                          + (-2 * s_ ** 3 + 3 * s_ ** 2) * stand[b])
                    A2[2] = z
                else:
                    A2 = C + (A - C) * (z - C[2]) / (A[2] - C[2])
            K = np.array(f["points"][kn])
            if k < b and (mode == "straight" or k > b - LAND):
                K2 = K + (A2 - A)
            else:
                K2 = along(C, K, np.linalg.norm(A2 - C) - np.linalg.norm(A - C))
            set_point(f, an, A2)
            set_point(f, kn, K2)
            if k % 4 == 0 or k == b:
                px = np.linalg.norm(tr.project(k, A2)[0] - tr.project(k, A)[0])
                print("%s foot, frame %3d: ankle (%.2f, %.2f, %.3f), %.1f px off the fit in the image" % (side, k, *A2, px))
        spot = np.mean(stood, axis=0)
        spans = [sp for sp in fit["planted"][side] if sp[1] < b]
        spans.append([b, last, [float(spot[0]), float(spot[1]), FLAT_Z]])
        fit["planted"][side] = spans
        print("%s foot stands from frame %d at (%.2f, %.2f), within %.1f cm" % (
            side, b, spot[0], spot[1], 100 * max(np.linalg.norm((p - spot)[:2]) for p in stood)))

    # the swing of a foot that follows the image, smoothed over five frames
    for side, (i, j) in SWING.items():
        an = "ankle_" + side
        old = {k: np.array(F[k]["points"][an]) for k in range(i - 2, j + 3)}
        for k in range(i, j + 1):
            set_point(F[k], an, sum(c * old[k + d] for d, c in zip(range(-2, 3), (1, 4, 6, 4, 1))) / 16)

    # the knees: on their own rays where the thigh and the shin have their lengths from the hip and
    # the ankle as they now are (moving a knee as far as its ankle moved made it jump from frame to
    # frame), then smoothed over a few frames
    rawF = json.load(open(raw))["frames"]
    for side in "LR":
        th, sh = fit["bones"][side]["th"], fit["bones"][side]["sh"]
        kn = "knee_" + side
        knees, worst = {}, 0.0
        for k in range(K0, last + 1):
            f, C = F[k], tr.C[k]
            H, A = np.array(f["points"]["hip_" + side]), np.array(f["points"]["ankle_" + side])
            Kr = np.array(rawF[k]["points"][kn])
            d = (Kr - C) / np.linalg.norm(Kr - C)
            r0 = np.linalg.norm(Kr - C)
            rs = r0 + np.linspace(-0.8, 0.8, 1601)
            P = C + rs[:, None] * d
            bone = (np.linalg.norm(P - A, axis=1) - sh) ** 2 + (np.linalg.norm(P - H, axis=1) - th) ** 2
            # of the two depths that fit, the one nearer where the knee was (in front of the leg)
            Kc = np.array(f["points"][kn])
            i = int(np.argmin(bone + (0.005 * np.linalg.norm(P - Kc, axis=1) / 0.5) ** 2))
            K = P[i] if math.sqrt(bone[i]) < 0.03 else Kc
            worst = max(worst, math.sqrt(bone[i]))
            knees[k] = K
        for k in range(K0, last + 1):
            ks = [knees[j] for j in range(max(K0, k - 2), min(last, k + 2) + 1)]
            set_point(F[k], kn, np.mean(ks, axis=0))
        print("%s knees on their rays: bone lengths off by %.1f cm at most" % (side, 100 * worst))

    fit["recovery"] = {"pelvis": [K0, K1], "hold": K_HOLD, "feet": {s: [*v[0], v[2]] for s, v in FEET.items()},
                       "why": __doc__.split("\n\n")[0]}
    json.dump(fit, open(path, "w"))
    print("wrote", path)


if __name__ == "__main__":
    main()
