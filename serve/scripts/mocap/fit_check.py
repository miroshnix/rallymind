"""A sheet to check the 3D fit by eye: for some frames, the video with the fitted skeleton drawn over
it (Vision's 2D joints as dots), and the skeleton with the table seen from above, from behind the
server and from the left of the table.

  python3 -I scripts/mocap/fit_check.py VIDEO_DIR OUT.png [frame,frame,...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402

BONES = [("ankle_L", "knee_L"), ("knee_L", "hip_L"), ("ankle_R", "knee_R"), ("knee_R", "hip_R"), ("hip_L", "hip_R"),
         ("mid_hips", "spine05"), ("spine05", "spine04"), ("spine04", "spine03"), ("spine03", "spine02"),
         ("spine02", "spine01"), ("spine01", "neck01"), ("neck01", "neck02"), ("neck02", "neck03"), ("neck03", "head"),
         ("shoulder_L", "shoulder_R"), ("shoulder_L", "elbow_L"), ("elbow_L", "wrist_L"),
         ("shoulder_R", "elbow_R"), ("elbow_R", "wrist_R"), ("head", "nose")]
LEFT = {"ankle_L", "knee_L", "hip_L", "shoulder_L", "elbow_L", "wrist_L"}
COL_L, COL_R, COL_C = np.array([60, 160, 255], np.uint8), np.array([255, 80, 60], np.uint8), np.array([255, 230, 60], np.uint8)
HX, HY, TOP = 0.7625, 1.37, 0.76


def colour(a, b):
    if a in LEFT or b in LEFT:
        return COL_L
    if a.endswith("_R") or b.endswith("_R"):
        return COL_R
    return COL_C


def ortho(P, axes, box, size):
    """Points to pixels of a w x h panel showing the world box (u0, u1, v0, v1) along two axes."""
    (u0, u1, v0, v1), (w, h) = box, size
    s = min(w / (u1 - u0), h / (v1 - v0))
    P = np.atleast_2d(P)
    return np.stack([(P[:, axes[0]] - u0) * s, h - (P[:, axes[1]] - v0) * s], 1)


def panel(pts, axes, box, size, table=True):
    w, h = size
    img = np.full((h, w, 3), 24, np.uint8)
    grid = np.array([50, 50, 50], np.uint8)
    u0, u1, v0, v1 = box
    # grid lines every 50 cm
    for u in np.arange(np.ceil(u0 * 2) / 2, u1 + 1e-9, 0.5):
        q = np.zeros((2, 3)); q[:, axes[0]] = u; q[0, axes[1]] = v0; q[1, axes[1]] = v1
        a, b = ortho(q, axes, box, size)
        ct.line(img, a, b, grid, 1)
    for v in np.arange(np.ceil(v0 * 2) / 2, v1 + 1e-9, 0.5):
        q = np.zeros((2, 3)); q[:, axes[1]] = v; q[0, axes[0]] = u0; q[1, axes[0]] = u1
        a, b = ortho(q, axes, box, size)
        ct.line(img, a, b, grid, 1)
    if table:
        T = np.array([[-HX, -HY, TOP], [HX, -HY, TOP], [HX, HY, TOP], [-HX, HY, TOP], [-HX, -HY, TOP]])
        Q = ortho(T, axes, box, size)
        for a, b in zip(Q, Q[1:]):
            ct.line(img, a, b, np.array([90, 150, 200], np.uint8), 1)
        for x in (-HX, HX):        # legs to the floor in the side views
            q = ortho(np.array([[x, -HY, 0], [x, -HY, TOP]]), axes, box, size)
            ct.line(img, q[0], q[1], np.array([90, 150, 200], np.uint8), 1)
        net = ortho(np.array([[-0.915, 0, TOP], [0.915, 0, TOP], [0.915, 0, TOP + 0.1525], [-0.915, 0, TOP + 0.1525], [-0.915, 0, TOP]]), axes, box, size)
        for a, b in zip(net, net[1:]):
            ct.line(img, a, b, np.array([200, 200, 200], np.uint8), 1)
    for a, b in BONES:
        if a in pts and b in pts:
            p = ortho(np.array([pts[a], pts[b]]), axes, box, size)
            ct.line(img, p[0], p[1], colour(a, b), 2)
    return img


def main():
    video, out = sys.argv[1], sys.argv[2]
    work = os.path.join(video, "work")
    fit = json.load(open(os.path.join(work, "fit3d.json")))
    tr = ct.Track(os.path.join(work, "camera.json"))
    full = {f["i"]: f for f in json.load(open(os.path.join(work, "kp_full.json")))["frames"]}
    n = fit["n"]
    sel = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(np.linspace(0, n - 1, 9).astype(int))
    cols = []
    for i in sel:
        P = {k: np.array(v) for k, v in fit["frames"][i]["points"].items()}
        img = ct.read_frame(os.path.join(video, "frames", "frame_%03d.jpg" % i))
        for a, b in BONES:
            if a in P and b in P:
                q = tr.project(i, np.array([P[a], P[b]]))
                ct.line(img, q[0], q[1], colour(a, b), 3)
        people = [b for b in full[i].get("body2d_all", []) if b.get("root")]
        b2 = max(people, key=lambda b: b["root"][1]) if people else {}
        for k, p in b2.items():
            if p[2] > 0.15:
                ct.dot(img, p[:2], np.array([255, 255, 255], np.uint8), 4)
        crop = img[560:1560, 200:1080][::2, ::2]           # 440 x 500
        w = crop.shape[1]
        top = panel(P, (0, 1), (-2.2, 0.6, -2.4, 0.2), (w, 300))
        back = panel(P, (0, 2), (-2.2, 0.6, 0.0, 2.0), (w, 300))
        side = panel(P, (1, 2), (-2.6, 0.2, 0.0, 2.0), (w, 300))
        sep = np.full((6, w, 3), 255, np.uint8)
        cols.append(np.concatenate([crop, sep, top, sep, back, sep, side], 0))
    gap = np.full((cols[0].shape[0], 6, 3), 255, np.uint8)
    sheet = cols[0]
    for c in cols[1:]:
        sheet = np.concatenate([sheet, gap, c], 1)
    ct.write_png(sheet, out)
    print("wrote", out, sheet.shape)


if __name__ == "__main__":
    main()
