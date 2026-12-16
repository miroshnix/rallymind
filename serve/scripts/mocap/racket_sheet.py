"""A sheet of crops around the racket hand with the fitted racket drawn over the video: the head's
outline (cyan where the forehand, Fan's black rubber, faces the camera, magenta where the backhand
does, yellow edge-on), the handle in green, the forehand's normal in white, and what was read off the
frame: the tip as a red cross, an edge-on blade as an orange line, the black rubber's ellipse in grey.

  python3 -I scripts/mocap/racket_sheet.py VIDEO_DIR OUT.png FRAMES(comma-separated) [RACKET3D.json]
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402
from fit3d import rot  # noqa: E402
from racket3d import Model, OUTLINE, CENTRE, TIP, THROAT  # noqa: E402

G = {"0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111", "4": "101101111001001",
     "5": "111100111001111", "6": "111100111101111", "7": "111001001001001", "8": "111101111101111", "9": "111101111001111"}
S = 320


def text(img, x, y, s, col, k=2):
    for n, ch in enumerate(s):
        g = G[ch]
        for r in range(5):
            for c in range(3):
                if g[r * 3 + c] == "1":
                    img[y + r * k:y + (r + 1) * k, x + (n * 4 + c) * k:x + (n * 4 + c + 1) * k] = col


def main():
    video, out = sys.argv[1], sys.argv[2]
    frames = [int(s) for s in sys.argv[3].split(",")]
    work = os.path.join(video, "work")
    tr = ct.Track(os.path.join(work, "camera.json"))
    fit = json.load(open(os.path.join(work, "fit3d.json")))
    fitted = json.load(open(sys.argv[4] if len(sys.argv) > 4 else os.path.join(work, "racket3d.json")))
    rk = fitted["frames"]
    model = Model(json.load(open(os.path.join(work, "grip_rest.json"))), fitted.get("roll", 0.0), fitted.get("yaw", 0.0))
    ball = json.load(open(os.path.join(work, "ball3d.json")))
    tiles = []
    for i in frames:
        img = ct.read_frame(os.path.join(video, "frames", "frame_%03d.jpg" % i)).copy()
        P = fit["frames"][i]["points"]
        W, E = np.array(P["wrist_R"]), np.array(P["elbow_R"])
        D = rot(np.array(rk[i]["D"]))
        RC = model.in_hand(rk[i].get("yaw", fitted.get("yaw", 0.0)))
        pr = lambda X: tr.project(i, np.atleast_2d(X))
        head = pr(model.pts(D, W, OUTLINE, RC))
        ctr3 = model.pts(D, W, CENTRE[None], RC)[0]
        nf = model.normal(D, RC)
        to_cam = tr.C[i] - ctr3
        k = nf @ to_cam / np.linalg.norm(to_cam)
        col = (0, 255, 255) if k > 0.25 else (255, 0, 255) if k < -0.25 else (255, 255, 0)
        mid = (pr(W)[0] + pr(ctr3)[0]) / 2
        cx, cy = int(np.clip(mid[0], S // 2, 1080 - S // 2)), int(np.clip(mid[1], S // 2, 1920 - S // 2))
        x0, y0 = cx - S // 2, cy - S // 2
        o = np.array([x0, y0], float)
        seen = rk[i].get("seen", {})
        if "ellipse" in seen:
            c, a, b, ang = seen["ellipse"]
            t = np.linspace(0, 2 * np.pi, 40)
            u, v = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
            pts = np.array(c) + np.outer(a * np.cos(t), u) + np.outer(b * np.sin(t), v)
            for p, q in zip(pts[:-1], pts[1:]):
                ct.line(img, p, q, (160, 160, 160), 1)
        for p, q in zip(head, np.roll(head, -1, 0)):
            ct.line(img, p, q, col, 2)
        butt, thr = pr(model.pts(D, W, np.stack([np.zeros(3), THROAT]), RC))
        ct.line(img, butt, thr, (0, 255, 0), 3)
        ct.line(img, pr(ctr3)[0], pr(ctr3 + 0.06 * nf)[0], (255, 255, 255), 2)
        ct.line(img, pr(E)[0], pr(W)[0], (60, 120, 255), 2)
        ct.dot(img, pr(W)[0], (0, 255, 0), 4)
        if "tip" in seen:
            t = np.array(seen["tip"])
            ct.line(img, t - (8, 8), t + (8, 8), (255, 40, 40), 2)
            ct.line(img, t - (8, -8), t + (8, -8), (255, 40, 40), 2)
        if "line" in seen:
            p, q = seen["line"]
            ct.line(img, np.array(p), np.array(q), (255, 140, 0), 2)
        bt = ball["track"].get(str(i))
        if bt is not None and i <= ball["last_seen"]:
            ct.dot(img, np.array(bt), (255, 255, 255), 3)
        tile = img[y0:y0 + S, x0:x0 + S].copy()
        text(tile, S - 40, S - 14, "%03d" % i, (255, 255, 255))
        tiles.append(tile)
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[r * 6:(r + 1) * 6], 1) for r in range(len(tiles) // 6)]
    ct.write_png(np.concatenate(rows, 0), out)
    print("wrote", out)


if __name__ == "__main__":
    main()
