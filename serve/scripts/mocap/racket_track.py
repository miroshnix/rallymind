"""The racket's head in the real video, frame by frame: the black backhand rubber or the red
forehand rubber as a blob near where the head was a frame before, read as an ellipse (centre, half
axes, the long axis's angle) from its moments.

  python3 -I scripts/mocap/racket_track.py VIDEO_DIR [frames]
writes VIDEO_DIR/work/racket2d.json, and with frames a check sheet to the path in RACKET_SHEET
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402

WIN = 110          # half the window searched around the head's last place, px
R_MAX = 80         # the blob's pixels within this of its seed, px (the head is ~100 px across)


def masks(sub):
    s = sub.astype(float)
    R, G, B = s[..., 0], s[..., 1], s[..., 2]
    mx, mn = s.max(2), s.min(2)
    black = (mx < 75) & (B - R < 30) & (mx - mn < 45)
    red = (R > 85) & (G < 0.42 * R) & (B < 0.55 * R) & (R - G > 60)
    return {"black": black, "red": red}


def blob(mask, seed, rmax=R_MAX):
    """The connected pixels of `mask` around `seed` (row, col), kept within rmax of it."""
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    near = mask & ((yy - seed[0]) ** 2 + (xx - seed[1]) ** 2 <= rmax * rmax)
    if not near.any():
        return None
    # start from the masked pixel nearest the seed, flood within `near`
    d = np.where(near, (yy - seed[0]) ** 2 + (xx - seed[1]) ** 2, 1 << 30)
    start = np.unravel_index(np.argmin(d), d.shape)
    out = np.zeros_like(near)
    out[start] = True
    while True:
        grown = out.copy()
        grown[1:] |= out[:-1]; grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]; grown[:, :-1] |= out[:, 1:]
        grown &= near
        if grown.sum() == out.sum():
            return out
        out = grown


def ellipse(m, x0, y0):
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    C = np.cov(np.vstack([xs, ys]))
    ev, evec = np.linalg.eigh(C)
    a, b = 2 * np.sqrt(max(ev[1], 1e-6)), 2 * np.sqrt(max(ev[0], 1e-6))
    ang = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])))
    return {"c": [cx + x0, cy + y0], "a": float(a), "b": float(b), "angle": ang, "n": int(len(xs)),
            "cov": C.tolist()}


def track(video, seeds):
    frames = os.path.join(video, "frames", "frame_%03d.jpg")
    out = {}
    keys = sorted(seeds)
    for i in range(217):
        prev = out.get(i - 1)
        k = max([s for s in keys if s <= i], default=keys[0])
        seed_uv, colour = seeds[k]
        guess = np.array(prev["c"]) if prev and prev["colour"] == colour and i - 1 >= k else np.array(seed_uv, float)
        img = ct.read_frame(frames % i)
        x0, y0 = int(max(0, guess[0] - WIN)), int(max(0, guess[1] - WIN))
        sub = img[y0:int(guess[1] + WIN), x0:int(guess[0] + WIN)]
        m = masks(sub)[colour]
        b = blob(m, (guess[1] - y0, guess[0] - x0))
        if b is None or b.sum() < 40:
            out[i] = {"colour": colour, "lost": True, "c": guess.tolist()}
            continue
        e = ellipse(b, x0, y0)
        e["colour"] = colour
        out[i] = e
    return out


def main():
    video = sys.argv[1]
    work = os.path.join(video, "work")
    # where the head is and which rubber shows, from the frames themselves (racket_sheet.png): the
    # backhand faces the camera from the start until the backswing, the forehand from then on
    seeds = json.load(open(os.path.join(work, "racket_seeds.json")))
    seeds = {int(k): (v[0], v[1]) for k, v in seeds.items()}
    out = track(video, seeds)
    json.dump({str(i): v for i, v in out.items()}, open(os.path.join(work, "racket2d.json"), "w"), indent=1)
    lost = [i for i in out if out[i].get("lost")]
    print("racket head found in %d frames, lost in %s" % (217 - len(lost), lost))
    if len(sys.argv) > 2:
        show = [int(s) for s in sys.argv[2].split(",")]
        tiles = []
        for i in show:
            img = ct.read_frame(os.path.join(video, "frames", "frame_%03d.jpg" % i)).copy()
            e = out[i]
            c = np.array(e["c"])
            if not e.get("lost"):
                t = np.linspace(0, 2 * np.pi, 60)
                ang = np.radians(e["angle"])
                u, v = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
                pts = [c + e["a"] * np.cos(s) * u + e["b"] * np.sin(s) * v for s in t]
                for p, q in zip(pts[:-1], pts[1:]):
                    ct.line(img, p, q, (0, 255, 0) if e["colour"] == "red" else (0, 255, 255), 2)
            cx, cy = int(np.clip(c[0], 160, 920)), int(np.clip(c[1], 160, 1760))
            tile = img[cy - 160:cy + 160, cx - 160:cx + 160].copy()
            for k in range(show.index(i) + 1):
                tile[6:12, 6 + k * 9:12 + k * 9] = (255, 255, 255)
            tiles.append(tile)
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.concatenate(tiles[r * 6:(r + 1) * 6], 1) for r in range(len(tiles) // 6)]
        ct.write_png(np.concatenate(rows, 0), os.environ["RACKET_SHEET"])


if __name__ == "__main__":
    main()
