"""The ball in the real video, frame by frame, from a frame where it is seen clearly, forwards and
backwards: in a window around where it should be by its last two positions, the brightest round
patch of white (bright and colourless, a disc brighter than the ring around it), refined to the
centroid of its pixels.

  python3 -I scripts/mocap/ball_track.py VIDEO_DIR SEED_FRAME X Y FIRST LAST OUT.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402

R_BALL = 11            # the ball's radius in pixels near the player


def disc(r, size=None):
    n = size or r
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return (x * x + y * y <= r * r).astype(float)


def conv(img, k):
    """Same-size 2D correlation by FFT."""
    H, W = img.shape
    kh, kw = k.shape
    F = np.fft.rfft2(img, (H + kh, W + kw)) * np.fft.rfft2(k[::-1, ::-1], (H + kh, W + kw))
    out = np.fft.irfft2(F, (H + kh, W + kw))
    return out[kh // 2:kh // 2 + H, kw // 2:kw // 2 + W]


D_IN = disc(R_BALL - 2, R_BALL + 6)
D_IN /= D_IN.sum()
RING = disc(R_BALL + 6) - disc(R_BALL + 2, R_BALL + 6)
RING /= RING.sum()


def find(img, guess, rad):
    """The ball near `guess` (within `rad` px): its centre, its score, its size."""
    H, W = img.shape[:2]
    x0, y0 = int(max(0, guess[0] - rad - 20)), int(max(0, guess[1] - rad - 20))
    x1, y1 = int(min(W, guess[0] + rad + 20)), int(min(H, guess[1] + rad + 20))
    sub = img[y0:y1, x0:x1].astype(float)
    mn, mx = sub.min(2), sub.max(2)
    white = np.clip(mn - 0.6 * (mx - mn), 0, None)
    score = conv(white, D_IN) - conv(white, RING)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    far = (xx - guess[0]) ** 2 + (yy - guess[1]) ** 2 > rad * rad
    score[far] = -1e9
    j = np.unravel_index(np.argmax(score), score.shape)
    cy, cx = j[0] + y0, j[1] + x0
    # the ball's own pixels: bright and colourless, within its radius and a bit (blur)
    near = (xx - cx) ** 2 + (yy - cy) ** 2 <= (R_BALL + 4) ** 2
    thr = 0.5 * (white[j] + np.median(white[near]))
    m = near & (white > max(thr, 60))
    if m.sum() < 15:
        return np.array([cx, cy], float), float(score[j]), 0
    wsum = white[m].sum()
    return np.array([(xx[m] * white[m]).sum() / wsum, (yy[m] * white[m]).sum() / wsum]), float(score[j]), int(m.sum())


def main():
    video, seed, sx, sy, first, last, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    frames = os.path.join(video, "frames", "frame_%03d.jpg")
    track = {}
    img = ct.read_frame(frames % seed)
    p, sc, n = find(img, (sx, sy), 25)
    track[seed] = (p, sc, n)
    for step, end in ((1, last), (-1, first)):
        hist = [track[seed][0]]
        i = seed + step
        while (i <= end) if step > 0 else (i >= end):
            img = ct.read_frame(frames % i)
            if len(hist) >= 2:
                guess, rad = 2 * hist[-1] - hist[-2], 22 + 0.8 * np.linalg.norm(hist[-1] - hist[-2])
            else:
                guess, rad = hist[-1], 30
            p, sc, n = find(img, guess, rad)
            if sc < 20:
                print("frame %d: lost (score %.0f) near (%.0f, %.0f)" % (i, sc, *guess))
                break
            track[i] = (p, sc, n)
            hist.append(p)
            i += step
    rows = [{"i": i, "uv": track[i][0].tolist(), "score": track[i][1], "pixels": track[i][2]} for i in sorted(track)]
    json.dump({"seed": seed, "track": rows}, open(out, "w"), indent=1)
    print("tracked frames %d..%d (%d), wrote %s" % (rows[0]["i"], rows[-1]["i"], len(rows), out))
    for r in rows[::4]:
        print("  %3d (%6.1f, %6.1f) score %4.0f px %d" % (r["i"], *r["uv"], r["score"], r["pixels"]))


if __name__ == "__main__":
    main()
