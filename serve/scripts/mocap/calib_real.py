"""The camera of the real slow-motion video (swiftTT's "Fan Zhendong's Backspin Serve in SLOW
MOTION"), frame by frame, from what it shows of the table and the court:

  the end line's white stripe (along x, at y = -1.37 + 1 cm, on the table top, z = 0.76),
  the far sideline's white stripe (along y, at x = -0.7625 + 1 cm, z = 0.76),
  the 3 mm centre line, by the frame's right edge (along y, at x = 0, z = 0.76): without it nothing
  but the lines' slopes sets the scale across the table,
  the net's top tape (along x, at y = 0, z = 0.76 + 0.1525),
  the top edge of the court's barrier behind the player (along y, at an unknown x and height,
  the same in every frame).

World axes as in the Blender scene: x across the table, y along it (the server's end negative),
z up, the table's centre on the floor at the origin. The camera is a pinhole with its principal
point at the frame's centre; it may turn, move and zoom a little from frame to frame.

  python3 -I scripts/mocap/calib_real.py FRAMES_DIR N OUT.json
"""
import json
import math
import subprocess
import sys

import numpy as np

W, H = 1080, 1920
TOP, HX, HY, STRIPE = 0.76, 0.7625, 1.37, 0.01
NET_TOP = TOP + 0.1525


def read(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(H, W, 3).astype(np.float32)


def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def look(C, target, up=(0, 0, 1)):
    """rvec of a camera at C looking at target (OpenCV axes: x right, y down, z forward)."""
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    th = math.acos(max(-1, min(1, (np.trace(R) - 1) / 2)))
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return v * th


def project(rvec, C, f, X):
    Xc = (np.atleast_2d(X) - C) @ rodrigues(rvec).T
    return np.stack([W / 2 + f * Xc[:, 0] / Xc[:, 2], H / 2 + f * Xc[:, 1] / Xc[:, 2]], 1), Xc[:, 2]


# --------------------------------------------------------------------------------------------
# finding the lines

def ransac_line(P, rng, tries=2000, tol=1.4, slope=None, min_len=50):
    """The line through the most points of P (N x 2), its slope within `slope` if given."""
    best = None
    n = len(P)
    if n < 20:
        return None
    for _ in range(tries):
        a, b = P[rng.integers(n, size=2)]
        d = b - a
        L = np.linalg.norm(d)
        if L < min_len or abs(d[0]) < 1e-6:
            continue
        if slope and not (slope[0] < d[1] / d[0] < slope[1]):
            continue
        nrm = np.array([-d[1], d[0]]) / L
        inl = np.abs((P - a) @ nrm) < tol
        c = inl.sum()
        if best is None or c > best[0]:
            best = (c, inl)
    if best is None or best[0] < 25:
        return None
    Q = P[best[1]]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    d = vt[0]
    nrm = np.array([-d[1], d[0]])
    keep = np.abs((Q - c) @ nrm) < 1.0          # refit on the tight core
    Q = Q[keep]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    return Q, c, vt[0]


def white_points(img, x0, y0, x1, y1, lo=150, sat=60):
    sub = img[y0:y1, x0:x1]
    mx, mn = sub.max(axis=2), sub.min(axis=2)
    ys, xs = np.nonzero((mn > lo) & (mx - mn < sat))
    return np.stack([xs + x0, ys + y0], 1).astype(float)


def barrier_top(img):
    """Points on the top edge of the blue barrier: where it turns blue going down each column."""
    blue = img[:, :, 2] - img[:, :, 0]
    pts = []
    for x in range(20, 830, 12):
        col = np.convolve(blue[:, x], np.ones(5) / 5, mode="same")
        for y in range(420, 800):
            if col[y] > 25 and col[y - 6] < 0:
                v = col[y - 8:y + 8] - 12.0
                k = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
                if len(k):
                    pts.append((x, y - 8 + k[0] + v[k[0]] / (v[k[0]] - v[k[0] + 1])))
                break
    return np.array(pts, float)


def barrier_bottom(img):
    """Points on the bottom edge of the blue barrier: going up each column from the red floor,
    where it turns blue."""
    blue = img[:, :, 2] - img[:, :, 0]
    pts = []
    for x in range(20, 1000, 12):
        col = np.convolve(blue[:, x], np.ones(5) / 5, mode="same")
        for y in range(1150, 700, -1):
            if col[y] > 25 and col[y + 6] < -10:
                v = col[y - 8:y + 8] - 8.0
                k = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
                if len(k):
                    pts.append((x, y - 8 + k[-1] + v[k[-1]] / (v[k[-1]] - v[k[-1] + 1])))
                break
    return np.array(pts, float)


def centre_points(img, end):
    """Points on the table's 3 mm centre line, short of the frame's right edge: in each column, the
    thin line brighter than the pixels 3 px above and below it, 7 to 45 px above the end line."""
    c, d = end[1], end[2]
    k = d[1] / d[0]
    g = img.mean(axis=2)
    ridge = g[3:-3] - 0.5 * (g[:-6] + g[6:])
    pts = []
    for x in range(1004, W):
        ye = c[1] + k * (x - c[0])
        ys = np.arange(int(ye - 45), int(ye - 7))
        r = ridge[ys - 3, x]
        j = int(np.argmax(r))
        if r[j] > 10 and g[ys[j], x] > 120:
            # the ridge's peak to a fraction of a pixel
            a, b, cc = ridge[ys[j] - 4, x], r[j], ridge[ys[j] - 2, x]
            den = a - 2 * b + cc
            pts.append((x, ys[j] + (0.5 * (a - cc) / den if abs(den) > 1e-6 else 0.0)))
    return np.array(pts, float)


def detect(img, rng):
    """The lines' points in one frame: {name: (points N x 2)}."""
    found = {}
    P = white_points(img, 520, 870, W, 1110)
    end = ransac_line(P, rng, slope=(0.04, 0.22), min_len=120)
    if end:
        found["end"] = end[0]
        c, d = end[1], end[2]
        nrm = np.array([-d[1], d[0]])
        P = P[np.abs((P - c) @ nrm) > 4]
    side = ransac_line(P, rng, slope=(-0.3, -0.08), min_len=120)
    if side:
        found["side"] = side[0]
    if end:
        Q = centre_points(img, end)
        cl = ransac_line(Q, rng, slope=(-0.3, -0.08), min_len=25, tol=1.0) if len(Q) >= 20 else None
        if cl and len(cl[0]) >= 20:
            found["centre"] = cl[0]
    N = white_points(img, 940, 790, W, 880, lo=170, sat=50)
    net = ransac_line(N, rng, slope=(0.0, 0.35), min_len=40, tol=1.2)
    if net and len(net[0]) >= 30:
        found["net"] = net[0]
    B = barrier_top(img)
    if len(B) >= 10:
        bt = ransac_line(B, rng, slope=(-0.3, 0.0), min_len=150, tol=1.5)
        if bt:
            found["barrier"] = bt[0]
    B = barrier_bottom(img)
    if len(B) >= 10:
        bb = ransac_line(B, rng, slope=(-0.3, 0.0), min_len=150, tol=1.5)
        if bb:
            found["barrier_foot"] = bb[0]
    return found


# --------------------------------------------------------------------------------------------
# the lines in the world: a point and a direction (barrier: x and height are unknowns)

def world_lines(xb, hb):
    return {
        "end": (np.array([0.0, -HY + STRIPE, TOP]), np.array([1.0, 0, 0])),
        "side": (np.array([-HX + STRIPE, 0.0, TOP]), np.array([0, 1.0, 0])),
        "centre": (np.array([0.0, 0.0, TOP]), np.array([0, 1.0, 0])),
        "net": (np.array([0.0, 0.0, NET_TOP]), np.array([1.0, 0, 0])),
        "barrier": (np.array([-xb, 0.0, hb]), np.array([0, 1.0, 0])),
        "barrier_foot": (np.array([-xb, 0.0, 0.0]), np.array([0, 1.0, 0])),
    }


def line_residuals(rvec, C, f, found, lines, weight):
    res = []
    for name, pts in found.items():
        A, d = lines[name]
        # the part of the 3D line in front of the camera, as two far-apart points
        R = rodrigues(rvec)
        za, zd = (A - C) @ R[2], d @ R[2]
        lo, hi = -8.0, 8.0
        if abs(zd) < 1e-9:
            if za <= 0.2:
                lo, hi = 1.0, 0.0
        elif zd > 0:
            lo = max(lo, (0.2 - za) / zd)
        else:
            hi = min(hi, (0.2 - za) / zd)
        if hi - lo < 0.05:
            res.append(np.full(len(pts), 1e3))
            continue
        uv, _ = project(rvec, C, f, np.stack([A + lo * d, A + hi * d]))
        a, b = uv
        t = b - a
        t /= np.linalg.norm(t) + 1e-12
        nrm = np.array([-t[1], t[0]])
        res.append(weight.get(name, 1.0) * ((pts - a) @ nrm))
    return np.concatenate(res) if res else np.zeros(0)


def lm(fun, x0, iters=60, lam=1e-2, eps=1e-6):
    x = np.array(x0, float)
    r = fun(x)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            dx = np.zeros_like(x)
            dx[j] = eps * max(1.0, abs(x[j]))
            J[:, j] = (fun(x + dx) - r) / dx[j]
        A = J.T @ J
        g = J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            xn = x + step
            rn = fun(xn)
            cn = rn @ rn
            if cn < cost:
                x, r, cost = xn, rn, cn
                lam = max(lam / 3, 1e-7)
                break
            lam *= 4
            if lam > 1e8:
                return x, r
        if np.linalg.norm(step) < 1e-9:
            break
    return x, r


def subsample(found, k=60):
    out = {}
    for n, p in found.items():
        if len(p) > k:
            idx = np.linspace(0, len(p) - 1, k).astype(int)
            p = p[np.argsort(p[:, 0])][idx]
        out[n] = p
    return out


WEIGHT = {"end": 1.0, "side": 1.0, "centre": 1.0, "net": 1.0, "barrier": 0.5, "barrier_foot": 0.5}


def solve_reference(found):
    """Camera and barrier (x, height) from one frame, searching starting points first."""
    best = None
    corner = np.array([-HX, -HY, TOP])
    for cx in (3.0, 6.0):
        for cy in (-6.0, -12.0, -18.0):
            for cz in (1.5, 2.5):
                for f in (4000, 8000, 14000):
                    C = np.array([cx, cy, cz])
                    x0 = np.concatenate([look(C, corner + np.array([0.6, 0.6, 0])), C, [f, 4.0, 0.75]])

                    def fun(x):
                        return line_residuals(x[:3], x[3:6], x[6], found, world_lines(x[7], x[8]), WEIGHT)
                    try:
                        x, r = lm(fun, x0, iters=40)
                    except np.linalg.LinAlgError:
                        continue
                    c = float(np.sqrt(np.mean(r ** 2)))
                    if np.isfinite(c) and x[6] > 300 and (best is None or c < best[0]):
                        best = (c, x)
    c, x = best

    def fun(x):
        return line_residuals(x[:3], x[3:6], x[6], found, world_lines(x[7], x[8]), WEIGHT)
    x, r = lm(fun, x, iters=300)
    return x, float(np.sqrt(np.mean(r ** 2)))


def main():
    frames, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng(7)
    found_all = []
    for i in range(n):
        found_all.append(subsample(detect(read("%s/frame_%03d.jpg" % (frames, i)), rng)))
        if i % 40 == 0:
            print("frame", i, {k: len(v) for k, v in found_all[-1].items()}, flush=True)
    # the reference: the frame with every line and the most points
    ref = max(range(n), key=lambda i: (len(found_all[i]), sum(len(v) for v in found_all[i].values())))
    x, rms = solve_reference(found_all[ref])
    xb, hb = x[7], x[8]
    print("reference frame %d: rms %.2f px, camera at (%.2f, %.2f, %.2f), f %.0f px, barrier at x=-%.2f m, top %.2f m"
          % (ref, rms, *x[3:6], x[6], xb, hb))
    lines = world_lines(xb, hb)
    # every frame from its neighbour, both ways from the reference
    sol = [None] * n
    sol[ref] = x[:7].copy()
    for order in (range(ref + 1, n), range(ref - 1, -1, -1)):
        prev = x[:7].copy()
        for i in order:
            fd = found_all[i]

            def fun(p):
                r = line_residuals(p[:3], p[3:6], p[6], fd, lines, WEIGHT)
                # the camera moves and zooms only a little from one frame to the next
                reg = np.concatenate([(p[3:6] - prev[3:6]) * 400.0, [(p[6] - prev[6]) / prev[6] * 400.0]])
                return np.concatenate([r, reg])
            p, _ = lm(fun, prev, iters=40)
            sol[i] = p
            prev = p
    S = np.array(sol)
    rms = [float(np.sqrt(np.mean(line_residuals(S[i, :3], S[i, 3:6], S[i, 6], found_all[i], lines, {}) ** 2)))
           for i in range(n)]
    print("per-frame line rms: median %.2f, max %.2f px" % (np.median(rms), max(rms)))
    print("camera centre moves within x %.2f..%.2f, y %.2f..%.2f, z %.2f..%.2f m; f %.0f..%.0f px"
          % (S[:, 3].min(), S[:, 3].max(), S[:, 4].min(), S[:, 4].max(), S[:, 5].min(), S[:, 5].max(), S[:, 6].min(), S[:, 6].max()))
    json.dump({"width": W, "height": H, "cx": W / 2, "cy": H / 2, "reference": ref, "barrier": [xb, hb],
               "frames": [{"i": i, "rvec": S[i, :3].tolist(), "center": S[i, 3:6].tolist(), "focal_px": float(S[i, 6]),
                           "rms_px": rms[i], "lines": {k: len(v) for k, v in found_all[i].items()}} for i in range(n)]},
              open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
