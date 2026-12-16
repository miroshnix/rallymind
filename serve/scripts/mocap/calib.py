"""The swiftTT camera, found from the table: the white lines on its top (the near sideline, the
end line, the centre line and the far sideline) are found in a frame, and the camera (position,
orientation, focal length; the principal point at the frame's centre) is the one that puts the
table's lines there. Run with Blender's Python (it has numpy), never inside Blender:

    PY -I scripts/mocap/calib.py video/frames/frame_%03d.jpg video/work/camera.json 330

The camera drifts slowly through the video, so it is found in every frame (decoded by ffmpeg),
with one focal length for all of them, and its path is smoothed. World axes as in the Blender
scene: x across the table (the right-hander's left negative), y along it (the server's end at
-1.37), z up, the top at 0.76. The camera stands at the right sideline's side of the server's
end: the near sideline in the picture is x = +0.7625."""
import json
import math
import sys

import numpy as np

W, H = 1080, 1920
TOP = 0.76
HX, HY = 0.7625, 1.37
STRIPE = 0.01            # the white edge lines are 2 cm wide: their middle is 1 cm in from the edge

# rough lines in the frame (pixels), refined from the picture; and the 3D line each is
LINES = {
    "near_side": ((532, 1546), (1076, 1573), ((HX - STRIPE, -HY, TOP), (HX - STRIPE, 0.0, TOP))),
    "end": ((531, 1541), (731, 1180), ((HX, -HY + STRIPE, TOP), (-HX, -HY + STRIPE, TOP))),
    "centre": ((655, 1336), (1076, 1355), ((0.0, -HY, TOP), (0.0, 0.0, TOP))),
    "far_side": ((740, 1178), (1076, 1191), ((-HX + STRIPE, -HY, TOP), (-HX + STRIPE, 0.0, TOP))),
}


def load(path):
    return np.fromfile(path, dtype=np.uint8).reshape(H, W, 3).astype(np.float32)


def lum(img):
    return img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def find_line(L, a, b, half=16, step=3, skip=(0.06, 0.04)):
    """Points on the bright stripe near the rough segment a-b: the brightness-weighted middle of
    each cross-section, then a line through them (outliers dropped)."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    length = np.linalg.norm(b - a)
    pts = []
    for s in np.arange(skip[0] * length, (1 - skip[1]) * length, step):
        c = a + s * d
        offs = np.arange(-half, half + 1, 0.5)
        xy = c[None, :] + offs[:, None] * n[None, :]
        x, y = xy[:, 0], xy[:, 1]
        if x.min() < 1 or y.min() < 1 or x.max() > W - 2 or y.max() > H - 2:
            continue
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        v = (L[y0, x0] * (1 - fx) * (1 - fy) + L[y0, x0 + 1] * fx * (1 - fy)
             + L[y0 + 1, x0] * (1 - fx) * fy + L[y0 + 1, x0 + 1] * fx * fy)
        base = np.percentile(v, 30)
        w = np.clip(v - base - 25, 0, None)
        if w.max() < 30 or w.sum() <= 0:
            continue
        # only the peak's own run, not another bright thing in the window
        k = int(np.argmax(w))
        lo, hi = k, k
        while lo > 0 and w[lo - 1] > 0:
            lo -= 1
        while hi < len(w) - 1 and w[hi + 1] > 0:
            hi += 1
        ww = w[lo:hi + 1]
        off = float((offs[lo:hi + 1] * ww).sum() / ww.sum())
        pts.append(c + off * n)
    P = np.array(pts)
    keep = np.ones(len(P), bool)
    for _ in range(4):
        m = P[keep].mean(axis=0)
        u, s, vt = np.linalg.svd(P[keep] - m)
        dirn = vt[0]
        nn = np.array([-dirn[1], dirn[0]])
        dist = (P - m) @ nn
        keep = np.abs(dist) < max(1.0, 2.5 * np.std(dist[keep]))
    return P[keep], m, dirn, float(np.sqrt(np.mean(((P[keep] - m) @ nn) ** 2)))


def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def project(params, X, cxy=(W / 2, H / 2)):
    """Camera: params = rotation vector (world to camera, 3), centre (3), focal length (pixels).
    Camera axes: x right, y down, z forward (OpenCV)."""
    R = rodrigues(params[:3])
    C = params[3:6]
    f = params[6]
    Xc = (np.atleast_2d(X) - C) @ R.T
    return np.stack([cxy[0] + f * Xc[:, 0] / Xc[:, 2], cxy[1] + f * Xc[:, 1] / Xc[:, 2]], axis=1), Xc[:, 2]


def residuals(params, found):
    res = []
    for name, (P, _, _, _) in found.items():
        A, B = (np.array(p, float) for p in LINES[name][2])
        a2, _ = project(params, A)
        b2, _ = project(params, B)
        d = (b2 - a2)[0]
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        res.append((P - a2[0]) @ n)
    return np.concatenate(res)


def look(C, target):
    """Rotation vector of a camera at C looking at target with the world's z up."""
    f = np.array(target, float) - np.array(C, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)          # image down
    R = np.stack([r, d, f])     # rows: camera axes in world
    # rotation vector from R
    th = math.acos(max(-1, min(1, (np.trace(R) - 1) / 2)))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def lm(fun, x0, iters=200, lam=1e-3):
    x = np.array(x0, float)
    r = fun(x)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            h = 1e-6 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (fun(xp) - r) / h
        A = J.T @ J
        g = J.T @ r
        while True:
            dx = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            xn = x + dx
            rn = fun(xn)
            cn = rn @ rn
            if cn < cost:
                x, r, cost = xn, rn, cn
                lam = max(lam / 3, 1e-9)
                break
            lam *= 4
            if lam > 1e9:
                return x, r
        if np.linalg.norm(dx) < 1e-10:
            break
    return x, r


def solve(img_path, verbose=True):
    L = lum(load(img_path))
    found = {}
    for name, (a, b, _) in LINES.items():
        found[name] = find_line(L, a, b)
        P, m, d, rms = found[name]
        if verbose:
            print("%-10s %3d points, rms %.2f px, through (%.1f, %.1f) dir (%.4f, %.4f)" % (name, len(P), rms, m[0], m[1], d[0], d[1]))
    best = None
    for C0 in ((3.0, -1.8, 2.6), (2.5, -2.5, 2.2), (3.5, -1.0, 3.0), (2.0, -1.6, 2.0)):
        x0 = np.concatenate([look(C0, (-0.5, -1.5, 0.8)), C0, [1500.0]])
        x, r = lm(lambda p: residuals(p, found), x0)
        rms = math.sqrt(np.mean(r ** 2))
        if best is None or rms < best[1]:
            best = (x, rms)
    x, rms = best
    if verbose:
        R = rodrigues(x[:3])
        fwd = R[2]
        print("camera at (%.3f, %.3f, %.3f) m, looking (%.3f, %.3f, %.3f), focal %.1f px (vertical fov %.1f deg), rms %.3f px"
              % (*x[3:6], *fwd, x[6], math.degrees(2 * math.atan(H / 2 / x[6])), rms))
    return x, rms, found


def frames_rgb(pattern, n):
    """Raw RGB frames decoded by ffmpeg, one at a time."""
    import subprocess
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-start_number", "0", "-i", pattern, "-frames:v", str(n),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = W * H * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3).astype(np.float32)
    proc.wait()


def detect(img):
    L = lum(img)
    found = {}
    for name, (a, b, _) in LINES.items():
        try:
            P, m, d, rms = find_line(L, a, b, half=12 if name == "centre" else 16)
            if len(P) >= 20:
                found[name] = (P, m, d, rms)
        except Exception:
            pass
    return found


def solve_lines(found, f=None, x0=None):
    """Camera from the lines found; with f given the focal length is held."""
    if f is None:
        fun = lambda p: residuals(p, found)
        starts = [x0] if x0 is not None else [np.concatenate([look(C0, (-0.5, -1.5, 0.8)), C0, [1500.0]])
                                              for C0 in ((3.0, -1.8, 2.6), (2.5, -2.5, 2.2), (3.5, -1.0, 3.0))]
    else:
        fun = lambda p: residuals(np.concatenate([p, [f]]), found)
        starts = [x0[:6]] if x0 is not None else [np.concatenate([look(C0, (-0.5, -1.5, 0.8)), C0])
                                                  for C0 in ((3.0, -1.8, 2.6), (2.5, -2.5, 2.2), (3.5, -1.0, 3.0))]
    best = None
    for s0 in starts:
        x, r = lm(fun, s0)
        rms = math.sqrt(np.mean(r ** 2))
        if best is None or rms < best[1]:
            best = (x, rms)
    x, rms = best
    if f is not None:
        x = np.concatenate([x, [f]])
    return x, rms


if __name__ == "__main__":
    # every frame: the lines, the camera with its focal length free; then the focal length held
    # at the median and the camera solved again; then the track smoothed over time
    pattern, out_path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    found_all, free = [], []
    x0 = None
    for i, img in enumerate(frames_rgb(pattern, n)):
        found = detect(img)
        found_all.append(found)
        x, rms = solve_lines(found, x0=x0)
        x0 = x
        free.append((x, rms, sorted(found)))
        if i % 30 == 0:
            print("frame %3d: f %.1f px, camera (%.3f, %.3f, %.3f), rms %.3f px, lines %s" % (i, x[6], *x[3:6], rms, ",".join(sorted(found))), flush=True)
    fs = np.array([x[6] for x, _, _ in free])
    f = float(np.median(fs))
    print("focal length over frames: median %.1f, 10-90%% %.1f..%.1f px" % (f, np.percentile(fs, 10), np.percentile(fs, 90)))
    held = []
    for i, found in enumerate(found_all):
        x, rms = solve_lines(found, f=f, x0=free[i][0])
        held.append((x, rms))
    X = np.array([x for x, _ in held])
    rmss = np.array([r for _, r in held])
    # smooth the camera's path a little: a moving median over 5 frames, then a moving mean over 5
    # (the camera glides, but not along one curve: it speeds up for a while around frame 70)
    def moving(a, k, fn):
        pad = np.pad(a, (k // 2, k // 2), mode="edge")
        return np.array([fn(pad[i:i + k]) for i in range(len(a))])
    Xs = X.copy()
    for j in range(6):
        Xs[:, j] = moving(moving(X[:, j], 5, np.median), 5, np.mean)
    # how far the smoothed camera puts the lines from where they were found
    res_s = []
    for i, found in enumerate(found_all):
        r = residuals(Xs[i], found)
        res_s.append(math.sqrt(np.mean(r ** 2)))
    print("per-frame rms (held f): median %.3f, max %.3f px; smoothed track: median %.3f, max %.3f px"
          % (np.median(rmss), rmss.max(), np.median(res_s), max(res_s)))
    print("camera moves: centre from (%.3f, %.3f, %.3f) to (%.3f, %.3f, %.3f)" % (*Xs[0, 3:6], *Xs[-1, 3:6]))
    out = dict(width=W, height=H, cx=W / 2, cy=H / 2, focal_px=f, fps=30,
               frames=[dict(i=i, rvec=[float(v) for v in Xs[i, :3]], center=[float(v) for v in Xs[i, 3:6]],
                            rms_px=float(res_s[i]), raw_rvec=[float(v) for v in X[i, :3]],
                            raw_center=[float(v) for v in X[i, 3:6]], lines=free[i][2]) for i in range(len(Xs))])
    json.dump(out, open(out_path, "w"), indent=1)
