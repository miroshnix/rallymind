"""Shared helpers for the swiftTT camera: load the track, project world points into a frame,
draw on raw RGB frames. World axes as in the Blender scene (x across, y along the table, z up)."""
import json
import math
import subprocess

import numpy as np

W, H = 1080, 1920


def rodrigues(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class Track:
    """A camera per frame: a focal length for the whole video (`focal_px`) or one per frame."""

    def __init__(self, path):
        d = json.load(open(path))
        self.cx, self.cy = d["cx"], d["cy"]
        self.R = [rodrigues(fr["rvec"]) for fr in d["frames"]]
        self.C = [np.array(fr["center"]) for fr in d["frames"]]
        self.F = [fr.get("focal_px", d.get("focal_px")) for fr in d["frames"]]
        self.f = float(np.median(self.F))

    def project(self, i, X):
        X = np.atleast_2d(np.asarray(X, float))
        Xc = (X - self.C[i]) @ self.R[i].T
        f = self.F[i]
        return np.stack([self.cx + f * Xc[:, 0] / Xc[:, 2], self.cy + f * Xc[:, 1] / Xc[:, 2]], axis=1)

    def ray(self, i, uv):
        """The world ray (origin, unit direction) through pixel uv."""
        f = self.F[i]
        d = np.array([(uv[0] - self.cx) / f, (uv[1] - self.cy) / f, 1.0])
        d = self.R[i].T @ d
        return self.C[i], d / np.linalg.norm(d)


def read_frame(path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(H, W, 3).copy()


def write_png(img, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (img.shape[1], img.shape[0]),
                    "-i", "-", path], input=np.ascontiguousarray(img).tobytes(), check=True)


def line(img, a, b, color, width=2):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = int(max(2, np.linalg.norm(b - a) * 2))
    for s in np.linspace(0, 1, n):
        x, y = a + s * (b - a)
        x0, y0 = int(round(x)), int(round(y))
        if not (0 <= x0 < img.shape[1] and 0 <= y0 < img.shape[0]):
            continue
        img[max(0, y0 - width // 2):y0 + width // 2 + 1, max(0, x0 - width // 2):x0 + width // 2 + 1] = color


def dot(img, p, color, r=4):
    x0, y0 = int(round(p[0])), int(round(p[1]))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    m = xx * xx + yy * yy <= r * r
    ys, xs = np.nonzero(m)
    for y, x in zip(ys + y0 - r, xs + x0 - r):
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            img[y, x] = color
