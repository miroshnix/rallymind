"""The ball in 3D from its track in the video, and the video's real time.

The toss is a free flight (gravity and air drag, the topspin project's own ball), so its curve in
the image sets how much real time a video frame is, once its depth is known: the ball leaves the
left palm, which the body fit places. The serve itself leaves the racket at contact and lands on
the server's own half: the frame where the ball's image turns back up is the bounce, on the table
top, which sets its depth there; the flight between is fitted with spin (Magnus), and the bounce
uses the topspin project's table.

  python3 -I scripts/mocap/ball3d.py VIDEO_DIR
writes VIDEO_DIR/work/ball3d.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camtools as ct  # noqa: E402
from fit3d import rot, log  # noqa: E402
from racket3d import Model, CENTRE  # noqa: E402

R_BALL, M_BALL = 0.020, 0.0027
AREA = np.pi * R_BALL ** 2
KD = 0.5 * 1.20 * 0.45 * AREA / M_BALL
KL = 0.5 * 1.20 * AREA / M_BALL
G = np.array([0, 0, -9.81])
TOP = 0.76
E_TABLE, MU_TABLE = 0.93, 0.25   # a slow ball's bounce: the restitution falls from about 0.93 at 2 m/s to 0.87 at 8
I_BALL = 2.0 / 3.0 * M_BALL * R_BALL ** 2
REACH = 0.21          # the right wrist to the ball on the racket's face at contact, m
SIG_REACH = 0.005     # the racket shows nearly its whole length then: the ball is as deep as the wrist
# once the racket is fitted (racket3d.py), the ball at contact lies on its forehand rubber instead,
# near the middle of the head: how deep the toss goes is all but free in the image, so this costs
# the track nothing and puts ball and racket together in 3D
RUBBER = 0.0069       # the forehand rubber's face over the blade's middle plane, m (as racket3d.py and the rig have it)
SIG_FACE = 0.003
SWEET = 0.05          # how far from the head's centre along the face the ball may be met, m


def accel(v, w):
    s = np.linalg.norm(v)
    a = G - KD * s * v
    wl = np.linalg.norm(w)
    if wl > 1e-6 and s > 1e-6:
        S = R_BALL * wl / s
        a = a + KL / (2.0 + 1.0 / S) * s * s * np.cross(w / wl, v / s)
    return a


def table_bounce(v, w):
    n = np.array([0, 0, 1.0])
    vn = v @ n
    vt = v - vn * n
    slip = vt + np.cross(w, -R_BALL * n)
    slip -= n * (slip @ n)
    Jn = -(1 + E_TABLE) * M_BALL * vn
    need = 0.4 * M_BALL * np.linalg.norm(slip)
    if np.linalg.norm(slip) < 1e-9:
        Jt = np.zeros(3)
    elif MU_TABLE * Jn >= need:
        Jt = -0.4 * M_BALL * slip
    else:
        Jt = -MU_TABLE * Jn * slip / np.linalg.norm(slip)
    return v + (Jn * n + Jt) / M_BALL, w + np.cross(-R_BALL * n, Jt) / I_BALL


def fly(p, v, w, times, bounce=False, h=1 / 600):
    """Positions at `times` (seconds from the start, increasing), RK4; bounces on the table top."""
    out, t, p, v, w = [], 0.0, np.array(p, float), np.array(v, float), np.array(w, float)
    bounced = None
    for T in times:
        while t < T - 1e-12:
            dt = min(h, T - t)
            k1v = accel(v, w); k1p = v
            k2v = accel(v + 0.5 * dt * k1v, w); k2p = v + 0.5 * dt * k1v
            k3v = accel(v + 0.5 * dt * k2v, w); k3p = v + 0.5 * dt * k2v
            k4v = accel(v + dt * k3v, w); k4p = v + dt * k3v
            p2 = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            v2 = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            if bounce and bounced is None and p2[2] < TOP + R_BALL and v2[2] < 0 and abs(p2[0]) < 0.7625 and abs(p2[1]) < 1.37:
                f = (p[2] - TOP - R_BALL) / (p[2] - p2[2])
                p2 = p + f * (p2 - p)
                v2 = v + f * (v2 - v)
                bounced = (t + f * dt, p2.copy())
                v2, w = table_bounce(v2, w)
                t += f * dt
            else:
                t += dt
            p, v = p2, v2
        out.append(p.copy())
    return np.array(out), bounced, v, w


SPIN_BACK = 50.0      # rev/s, the serve's backspin before the track says otherwise
NET_CLEAR = 0.015     # m between the ball and the net's tape


def fly_path(p, v, w, t_end, h=1 / 1200):
    """The ball from p, v, w for t_end seconds, bouncing on the table top as often as it lands on
    it: [(t, position, spin)] every h, and the bounces and the net crossing as (t, position)."""
    p, v, w = np.array(p, float), np.array(v, float), np.array(w, float)
    out, bounces, net, t = [(0.0, p.copy(), w.copy())], [], None, 0.0
    while t < t_end - 1e-12:
        dt = min(h, t_end - t)
        k1v = accel(v, w); k1p = v
        k2v = accel(v + 0.5 * dt * k1v, w); k2p = v + 0.5 * dt * k1v
        k3v = accel(v + 0.5 * dt * k2v, w); k3p = v + 0.5 * dt * k2v
        k4v = accel(v + dt * k3v, w); k4p = v + dt * k3v
        p2 = p + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        v2 = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        if p2[2] < TOP + R_BALL and v2[2] < 0 and p[2] >= TOP + R_BALL and abs(p2[0]) < 0.7625 and abs(p2[1]) < 1.37:
            f = (p[2] - TOP - R_BALL) / (p[2] - p2[2])
            p2, v2 = p + f * (p2 - p), v + f * (v2 - v)
            v2, w = table_bounce(v2, w)
            dt *= f
            bounces.append((t + dt, p2.copy()))
        if net is None and p[1] < 0.0 <= p2[1]:
            net = (t + dt * (0.0 - p[1]) / (p2[1] - p[1]), p + (p2 - p) * (0.0 - p[1]) / (p2[1] - p[1]))
        p, v, t = p2, v2, t + dt
        w = w * np.exp(-0.15 * dt)
        out.append((t, p.copy(), w.copy()))
    return out, bounces, net


def net_height(p, v, w):
    """How far over the net's tape the ball's bottom passes after its first bounce (negative: into it)."""
    P, bounced, v1, w1 = fly(p, v, w, [0.3], bounce=True)
    if not bounced:
        return -1.0
    tb = bounced[0]
    Q, _, vb, wb = fly(p, v, w, [tb + 1e-6], bounce=True)
    q, vv = Q[0], vb
    if vv[1] <= 0:
        return -1.0
    t_net = (0.0 - q[1]) / vv[1]
    ts = np.linspace(0.6, 1.6, 41) * t_net
    R, _, _, _ = fly(q, vv, wb, list(ts))
    k = int(np.searchsorted(R[:, 1], 0.0))
    if k == 0 or k >= len(ts):
        return -1.0
    f = (0.0 - R[k - 1, 1]) / (R[k, 1] - R[k - 1, 1])
    return R[k - 1, 2] + f * (R[k, 2] - R[k - 1, 2]) - R_BALL - (TOP + 0.1525)


def lm(fun, x0, iters=60, lam=1e-2):
    x = np.array(x0, float)
    r = fun(x)
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            d = np.zeros(len(x)); d[k] = 1e-6 * max(1.0, abs(x[k]))
            J[:, k] = (fun(x + d) - r) / d[k]
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            r2 = fun(x + step)
            if r2 @ r2 < r @ r:
                x, r, lam = x + step, r2, lam * 0.3
                break
            lam *= 10
            if lam > 1e9:
                return x, r
        if np.abs(step).max() < 1e-9:
            break
    return x, r


def main():
    video = sys.argv[1]
    work = os.path.join(video, "work")
    tr = ct.Track(os.path.join(work, "camera.json"))
    fit = json.load(open(os.path.join(work, "fit3d.json")))
    rows = json.load(open(os.path.join(work, "ball2d.json")))["track"]
    uv = {r["i"]: np.array(r["uv"]) for r in rows}
    # the track stops where the ball leaves the frame: from there it sits still on something else
    last = max(i for i in uv if i < 216 and np.linalg.norm(uv[i + 1] - uv[i]) > 0.8 or i < 140)
    print("ball seen up to frame %d" % last)

    def proj(i, X):
        return tr.project(i, [X])[0]

    # where the ball sits on the palm: the point of its ray nearest the fitted left wrist
    palm = {}
    for i in range(0, 40):
        W = np.array(fit["frames"][i]["points"]["wrist_L"])
        C, d = tr.ray(i, uv[i])
        palm[i] = C + d * ((W - C) @ d)
    # the ball rises with the palm, then flies: try each release frame, keep the earliest after
    # which the free flight explains the track to contact within a pixel or so
    CONTACT_GUESS = 136
    best = None
    for rel in range(18, 34):
        idx = list(range(rel, CONTACT_GUESS - 2))

        def res(x):
            p0, v0, dt = x[:3], x[3:6], x[6]
            P, _, _, _ = fly(p0, v0, np.zeros(3), [dt * (i - rel) for i in idx])
            r = [(proj(i, P[k]) - uv[i]) / 1.5 for k, i in enumerate(idx)]
            r.append((p0 - palm[rel]) / 0.05)          # it leaves the palm
            return np.concatenate([np.ravel(q) for q in r])
        x0 = np.concatenate([palm[rel], [-0.4, -0.1, 4.6], [1 / 120]])
        x, r = lm(res, x0, iters=30)
        px = np.linalg.norm(r[:-3].reshape(-1, 2), axis=1) * 1.5
        print("release at frame %d: dt 1/%.2f s (slow motion x%.3f), rms %.2f px, worst %.1f px, palm miss %.1f cm, v0 (%.2f, %.2f, %.2f)"
              % (rel, 1 / x[6], 1 / x[6] / 29.97, np.sqrt((px ** 2).mean()), px.max(), 5 * np.linalg.norm(r[-3:]), *x[3:6]))
        if best is None or (np.sqrt((px ** 2).mean()) < 1.6 and best[2] >= 1.6) or (np.sqrt((px ** 2).mean()) < best[2] - 0.15):
            best = (rel, x, np.sqrt((px ** 2).mean()))
    rel, xt, _ = best
    dt = xt[6]
    print("toss: release frame %d, frame interval 1/%.2f s" % (rel, 1 / dt))
    # contact: the first frame the track leaves the toss's curve
    times = [dt * (i - rel) for i in range(rel, last + 1)]
    Pt, _, _, _ = fly(xt[:3], xt[3:6], np.zeros(3), times)
    off = {i: np.linalg.norm(proj(i, Pt[i - rel]) - uv[i]) for i in range(rel, last + 1)}
    # contact: the falling ball's image jumps sideways (the toss drifts a few pixels by then)
    contact = next(i + 1 for i in range(110, last) if uv[i + 1][0] - uv[i][0] > 8)
    print("toss curve misses the track by: " + " ".join("%d:%.0f" % (i, off[i]) for i in range(128, 146)))
    print("contact between frames %d and %d" % (contact - 1, contact))
    # the bounce: the image's lowest point after contact
    after = [i for i in range(contact, last + 1)]
    b = max(after[:30], key=lambda i: uv[i][1])
    print("bounce near frame %d at (%.0f, %.0f)" % (b, *uv[b]))
    C, d = tr.ray(b, uv[b])
    B = C + d * (TOP + R_BALL - C[2]) / d[2]
    print("bounce point on the table: (%.3f, %.3f), %.0f cm in front of the end line" % (B[0], B[1], 100 * (B[1] + 1.37)))
    # everything at once: the toss from the palm, behind the end line (the rules), to a contact a
    # racket's length from the fitted right wrist, then the serve's flight with its spin through the
    # bounce; the frame interval stays free
    W_R = [np.array(f["points"]["wrist_R"]) for f in fit["frames"]]
    # the frame before the jump already has the ball turning (it is struck late in the frame before):
    # the toss to two frames before the jump, the serve from a frame after it; the frame's edge left out
    idx_t = list(range(rel, contact - 1))
    idx_s = list(range(contact + 1, last))

    def wrist_at(fr):
        k = int(np.floor(fr))
        return W_R[k] + (fr - k) * (W_R[k + 1] - W_R[k])

    rk_path = os.path.join(work, "racket3d.json")
    racket = None
    if os.path.exists(rk_path):
        rk = json.load(open(rk_path))
        model = Model(json.load(open(os.path.join(work, "grip_rest.json"))))
        D_R = [rot(np.array(f["D"])) for f in rk["frames"]]
        # the racket's turn in the fingers, frame by frame (it pivots there through the swing)
        G_R = [(f.get("roll", rk.get("roll", 0.0)), f.get("yaw", rk.get("yaw", 0.0))) for f in rk["frames"]]

        def racket(fr):
            """The racket's head centre and forehand normal at (fractional) frame fr."""
            k = int(np.floor(fr))
            D = D_R[k] @ rot((fr - k) * log(D_R[k].T @ D_R[k + 1]))
            RC = model.in_hand(*(a + (fr - k) * (b - a) for a, b in zip(G_R[k], G_R[k + 1])))
            return model.pts(D, wrist_at(fr), CENTRE[None], RC)[0], model.normal(D, RC)
        print("the contact goes on the fitted racket's forehand rubber (the grip rolled %.0f and turned %.0f in its plane at contact)"
              % G_R[int(round(contact))])

    def serve(x):
        p0, v0, dt = x[:3], x[3:6], x[6]
        fc = contact - 2 + 1.5 * np.clip(x[7], 0, 1)
        tc = dt * (fc - rel)
        P, _, _, _ = fly(p0, v0, np.zeros(3), [dt * (i - rel) for i in idx_t])
        Q, _, _, _ = fly(p0, v0, np.zeros(3), [tc - 1e-4, tc])
        Pc, v_in = Q[-1], (Q[-1] - Q[-2]) / 1e-4
        Ps, bounced, _, _ = fly(Pc, x[8:11], 2 * np.pi * x[11:14], [dt * (i - rel) - tc for i in idx_s], bounce=True)
        return P, fc, tc, Pc, v_in, Ps, bounced

    def res3(x):
        P, fc, tc, Pc, v_in, Ps, bounced = serve(x)
        r = [(proj(i, P[k]) - uv[i]) / 1.5 for k, i in enumerate(idx_t)]
        r += [(proj(i, Ps[k]) - uv[i]) / 1.5 for k, i in enumerate(idx_s)]
        r.append((x[:3] - palm[rel]) / 0.05)
        r.append(np.maximum(0.0, np.append(P[:, 1], Pc[1]) + 1.37) / 0.02)
        if racket is None:
            r.append([(np.linalg.norm(Pc - wrist_at(fc)) - REACH) / SIG_REACH])
        else:
            ctr, n = racket(fc)
            d = (Pc - ctr) @ n
            r.append([(d - R_BALL - RUBBER) / SIG_FACE, max(0.0, np.linalg.norm(Pc - ctr - d * n) - SWEET) / SIG_FACE])
        r.append([0.0 if bounced else 50.0])
        # a backspin serve: the spin's axis lies along the end line, the bottom of the ball moving to
        # the net (+x), with some sidespin; the track alone hardly tells spin from a pixel's noise
        r.append([max(0.0, np.linalg.norm(x[11:14]) - 100.0) / 5.0, (x[11] - SPIN_BACK) / 25.0, x[12] / 25.0, x[13] / 60.0])
        # the serve clears the net: its centre 2 cm over the tape at the least
        r.append([max(0.0, NET_CLEAR - net_height(Pc, x[8:11], 2 * np.pi * x[11:14])) / 0.003])
        return np.concatenate([np.ravel(q) for q in r])
    x0 = np.concatenate([xt[:7], [0.5], [0.5, 5.5, -0.6], [SPIN_BACK, 0.0, 0.0]])
    x3, r3 = lm(res3, x0, iters=80)
    P, fc, tc, Pc, v_in, Ps, bounced = serve(x3)
    dt = x3[6]
    e_t = np.array([np.linalg.norm(proj(i, P[k]) - uv[i]) for k, i in enumerate(idx_t)])
    e_s = np.array([np.linalg.norm(proj(i, Ps[k]) - uv[i]) for k, i in enumerate(idx_s)])
    print("joint fit: frame interval 1/%.2f s (slow motion x%.3f); toss rms %.2f px (worst %.1f); serve rms %.2f px (worst %.1f)"
          % (1 / dt, 1 / dt / 29.97, np.sqrt((e_t ** 2).mean()), e_t.max(), np.sqrt((e_s ** 2).mean()), e_s.max()))
    print("  release at (%.3f, %.3f, %.3f) moving (%.2f, %.2f, %.2f) m/s, %.1f cm from the palm; the toss rises %.2f m"
          % (*x3[:3], *x3[3:6], 100 * np.linalg.norm(x3[:3] - palm[rel]), P[:, 2].max() - x3[2]))
    print("  contact at frame %.2f at (%.3f, %.3f, %.3f), %.0f cm behind the end line, %.2f m from the right wrist"
          % (fc, *Pc, 100 * (-1.37 - Pc[1]), np.linalg.norm(Pc - wrist_at(fc))))
    if racket is not None:
        ctr, n = racket(fc)
        d = (Pc - ctr) @ n
        print("  on the racket: the ball's centre %.1f mm off the rubber, %.1f cm from the head's centre; the forehand faces (%.2f, %.2f, %.2f)"
              % (1000 * (d - R_BALL - RUBBER), 100 * np.linalg.norm(Pc - ctr - d * n), *n))
    print("  ball in (%.2f, %.2f, %.2f) m/s, out (%.2f, %.2f, %.2f) = %.2f m/s, spin (%.0f, %.0f, %.0f) rev/s"
          % (*v_in, *x3[8:11], np.linalg.norm(x3[8:11]), *x3[11:14]))
    if bounced:
        print("  bounce at frame %.2f at (%.3f, %.3f); over the net %.1f cm clear"
              % (bounced[0] / dt + fc, *bounced[1][:2], 100 * net_height(Pc, x3[8:11], 2 * np.pi * x3[11:14])))
    print("  serve track misses: " + " ".join("%d:%.1f" % (i, e) for i, e in zip(idx_s, e_s)))
    # the whole flight for the animation: the toss from the release to contact, then the serve with
    # every bounce, timed from the release
    toss, _, _ = fly_path(x3[:3], x3[3:6], np.zeros(3), tc, h=1 / 1200)
    srv, bounces, net = fly_path(Pc, x3[8:11], 2 * np.pi * x3[11:14], 1.4, h=1 / 1200)
    path = [[t] + list(q) + [0.0, 0.0, 0.0] for t, q, _ in toss[:-1]]
    path += [[tc + t] + list(q) + list(wv) for t, q, wv in srv]
    for k, (tb, pb) in enumerate(bounces):
        print("  bounce %d at %.3f s after contact at (%.3f, %.3f)" % (k + 1, tb, pb[0], pb[1]))
    if net:
        print("  over the net %.3f s after contact, %.1f cm clear" % (net[0], 100 * (net[1][2] - R_BALL - TOP - 0.1525)))
    x2 = None
    out = {"path": path, "path_note": "t (s from the release), position, spin (rad/s); the toss to contact at t_contact, then the serve",
           "t_contact": tc, "bounces": [[tb + tc] + pb.tolist() for tb, pb in bounces],
           "net": [net[0] + tc] + net[1].tolist() if net else None,"fps_video": 29.97, "dt": dt, "slowmo": 1 / dt / 29.97, "release_frame": rel, "p_release": x3[:3].tolist(),
           "v_release": x3[3:6].tolist(), "contact_frame": float(fc), "p_contact": Pc.tolist(),
           "v_in": v_in.tolist(), "v_out": x3[8:11].tolist(), "spin_out_rps": x3[11:14].tolist(),
           "bounce_frame": float(bounced[0] / dt + fc) if bounced else None, "p_bounce": bounced[1].tolist() if bounced else None,
           "palm": {str(i): palm[i].tolist() for i in palm}, "last_seen": last,
           "track": {str(i): uv[i].tolist() for i in range(0, last + 1)}}
    json.dump(out, open(os.path.join(work, "ball3d.json"), "w"), indent=1)
    print("wrote", os.path.join(work, "ball3d.json"))


if __name__ == "__main__":
    main()
