"""The ball for the animation, from ball3d.json: the fitted toss and serve as they are while the
video sees the ball well, and from a few frames before it loses the ball the same flight lifted just
enough that it clears the net by NET_CLEAR (the fit leaves it a millimetre over the tape, which the
track cannot tell from a few centimetres), then on through the bounce on the receiver's half.

  python3 -I scripts/mocap/ball_anim.py VIDEO_DIR
writes VIDEO_DIR/work/ball_anim.json: times in seconds from contact, positions, spins (rad/s)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ball3d import fly_path, R_BALL, TOP  # noqa: E402

NET_CLEAR = 0.025    # m between the ball's bottom and the net's tape
LIFT_FRAME = 165     # the video frame from which the flight may be lifted (it loses the ball at 167)
T_END = 0.95         # s after contact
H = 1 / 1200


def clearance(net):
    return net[1][2] - R_BALL - (TOP + 0.1525) if net else -1.0


def main():
    work = os.path.join(sys.argv[1], "work")
    b = json.load(open(os.path.join(work, "ball3d.json")))
    dt, fc, rel = b["dt"], b["contact_frame"], b["release_frame"]
    tc = b["t_contact"]
    rows = np.array(b["path"])
    toss = rows[rows[:, 0] < tc - 1e-9]
    Pc, v_out, w_out = np.array(b["p_contact"]), np.array(b["v_out"]), 2 * np.pi * np.array(b["spin_out_rps"])
    t_lift = (LIFT_FRAME - fc) * dt
    srv, bounces, net = fly_path(Pc, v_out, w_out, T_END, h=H)
    print("as fitted: bounces at %s s, over the net %.1f cm clear" % (
        ", ".join("%.3f" % t for t, _ in bounces), 100 * clearance(net)))
    # the state at the lift: position and spin from the path, velocity from its neighbours
    k = int(round(t_lift / H))
    p_s, w_s = srv[k][1], srv[k][2]
    v_s = (srv[k + 1][1] - srv[k - 1][1]) / (srv[k + 1][0] - srv[k - 1][0])

    def after(dvz):
        return fly_path(p_s, v_s + np.array([0, 0, dvz]), w_s, T_END - srv[k][0], h=H)
    lo, hi = 0.0, 1.0
    if clearance(after(0.0)[2]) < NET_CLEAR:
        for _ in range(40):
            m = 0.5 * (lo + hi)
            if clearance(after(m)[2]) < NET_CLEAR:
                lo = m
            else:
                hi = m
    dvz = hi if clearance(after(0.0)[2]) < NET_CLEAR else 0.0
    tail, b2, net2 = after(dvz)
    t0 = srv[k][0]
    seen = b["last_seen"]
    shift = [np.linalg.norm(q - srv[min(len(srv) - 1, int(round((t0 + t) / H)))][1]) for t, q, _ in tail
             if t0 + t <= (seen - fc) * dt + 1e-9]
    print("lifted at frame %d by %.3f m/s up: over the net %.1f cm clear, %.1f cm off the fit by frame %d"
          % (LIFT_FRAME, dvz, 100 * clearance(net2), 100 * max(shift), seen))
    t = [r[0] - tc for r in toss] + [s[0] for s in srv[:k]] + [t0 + s[0] for s in tail]
    p = [list(r[1:4]) for r in toss] + [list(s[1]) for s in srv[:k]] + [list(s[1]) for s in tail]
    w = [[0.0, 0.0, 0.0] for _ in toss] + [list(s[2]) for s in srv[:k]] + [list(s[2]) for s in tail]
    ev = [["bounce", tb] + list(pb) for tb, pb in bounces if tb < t0] + [["bounce", t0 + tb] + list(pb) for tb, pb in b2]
    if net2:
        ev.append(["net", t0 + net2[0]] + list(net2[1]))
    for e in sorted(ev, key=lambda e: e[1]):
        print("  %s at %.3f s after contact (video frame %.1f) at (%.3f, %.3f, %.3f)" % (e[0], e[1], fc + e[1] / dt, *e[2:]))
    out = {"note": "t: s from contact; p: m; w: rad/s. The ball sits on the palm before the release.",
           "dt": dt, "contact_frame": fc, "release_frame": rel, "t_release": -tc, "lift_dvz": dvz,
           "t": t, "p": p, "w": w, "events": sorted(ev, key=lambda e: e[1])}
    json.dump(out, open(os.path.join(work, "ball_anim.json"), "w"))
    print("wrote", os.path.join(work, "ball_anim.json"), len(t), "samples")


if __name__ == "__main__":
    main()
