# How smoothly a serve moves: builds it and prints the racket's path in numbers, every 1/120 s over
# the whole serve: the sweet spot's speed, how fast the racket turns and how fast the elbow moves,
# the fastest moments and a profile, so jumps, flips and a racket that stops and whips show up
# without rendering. The racket should be fastest at contact.
#   Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
#       --python scripts/check_motion.py -- pendulum|reverse|backspin
import bpy, os, sys, math
SERVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SERVE_KIND = args[0] if args else "pendulum"
for name in ("common.py", "serve.py"):
    exec(open(os.path.join(SERVE, "scripts", name), encoding="utf-8").read(), globals())
info = build(verbose=False)
plan_ball(verbose=True)
for t, spec, flat in R_ARM:
    if isinstance(spec, str):
        w, P = R_SOLVED[t]
        print("key %-8s t=%.2f wrist %6.1f %6.1f %6.1f | swivel %6.1f pron %6.1f flex %6.1f dev %6.1f"
              % ((spec, t) + tuple(w) + tuple(P)))

h = 1 / 120
rows = []
prev = None
t = T_START
while t <= T_END + 1e-9:
    pose, ss, rk = solve_at(rest, t)
    m = rk.to_3x3().normalized()
    E = pose.head("lowerarm01.R")
    if prev is not None:
        pss, pm, pE = prev
        q = (pm.inverted() @ m).to_quaternion()
        turn = math.degrees(2 * math.acos(min(1.0, abs(q.w)))) / h
        rows.append((t, (ss - pss).length / h, turn, (E - pE).length / h, ss.copy()))
    prev = (ss.copy(), m, E.copy())
    t += h

hit = lambda t: T_C - 0.12 <= t <= T_C + 0.06
out, near = [r for r in rows if not hit(r[0])], [r for r in rows if hit(r[0])]
print("fastest away from the hit: racket %.2f m/s, turning %.0f deg/s, elbow %.2f m/s"
      % (max(r[1] for r in out), max(r[2] for r in out), max(r[3] for r in out)))
print("fastest at the hit:        racket %.2f m/s, turning %.0f deg/s" % (max(r[1] for r in near), max(r[2] for r in near)))
for r in sorted(rows, key=lambda r: -r[2])[:5]:
    print("  turning %4.0f deg/s at t=%.3f (racket %.2f m/s, elbow %.2f m/s) sweet spot at (%+.2f %+.2f %.2f)"
          % (r[2], r[0], r[1], r[3], *r[4]))
print("profile, t: racket m/s / turning deg/s / elbow m/s")
line = ["%.2f: %.1f/%d/%.1f" % (r[0], r[1], r[2], r[3]) for r in rows[::4]]
for i in range(0, len(line), 8):
    print("  " + "  ".join(line[i:i + 8]))
d, when = table_clash()
print("table: the blade goes %.1f cm into the table" % (100 * d))
