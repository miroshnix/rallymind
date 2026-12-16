# Which racket motion makes the serve: the face (azimuth, elevation) and the racket's velocity
# at contact (speed, azimuth, elevation) for a short side-backspin serve from the backhand corner.
# Runs in Blender without a scene (needs only mathutils):
#   Blender -b --factory-startup --python scripts/tune_ball.py
import os, math
from mathutils import Vector
TOPSPIN = os.path.expanduser("~/Documents/TableTennisTopspin")
_s = open(os.path.join(TOPSPIN, "scripts", "08_ball.py")).read()
_s = _s[:_s.index("BALL = plan_ball()")].replace("import bpy, math", "import math")
exec(_s, globals())

C_BALL = Vector((-0.62, -1.52, 0.87))
T_C = 0.60
P_REL = Vector((C_BALL.x + 0.012, C_BALL.y - 0.025, C_BALL.z + 0.165))


def toss():
    def f(v):
        p, _, _ = fly(P_REL, v, Vector(), 0.0, T_C, bounce=False)
        return p - C_BALL
    v0 = (C_BALL - P_REL) / T_C + Vector((0, 0, 0.5 * 9.81 * T_C))
    v, err = solve3(f, v0)
    p, v_in, _ = fly(P_REL, v, Vector(), 0.0, T_C, bounce=False)
    return v, v_in, err


V_REL, V_IN, ERR = toss()
print("toss: release v (%.3f, %.3f, %.3f), apex %.3f m over release, at contact v (%.2f, %.2f, %.2f), err %.1f mm"
      % (*V_REL, V_REL.z ** 2 / 19.62, *V_IN, ERR * 1000))


def dir_ae(az, el):
    az, el = math.radians(az), math.radians(el)
    return Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)))


def serve(x, dt=None):
    s, a, b, fa, fe = x
    n = dir_ae(fa, fe)
    v_r = s * dir_ae(a, b)
    v_out, w_out = racket_impact(V_IN, Vector(), v_r, n)
    ev = []
    global DT
    old = DT
    if dt:
        DT = dt
    fly(C_BALL + Vector(), v_out, w_out, T_C, T_C + 1.6, events=ev)
    DT = old
    return v_out, w_out, ev


def score(x, verbose=False):
    """Smooth enough for a simplex: illegal serves cost more the further they are from legal."""
    v_out, w_out, ev = serve(x, dt=1 / 1200)
    b = [e for e in ev if e[0] == "bounce"]
    net = [e for e in ev if e[0] == "net"]
    s, a, be, fa, fe = x
    c = ((s - 7.0) / 2.5) ** 2 + ((a + 25) / 25) ** 2 + ((be + 25) / 15) ** 2 + ((fa - 10) / 25) ** 2 + ((fe - 40) / 20) ** 2
    if not net:
        return 1e4 + c + 100 * (len(b) == 0)
    clear = net[0][2].z - R_BALL - NET_TOP
    if not b or b[0][2].y > 0:
        return 3e3 + c + 1e3 * (b[0][2].y if b else 1.0)
    if clear < 0:
        return 2e3 + c - 1e4 * clear
    b1 = b[0][2]
    if len(b) < 2 or b[1][2].y < 0:
        return 1e3 + c
    b2 = b[1][2]
    c += ((b2.y - 0.42) / 0.05) ** 2 + ((b2.x + 0.25) / 0.06) ** 2 + ((clear - 0.04) / 0.012) ** 2
    c += ((b1.y + 1.15) / 0.12) ** 2
    if len(b) >= 3:
        c += (max(0.0, b[2][2].y - 1.25) / 0.05) ** 2      # short: it would bounce twice on their side
    else:
        c += 400.0
    w = w_out / (2 * math.pi)          # backspin along +x for a ball going +y, side about -z
    c += ((w.x - 38) / 10) ** 2 + ((w.z + 25) / 10) ** 2
    if verbose:
        print("  bounces", [(round(e[2].x, 2), round(e[2].y, 2), round(e[1] - T_C, 3)) for e in b[:3]],
              "net clear %.3f" % clear, "spin rps", tuple(round(c_, 1) for c_ in w), "out %.2f m/s" % v_out.length)
    return c


def nelder(f, x0, steps, iters=500):
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (steps[j] if j == i else 0) for j in range(n)] for i in range(n)]
    vals = [f(p) for p in pts]
    for it in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[j] + 2 * (cen[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (pts[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = f(pts[i])
        if max(vals) - min(vals) < 1e-4:
            break
    i = min(range(n + 1), key=lambda i: vals[i])
    return pts[i], vals[i]


grid = []
for sp in (5.0, 6.5, 8.0, 9.5):
    for a in (-50, -30, -10, 10):
        for be in (-45, -30, -15, 0):
            for fa in (-20, 5, 30):
                for fe in (20, 40, 60):
                    x = [sp, a, be, fa, fe]
                    grid.append((score(x), x))
grid.sort(key=lambda g: g[0])
print("grid: %d legal of %d" % (sum(1 for g in grid if g[0] < 1e3), len(grid)))
best = None
for v0, x0 in grid[:6]:
    x, v = nelder(score, x0, [0.8, 8, 6, 8, 8])
    print("start", x0, "(%.1f)" % v0, "->", [round(c, 2) for c in x], "cost %.2f" % v)
    score(x, verbose=True)
    if best is None or v < best[1]:
        best = (x, v)
x = best[0]
v_out, w_out, ev = serve(x)
print("BEST speed %.2f az %.1f el %.1f | face az %.1f el %.1f" % tuple(x))
print("out v (%.2f, %.2f, %.2f) %.2f m/s el %.1f, spin (%.1f, %.1f, %.1f) rps = %.1f rps"
      % (*v_out, v_out.length, math.degrees(math.asin(v_out.normalized().z)), *(w_out / (2 * math.pi)), w_out.length / (2 * math.pi)))
for e in ev:
    print("  %-6s t+%.3f at (%.2f, %.2f, %.3f)" % (e[0], e[1] - T_C, e[2].x, e[2].y, e[2].z))
