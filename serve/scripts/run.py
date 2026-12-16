# Runner: Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
#             --python scripts/run.py -- <mode> <kind> [times]
#   kind     pendulum | reverse | backspin (serve.py)
#   build    solve the serve and print the report
#   keys     + the right-hander's key poses on one sheet, posed without baking (quick looks)
#   look T1,T2,.. [cam,..]  + bigger stills of those moments (side, front, back, close, top)
#   sheet    + bake and render the key-pose contact sheets (right and left)
#   preview  + render the four-camera preview frames (real time and 4x slower)
#   close    bake and render only the slow close-up frames again
import bpy, os, sys, time
SERVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
mode = args[0] if args else "build"
SERVE_KIND = args[1] if len(args) > 1 else "pendulum"
t0 = time.time()
for name in ("common.py", "serve.py"):
    exec(open(os.path.join(SERVE, "scripts", name), encoding="utf-8").read(), globals())
info = build()
print("build: %.1f s" % (time.time() - t0))
if mode == "keys":
    exec(open(os.path.join(SERVE, "scripts", "preview.py"), encoding="utf-8").read(), globals())
    preview_scene(info)
    pose_sheet(info, "R")
    print("key sheet: %.1f s" % (time.time() - t0))
if mode == "look":
    exec(open(os.path.join(SERVE, "scripts", "preview.py"), encoding="utf-8").read(), globals())
    preview_scene(info)
    ts = [float(x) for x in args[2].split(",")]
    cams = tuple(args[3].split(",")) if len(args) > 3 else ("side", "front", "back", "close")
    look(info, ts, cams=cams)
    print("look: %.1f s" % (time.time() - t0))
if mode in ("sheet", "preview", "close"):
    exec(open(os.path.join(SERVE, "scripts", "preview.py"), encoding="utf-8").read(), globals())
    N_RT, TRACK = bake_serve("Serve 60fps", T_START, T_END)
    key_ball(info, "Ball Serve 60fps", T_START, T_END)
    N_SLOW, _ = bake_serve("Serve Slow", SLOW_T0, SLOW_T1, FPS * SLOW)
    key_ball(info, "Ball Serve Slow", SLOW_T0, SLOW_T1, FPS * SLOW)
    print("baked: %d real-time frames, %d slow frames, %.1f s" % (N_RT, N_SLOW, time.time() - t0))
    preview_scene(info)
    if mode == "close":
        anims(only={("slow", "close")})
        print("preview frames: %.1f s" % (time.time() - t0))
        sys.exit(0)
    sheets()
    print("sheets: %.1f s" % (time.time() - t0))
    if mode == "preview":
        anims()
        print("preview frames: %.1f s" % (time.time() - t0))
