# Shared setup, run inside Blender after it has opened TableTennisTopspin.blend:
#   Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python scripts/<script>.py
# The topspin project is only read: its pose solver, grip and ball physics come from its
# scripts, and the session's file is re-pointed at once to this project's .blend, so no
# save can ever reach the topspin file.
import bpy, os, math, sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler

TOPSPIN = os.path.expanduser("~/Documents/TableTennisTopspin")
SERVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # exec'd from scripts/*.py, so __file__ is the caller in scripts/
RENDERS = os.path.join(SERVE, "renders")
SERVE_BLEND = os.path.join(SERVE, "TableTennisServe.blend")
if "SERVE_KIND" in globals():     # a preview run of one serve: its own session file, so runs can go side by side
    SERVE_BLEND = os.path.join(RENDERS, "preview", SERVE_KIND, "session%s.blend" % os.environ.get("SERVE_TAG", ""))
    os.makedirs(os.path.dirname(SERVE_BLEND), exist_ok=True)
os.makedirs(RENDERS, exist_ok=True)


def safe_save(path=SERVE_BLEND):
    path = os.path.abspath(path)
    if path.startswith(os.path.abspath(TOPSPIN) + os.sep):
        raise RuntimeError("refusing to write into the topspin project: " + path)
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=False)
    return path


if os.path.abspath(bpy.data.filepath).startswith(os.path.abspath(TOPSPIN) + os.sep):
    safe_save()          # from here on the open file is TableTennisServe.blend


def _src(name, cut=None):
    s = open(os.path.join(TOPSPIN, "scripts", name), encoding="utf-8").read()
    return s[:s.index(cut)] if cut else s


# --- helpers (from the topspin's 00_helpers.py and 07_diag.py) -------------------------------
def look_at(obj, target, roll=0.0):
    d = Vector(target) - obj.location
    q = d.to_track_quat("-Z", "Y")
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = (q @ Quaternion((0, 0, 1), roll)).to_euler()


def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def link(obj, collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def compose(out, files, cols, gap=4):
    """Contact sheet of equally sized PNGs, `cols` per row, read and written by Blender."""
    imgs = [bpy.data.images.load(f, check_existing=False) for f in files]
    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    W, H = w * cols + gap * (cols - 1), h * rows + gap * (rows - 1)
    buf = np.ones((H, W, 4), dtype=np.float32)
    for i, im in enumerate(imgs):
        px = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        r, c = divmod(i, cols)
        y0 = H - (r + 1) * h - r * gap
        x0 = c * (w + gap)
        buf[y0:y0 + h, x0:x0 + w] = px.reshape(h, w, 4)
    o = bpy.data.images.new("_sheet", W, H)
    o.pixels.foreach_set(buf.ravel())
    o.filepath_raw = out
    o.file_format = "PNG"
    o.save()
    for im in imgs + [o]:
        bpy.data.images.remove(im)
    return out


def new_action(obj, name):
    act = bpy.data.actions.get(name)
    if act:
        bpy.data.actions.remove(act)
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    obj.animation_data_create()
    obj.animation_data.action = act
    return act


def fcurves_of(act):
    try:
        from bpy_extras import anim_utils
        out = []
        for slot in act.slots:
            cb = anim_utils.action_get_channelbag_for_slot(act, slot)
            if cb:
                out.extend(cb.fcurves)
        return out
    except Exception:
        return list(getattr(act, "fcurves", []))


# --- the topspin's body model, grip and ball physics (read, never written) --------------------
exec(_src("anim.py"), globals())
exec(_src("05_grip.py"), globals())
exec(_src("06_stroke.py", "rest = setup_rig()\nARM_L"), globals())
exec(_src("08_ball.py", "BALL = plan_ball()"), globals())
ARM_L = ((rest.H["lowerarm01.R"] - rest.H["upperarm01.R"]).length,
         (rest.H["wrist.R"] - rest.H["lowerarm01.R"]).length)
print("common ready; file:", bpy.data.filepath)
