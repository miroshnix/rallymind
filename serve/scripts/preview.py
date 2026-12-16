# Schematic preview of the serve, for approval before the final renders: Workbench shading,
# key poses from three sides (contact sheets) and the motion from four cameras, in real time and
# 4x slower, for the right-hander and the left-hander (their mirror image: the player and the ball
# hang under an empty scaled -1 in x, and every camera is mirrored the same way).
import bpy, os, math
from mathutils import Vector, Matrix, Quaternion

PREV = os.path.join(RENDERS, "preview", KIND)
os.makedirs(PREV, exist_ok=True)
MIRROR_X = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
SLOW_T0, SLOW_T1, SLOW = -0.20, T_C + 0.30, 4
# the key poses on the contact sheets are the serve's own (serve.py, POSES)

# cameras for the right-hander (the left-hander's are their mirror images):
# name: (location, target, lens) or ("top", centre, ortho width)
CAMS = {
    "side": ((1.25, -2.15, 1.30), (-1.05, -1.72, 0.95), 27.0),
    "front": ((-0.70, 1.15, 1.55), (-1.10, -1.78, 0.92), 30.0),
    "back": ((-1.95, -4.55, 1.60), (-0.95, -1.55, 0.92), 30.0),
    "top": ("top", (-0.30, -0.55), 4.6),
    "close": ((0.40, -1.10, 1.30), (-0.85, -1.70, 1.10), 24.0),
}


def mirror_root():
    m = bpy.data.objects.get("Mirror")
    if m is None:
        m = bpy.data.objects.new("Mirror", None)
        bpy.context.scene.collection.objects.link(m)
    m.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    for name in ("Player", "Ball", "Serve SS Path", "Serve Ball Path"):
        ob = bpy.data.objects.get(name)
        if ob is not None and ob.parent is not m:
            mw = ob.matrix_world.copy()
            ob.parent = m
            ob.matrix_parent_inverse = Matrix.Identity(4)
            ob.matrix_world = mw
    return m


def set_hand(hand):
    m = bpy.data.objects["Mirror"]
    m.scale = (-1, 1, 1) if hand == "L" else (1, 1, 1)
    bpy.context.view_layer.update()


def make_camera(name, spec, hand):
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        bpy.data.collections["Cameras"].objects.link(ob)
    cd = ob.data
    cd.sensor_width = 36
    cd.clip_start, cd.clip_end = 0.05, 60
    if spec[0] == "top":
        c, width = spec[1], spec[2]
        cd.type = "ORTHO"
        cd.ortho_scale = width
        ob.location = (c[0], c[1], 8.0)
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (0.0, 0.0, math.pi / 2)   # the table's length across the picture
    else:
        cd.type = "PERSP"
        cd.lens = spec[2]
        ob.location = spec[0]
        bpy.context.view_layer.update()
        look_at(ob, spec[1])
    bpy.context.view_layer.update()
    if hand == "L":
        ob.matrix_world = MIRROR_X @ ob.matrix_world @ MIRROR_X
        if spec[0] == "top":     # keep the server on the left of the picture
            ob.matrix_world = ob.matrix_world @ Matrix.Rotation(math.pi, 4, "Z")
    return ob


def path_curve(points, name, color, radius=0.0035):
    cu = bpy.data.curves.get(name) or bpy.data.curves.new(name, "CURVE")
    cu.splines.clear()
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    sp = cu.splines.new("POLY")
    sp.points.add(len(points) - 1)
    for i, p in enumerate(points):
        sp.points[i].co = (p.x, p.y, p.z, 1)
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, cu)
        bpy.context.scene.collection.objects.link(ob)
    ob.color = color
    return ob


COLORS = {
    "Player.body": (0.86, 0.69, 0.58, 1), "Player.high-poly": (0.25, 0.15, 0.10, 1),
    "Player.namuhekam_male_polo_shirt": (0.22, 0.42, 0.78, 1), "Player.short02": (0.12, 0.13, 0.18, 1),
    "Player.elvs_male_swim_shorts1": (0.12, 0.13, 0.18, 1), "Player.punkduck_tennis_shoes": (0.95, 0.95, 0.95, 1),
    "Racket FH Rubber": (0.85, 0.06, 0.06, 1), "Racket BH Rubber": (0.04, 0.04, 0.04, 1),
    "Racket Blade": (0.80, 0.62, 0.38, 1), "Racket Handle": (0.80, 0.62, 0.38, 1),
    "Ball": (1.0, 0.50, 0.0, 1), "Net": (0.92, 0.92, 0.92, 1), "Net Tape": (1, 1, 1, 1),
    "Court Floor": (0.55, 0.24, 0.20, 1), "Outer Floor": (0.36, 0.20, 0.18, 1),
}


def workbench():
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light = "STUDIO"
    sh.color_type = "OBJECT"
    sh.show_cavity = True
    sh.cavity_type = "WORLD"
    sh.show_object_outline = True
    sh.object_outline_color = (0.08, 0.08, 0.08)
    sh.show_shadows = True
    sh.shadow_intensity = 0.35
    sc.display.render_aa = "8"
    sc.render.film_transparent = False
    sc.render.use_motion_blur = False
    if sc.world:
        sc.world.color = (0.90, 0.91, 0.93)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    for ob in bpy.data.objects:
        if ob.type in ("MESH", "CURVE"):
            name = ob.name
            if name in COLORS:
                ob.color = COLORS[name]
            elif name.startswith(("Table Top",)):
                ob.color = (0.10, 0.24, 0.48, 1)
            elif "Line" in name:
                ob.color = (1, 1, 1, 1)
            elif name.startswith(("Surround",)):
                ob.color = (0.12, 0.16, 0.30, 1)
            elif name.startswith(("Leg", "Foot", "Wheel", "Apron", "Brace", "Cross", "Net Post", "Net Clamp")):
                ob.color = (0.20, 0.20, 0.22, 1)
            for md in ob.modifiers if ob.type == "MESH" else ():
                if md.type == "SUBSURF":
                    md.render_levels = min(md.render_levels, 1)
        if ob.name in ("Player.eyebrow001", "Player.eyelashes02", "Player.teeth_base", "Player.tongue01"):
            ob.hide_render = True
    lc = bpy.context.view_layer.layer_collection.children.get("Diagnostics")
    if lc:
        lc.exclude = True
    for o in ("SS Path", "Ball Path"):
        ob = bpy.data.objects.get(o)
        if ob:
            ob.hide_render = True


def render_still(path, cam, res):
    sc = bpy.context.scene
    sc.camera = cam
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = res[0], res[1], 100
    r.filepath = path
    bpy.ops.render.render(write_still=True)
    return path


def render_anim(out_dir, cam, f0, f1, res):
    sc = bpy.context.scene
    sc.camera = cam
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = res[0], res[1], 100
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    sc.frame_start, sc.frame_end = f0, f1
    r.filepath = os.path.join(out_dir, "f_")
    r.use_overwrite = True
    bpy.ops.render.render(animation=True)


def sheets(hands=("R", "L"), cams=("side", "back", "top"), res=(400, 300)):
    out = []
    sc = bpy.context.scene
    act_rt = bpy.data.actions["Serve 60fps"]
    rest.rig.animation_data.action = act_rt
    bpy.data.objects["Ball"].animation_data.action = bpy.data.actions["Ball Serve 60fps"]
    for hand in hands:
        set_hand(hand)
        files = []
        for cn in cams:
            cam = make_camera("PV %s %s" % (cn, hand), CAMS[cn], hand)
            for t, label in POSES:
                sc.frame_set(frame_of(t))
                p = os.path.join(PREV, "keys", "%s_%s_%s.png" % (hand, cn, label))
                files.append(render_still(p, cam, res))
        o = os.path.join(PREV, "sheet_%s.png" % hand)
        compose(o, files, len(POSES))
        out.append(o)
        print("sheet", o)
    return out


def anims(hands=("R", "L"), res=(640, 360), only=None):
    sc = bpy.context.scene
    for hand in hands:
        set_hand(hand)
        for part, act, ball_act, n, cams in (("rt", "Serve 60fps", "Ball Serve 60fps", N_RT, ("side", "front", "back", "top")),
                                               ("slow", "Serve Slow", "Ball Serve Slow", N_SLOW, ("side", "close", "back", "front"))):
            rest.rig.animation_data.action = bpy.data.actions[act]
            bpy.data.objects["Ball"].animation_data.action = bpy.data.actions[ball_act]
            for cn in cams:
                if only and (part, cn) not in only:
                    continue
                cam = make_camera("PV %s %s" % (cn, hand), CAMS[cn], hand)
                render_anim(os.path.join(PREV, "%s_%s_%s" % (hand, part, cn)), cam, 1, n, res)
            print("frames", hand, part, n)


def preview_scene(info):
    ss_pts = [ss_at(rest, T_START + i / 240)[0] for i in range(int((T_END - T_START) * 240) + 1)]
    path_curve(ss_pts, "Serve SS Path", (0.85, 0.10, 0.45, 1), 0.003)
    path_curve([r[1] for r in info["rec"][::8]] + [info["rec"][-1][1]], "Serve Ball Path", (1.0, 0.80, 0.0, 1), 0.003)
    mirror_root()
    workbench()


def hold_pose(t, info):
    """Pose the rig and the ball at time t without keys (for quick looks while designing)."""
    rig = rest.rig
    if rig.animation_data:
        rig.animation_data.action = None
    pose, ss, rk = solve_at(rest, t)
    apply_pose(pose, extra=fingers_L(t))
    for n, q in GRIP_FINGERS.items():
        rig.pose.bones[n].rotation_quaternion = q
    ball = bpy.data.objects["Ball"]
    if ball.animation_data:
        ball.animation_data.action = None
    ball.hide_render = ball.hide_viewport = False
    ball.location = sample(info["rec"], t)
    bpy.context.view_layer.update()


def pose_sheet(info, hand="R", cams=("side", "back", "top"), res=(400, 300), name="keys"):
    set_hand(hand)
    files = []
    for cn in cams:
        cam = make_camera("PV %s %s" % (cn, hand), CAMS[cn], hand)
        for t, label in POSES:
            hold_pose(t, info)
            files.append(render_still(os.path.join(PREV, "keys", "%s_%s_%s.png" % (hand, cn, label)), cam, res))
    o = os.path.join(PREV, "%s_%s.png" % (name, hand))
    compose(o, files, len(POSES))
    print("sheet", o)
    return o


def look(info, times, cams=("side", "front", "back", "close"), res=(800, 450), name="look", hand="R"):
    """Bigger stills of a few moments from several cameras, one row per moment."""
    set_hand(hand)
    files = []
    for t in times:
        for cn in cams:
            cam = make_camera("PV %s %s" % (cn, hand), CAMS[cn], hand)
            hold_pose(t, info)
            files.append(render_still(os.path.join(PREV, "look", "%s_%s_%03d.png" % (cn, hand, int(round(t * 1000)) + 600)), cam, res))
    o = os.path.join(PREV, "%s_%s.png" % (name, hand))
    compose(o, files, len(cams))
    print("look", o)
    return o
