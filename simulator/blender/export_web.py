# The topspin project's player, racket and hall for the browser (viewer/app/assets), so the 3D
# replays draw the same people in the same hall as the Blender clips:
#
#   blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python export_web.py -- OUT_DIR
#
# player.glb  the rig and every mesh of the player (modifiers applied, subdivided once), no
#             materials: the page makes them from the textures by the meshes' names
# racket.glb  the racket in its own frame (blade, rubbers, handle)
# hall.glb    table, net, lines, floor and surround, with their materials' names and colours
# rig.json    the rest pose of every bone in the player's own frame (anim.py's Rest), the grip,
#             the fingers' poses and the constants the poses are solved with
# scene.json  the lights and the cameras
# tex/        the textures, made smaller (sips)
#
# Nothing is saved into the topspin project: everything changes only in memory.
import bpy, sys, os, json, math, subprocess
from mathutils import Vector, Matrix, Quaternion

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if not ARGS:
    raise SystemExit("usage: blender -b TableTennisTopspin.blend --python export_web.py -- OUT_DIR")
OUT = os.path.abspath(ARGS[0])
os.makedirs(os.path.join(OUT, "tex"), exist_ok=True)
PROJECT = os.path.dirname(bpy.data.filepath)
exec(open(os.path.join(PROJECT, "scripts", "anim.py")).read(), globals())
_src = open(os.path.join(PROJECT, "scripts", "05_grip.py")).read()
exec(_src[_src.index("def fq("):_src.index("def apply_fingers(")], globals())

rest = setup_rig()
rig = rest.rig
racket = bpy.data.objects["Racket"]
sweet = bpy.data.objects["Racket Sweet Spot"]


def flat(m):
    return [round(m[i][j], 6) for i in range(4) for j in range(4)]   # row-major


def q4(q):
    return [round(q.w, 6), round(q.x, 6), round(q.y, 6), round(q.z, 6)]


# ----------------------------------------------------------------------------- rig.json
grip_fh = rest.M["wrist.R"].inverted() @ racket.matrix_world
bones = []
for n in rest.order:
    b = rig.data.bones[n]
    bones.append(dict(name=n, parent=rest.P[n], m=flat(rest.M[n]), deform=b.use_deform))
fingers = {k: q4(v) for k, v in list(GRIP_FINGERS.items()) + list(RELAXED_FINGERS_L.items())}
rig_json = dict(
    note="rest pose of the topspin player in its own frame: at the origin, facing +y, z up; matrices row-major",
    sole=SOLE, fps=FPS, rig_matrix=flat(rig.matrix_world), bones=bones,
    ball={s: list(rest.ball[s]) for s in ("L", "R")}, heading=rest.heading,
    neutral_tau=NEUTRAL_TAU, grip_fh=flat(grip_fh), sweet=list(sweet.matrix_basis.translation),
    fingers=fingers)
with open(os.path.join(OUT, "rig.json"), "w") as f:
    json.dump(rig_json, f, separators=(",", ":"))

# ----------------------------------------------------------------------------- scene.json
lights = []
for o in bpy.data.objects:
    if o.type != "LIGHT":
        continue
    L = o.data
    d = dict(name=o.name, type=L.type, energy=L.energy, color=list(L.color), m=flat(o.matrix_world))
    if L.type == "AREA":
        d.update(shape=L.shape, size=L.size, size_y=L.size_y)
    if L.type == "SPOT":
        d.update(spot=math.degrees(L.spot_size), blend=L.spot_blend)
    lights.append(d)
cams = [dict(name=o.name, lens=o.data.lens, sensor=o.data.sensor_width, m=flat(o.matrix_world))
        for o in bpy.data.objects if o.type == "CAMERA" and not o.name.startswith(("Diag", "Tmp"))]
world = bpy.context.scene.world
bg = None
if world and world.node_tree:
    for n in world.node_tree.nodes:
        if n.type == "BACKGROUND":
            bg = dict(color=list(n.inputs["Color"].default_value)[:3], strength=n.inputs["Strength"].default_value)
with open(os.path.join(OUT, "scene.json"), "w") as f:
    json.dump(dict(lights=lights, cameras=cams, background=bg,
                   view=dict(transform=bpy.context.scene.view_settings.view_transform,
                             look=bpy.context.scene.view_settings.look)), f, indent=1)


# ----------------------------------------------------------------------------- glb
def select(objs):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.hide_set(False)
        o.hide_viewport = False
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def export(path, objs, materials):
    select(objs)
    bpy.ops.export_scene.gltf(
        filepath=path, export_format="GLB", use_selection=True, export_yup=False, export_apply=True,
        export_skins=True, export_animations=False, export_morph=False, export_materials=materials,
        export_texcoords=True, export_normals=True, export_tangents=False, export_cameras=False,
        export_lights=False, export_extras=False, export_image_format="NONE")
    print("exported", os.path.basename(path), os.path.getsize(path) // 1024, "KB")


# the player: the rig at rest, each mesh subdivided once (not what hides inside the head)
rig.data.pose_position = "REST"
inside = ("teeth", "tongue", "eyebrow", "eyelashes", "high-poly")
meshes = [o for o in rig.children if o.type == "MESH"]
for o in meshes:
    for m in o.modifiers:
        if m.type == "SUBSURF":
            m.levels = 0 if any(k in o.name for k in inside) else 1
export(os.path.join(OUT, "player.glb"), [rig] + meshes, "NONE")

# the racket in its own frame
racket.parent = None
racket.matrix_world = Matrix.Identity(4)
bpy.context.view_layer.update()
export(os.path.join(OUT, "racket.glb"), [racket] + [o for o in racket.children if o.type == "MESH"], "EXPORT")

# the hall: everything that stands still
skip = {"Ball"}
hall = [o for o in bpy.data.objects if o.type == "MESH" and o.parent is None and o.name not in skip]
export(os.path.join(OUT, "hall.glb"), hall, "EXPORT")

# ----------------------------------------------------------------------------- textures
TEX = [  # image, file, longest side
    ("young_lightskinned_male_diffuse3.png", "skin.jpg", 2048),
    ("Polo_Base_Color.png", "polo_color.jpg", 2048),
    ("Polo_Normal_OpenGL.png", "polo_normal.jpg", 1024),
    ("Polo_Roughness.png", "polo_rough.jpg", 1024),
    ("trunktest7normal.png", "shorts_normal.jpg", 1024),
    ("tennisshoes.png", "shoes.jpg", 1024),
    ("tennisshoes_normals.png", "shoes_normal.jpg", 1024),
    ("short02_diffuse.png", "hair.png", 1024),
    ("eyebrow001.png", "eyebrow.png", 512),
    ("eyelashes02.png", "eyelashes.png", 512),
    ("brown_eye.png", "eye.png", 512),
    ("teeth.png", "teeth.jpg", 512),
    ("tongue01_diffuse.png", "tongue.jpg", 256),
]
for name, out, side in TEX:
    src = bpy.path.abspath(bpy.data.images[name].filepath)
    dst = os.path.join(OUT, "tex", out)
    fmt = ["-s", "format", "jpeg", "-s", "formatOptions", "88"] if out.endswith(".jpg") else ["-s", "format", "png"]
    subprocess.run(["sips", *fmt, "-Z", str(side), src, "--out", dst], check=True, capture_output=True)
    print("texture", out, os.path.getsize(dst) // 1024, "KB")
print("EXPORT DONE")
