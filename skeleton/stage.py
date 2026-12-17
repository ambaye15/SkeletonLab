"""Blender scene. Invoke through skeleton.render or pass rig.npz, destination, start, stop, width, samples, yaw, threads."""

import bpy, sys, os
import numpy as np
from mathutils import Vector, Matrix
from math import sin, cos, pi, radians
from pathlib import Path

rig, out, start, stop, W, samples, yaw, threads = sys.argv[sys.argv.index("--") + 1 :]
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
W = int(W)
H = W
start = int(start)
stop = int(stop)
with np.load(rig) as a:
    detail = bool(a["detail"]) if "detail" in a else False
    curl = a["curl"] if detail else None
    positions = a["pos"]
    rotations = a["rot"]
    bones = list(a["bones"])
    task = str(a["movement"])
    fps = int(a["fps"])
    arms = float(a["arms"]) if "arms" in a else 1.0
    breadth = float(a["breadth"]) if "breadth" in a else 1.0
    daily = "daily_task" in a
    if daily:
        prop_labels = a["prop_label"]
        prop_kinds = a["prop_kind"]
        prop_size = a["prop_size"]
        prop_rgb = a["prop_rgb"]
        prop_pose = a["prop_pose"]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = int(samples)
sc.cycles.max_bounces = 2 if detail else 1
sc.cycles.diffuse_bounces = 1
sc.cycles.use_denoising = False
sc.render.threads_mode = "FIXED"
sc.render.threads = int(threads)
sc.render.use_persistent_data = True
sc.render.resolution_x = W
sc.render.resolution_y = H
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
sc.render.image_settings.color_depth = "32"
sc.render.image_settings.exr_codec = "ZIP"
sc.view_layers[0].use_pass_object_index = True
sc.view_layers[0].use_pass_z = True
sc.render.fps = fps
sc.world = bpy.data.worlds.new("Sky fill")
sc.world.use_nodes = True
sc.world.node_tree.nodes.get("Background").inputs[0].default_value = (
    0.62,
    0.75,
    0.93,
    1,
)
sc.world.node_tree.nodes.get("Background").inputs[1].default_value = 0.53
rng = np.random.default_rng(251)


def material(name, col, rough=0.62, texture=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    if texture:
        ns = m.node_tree.nodes
        ls = m.node_tree.links
        noise = ns.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = texture
        noise.inputs["Detail"].default_value = 2.0
        ramp = ns.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[v * 0.62 for v in col], 1)
        ramp.color_ramp.elements[1].color = (*[v * 1.22 for v in col], 1)
        ls.new(noise.outputs[0], ramp.inputs[0])
        ls.new(ramp.outputs[0], p.inputs["Base Color"])
        bump = ns.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.21
        bump.inputs["Distance"].default_value = 0.0015
        ls.new(noise.outputs[0], bump.inputs["Height"])
        ls.new(bump.outputs[0], p.inputs["Normal"])
    return m


skin = material("skin", (0.52, 0.245, 0.145), 0.56)
hair = material("dark curls", (0.03, 0.014, 0.008), 0.66, 17)
shirt = material("washed cotton", (0.023, 0.225, 0.208), 0.82, 80)
rib = material("knit collar", (0.009, 0.107, 0.103))
pants = material("indigo twill", (0.034, 0.055, 0.102), 0.86, 78)
trim = material("denim hem", (0.023, 0.034, 0.07))
white = material("warm linen", (0.86, 0.81, 0.7), 0.75, 48)
sole = material("sole", (0.25, 0.18, 0.108))
black = material("brow", (0.018, 0.009, 0.005))
lip = material("mouth", (0.17, 0.043, 0.028))
wall = material("plaster", (0.66, 0.643, 0.552), 0.9, 12)
wood = material("oak", (0.32, 0.159, 0.079), 0.65, 6)
pine = material("ash", (0.595, 0.378, 0.212), 0.65, 10)
cream = material("paint", (0.84, 0.797, 0.718))
gold = material("ochre", (0.76, 0.32, 0.056))
burnt = material("sienna", (0.49, 0.10, 0.034))
sage = material("sage", (0.24, 0.354, 0.271), 0.88, 65)
leaf = material("leaves", (0.036, 0.174, 0.076))
leaf2 = material("leaves light", (0.137, 0.304, 0.087))
clay = material("ceramic", (0.56, 0.212, 0.108))
graphite = material("graphite", (0.058, 0.079, 0.097))
if detail and task == "rock":
    shirt = material("indigo knit", (0.074, 0.115, 0.264), 0.82, 90)
    rib = material("trim knit", (0.014, 0.049, 0.121))
    pants = material("brushed twill", (0.205, 0.115, 0.060), 0.85, 78)
# Mix light, cloth and skin independently from the simulated joint angles.
variant = int(os.getenv("WARDROBE", "0")) % 3
if variant == 1:
    shirt = material("burgundy jersey", (0.32, 0.045, 0.053), 0.83, 92)
    rib = material("wine rib", (0.113, 0.013, 0.018))
    skin = material("skin warm", (0.34, 0.134, 0.075), 0.61)
    hair = material("dark umber hair", (0.012, 0.006, 0.004), 0.67, 17)
    wall = material("eggshell", (0.59, 0.63, 0.63), 0.88, 9)
elif variant == 2:
    shirt = material("denim blue", (0.03, 0.111, 0.25), 0.79, 81)
    rib = material("navy edging", (0.011, 0.039, 0.088))
    pants = material("twill", (0.225, 0.15, 0.085), 0.87, 66)
    hair = material("chestnut", (0.099, 0.04, 0.018), 0.71, 17)
    skin = material("skin light", (0.68, 0.353, 0.195), 0.56)
    sage = material("upholstery", (0.18, 0.23, 0.218), 0.95, 41)
eyes = {}
digits = {}
fig = {}
shape = {}


def finish(ob, mat, bone=None, smooth=True):
    ob.data.materials.append(mat)
    ob.pass_index = bones.index(bone) if bone else 0
    if smooth:
        for face in ob.data.polygons:
            face.use_smooth = True
    if bone:
        fig.setdefault(bone, []).append((ob, ob.matrix_basis.copy()))
    return ob


def ball(at, rad, mat, bone=None, angles=(0, 0, 0), quality=16):
    if quality not in shape:
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=quality, ring_count=max(7, quality // 2)
        )
        ob = bpy.context.object
        shape[quality] = ob.data.copy()
    else:
        ob = bpy.data.objects.new("detail", shape[quality].copy())
        sc.collection.objects.link(ob)
    ob.location = at
    ob.scale = rad
    ob.rotation_euler = angles
    return finish(ob, mat, bone)


def box(at, w, mat, bone=None, bevel=0.006, angles=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=2)
    ob = bpy.context.object
    ob.location = at
    for v in ob.data.vertices:
        v.co = [x * y for x, y in zip(v.co, w)]
    ob.rotation_euler = angles
    if bevel:
        mod = ob.modifiers.new("rounded edges", "BEVEL")
        mod.width = bevel
        mod.segments = 3
    return finish(ob, mat, bone, False)


def tube(at, lines, mat, bone=None, fold=0, N=32, sub=1):
    # Cross sections run along local Y. Rows contain y, x radius, z radius, optional z or x shift.
    pts = []
    faces = []
    for i, row in enumerate(lines):
        y, a, b, *offset = row
        z = offset[0] if offset else 0
        x = offset[1] if len(offset) > 1 else 0
        for j in range(N):
            theta = j * 2 * pi / N
            s = 1 + fold * (
                0.45 * cos(8 * theta + i * 0.54)
                + 0.3 * sin(5 * theta - i * 0.15)
                + 0.25 * sin(11 * theta + i)
            )
            pts.append(
                (
                    x + a * s * cos(theta),
                    y + fold * 0.048 * cos(4 * theta + i),
                    z + b * s * sin(theta),
                )
            )
            if i:
                h = N * (i - 1)
                k = (j + 1) % N
                faces.append((h + j, h + N + j, h + N + k, h + k))
    faces += [list(range(N)), list(range(len(pts) - 1, len(pts) - N - 1, -1))]
    mesh = bpy.data.meshes.new("Form")
    mesh.from_pydata(np.array(pts) + np.array(at), [], faces)
    ob = bpy.data.objects.new("Form", mesh)
    sc.collection.objects.link(ob)
    if sub:
        mod = ob.modifiers.new("fine surface", "SUBSURF")
        mod.levels = sub
        mod.render_levels = sub
    return finish(ob, mat, bone)


def rod(p, q, r, mat, bone=None):
    v = Vector(q) - Vector(p)
    ang = v.to_track_quat("Y", "Z").to_euler()
    return ball(
        (Vector(p) + Vector(q)) * 0.5, (r, 0.54 * v.length, r), mat, bone, ang, 12
    )


# Garments follow individual bones. Broad overlap and compliant cuffs cover the hinge regions.
seat = task in ("seated_flap", "rock", "both", "hands", "desk", "idle")
tube(
    (0, 0, 0),
    [
        (-0.083, 0.081, 0.059),
        (-0.068, 0.13, 0.084),
        (-0.02, 0.15, 0.102),
        (0.04, 0.139, 0.098),
        (0.083, 0.131, 0.09),
    ],
    pants,
    "base",
    0.024,
)
tube(
    (0, 0, 0),
    [
        (-0.024, 0.147, 0.101),
        (-0.018, 0.15, 0.106),
        (0.015, 0.152, 0.109),
        (0.044, 0.144, 0.105),
        (0.065, 0.152, 0.104),
        (0.089, 0.136, 0.099),
        (0.165, 0.133, 0.101),
        (0.23, 0.146, 0.105),
        (0.32, 0.17, 0.105, 0.006),
        (0.364, 0.18, 0.094),
        (0.406, 0.18, 0.083),
        (0.425, 0.166, 0.072),
        (0.445, 0.084, 0.064),
        (0.451, 0.061, 0.056),
    ],
    shirt,
    "torso",
    0.052,
    40,
    2,
)
tube(
    (0, 0, 0),
    [(0.436, 0.078, 0.065), (0.45, 0.075, 0.064), (0.456, 0.061, 0.054)],
    rib,
    "torso",
    0.009,
)
tube(
    (0, 0, 0),
    [(0.412, 0.064, 0.056), (0.47, 0.051, 0.048), (0.545, 0.058, 0.055)],
    skin,
    "torso",
)
# Fitted stripes, stitching and placket
if variant != 1:
    for y, r, hz, mat in [
        (0.237, 0.151, 0.108, rib),
        (0.253, 0.155, 0.109, white),
        (0.262, 0.157, 0.11, white),
        (0.275, 0.161, 0.11, rib),
    ]:
        tube(
            (0, 0, 0),
            [
                (y, r, hz, 0.002),
                (y + 0.002, r, hz, 0.002),
                (y + 0.005, r + 0.001, hz, 0.002),
            ],
            mat,
            "torso",
            0.018,
            48,
            1,
        )
else:
    box(
        (0.002, 0.401, 0.086),
        (0.013, 0.047, 0.002),
        rib,
        "torso",
        bevel=0.001,
        angles=(-0.39, 0, 0),
    )
    for y in (0.37, 0.393, 0.416):
        ball(
            (0.002, y, 0.093 - (y - 0.393) * 0.39),
            (0.003, 0.003, 0.002),
            white,
            "torso",
        )
# Face and hair
# chest seam and sleeve ribbing
ball((-0.082, 0.332, 0.099), (0.024, 0.012, 0.003), rib, "torso", (0, -0.24, 0.12))
ball((-0.081, 0.335, 0.103), (0.014, 0.002, 0.001), white, "torso", (0, -0.24, 0.12))
head = "headbody"
tube(
    (0, 0, 0),
    [
        (0.004, 0.022, 0.026, 0.041),
        (0.012, 0.046, 0.042, 0.034),
        (0.036, 0.066, 0.068, 0.013),
        (0.073, 0.076, 0.079, 0.01),
        (0.098, 0.082, 0.094, 0.003),
        (0.125, 0.078, 0.092, 0),
        (0.151, 0.081, 0.09, -0.002),
        (0.195, 0.069, 0.074, -0.005),
        (0.213, 0.03, 0.037, -0.008),
    ],
    skin,
    head,
    0,
    48,
    2,
)
ball((0, 0.086, 0.091), (0.010, 0.021, 0.012), skin, head, (-0.21, 0, 0))
ball((0, 0.074, 0.099), (0.013, 0.009, 0.011), skin, head)
ball((0, 0.048, 0.087), (0.021, 0.0024, 0.0028), lip, head)
ball((0, 0.156, -0.012), (0.091, 0.079, 0.105), hair, head, quality=32)
ball((0, 0.107, -0.055), (0.082, 0.085, 0.053), hair, head)
for k in [-1, 1]:
    ball((k * 0.078, 0.083, 0.002), (0.014, 0.023, 0.014), skin, head)
    ball((k * 0.079, 0.084, 0.011), (0.008, 0.014, 0.007), lip, head)
    eyeball = ball(
        (k * 0.033, 0.103, 0.087),
        (0.013, 0.0051, 0.0041),
        white,
        head,
        (0, k * 0.33, 0),
    )
    pupil = ball((k * 0.032, 0.104, 0.091), (0.0064, 0.0055, 0.0040), black, head)
    eyes[eyeball] = False
    eyes[pupil] = True
    ball(
        (k * 0.033, 0.118, 0.087),
        (0.021, 0.0032, 0.0040),
        hair,
        head,
        (0, k * 0.33, -k * 0.096),
    )
    ball((k * 0.031, 0.11, 0.088), (0.016, 0.002, 0.003), hair, head, (0, k * 0.33, 0))
    ball((k * 0.079, 0.126, -0.004), (0.008, 0.032, 0.026), hair, head)
for _ in range(119):
    u = rng.uniform(-pi, pi)
    v = rng.uniform(0.06, 1.63)
    a = rng.uniform(0.011, 0.021)
    ball(
        (
            0.081 * sin(v) * cos(u),
            0.154 + 0.073 * cos(v) + 0.009 * sin(3 * u),
            -0.012 + 0.094 * sin(v) * sin(u),
        ),
        (a, 1.13 * a, 1.07 * a),
        hair,
        head,
        quality=10,
    )
for side, k in [("l", 1), ("r", -1)]:
    arm = "upperarm_" + side
    fore = "forearm_" + side
    hand = "handbody_" + side
    leg = "thighbody_" + side
    shin = "shinbody_" + side
    foot = "foot_" + side
    ball((0, -0.008, 0), (0.055, 0.058, 0.063), shirt, arm)
    tube(
        (0, 0, 0),
        [
            (-0.255, 0.032, 0.034),
            (-0.22, 0.036, 0.034),
            (-0.18, 0.043, 0.042),
            (-0.09, 0.046, 0.048),
            (-0.03, 0.047, 0.051),
        ],
        skin,
        arm,
    )
    tube(
        (0, 0, 0),
        [
            (-0.162, 0.054, 0.053),
            (-0.154, 0.055, 0.057),
            (-0.112, 0.056, 0.062),
            (-0.05, 0.06, 0.065),
            (0.008, 0.061, 0.063),
            (0.047, 0.04, 0.041),
        ],
        shirt,
        arm,
        0.059,
    )
    tube(
        (0, 0, 0),
        [(-0.164, 0.055, 0.055), (-0.16, 0.055, 0.056), (-0.153, 0.056, 0.057)],
        rib,
        arm,
        0.012,
    )
    ball((0, 0.0, 0), (0.034, 0.034, 0.034), skin, fore)
    tube(
        (0, 0, 0),
        [
            (-0.232, 0.023, 0.021),
            (-0.207, 0.024, 0.022),
            (-0.151, 0.028, 0.026),
            (-0.078, 0.039, 0.037),
            (-0.036, 0.037, 0.035),
            (0.011, 0.033, 0.032),
        ],
        skin,
        fore,
    )
    ball((0, -0.033, 0.005), (0.021, 0.049, 0.036), skin, hand, (0.08, 0, 0))
    for j in range(4):
        z = 0.026 - j * 0.015
        length = [0.054, 0.061, 0.056, 0.043][j]
        phalanx = rod(
            (0, -0.053, z), (-k * 0.01, -0.057 - length, z - 0.004), 0.0081, skin, hand
        )
        tip = rod(
            (-k * 0.009, -0.052 - length, z - 0.004),
            (-k * 0.021, -0.067 - length, z - 0.007),
            0.0074,
            skin,
            hand,
        )
        digits[phalanx] = (k, j, z, length, False)
        digits[tip] = (k, j, z, length, True)
    rod((0, -0.012, 0.028), (-k * 0.016, -0.067, 0.045), 0.012, skin, hand)
    tube(
        (0, 0, 0),
        [
            (-0.395, 0.048, 0.048),
            (-0.37, 0.056, 0.059),
            (-0.31, 0.061, 0.065),
            (-0.25, 0.063, 0.065),
            (-0.12, 0.074, 0.082),
            (-0.048, 0.079, 0.086),
            (0.023, 0.071, 0.076),
            (0.066, 0.048, 0.057),
        ],
        pants,
        leg,
        0.044,
    )
    ball((0, 0, 0), (0.057, 0.056, 0.057), pants, shin)
    tube(
        (0, 0, 0),
        [
            (-0.338, 0.042, 0.042),
            (-0.310, 0.049, 0.046),
            (-0.299, 0.046, 0.045),
            (-0.268, 0.05, 0.045),
            (-0.235, 0.046, 0.044),
            (-0.181, 0.056, 0.051, -0.006),
            (-0.132, 0.055, 0.057, -0.008),
            (-0.065, 0.054, 0.054),
            (0.019, 0.056, 0.056),
        ],
        pants,
        shin,
        0.056,
    )
    tube(
        (0, 0, 0),
        [(-0.326, 0.046, 0.047), (-0.319, 0.046, 0.047), (-0.299, 0.049, 0.049)],
        trim,
        shin,
    )
    tube(
        (0, 0, 0),
        [
            (-0.054, 0.049, 0.112, 0.028),
            (-0.052, 0.053, 0.116, 0.028),
            (-0.047, 0.054, 0.116, 0.028),
        ],
        sole,
        foot,
    )
    tube(
        (0, 0, 0),
        [
            (-0.049, 0.054, 0.116, 0.028),
            (-0.043, 0.055, 0.117, 0.028),
            (-0.033, 0.055, 0.117, 0.028),
            (-0.031, 0.054, 0.115, 0.028),
        ],
        white,
        foot,
    )
    tube(
        (0, 0, 0),
        [
            (-0.04, 0.051, 0.113, 0.028),
            (-0.028, 0.054, 0.114, 0.028),
            (-0.004, 0.052, 0.104, 0.022),
            (0.012, 0.051, 0.08, -0.003),
            (0.043, 0.047, 0.054, -0.024),
            (0.053, 0.045, 0.047, -0.023),
        ],
        white,
        foot,
    )
    for j in range(4):
        rod(
            (-0.029, 0.032 - 0.006 * j, 0.024 + 0.013 * j),
            (0.029, 0.032 - 0.006 * j, 0.024 + 0.013 * j),
            0.003,
            cream,
            foot,
        )
    ball((k * 0.048, -0.011, 0.013), (0.005, 0.012, 0.046), rib, foot, (0.2, 0, 0.0))
# Room, with timber floor, upholstered bench and framed prints
for i in range(29):
    q = 0.92 + 0.11 * rng.random()
    floor = material("timber", (0.52 * q, 0.319 * q, 0.176 * q), 0.56, 7)
    box((0, -0.024, -2.96 + i * 0.202), (6, 0.024, 0.1009), floor, bevel=0.001)
box((0, 1.63, -1.78), (6, 1.65, 0.04), wall)
box((-2.45, 1.63, 0.6), (0.04, 1.65, 2.42), wall)
box((0, 0.061, -1.72), (5, 0.06, 0.025), cream)
box((-2.393, 0.061, 0.7), (0.018, 0.06, 2.44), cream)
for i, x in enumerate([-0.80, 0.29, 1.38]):
    box((x, 1.44, -1.701), (0.36, 0.461, 0.024), wood)
    box((x, 1.44, -1.671), (0.343, 0.444, 0.009), cream)
    box((x, 1.44, -1.660), (0.269, 0.361, 0.005), [sage, shirt, pine][i])
    ball((x - 0.06, 1.58, -1.649), (0.136, 0.136, 0.006), [white, gold, burnt][i])
    ball(
        (x + 0.07, 1.325, -1.643),
        (0.172, 0.206, 0.007),
        [shirt, sage, white][i],
        angles=(0, 0, 0.76),
    )
for x in [-1.1, 1.13]:
    for z in [-1.52, -1.06]:
        box((x, 0.107, z), (0.027, 0.12, 0.027), wood)
box((0.02, 0.224, -1.3), (1.24, 0.071, 0.31), wood, bevel=0.024)
box((0.02, 0.358, -1.3), (1.245, 0.088, 0.307), sage, bevel=0.057)
for i in range(3):
    box(
        (-0.78 + 0.81 * i, 0.578, -1.527),
        (0.402, 0.265, 0.10),
        sage,
        bevel=0.073,
        angles=(-0.1, 0, 0),
    )
for x, mat in [(-0.9, white), (-0.64, gold), (0.79, shirt)]:
    box(
        (x, 0.607, -1.30),
        (0.189, 0.184, 0.081),
        mat,
        bevel=0.07,
        angles=(-0.26, 0.14, 0.19 * x),
    )


def plant(x, z):
    tube(
        (x, 0, z),
        [
            (0, 0.135, 0.135),
            (0.02, 0.139, 0.139),
            (0.297, 0.187, 0.187),
            (0.318, 0.189, 0.189),
        ],
        clay,
    )
    for j in range(24):
        a = j * 2.401
        h = rng.uniform(0.38, 1.0)
        p = (x + 0.08 * cos(a), 0.31, z + 0.08 * sin(a))
        q = (x + 0.22 * cos(a), h + 0.26, z + 0.22 * sin(a))
        rod(p, q, 0.004, leaf)
        ball(
            q,
            (0.054, 0.155, 0.023),
            leaf if j % 2 else leaf2,
            angles=(0.5 * sin(a), -a, -0.61 * cos(a)),
            quality=12,
        )


plant(-1.53, -0.76)
plant(1.64, -1.32)
if seat:
    for x in [-0.203, 0.203]:
        for z in [-0.153, 0.045]:
            box((x, 0.185, z), (0.018, 0.185, 0.02), wood)
        box((x, 0.565, -0.187), (0.018, 0.239, 0.018), wood, angles=(-0.1, 0, 0))
    box((0, 0.367, -0.065), (0.263, 0.038, 0.151), pine, bevel=0.018)
    box(
        (0, 0.721, -0.219),
        (0.242, 0.101, 0.025),
        pine,
        bevel=0.02,
        angles=(-0.11, 0, 0),
    )
if task == "desk":
    box((0, 0.59, 0.58), (0.49, 0.026, 0.22), wood)
    for k in (-1, 1):
        box((k * 0.4, 0.285, 0.5), (0.025, 0.285, 0.035), graphite)
    box((0, 0.628, 0.536), (0.193, 0.011, 0.132), graphite)
    box((0, 0.752, 0.681), (0.193, 0.133, 0.008), graphite, angles=(0.18, 0, 0))


def make_prop(label, kind, size, rgb):
    # Inputs are display sRGB, while the surface shader expects linear RGB.
    c = np.asarray(rgb, dtype=float) / 255
    color = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    mat = material(str(label), color, rough=0.49)
    bevel = min(0.008, 0.22 * min(size))
    if kind == "box":
        obj = box((0, 0, 0), size, mat, bevel=bevel)
    elif kind == "sphere":
        obj = ball((0, 0, 0), size, mat, quality=40)
    elif kind == "cylinder":
        # Model around Y and bake the half extents so bevels stay in meters.
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1, depth=2)
        obj = bpy.context.object
        for vertex in obj.data.vertices:
            x, y, z = vertex.co
            vertex.co = (x * size[0], z * size[1], -y * size[2])
        for face in obj.data.polygons:
            face.use_smooth = len(face.vertices) == 4
        mod = obj.modifiers.new("Soft rim", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.limit_method = "ANGLE"
        finish(obj, mat, smooth=False)
    else:
        raise ValueError(f"Unknown prop kind {kind}")
    obj.name = str(label)
    # Index zero occludes the body in the depth pass without entering its mask.
    obj.pass_index = 0
    return obj, obj.matrix_basis.copy()


props = []
if daily:
    for data in zip(prop_labels, prop_kinds, prop_size, prop_rgb):
        props.append(make_prop(*data))


def frame_daily_scene(camera, angle):
    """Fit one perspective camera to all poses so the view stays fixed."""
    from itertools import product

    corners = np.array(list(product((-1, 1), repeat=3)))
    world = []
    for bone, pieces in fig.items():
        # Bound the actual mesh in bone-local space, then move the eight
        # corners through the whole sequence. This includes feet and hair.
        points = []
        for obj, local in pieces:
            vertices = np.array([v.co[:] for v in obj.data.vertices])
            m = np.asarray(local)
            points.append(vertices @ m[:3, :3].T + m[:3, 3])
        points = np.vstack(points)
        lo, hi = points.min(0), points.max(0)
        if bone.startswith("handbody"):
            lo -= 0.025
            hi += 0.025
        bounds = (lo + hi + corners * (hi - lo)) * 0.5
        if bone == "torso":
            bounds[:, 0] *= breadth
        if bone.startswith(("upperarm", "forearm")):
            bounds[:, 1] *= arms
        j = bones.index(bone)
        world.append(bounds @ rotations[:, j].transpose(0, 2, 1) + positions[:, j, None])
    for size, pose in zip(prop_size, prop_pose):
        world.append((corners * size) @ pose[:, :3, :3].transpose(0, 2, 1) + pose[:, None, :3, 3])

    back = np.array([sin(angle), 0.24 if seat else 0.15, cos(angle)])
    back /= np.linalg.norm(back)
    right = np.cross([0, 1, 0], back)
    right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(back, right), back], axis=1)
    projected = np.concatenate(world).reshape(-1, 3) @ basis
    xy, z = projected[:, :2], projected[:, 2:]
    # Each point must satisfy |xy - center| <= slope * (camera_z - z).
    # The two supporting lines in each direction give the exact minimum
    # distance for our bounding boxes and a 6 percent margin per side.
    slope = 0.44 * camera.data.sensor_width / camera.data.lens
    upper = (xy + slope * z).max(0)
    lower = (xy - slope * z).min(0)
    distance = max((upper - lower).max() / (2 * slope), z.max() + 0.3)
    camera.matrix_world = Matrix(basis.tolist()).to_4x4()
    camera.location = basis @ np.r_[(upper + lower) / 2, distance]


def light(pos, to, energy, size, color):
    bpy.ops.object.light_add(type="AREA", location=pos)
    obj = bpy.context.object
    obj.data.energy = energy
    obj.data.shape = "DISK"
    obj.data.size = size
    obj.data.color = color
    obj.rotation_euler = (Vector(to) - obj.location).to_track_quat("-Z", "Y").to_euler()


light(
    (2.21 * (-1 if variant == 1 else 1), 2.85, 1.93),
    (0, 0.75, 0),
    152,
    1.6,
    (1, 0.903, 0.796),
)
light(
    (-0.92 * (-1 if variant == 1 else 1), 2.38, 0.95),
    (0, 0.65, 0),
    41,
    1.8,
    (0.77, 0.873, 1),
)
light((0.78, 2.36, -1.32), (0, 1, 0), 71, 1.5, (1, 0.85, 0.62))
bpy.ops.object.camera_add()
cam = bpy.context.object
sc.camera = cam
cam.data.lens = 53
cam.data.sensor_width = 36
angle = radians(float(yaw))
center = np.array([0, 0.644 if seat else 0.768, 0.56 if task == "walk" else 0.05])
dist = 2.43 if seat else 2.77
if detail:
    center = np.array([0.0, 0.795 if seat else 1.01, 0.13 if seat else 0.09])
    dist = 1.95 if seat else 1.94
cam.location = center + dist * np.array([sin(angle), 0.106, cos(angle)])
# Local Y of the camera is world-up projected perpendicular to the optical axis.
back = np.array(cam.location) - center
back /= np.linalg.norm(back)
right = np.cross([0, 1, 0], back)
right /= np.linalg.norm(right)
cam.matrix_world = Matrix(
    np.stack([right, np.cross(back, right), back], 1).tolist()
).to_4x4()
cam.location = center + dist * np.array([sin(angle), 0.106, cos(angle)])
if daily:
    frame_daily_scene(cam, angle)
sc.view_layers[0].name = "View"
if os.getenv("LABELS_ONLY"):
    flat = material("index", (0.5, 0.5, 0.5))
    sc.view_layers[0].material_override = flat
    sc.cycles.max_bounces = 0
bpy.context.view_layer.update()
np.savez(
    out / "view.npz", camera=np.array(cam.matrix_world), focal=W * 53 / 36, resolution=W
)
moving = list(digits) + list(eyes) if detail else []
for l, obj in enumerate(moving, len(bones)):
    obj.pass_index = l
extra = []
for idx in range(start, min(stop, len(positions))):
    for p, (obj, local) in enumerate(props):
        obj.matrix_world = Matrix(prop_pose[p, idx].tolist()) @ local
    for b, parts in fig.items():
        j = bones.index(b)
        frame = Matrix(rotations[idx, j].tolist()).to_4x4()
        frame.translation = Vector(positions[idx, j])
        if b.startswith(("upperarm", "forearm")) and arms != 1:
            frame = frame @ Matrix.Diagonal((1.0, arms, 1.0, 1.0))
        if b == "torso" and breadth != 1:
            frame = frame @ Matrix.Diagonal((breadth, 1.0, 1.0, 1.0))
        for obj, local in parts:
            if detail and obj in digits:
                k, number, z, length, distal = digits[obj]
                flex = (0.75 + 0.125 * number) * curl[idx, 0 if k == 1 else 1]
                anchor = Vector((0, -0.053, z))
                rot = (
                    Matrix.Translation(anchor)
                    @ Matrix.Rotation(-k * flex, 4, "Z")
                    @ Matrix.Translation(-anchor)
                )
                if distal:
                    tip = Vector((-k * 0.009, -0.052 - length, z - 0.004))
                    rot = (
                        rot
                        @ Matrix.Translation(tip)
                        @ Matrix.Rotation(-k * 0.75 * flex, 4, "Z")
                        @ Matrix.Translation(-tip)
                    )
                local = rot @ local
            if detail and obj in eyes:
                tick = idx / fps
                close = max(np.exp(-(((tick - t) / 0.058) ** 2)) for t in (1.28, 3.85))
                local = local @ Matrix.Diagonal((1.0, 1.0 - 0.95 * close, 1.0, 1.0))
                if eyes[obj]:
                    local.translation.x += 0.0018 * sin(2.4 * tick)
                    local.translation.y -= 0.001 * close
            obj.matrix_world = frame @ local
    bpy.context.view_layer.update()
    if moving:
        extra.append(np.stack([np.array(o.matrix_world) for o in moving]))
    sc.render.filepath = str(out / f"{idx:04d}.exr")
    bpy.ops.render.render(write_still=True)

if moving:
    np.savez(out / "extra.npz", world=extra)
