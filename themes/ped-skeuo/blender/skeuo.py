# Ped Skeuo: wallpapers built from geometry and procedural materials (no image model, no image textures).
#
#   blender -b -P skeuo.py -- <mode> <out.png> [width height samples supersample]
#
# Flat modes (orthographic camera, straight down; Skeuo's light: a low key from the upper left, contact shadows
# below and to the right):
# instrument: a brushed-steel faceplate screwed to a walnut cabinet, two brass-rimmed glazed meters, a row of knobs.
# taster:     cream keycaps in a dark steel tray, one key held down, one amber key.
# arkiv:      a walnut desk with a leather pad, fanned ruled index cards, a brass paper clip and a pen.
# Photographic modes (real scale, a lens with depth of field, soft studio light, procedural wear):
# kamera:     the top of a well-used black-paint rangefinder on a desk.
# miksebord:  channel strips of an old mixing desk, seen low along the faders.
# hifi:       the faceplate of a 1970s integrated amplifier, worn aluminium knobs and a lit VU meter.
# skrivebord: the corner of a stitched leather desk pad on an oiled walnut desk, a pen and a handwritten note.
# bakelitt:   a 1950s telephone dial, mottled bakelite in a stamped and painted steel case.
# supersample N renders at N times the size and averages each N x N block down. RENDER_DEVICE=CPU in the
# environment keeps the render off the GPU.

import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "instrument"
OUT = args[1] if len(args) > 1 else f"/tmp/{MODE}.png"
W = int(args[2]) if len(args) > 2 else 1920
H = int(args[3]) if len(args) > 3 else 1200
SAMPLES = int(args[4]) if len(args) > 4 else 128
SS = int(args[5]) if len(args) > 5 else 1

VIEW_W = 19.2
VIEW_H = VIEW_W * H / W
random.seed(7)

# --- scene --------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = W * SS, H * SS
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = OUT
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Base Contrast"

prefs = bpy.context.preferences.addons["cycles"].preferences
for backend in () if os.environ.get("RENDER_DEVICE") == "CPU" else ("OPTIX", "CUDA", "HIP", "ONEAPI"):
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
        if any(d.type == backend for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            break
    except TypeError:
        continue

world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
# A warm room above the desk for the metal and glass to reflect: brighter towards the upper left, like the key.
wn = world.node_tree
grad = wn.nodes.new("ShaderNodeTexGradient")
ramp = wn.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.03, 0.028, 0.025, 1)
ramp.color_ramp.elements[1].color = (0.32, 0.29, 0.25, 1)
wmap = wn.nodes.new("ShaderNodeMapping")
wmap.inputs["Rotation"].default_value = (0, 0, math.radians(135))
wtc = wn.nodes.new("ShaderNodeTexCoord")
wn.links.new(wtc.outputs["Generated"], wmap.inputs["Vector"])
wn.links.new(wmap.outputs["Vector"], grad.inputs["Vector"])
wn.links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
wn.links.new(ramp.outputs["Color"], wn.nodes["Background"].inputs["Color"])


def srgb(hexstr):
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


# --- materials ----------------------------------------------------------------------------------------------
def material(name, color, metallic=0.0, roughness=0.5, coat=0.0, aniso=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = roughness
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.12
    p.inputs["Anisotropic"].default_value = aniso
    return m


def walnut(name, dark="#2a1a11", light="#5e3c25", scale=1.0, along="X"):
    """Walnut: wave bands along the board, warped by noise, with a fine pore bump; satin lacquer."""
    m = material(name, dark, roughness=0.42, coat=0.35)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale * 0.35, scale * 6.0, 1) if along == "X" else (scale * 6.0, scale * 0.35, 1)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Y" if along == "X" else "X"
    wave.inputs["Scale"].default_value = 1.2
    wave.inputs["Distortion"].default_value = 7.0
    wave.inputs["Detail"].default_value = 6.0
    wave.inputs["Detail Roughness"].default_value = 0.6
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = srgb(dark)
    ramp.color_ramp.elements[1].color = srgb(light)
    pores = nt.nodes.new("ShaderNodeTexNoise")
    pores.inputs["Scale"].default_value = 220.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(mp.outputs["Vector"], pores.inputs["Vector"])
    nt.links.new(pores.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def brushed(name, color="#b9b4aa", roughness=0.3):
    """Brushed metal: anisotropic, with streaks along X from stretched noise in the roughness."""
    m = material(name, color, metallic=1.0, roughness=roughness, aniso=0.7)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.5, 300.0, 1.0)
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 4.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = roughness - 0.08
    mr.inputs["To Max"].default_value = roughness + 0.1
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], p.inputs["Roughness"])
    tan = nt.nodes.new("ShaderNodeTangent")          # straight brushing along X, not round the object's centre
    tan.direction_type = "RADIAL"
    tan.axis = "Y"
    nt.links.new(tan.outputs["Tangent"], p.inputs["Tangent"])
    return m


def leather(name, color):
    m = material(name, color, roughness=0.62, coat=0.1)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 90.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def glass(name):
    m = material(name, "#ffffff", roughness=0.02)
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Transmission Weight"].default_value = 1.0
    p.inputs["IOR"].default_value = 1.5
    return m


BRASS = material("brass", "#d4a85c", metallic=1.0, roughness=0.24)
BRASS_DARK = material("brass-dark", "#9a7440", metallic=1.0, roughness=0.32)
STEEL_DARK = brushed("steel-dark", "#55524d", 0.34)
BLACK = material("black", "#1b1917", roughness=0.35, coat=0.4)
CREAM = material("cream", "#efe5cf", roughness=0.55)
INK = material("ink", "#2b2620", roughness=0.6)
RUST = material("rust", "#9d321b", roughness=0.5)
AMBER = material("amber", "#e0a246", roughness=0.35, coat=0.6)


# --- geometry helpers ---------------------------------------------------------------------------------------
def link(ob, mat):
    ob.data.materials.append(mat)
    return ob


def box(name, x, y, z, sx, sy, sz, mat, bevel=0.0, segments=4, rot=0.0):
    """A box centred on (x, y) whose bottom rests at z, with rounded edges."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z + sz / 2))
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (sx, sy, sz)
    ob.rotation_euler[2] = math.radians(rot)
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = segments
        mod.limit_method = "NONE"
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))   # flat faces stay flat
    return link(ob, mat)


def cyl(name, x, y, z, r, h, mat, bevel=0.0, verts=96):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, vertices=verts, location=(x, y, z + h / 2))
    ob = bpy.context.active_object
    ob.name = name
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 4
        mod.limit_method = "ANGLE"
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
    return link(ob, mat)


def torus(name, x, y, z, R, r, mat):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=128, minor_segments=24,
                                     location=(x, y, z + r))
    ob = bpy.context.active_object
    ob.name = name
    bpy.ops.object.shade_smooth()
    return link(ob, mat)


def wire(name, polylines, radius, mat, resolution=3):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = resolution
    cu.use_fill_caps = True
    for pts in polylines:
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for p, (x, y, z) in zip(sp.points, pts):
            p.co = (x, y, z, 1)
    ob = bpy.data.objects.new(name, cu)
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    return ob


def screw(x, y, z, r=0.13, angle=None):
    cyl("screw", x, y, z, r, 0.05, STEEL_DARK, bevel=0.03, verts=48)
    a = math.radians(angle if angle is not None else random.uniform(0, 180))
    box("slot", x, y, z + 0.035, 2 * r * 0.9, r * 0.22, 0.03, BLACK, rot=math.degrees(a))


def camera():
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = VIEW_W
    ob = bpy.data.objects.new("cam", cam)
    ob.location = (0, 0, 30)
    scene.collection.objects.link(ob)
    scene.camera = ob


def light(kind, rotation, energy, size=1.0, color=(1.0, 0.95, 0.88), location=(0, 0, 12)):
    li = bpy.data.lights.new(kind, kind)
    li.energy = energy
    li.color = color
    if kind == "AREA":
        li.size = size
    if kind == "SUN":
        li.angle = math.radians(size)
    ob = bpy.data.objects.new(kind, li)
    ob.location = location
    ob.rotation_euler = [math.radians(a) for a in rotation]
    scene.collection.objects.link(ob)


def sheen(objects, energy=1600.0):
    """A big soft panel overhead, seen only by `objects` (light linking) and not by the camera: flat metal seen
    from straight above reflects what is straight above it, so this is what makes brushed steel read as steel."""
    coll = bpy.data.collections.new("sheen-receivers")
    for ob in objects:
        coll.objects.link(ob)
    li = bpy.data.lights.new("sheen", "AREA")
    li.energy = energy
    li.size = 20.0
    li.color = (1.0, 0.97, 0.92)
    ob = bpy.data.objects.new("sheen", li)
    ob.location = (-6.0, 5.0, 20)          # up and left, so the plate falls off towards the lower right
    ob.visible_camera = False
    scene.collection.objects.link(ob)
    ob.light_linking.receiver_collection = coll


def skeuo_light(elevation=34, key=3.6, fill=0.7):
    """Key sun from the upper left at a low elevation, cool soft fill from the lower right."""
    light("SUN", (90 - elevation, 0, -135), key, size=4.0)
    light("SUN", (50, 0, 45), fill, size=20.0, color=(0.85, 0.9, 1.0))


def boards(z, width=1.6, along="X", dark="#2a1a11", light="#5e3c25"):
    """Walnut boards covering the view, with a dark groove between each."""
    n = int((VIEW_H if along == "X" else VIEW_W) / width) + 3
    for i in range(n):
        off = -((VIEW_H if along == "X" else VIEW_W) / 2) - width + i * width
        mat = walnut(f"walnut{i}", dark, light, scale=random.uniform(0.8, 1.25), along=along)
        if along == "X":
            box("board", random.uniform(-2, 2), off, z, VIEW_W + 6, width - 0.03, 0.2, mat, bevel=0.012)
        else:
            box("board", off, random.uniform(-2, 2), z, width - 0.03, VIEW_H + 6, 0.2, mat, bevel=0.012)
    box("groove", 0, 0, z - 0.05, VIEW_W + 8, VIEW_H + 8, 0.05, BLACK)


# --- instrument: faceplate with meters ----------------------------------------------------------------------
def meter(cx, cy, z, R):
    """A glazed meter: brass bezel, cream dial with ticks and an arc, a rust needle, glass over it."""
    cyl("well", cx, cy, z, R * 1.04, 0.04, BLACK)
    cyl("dial", cx, cy, z + 0.04, R * 0.96, 0.02, CREAM)
    torus("bezel", cx, cy, z, R, 0.09, BRASS)
    cx0, cy0 = cx, cy - R * 0.55               # the needle's pivot, low on the dial
    ticks, arc = [], []
    for k in range(21):
        a = math.radians(140 - 100 * k / 20)
        r0, r1 = R * 0.98, R * (1.08 if k % 5 == 0 else 1.03)
        ticks.append([(cx0 + r0 * math.cos(a), cy0 + r0 * math.sin(a), z + 0.065),
                      (cx0 + r1 * math.cos(a), cy0 + r1 * math.sin(a), z + 0.065)])
    for k in range(41):
        a = math.radians(140 - 100 * k / 40)
        arc.append((cx0 + R * 0.95 * math.cos(a), cy0 + R * 0.95 * math.sin(a), z + 0.065))
    red = [(cx0 + R * 1.11 * math.cos(math.radians(a)), cy0 + R * 1.11 * math.sin(math.radians(a)), z + 0.065)
           for a in range(56, 39, -2)]
    wire("ticks", ticks, 0.012, INK, resolution=1)
    wire("arc", [arc], 0.008, INK, resolution=1)
    wire("red", [red], 0.03, RUST, resolution=2)
    a = math.radians(random.uniform(78, 112))
    wire("needle", [[(cx0, cy0, z + 0.09), (cx0 + R * 1.02 * math.cos(a), cy0 + R * 1.02 * math.sin(a), z + 0.09)]],
         0.016, RUST, resolution=2)
    cyl("pivot", cx0, cy0, z + 0.06, 0.1, 0.06, BLACK, bevel=0.02)
    cyl("glass", cx, cy, z + 0.12, R * 0.97, 0.03, glass("glass"))


def knob(cx, cy, z, r):
    cyl("knob-skirt", cx, cy, z, r * 1.25, 0.08, STEEL_DARK, bevel=0.03)
    cyl("knob", cx, cy, z + 0.08, r, 0.32, BLACK, bevel=0.06)
    ridges = []
    for k in range(36):
        a = 2 * math.pi * k / 36
        ridges.append([(cx + r * math.cos(a), cy + r * math.sin(a), z + 0.1),
                       (cx + r * math.cos(a), cy + r * math.sin(a), z + 0.36)])
    wire("knurl", ridges, 0.018, BLACK, resolution=1)
    a = math.radians(random.uniform(60, 300))
    cyl("cap", cx, cy, z + 0.4, r * 0.7, 0.03, brushed("cap", "#c9c4ba", 0.22), bevel=0.01)
    box("index", cx + r * 0.45 * math.cos(a), cy + r * 0.45 * math.sin(a), z + 0.43, 0.06, r * 0.5, 0.01, AMBER,
        rot=math.degrees(a) - 90)


def instrument():
    boards(-0.2, width=1.5, along="X")
    PW, PH = 13.6, 7.4
    plate = box("plate", 0.3, 0.2, 0.0, PW, PH, 0.22, brushed("steel", "#bdb8ae", 0.28), bevel=0.12)
    sheen([plate])
    for sx in (-1, 1):
        for sy in (-1, 1):
            screw(0.3 + sx * (PW / 2 - 0.42), 0.2 + sy * (PH / 2 - 0.42), 0.22)
    meter(-2.6, 1.35, 0.22, 2.0)
    meter(3.2, 1.35, 0.22, 2.0)
    for i, x in enumerate((-4.4, -2.1, 0.3, 2.7, 5.0)):
        knob(x, -2.25, 0.22, 0.42 if i != 2 else 0.55)
    # a pilot lamp between the meters
    torus("lamp-rim", 0.3, 1.35, 0.22, 0.22, 0.05, BRASS)
    cyl("lamp", 0.3, 1.35, 0.22, 0.2, 0.1, AMBER, bevel=0.04)
    skeuo_light()


# --- taster: keys in a tray -------------------------------------------------------------------------------
def key(x, y, z, w, h, mat, down=False):
    d = 0.12 if down else 0.0
    box("key-skirt", x, y, z - d, w, h, 0.32, mat, bevel=0.11, segments=5)
    box("key-top", x, y, z + 0.3 - d, w * 0.8, h * 0.78, 0.08, mat, bevel=0.06, segments=5)


def taster():
    boards(-0.6, width=1.7, along="X", dark="#241710", light="#4d3120")
    TW, TH = 15.4, 7.2
    box("tray", 0, 0, -0.4, TW, TH, 0.5, STEEL_DARK, bevel=0.22)
    box("tray-floor", 0, 0, -0.2, TW - 0.7, TH - 0.7, 0.32, BLACK, bevel=0.05)
    for sx in (-1, 1):
        for sy in (-1, 1):
            screw(sx * (TW / 2 - 0.18), sy * (TH / 2 - 0.18), 0.1, r=0.1)
    U = 1.18
    rows = [[1] * 12, [1.5] + [1] * 9 + [1.5], [1.75] + [1] * 8 + [2.25], [2.25] + [1] * 7 + [2.75],
            [1.25, 1, 1.25, 5, 1.25, 1, 1.25]]
    darks = {(0, 0), (1, 0), (1, 10), (2, 0), (2, 9), (3, 0), (3, 8), (4, 0), (4, 1), (4, 2), (4, 4), (4, 5), (4, 6)}
    key_dark = material("key-dark", "#6b5a48", roughness=0.42)
    y = 2 * U
    for r, row in enumerate(rows):
        total = sum(row) * U
        x = -total / 2
        for c, w in enumerate(row):
            mat = key_dark if (r, c) in darks else CREAM
            if (r, c) == (1, 10):
                mat = AMBER
            key(x + w * U / 2, y, 0.12, w * U - 0.12, U - 0.12, mat, down=(r, c) == (2, 5))
            x += w * U
        y -= U
    skeuo_light(elevation=30, key=3.8)


# --- arkiv: cards on a desk ---------------------------------------------------------------------------------
def card(x, y, z, rot, w=5.2, h=3.2):
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))

    def at(u, v, dz):
        return (x + u * c - v * s, y + u * s + v * c, z + dz)

    paper = material(f"paper{z:.3f}", random.choice(["#f4ecd8", "#f1e8d2", "#f6efde"]), roughness=0.8)
    box("card", x, y, z, w, h, 0.012, paper, bevel=0.004, segments=2, rot=rot)
    rules = [[at(-w / 2 + 0.12, v, 0.016), at(w / 2 - 0.12, v, 0.016)] for v in
             [h / 2 - 0.85 - 0.33 * k for k in range(7)]]
    wire("rules", rules, 0.006, material("rule", "#8fa9c4", roughness=0.7), resolution=1)
    wire("head", [[at(-w / 2 + 0.12, h / 2 - 0.55, 0.016), at(w / 2 - 0.12, h / 2 - 0.55, 0.016)]], 0.01,
         material("rule-red", "#c0614f", roughness=0.7), resolution=1)


def arkiv():
    boards(-0.3, width=2.0, along="Y", dark="#2b1b12", light="#634029")
    box("pad", -0.6, -0.2, -0.1, 14.5, 9.4, 0.1, leather("leather", "#2f3a2e"), bevel=0.04)
    for k, (x, y, rot) in enumerate([(-3.4, 0.9, 8), (-2.6, 0.2, -4), (-1.6, -0.5, 13), (-0.3, -0.9, 2),
                                     (0.6, 0.1, -9)]):
        card(x, y, 0.0 + 0.016 * k, rot)
    # brass paper clip on the top card, a double rounded loop
    cx, cy, rot = 1.9, 1.35, -9
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))

    def half(cu, cv, r, a0, a1, n=24):
        return [(cu + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
                 cv + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]

    # a gem clip: out along the bottom, round the right end, back along the top, round the left end, in again
    path = ([(-0.3, -0.21)] + half(0.95, 0.0, 0.21, -90, 90) + half(-1.0, 0.03, 0.18, 90, 270)
            + half(0.75, -0.03, 0.12, -90, 90) + [(-0.4, 0.09)])
    z = 0.11
    wire("clip", [[(cx + u * c - v * s, cy + u * s + v * c, z) for (u, v) in path]], 0.028, BRASS)

    # a fountain pen lying across the lower right of the pad
    px, py, prot = 4.6, -2.6, 28
    pc, ps = math.cos(math.radians(prot)), math.sin(math.radians(prot))
    BARREL = material("barrel", "#3a1f17", roughness=0.18, coat=0.9)
    for (u0, u1, r, mat) in ((-3.0, 0.9, 0.26, BARREL), (0.9, 1.1, 0.27, BRASS), (1.1, 2.4, 0.22, BARREL),
                             (2.4, 2.75, 0.16, BRASS)):
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=u1 - u0, vertices=64,
                                            location=(px + (u0 + u1) / 2 * pc, py + (u0 + u1) / 2 * ps, r))
        ob = bpy.context.active_object
        ob.rotation_euler = (0, math.radians(90), math.radians(prot))
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = min(0.08, r * 0.4)
        mod.segments = 4
        bpy.ops.object.shade_smooth()
        link(ob, mat)
    # the clip on the cap and the nib
    wire("pen-clip", [[(px + (-2.6 + t * 2.6) * pc + 0.0, py + (-2.6 + t * 2.6) * ps, 0.55) for t in (0, 1)]],
         0.05, BRASS)
    bpy.ops.mesh.primitive_cone_add(radius1=0.16, radius2=0.01, depth=0.55, vertices=48,
                                    location=(px + 3.02 * pc, py + 3.02 * ps, 0.16))
    ob = bpy.context.active_object
    ob.rotation_euler = (0, math.radians(90), math.radians(prot))
    bpy.ops.object.shade_smooth()
    link(ob, BRASS)
    skeuo_light(elevation=36)


# --- photographic modes: real objects at real scale (1 unit = 1 cm), a lens with depth of field --------------
# The modes below build their own world, lights and camera; nothing above changes for them except the
# render settings. Wear is procedural: edge wear from a bevel-normal mask, smudges and micro-scratches in the
# roughness, dust from ambient occlusion in crevices.
class Graph:
    """A small helper for building shader node graphs: values or sockets go in, sockets come out."""

    def __init__(self, nt):
        self.nt = nt
        self.geo = nt.nodes.new("ShaderNodeNewGeometry")

    def n(self, kind, **props):
        node = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=0.0, clamp=False):
        node = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.put(node.inputs[0], a)
        self.put(node.inputs[1], b)
        return node.outputs[0]

    def mr(self, v, a, b, c=0.0, d=1.0):
        node = self.n("ShaderNodeMapRange", clamp=True)
        for i, x in enumerate((v, a, b, c, d)):
            self.put(node.inputs[i], x)
        return node.outputs[0]

    def mix(self, t, a, b, color=False):
        typ = "RGBA" if color else "VALUE"
        node = self.n("ShaderNodeMix", data_type="RGBA" if color else "FLOAT")
        self.put(next(s for s in node.inputs if s.name == "Factor" and s.type == "VALUE"), t)
        self.put(next(s for s in node.inputs if s.name == "A" and s.type == typ), a)
        self.put(next(s for s in node.inputs if s.name == "B" and s.type == typ), b)
        return next(s for s in node.outputs if s.type == typ)

    def pos(self, rot=0.0, scale=(1, 1, 1), offset=(0, 0, 0)):
        node = self.n("ShaderNodeMapping")
        self.put(node.inputs["Vector"], self.geo.outputs["Position"])
        node.inputs["Location"].default_value = offset
        node.inputs["Rotation"].default_value = (0, 0, math.radians(rot))
        node.inputs["Scale"].default_value = scale
        return node.outputs[0]

    def noise(self, vec, scale, detail=2.0, rough=0.5, distortion=0.0):
        node = self.n("ShaderNodeTexNoise")
        self.put(node.inputs["Vector"], vec)
        node.inputs["Scale"].default_value = scale
        node.inputs["Detail"].default_value = detail
        node.inputs["Roughness"].default_value = rough
        node.inputs["Distortion"].default_value = distortion
        return node.outputs["Fac"]

    def up(self):
        sep = self.n("ShaderNodeSeparateXYZ")
        self.put(sep.inputs[0], self.geo.outputs["Normal"])
        return sep.outputs["Z"]


def worn(name, color, metallic=0.0, rough=0.4, coat=0.0, aniso=0.0, edge=None, edge_metallic=1.0, edge_rough=0.3,
         edge_width=0.1, edge_gain=10.0, edge_level=0.5, smudge=0.06, smudge_scale=1.0, scratch=0.0,
         scratch_scale=1.0, dust=0.0, dust_dist=0.3, bump=None, seed=0.0):
    """A used surface. edge: the colour that shows through where the edges are worn; smudge: roughness swing of
    greasy patches; scratch: roughness added along fine random hairlines; dust: how much grey dust settles in
    crevices (ambient occlusion) and on upward faces; bump: ("pebble" | "noise", scale, strength)."""
    m = material(name, color, metallic, rough, coat, aniso)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    g = Graph(nt)
    pos = g.pos(offset=(seed * 13.7, seed * 7.1, seed * 3.3))
    col, met, rgh = srgb(color), metallic, rough
    if smudge:
        s = g.noise(g.pos(scale=(1 / smudge_scale,) * 3, offset=(seed, 0, 0)), 0.8, detail=6, rough=0.62)
        rgh = g.mr(s, 0.32, 0.72, max(rough - smudge, 0.02), rough + smudge)
    if scratch:
        lines = None
        for k, a in enumerate((11, 67, 128, 163)):
            v = g.pos(rot=a + seed * 40, scale=(0.9 * scratch_scale, 70 * scratch_scale, 70 * scratch_scale),
                      offset=(k * 3.1 + seed, k * 1.7, 0))
            hair = g.mr(g.noise(v, 1.4, detail=1, rough=0.4), 0.69, 0.70)
            sparse = g.mr(g.noise(g.pos(offset=(k * 5.3, seed, 0)), 1.1 * scratch_scale, detail=1), 0.56, 0.68)
            v = g.math("MULTIPLY", hair, sparse)
            lines = v if lines is None else g.math("MAXIMUM", lines, v)
        rgh = g.math("ADD", rgh, g.math("MULTIPLY", lines, scratch), clamp=True)
    if edge:
        bev = g.n("ShaderNodeBevel", samples=8)
        bev.inputs["Radius"].default_value = edge_width
        dot = g.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
        g.put(dot.inputs[0], bev.outputs["Normal"])
        g.put(dot.inputs[1], g.geo.outputs["Normal"])
        e = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, dot.outputs["Value"]), edge_gain, clamp=True)
        brk = g.noise(g.pos(offset=(seed, seed, 0)), 2.2 / edge_width ** 0.5, detail=10, rough=0.72)
        e = g.math("MULTIPLY", e, g.mr(brk, 0.3, 0.7, 0.2, 1.8))      # broken up, but nothing on flat faces
        wm = g.mr(e, edge_level, edge_level + 0.1)
        col = g.mix(wm, col, srgb(edge), color=True)
        met = g.mix(wm, met, edge_metallic)
        rgh = g.mix(wm, rgh, edge_rough)
    if dust:
        ao = g.n("ShaderNodeAmbientOcclusion", samples=8)
        ao.inputs["Distance"].default_value = dust_dist
        cav = g.mr(ao.outputs["AO"], 0.9, 0.35)
        top = g.mr(g.up(), 0.6, 1.0, 0.0, 0.25)
        film = g.mr(g.noise(pos, 9.0, detail=8, rough=0.7), 0.38, 0.7)
        dm = g.math("MULTIPLY", g.math("MULTIPLY", g.math("MAXIMUM", cav, top), film), dust, clamp=True)
        col = g.mix(dm, col, srgb("#8a8174"), color=True)
        met = g.mix(dm, met, 0.0)
        rgh = g.mix(dm, rgh, 0.92)
    if bump:
        kind, sc, strength = bump
        b = g.n("ShaderNodeBump")
        b.inputs["Strength"].default_value = strength
        if kind == "pebble":
            vor = g.n("ShaderNodeTexVoronoi", feature="SMOOTH_F1")
            g.put(vor.inputs["Vector"], pos)
            vor.inputs["Scale"].default_value = sc
            vor.inputs["Randomness"].default_value = 1.0
            h = g.math("ADD", vor.outputs["Distance"], g.math("MULTIPLY", g.noise(pos, sc * 0.3, 4), 0.4))
        elif kind == "ribs":
            wave = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
            g.put(wave.inputs["Vector"], pos)
            wave.inputs["Scale"].default_value = sc
            h = wave.outputs["Fac"]
        else:
            h = g.noise(pos, sc, detail=6, rough=0.6)
        g.put(b.inputs["Height"], h)
        g.put(p.inputs["Normal"], b.outputs["Normal"])
    g.put(p.inputs["Base Color"], col)
    g.put(p.inputs["Metallic"], met)
    g.put(p.inputs["Roughness"], rgh)
    return m


def oiled_wood(name, dark="#26170f", light="#5a3a24", rough=0.36, grain=1.0, seed=0.0):
    """Close-up walnut: long bands along X warped by noise, darker pores, satin oil with greasy patches."""
    m = material(name, dark, roughness=rough, coat=0.0)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Specular IOR Level"].default_value = 0.22
    g = Graph(nt)
    v = g.pos(scale=(0.02 * grain, 0.22 * grain, 0.22 * grain), offset=(seed, seed * 3, 0))
    warp = g.n("ShaderNodeTexNoise")
    g.put(warp.inputs["Vector"], g.pos(offset=(seed * 5, 0, 0)))
    warp.inputs["Scale"].default_value = 0.06 * grain
    warp.inputs["Detail"].default_value = 3.0
    sub = g.n("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    g.put(sub.inputs[0], warp.outputs["Color"])
    sub.inputs[1].default_value = (0.0, 3.0, 0.0)
    g.put(sub.inputs[2], v)
    v = sub.outputs[0]
    wave = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
    g.put(wave.inputs["Vector"], v)
    wave.inputs["Scale"].default_value = 1.0
    wave.inputs["Distortion"].default_value = 6.0
    wave.inputs["Detail"].default_value = 6.0
    wave.inputs["Detail Scale"].default_value = 1.5
    wave.inputs["Detail Roughness"].default_value = 0.65
    ramp = g.n("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = srgb(dark)
    ramp.color_ramp.elements[1].color = srgb(light)
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[1].position = 0.9
    g.put(ramp.inputs["Fac"], wave.outputs["Fac"])
    pores = g.mr(g.noise(g.pos(scale=(0.25 * grain, 14 * grain, 14 * grain)), 6.0, detail=2), 0.6, 0.72)
    tone = g.mr(g.noise(g.pos(scale=(0.08, 0.3, 0.3), offset=(seed, 0, 0)), 1.0, detail=3), 0.3, 0.7, 0.75, 1.15)
    col = g.mix(g.math("MULTIPLY", pores, 0.7), ramp.outputs["Color"], srgb("#120a06"), color=True)
    bright = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    g.put(next(s for s in bright.inputs if s.name == "Factor" and s.type == "VALUE"), 1.0)
    g.put(next(s for s in bright.inputs if s.name == "A" and s.type == "RGBA"), col)
    cmb = g.n("ShaderNodeCombineXYZ")
    for i in range(3):
        g.put(cmb.inputs[i], tone)
    g.put(next(s for s in bright.inputs if s.name == "B" and s.type == "RGBA"), cmb.outputs[0])
    g.put(p.inputs["Base Color"], next(s for s in bright.outputs if s.type == "RGBA"))
    s = g.noise(g.pos(scale=(0.12, 0.12, 0.12), offset=(seed, 0, 0)), 0.9, detail=6, rough=0.65)
    g.put(p.inputs["Roughness"], g.math("ADD", g.mr(s, 0.3, 0.75, rough - 0.1, rough + 0.12),
                                         g.math("MULTIPLY", pores, 0.15)))
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.15
    g.put(b.inputs["Height"], g.math("SUBTRACT", 1.0, pores))
    g.put(p.inputs["Normal"], b.outputs["Normal"])
    return m


def studio(top="#1a1511", bottom="#060504", look="AgX - Base Contrast", exposure=0.0):
    """A dark room around the subject, a little lighter overhead, for the photographic modes."""
    w = bpy.data.worlds.new("studio")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = srgb(bottom)
    ramp.color_ramp.elements[1].color = srgb(top)
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.2
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Background"].inputs["Color"])
    scene.view_settings.look = look
    scene.view_settings.exposure = exposure
    scene.cycles.max_bounces = 10
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 8


def softbox(loc, target, sx, sy=None, level=1.0, color=(1.0, 0.95, 0.88), spread=180):
    """A rectangular area light aimed at target, unseen by the camera but seen in reflections. level is roughly
    the light it lands on target with, whatever the distance."""
    d = Vector(target) - Vector(loc)
    li = bpy.data.lights.new("softbox", "AREA")
    li.shape = "RECTANGLE"
    li.size = sx
    li.size_y = sy or sx
    li.energy = level * d.length ** 2 * 4.0
    li.color = color
    li.spread = math.radians(spread)
    ob = bpy.data.objects.new("softbox", li)
    ob.location = loc
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False
    scene.collection.objects.link(ob)
    return ob


def lens(loc, target, focal=85, fstop=4.0, focus=None, shift=(0.0, 0.0)):
    """A perspective camera at loc looking at target. fstop is the real-world f-number; the scene is in
    centimetres, so Blender gets it divided by 100 to give the same blur. focus: the point that is sharp."""
    cam = bpy.data.cameras.new("lens")
    cam.lens = focal
    cam.sensor_width = 36
    cam.shift_x, cam.shift_y = shift
    d = Vector(target) - Vector(loc)
    cam.dof.use_dof = True
    cam.dof.focus_distance = (Vector(focus or target) - Vector(loc)).dot(d.normalized())
    cam.dof.aperture_fstop = fstop / 100
    cam.dof.aperture_blades = 7
    cam.dof.aperture_rotation = math.radians(12)
    ob = bpy.data.objects.new("lens", cam)
    ob.location = loc
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    scene.camera = ob


def rrect(w, h, r, n=10):
    """Outline of a w x h rectangle with corner radius r, centred on the origin."""
    r = min(r, w / 2 - 1e-3, h / 2 - 1e-3)
    pts = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180),
                       (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def ring(r, n=128, teeth=0, depth=0.0, sharp=3.0):
    """Outline of a circle; with teeth, a knurled or fluted edge cut depth deep."""
    n = max(n, teeth * 10)
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        cut = depth * max(0.0, math.cos(teeth * a)) ** sharp if teeth else 0.0
        pts.append(((r - cut) * math.cos(a), (r - cut) * math.sin(a)))
    return pts


def turned(pts, ang=0.0, at=(0.0, 0.0)):
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    return [(at[0] + x * c - y * s, at[1] + x * s + y * c) for x, y in pts]


def inset(pts, d):
    """Move each point of a counter-clockwise outline d inwards (mitred), so a curve bevel of d grows it back."""
    out = []
    n = len(pts)
    for i in range(n):
        (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[(i + 1) % n]
        e0 = Vector((x1 - x0, y1 - y0)).normalized()
        e1 = Vector((x2 - x1, y2 - y1)).normalized()
        n0, n1 = Vector((e0.y, -e0.x)), Vector((e1.y, -e1.x))
        m = n0 + n1
        m = m.normalized() if m.length > 1e-6 else n0
        k = d / max(m.dot(n0), 0.3)
        out.append((x1 - m.x * k, y1 - m.y * k))
    # a knurled edge has grooves narrower than 2d, where mitring folds the outline over: shrink it about its
    # centre instead
    for i in range(n):
        a = Vector((pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
        b = Vector((out[i][0] - out[i - 1][0], out[i][1] - out[i - 1][1]))
        if a.dot(b) <= 0:
            cx = sum(x for x, _ in pts) / n
            cy = sum(y for _, y in pts) / n
            out = []
            for x, y in pts:
                r = math.hypot(x - cx, y - cy)
                f = (r - d) / r if r > d else 0.0
                out.append((cx + (x - cx) * f, cy + (y - cy) * f))
            break
    return out


def prism(name, pts, h, mat, center, axis=(0, 0, 1), bevel=0.0, spin=0.0, res=3, hole=None):
    """The outline pts extruded h along axis, centred on center, with rounded edges (bevel); hole: an inner
    outline cut through it."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "2D"
    cu.fill_mode = "BOTH"
    cu.extrude = max(h / 2 - bevel, 0.0)
    cu.bevel_depth = bevel
    cu.bevel_resolution = res
    sp = cu.splines.new("POLY")
    pts = inset(pts, bevel) if bevel else pts
    sp.points.add(len(pts) - 1)
    for pt, (x, y) in zip(sp.points, pts):
        pt.co = (x, y, 0, 1)
    sp.use_cyclic_u = True
    sp.use_smooth = True
    if hole:
        sp = cu.splines.new("POLY")
        sp.points.add(len(hole) - 1)
        for pt, (x, y) in zip(sp.points, hole):
            pt.co = (x, y, 0, 1)
        sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu)
    ob.location = center
    ob.rotation_euler = Vector((0, 0, 1)).rotation_difference(Vector(axis)).to_euler()
    ob.rotation_euler.rotate_axis("Z", math.radians(spin))
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    # as a mesh, smoothed by angle: flat caps stay flat, which the edge-wear mask depends on
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
    ob.select_set(False)
    # the caps come out as slivers of triangles, shaded smooth with the rounded edge: their normals lean all
    # over, which the bevel shader behind the edge wear reads as an edge. Merge each cap into one flat-shaded
    # face and fan it from its centre.
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    if not hole:
        bmesh.ops.dissolve_limit(bm, angle_limit=0.001, verts=bm.verts[:], edges=bm.edges[:])
    caps = [f for f in bm.faces if len(f.verts) > 8]
    for f in caps:
        for e in f.edges:
            e.smooth = False
    bmesh.ops.poke(bm, faces=caps)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def upright(name, pts, z0, h, mat, x=0.0, y=0.0, bevel=0.0, spin=0.0, res=3):
    """prism standing on z0."""
    return prism(name, pts, h, mat, (x, y, z0 + h / 2), bevel=bevel, spin=spin, res=res)


FONT = []


def engrave(text, x, y, z, size, mat, rot=0.0, depth=0.02, align="CENTER", spacing=1.0, roll=0.0):
    """Paint-filled engraving: Blender's built-in font, a hair proud of the surface. rot: a turn about Z, or an
    (x, y, z) Euler for a face that is not on top; roll: a further turn in the face's own plane."""
    if not FONT:
        FONT.append(bpy.data.fonts.load("<builtin>"))
    cu = bpy.data.curves.new("text", "FONT")
    cu.body = text
    cu.font = FONT[0]
    cu.size = size
    cu.space_character = spacing
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.extrude = depth / 2
    ob = bpy.data.objects.new("text", cu)
    if isinstance(rot, tuple):
        ob.location = (x, y, z)
        ob.rotation_euler = [math.radians(v) for v in rot]
    else:
        ob.location = (x, y, z + depth / 2)
        ob.rotation_euler = (0, 0, math.radians(rot))
    ob.rotation_euler.rotate_axis("Z", math.radians(roll))
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    return ob


# --- kamera: the top of a well-used black-paint rangefinder --------------------------------------------------
def kamera():
    studio(top="#17120e", bottom="#050403")
    random.seed(23)
    paint = worn("black-paint", "#0e0d0c", 0.0, 0.3, coat=0.0, edge="#b99257", edge_rough=0.32, edge_width=0.08,
                 edge_gain=9.0, edge_level=0.3, smudge=0.1, scratch=0.1, scratch_scale=0.8)
    chrome = worn("chrome", "#d3cec5", 1.0, 0.13, smudge=0.04, scratch=0.12, dust=0.2, dust_dist=0.08, seed=2)
    satin = worn("satin-chrome", "#c2bdb3", 1.0, 0.27, aniso=0.5, smudge=0.05, scratch=0.2, seed=3)
    vulcanite = worn("vulcanite", "#0b0a09", 0.0, 0.5, smudge=0.08, dust=0.4, dust_dist=0.15,
                     bump=("pebble", 10.0, 0.45), seed=4)
    vulcanite.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.3
    white = material("fill-white", "#ece5d3", roughness=0.55)
    red = material("fill-red", "#c0462c", roughness=0.5)
    window = glass("window")
    window.node_tree.nodes["Principled BSDF"].inputs["Thin Film Thickness"].default_value = 280
    coated = glass("coated")
    coated.node_tree.nodes["Principled BSDF"].inputs["Thin Film Thickness"].default_value = 420
    coated.node_tree.nodes["Principled BSDF"].inputs["IOR"].default_value = 1.62
    void = material("void", "#020202", roughness=0.6)
    finder = material("finder", "#1c2328", roughness=0.25)
    frosted = worn("frosted", "#77726a", 0.0, 0.5, coat=1.0, smudge=0.0, bump=("ribs", 4.0, 0.6))

    box("table", 0, 0, -2.0, 400, 400, 2.0, oiled_wood("table", dark="#170e08", light="#33200f", rough=0.55, grain=1.4))

    L, D = 13.8, 3.3
    upright("base", rrect(L, D, 1.5, 14), 0.0, 0.45, paint, bevel=0.12)
    upright("body", rrect(L - 0.2, D - 0.24, 1.38, 14), 0.42, 5.8, vulcanite, bevel=0.03)
    upright("top-plate", rrect(L, D, 1.5, 14), 6.15, 1.4, paint, bevel=0.3, res=5)
    T = 7.55                                                   # top of the plate

    # front of the top plate: viewfinder, frosted illumination window and rangefinder window
    fy = -D / 2
    for x, w, h, mat in ((-4.3, 2.3, 1.05, window), (-1.65, 1.7, 0.85, frosted), (4.5, 1.3, 0.9, window)):
        prism("win-frame", rrect(w + 0.26, h + 0.24, 0.15), 0.16, paint, (x, fy - 0.02, 6.85), axis=(0, -1, 0),
              bevel=0.05, hole=list(reversed(rrect(w, h, 0.08))))
        prism("win-back", rrect(w + 0.1, h + 0.1, 0.08), 0.04, finder, (x, fy + 0.02, 6.85), axis=(0, -1, 0))
        prism("win", rrect(w + 0.02, h + 0.02, 0.08), 0.03, mat, (x, fy - 0.06, 6.85), axis=(0, -1, 0))

    # the lens: mount, aperture ring, depth-of-field scale, focus ring with a tab, front barrel, coated glass
    lx, lz, ly = 0.35, 3.3, -D / 2 + 0.1

    def seg(name, y0, y1, r, mat, teeth=0, depth=0.0, bevel=0.06, hole=None):
        return prism(name, ring(r, 192, teeth, depth, 2.0), y1 - y0, mat, (lx, ly - (y0 + y1) / 2, lz),
                     axis=(0, -1, 0), bevel=bevel, hole=hole)

    seg("mount", 0.0, 0.32, 2.6, paint, bevel=0.06)
    seg("aperture", 0.32, 1.05, 2.42, paint, teeth=36, depth=0.07, bevel=0.07)
    seg("scale", 1.05, 1.6, 2.28, satin, bevel=0.04)
    seg("focus", 1.6, 2.8, 2.45, paint, teeth=72, depth=0.06, bevel=0.08)
    seg("barrel", 2.8, 3.75, 2.3, paint, bevel=0.14, hole=ring(1.9, 192))
    prism("bezel", ring(2.14, 192), 0.2, paint, (lx, ly - 3.72, lz), axis=(0, -1, 0), bevel=0.04,
          hole=ring(1.86, 192))
    # the coated front element, then a retaining ring, a second element and the iris inside the barrel
    def element(y_front, r, R, thick, mat):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=R, segments=128, ring_count=64, location=(lx, ly - y_front + R, lz))
        el = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=thick, vertices=128,
                                            location=(lx, ly - y_front + thick / 2, lz),
                                            rotation=(math.radians(90), 0, 0))
        cutter = bpy.context.active_object
        cutter.hide_render = True
        mod = el.modifiers.new("cut", "BOOLEAN")
        mod.object = cutter
        mod.operation = "INTERSECT"
        link(el, mat)

    element(3.7, 1.87, 4.2, 0.45, coated)
    prism("retainer", ring(1.9, 192), 0.12, void, (lx, ly - 3.2, lz), axis=(0, -1, 0), hole=ring(1.5, 192))
    element(2.95, 1.45, 2.6, 0.3, coated)
    prism("iris", ring(1.9, 192), 0.05, void, (lx, ly - 2.45, lz), axis=(0, -1, 0), hole=ring(0.62, 96))
    prism("back", ring(1.9, 96), 0.05, void, (lx, ly - 2.0, lz), axis=(0, -1, 0))
    # the maker's ring: white engraving round the bezel, read from the front
    legend = "1:2   f = 5 cm   No 1734281"
    a = math.radians(90 + len(legend) * 2.05)
    for ch in legend:
        if ch != " ":
            engrave(ch, lx + 2.0 * math.cos(a), ly - 3.83, lz + 2.0 * math.sin(a), 0.15, white,
                    rot=(90, 0, 0), roll=math.degrees(a) - 90)
        a -= math.radians(4.1)
    # depth-of-field ticks on the scale ring, the index on the mount, the white ticks of the aperture ring
    for k in range(-4, 5):
        a = math.radians(90 + 7 * k)
        r = 2.29
        wire("dof-tick", [[(lx + r * math.cos(a), ly - 1.1, lz + r * math.sin(a)),
                           (lx + r * math.cos(a), ly - (1.4 if k % 2 == 0 else 1.28), lz + r * math.sin(a))]],
             0.012, void, resolution=1)
    for k in range(-3, 4):
        a = math.radians(90 + 11 * k)
        r = 2.43
        wire("ap-tick", [[(lx + r * math.cos(a), ly - 0.55, lz + r * math.sin(a)),
                          (lx + r * math.cos(a), ly - 0.8, lz + r * math.sin(a))]], 0.014, white, resolution=1)
    a = math.radians(90)
    cyl("index", lx, ly - 0.16, lz + 2.6, 0.06, 0.03, red)
    # the focus tab, under the lens on its left
    ta = math.radians(-120)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.42, segments=48, ring_count=24,
                                         location=(lx + 2.55 * math.cos(ta), ly - 2.2, lz + 2.55 * math.sin(ta)))
    tab = bpy.context.active_object
    tab.scale = (1.0, 0.9, 0.55)
    tab.rotation_euler = (0, -ta, 0)
    bpy.ops.object.shade_smooth()
    link(tab, paint)

    # lens release button and self-timer lever on the front
    prism("release-btn", ring(0.34, 64), 0.25, chrome, (3.2, -D / 2 - 0.12, 4.9), axis=(0, -1, 0), bevel=0.06)
    prism("timer", rrect(1.5, 0.5, 0.24), 0.22, paint, (-3.6, -D / 2 - 0.1, 4.7), axis=(0, -1, 0), bevel=0.06,
          spin=-30)
    # strap lugs
    for sx in (-1, 1):
        prism("lug", ring(0.26, 48), 0.5, chrome, (sx * (L / 2 + 0.15), 0, 5.6), axis=(sx, 0, 0), bevel=0.06)

    # shutter speed dial: black paint, knurled skirt worn to brass, white engraved speeds, the sync speed red
    dx, dy = -3.7, 0.15
    upright("dial-collar", ring(1.02), T - 0.05, 0.2, paint, x=dx, y=dy, bevel=0.04)
    upright("dial", ring(1.24, 240, teeth=64, depth=0.07, sharp=2.0), T + 0.12, 0.55, paint, x=dx, y=dy, bevel=0.07)
    zt = T + 0.67
    speeds = ["B", "1", "2", "4", "8", "15", "30", "60", "125", "250", "500", "1000"]
    for k, sp in enumerate(speeds):
        a = math.radians(-100 + k * (360 / len(speeds)))
        r = 0.86
        engrave(sp, dx + r * math.cos(a), dy + r * math.sin(a), zt, 0.2 if len(sp) < 4 else 0.165,
                red if sp == "60" else white, rot=math.degrees(a) - 90)
    upright("dial-boss", ring(0.42), zt - 0.02, 0.06, paint, x=dx, y=dy, bevel=0.02)
    wire("dial-index", [[(dx, dy - 1.38, T + 0.002), (dx, dy - 1.58, T + 0.002)]], 0.02, white, resolution=1)

    # release button in the hub of the film advance lever, the lever lying along the back, its plastic tip
    rx, ry = -5.55, 0.15
    upright("hub", ring(0.66), T - 0.02, 0.2, paint, x=rx, y=ry, bevel=0.05)
    upright("hub-post", ring(0.5), T + 0.15, 0.6, paint, x=rx, y=ry, bevel=0.04)
    tipx, tipy = -1.75, 1.3
    ang = math.degrees(math.atan2(tipy - ry, tipx - rx))
    length = math.hypot(tipx - rx, tipy - ry)
    arm = turned(rrect(length + 0.9, 0.62, 0.3), ang, ((rx + tipx) / 2, (ry + tipy) / 2))
    upright("lever", arm, T + 0.72, 0.14, chrome, bevel=0.05)
    upright("lever-tip", ring(0.3), T + 0.72, 0.5, material("plastic", "#151413", roughness=0.4), x=tipx, y=tipy,
            bevel=0.12)
    upright("release-collar", ring(0.44, 160, teeth=28, depth=0.04), T + 0.86, 0.3, chrome, x=rx, y=ry,
            bevel=0.04)
    upright("release", ring(0.3), T + 1.12, 0.14, chrome, x=rx, y=ry, bevel=0.05)
    upright("release-hole", ring(0.09), T + 1.22, 0.05, void, x=rx, y=ry)
    # frame counter window
    upright("counter", ring(0.34), T - 0.02, 0.06, paint, x=-5.0, y=-1.0, bevel=0.02)
    upright("counter-dial", ring(0.26), T + 0.02, 0.04, void, x=-5.0, y=-1.0)
    upright("counter-glass", ring(0.27), T + 0.07, 0.04, window, x=-5.0, y=-1.0, bevel=0.015)

    # accessory shoe
    sx0 = 0.35
    upright("shoe", rrect(2.0, 1.95, 0.12), T - 0.02, 0.08, satin, x=sx0, bevel=0.025)
    for sy in (-1, 1):
        upright("rail", rrect(2.0, 0.34, 0.05), T + 0.06, 0.22, satin, x=sx0, y=sy * 0.78, bevel=0.03)
        upright("lip", rrect(2.0, 0.55, 0.05), T + 0.28, 0.06, satin, x=sx0, y=sy * 0.7, bevel=0.02)
    upright("spring", rrect(1.6, 0.9, 0.08), T + 0.06, 0.03, chrome, x=sx0)
    for sxx in (-0.7, 0.7):
        upright("shoe-screw", ring(0.08), T + 0.06, 0.03, chrome, x=sx0 + sxx)
        box("slot", sx0 + sxx, 0, T + 0.085, 0.14, 0.025, 0.01, void, rot=random.uniform(0, 180))

    # rewind knob with its folded crank
    kx, ky = 4.6, 0.15
    upright("rewind-collar", ring(1.0), T - 0.02, 0.22, paint, x=kx, y=ky, bevel=0.05)
    upright("rewind", ring(0.88, 200, teeth=40, depth=0.06, sharp=2.0), T + 0.2, 0.55, paint, x=kx, y=ky,
            bevel=0.06)
    upright("crank", turned(rrect(1.15, 0.4, 0.19), 35, (kx + 0.18, ky + 0.12)), T + 0.75, 0.1, paint, bevel=0.03)
    upright("crank-knob", ring(0.17), T + 0.85, 0.28, paint, x=kx + 0.18 + 0.38 * math.cos(math.radians(35)),
            y=ky + 0.12 + 0.38 * math.sin(math.radians(35)), bevel=0.07)

    # serial number on the top plate
    engrave("917342", 2.65, -0.95, T, 0.24, white, spacing=1.15)

    target = (0.0, -0.6, 4.6)
    lens((-28, -52, 31.5), target, focal=85, fstop=2.4, focus=(-3.2, -0.6, 7.6), shift=(-0.14, 0.09))
    softbox((30, 50, 42), target, 50, 25, level=1.1, spread=50)       # behind: the sheen across the top plate
    softbox((-60, 5, 50), target, 60, 60, level=1.3, spread=32)       # key from the left, a little behind
    softbox((-45, -58, 48), target, 14, 14, level=0.35, spread=30)    # a small one by the lens, for glints
    softbox((22, -48, 9), (lx, ly - 3.7, lz), 40, 16, level=0.5)     # a low card the front glass mirrors
    softbox((60, -45, 12), target, 60, 30, level=0.25, color=(0.85, 0.9, 1.0))   # cool fill, low right


PHOTO = {"kamera": kamera}


# --- miksebord: channel strips of an old mixing desk, seen low along the faders ------------------------------
def scribble(x, y, w, z, ink, seed):
    """A word or two in marker on the tape: loops advancing along x, letter heights at random."""
    rnd = random.Random(seed)
    lines, pts = [], []
    t, u, cx = 0.0, 0.0, x - w / 2
    hgt = 0.12
    while u < w:
        if int(t) != int(t - 0.08):
            hgt = rnd.choice((0.1, 0.12, 0.13, 0.22, 0.24))
        px = cx + u + 0.055 * math.cos(2 * math.pi * t)
        py = y + hgt * math.sin(2 * math.pi * t) * 0.9 + 0.02 * math.sin(t * 0.7)
        pts.append((px, py, z))
        t += 0.08
        u += 0.08 * 0.085
        if rnd.random() < 0.012 and len(pts) > 30:      # a gap between words
            lines.append(pts)
            pts = []
            u += 0.25
    if len(pts) > 2:
        lines.append(pts)
    wire("scribble", lines, 0.016, ink, resolution=1)


def miksebord():
    studio(top="#110e0b", bottom="#040303")
    random.seed(5)
    panel = worn("panel", "#2f2e2b", 0.0, 0.42, edge="#a4a097", edge_rough=0.35, edge_width=0.06, edge_level=0.3,
                 smudge=0.14, smudge_scale=0.5, scratch=0.12, dust=0.8, dust_dist=0.35, seed=1)
    silk = material("silk", "#e6dfcc", roughness=0.6)
    silk_red = material("silk-red", "#d0654a", roughness=0.6)
    void = material("void", "#040404", roughness=0.8)
    plastic = worn("knob", "#2a2927", 0.0, 0.38, smudge=0.15, dust=0.6, dust_dist=0.12, seed=2)
    capgrey = worn("fader-cap", "#4a4946", 0.0, 0.45, smudge=0.2, smudge_scale=0.3, dust=0.4, dust_dist=0.1, seed=3)
    capcream = worn("fader-cap-master", "#d8cfbb", 0.0, 0.45, smudge=0.2, smudge_scale=0.3, dust=0.4,
                    dust_dist=0.1, seed=4)
    caps = {k: worn("cap-" + k, c, 0.0, 0.4, smudge=0.12, seed=i) for i, (k, c) in enumerate(
        (("gain", "#b8452c"), ("hi", "#c9bfa6"), ("mid", "#6f9a8c"), ("lo", "#a07548"), ("aux", "#6f8fb5"),
         ("pan", "#d6ccb6")))}
    button = worn("button", "#c9c0aa", 0.0, 0.35, smudge=0.15, dust=0.3, dust_dist=0.08, seed=8)
    lit = material("lit", "#f0a040", roughness=0.3)
    lit.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = srgb("#ffad4a")
    lit.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 6.0
    led_red = material("led-red", "#ff3a20", roughness=0.2)
    led_red.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = srgb("#ff3a20")
    led_red.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 12.0
    led_off = material("led-off", "#3a0d08", roughness=0.2)
    tape = worn("tape", "#e3d7b8", 0.0, 0.75, smudge=0.05, bump=("noise", 6.0, 0.08), seed=9)
    ink = material("ink", "#1b1f2c", roughness=0.4)
    vinyl = worn("vinyl", "#151312", 0.0, 0.42, smudge=0.15, smudge_scale=0.4, bump=("pebble", 9.0, 0.15), seed=10)

    N, W = 12, 3.8
    x0 = -(N - 1) / 2 * W
    upright("chassis", rrect(N * W + 3.0, 64, 0.6), -4.0, 3.8, material("chassis", "#121110", roughness=0.5),
            y=2.0, bevel=0.3)
    upright("armrest", rrect(N * W + 6.0, 7.0, 3.0), -3.5, 3.6, vinyl, y=-31.5, bevel=1.4, res=6)

    def knob(x, y, cap, r=0.72, ticks=True):
        upright("skirt", ring(r * 1.3), 0.0, 0.16, plastic, x=x, y=y, bevel=0.05)
        upright("knob", ring(r, 240, teeth=24, depth=0.05, sharp=2.0), 0.14, 1.05, plastic, x=x, y=y, bevel=0.1)
        upright("cap", ring(r * 0.78), 1.16, 0.12, cap, x=x, y=y, bevel=0.05)
        a = math.radians(random.choice((random.uniform(-140, 140), 0.0, random.uniform(-60, 60))))
        b = math.radians(90) - a
        box("pointer", x + 0.25 * math.cos(b), y + 0.25 * math.sin(b), 1.27, 0.07, 0.42, 0.012, silk,
            rot=math.degrees(b) - 90)
        if ticks:
            lines = []
            for k in range(11):
                t = math.radians(90 + 150 - 30 * k)
                lines.append([(x + r * 1.45 * math.cos(t), y + r * 1.45 * math.sin(t), 0.012),
                              (x + r * 1.68 * math.cos(t), y + r * 1.68 * math.sin(t), 0.012)])
            wire("ticks", lines, 0.018, silk, resolution=1)

    db = ["10", "5", "0", "5", "10", "20", "30", "40", "60"]
    for i in range(N):
        x = x0 + i * W
        master = i == N - 1
        upright("strip", rrect(W - 0.06, 57.5, 0.15), -0.3, 0.3, panel, x=x, y=2.0, bevel=0.05)
        for sy in (-25.6, 29.6):
            upright("screw", ring(0.17), 0.0, 0.06, panel, x=x, y=sy, bevel=0.03)
            box("slot", x, sy, 0.05, 0.26, 0.05, 0.02, void, rot=random.uniform(0, 180))
        # fader: the slot, its scale and the cap
        upright("fader-slot", rrect(0.26, 11.5, 0.12), -0.05, 0.08, void, x=x + 0.25, y=-15.5)
        ticks = []
        for k, label in enumerate(db):
            ty = -10.3 - k * 1.3
            ticks.append([(x - 0.65, ty, 0.012), (x - 0.25, ty, 0.012)])
            engrave(label, x - 1.2, ty, 0.0, 0.32, silk_red if label == "0" else silk)
        wire("fader-ticks", ticks, 0.014, silk, resolution=1)
        level = -12.9 + random.gauss(0, 1.0) if not master else -12.0
        if i in (2, 7):
            level = -18.5 + random.uniform(-1, 1)
        fx, fy = x + 0.25, level
        upright("stem", rrect(0.16, 0.5, 0.05), -0.2, 0.6, void, x=fx, y=fy)
        upright("fader", rrect(1.45, 2.2, 0.2), 0.35, 0.8, capcream if master else capgrey, x=fx, y=fy,
                bevel=0.12)
        for dy in (-0.62, 0.62):
            upright("grip", rrect(1.45, 0.42, 0.18), 1.1, 0.25, capcream if master else capgrey, x=fx, y=fy + dy,
                    bevel=0.1)
        box("fader-line", fx, fy, 1.14, 1.1, 0.07, 0.012, silk_red if master else silk)
        # mute and solo, a couple held in and lit
        muted = i in (4, 9)
        upright("mute", rrect(1.5, 1.0, 0.15), 0.0, 0.32 if muted else 0.55, lit if muted else button, x=x,
                y=-6.8, bevel=0.1)
        upright("solo", rrect(1.5, 1.0, 0.15), 0.0, 0.55, button, x=x, y=-5.0, bevel=0.1)
        # pan, four auxes, four EQ bands, gain
        knob(x, -1.6, caps["pan"])
        for k in range(4):
            knob(x, 2.4 + k * 3.2, caps["aux"], r=0.62)
        for k, band in enumerate(("lo", "mid", "mid", "hi")):
            knob(x, 15.6 + k * 3.3, caps[band])
        knob(x, 28.6 - 1.2, caps["gain"])
        peak = random.random() < 0.25
        upright("led", ring(0.14), 0.0, 0.14, led_red if peak else led_off, x=x + 1.2, y=25.4, bevel=0.05)
        # silkscreened dividers between sections
        for ly_ in (-8.2, 0.6, 13.8):
            wire("rule", [[(x - W / 2 + 0.25, ly_, 0.012), (x + W / 2 - 0.25, ly_, 0.012)]], 0.012, silk,
                 resolution=1)

    # the masking-tape scribble strip along the front, written on by hand
    rnd = random.Random(3)
    tw, th = N * W - 1.0, 1.9
    edge = []
    for k in range(9):
        edge.append((tw / 2 + rnd.uniform(-0.08, 0.08), -th / 2 + th * k / 8))
    top = [(tw / 2 - tw * k / 40, th / 2 + rnd.uniform(-0.01, 0.01)) for k in range(1, 40)]
    left = [(-tw / 2 + rnd.uniform(-0.08, 0.08), th / 2 - th * k / 8) for k in range(9)]
    bottom = [(-tw / 2 + tw * k / 40, -th / 2 + rnd.uniform(-0.01, 0.01)) for k in range(1, 40)]
    upright("tape", edge + top + left + bottom, 0.0, 0.03, tape, x=0.25, y=-24.0)
    for i in range(N):
        if i in (5, 10):
            continue
        scribble(x0 + i * W + rnd.uniform(-0.2, 0.2), -24.0 + rnd.uniform(-0.15, 0.15), rnd.uniform(1.6, 2.8),
                 0.045, ink, seed=i + 40)

    target = (2.0, -6.0, 0.0)
    lens((-24, -58, 19), target, focal=50, fstop=2.0, focus=(-3.5, -15.0, 1.0), shift=(0.0, -0.05))
    softbox((5, 55, 45), target, 70, 30, level=1.3, spread=60)          # far and high: sheen along the panel
    softbox((-65, 5, 14), target, 40, 25, level=1.0, spread=40)          # raking from the left
    softbox((10, -60, 35), target, 60, 40, level=0.15, color=(0.85, 0.9, 1.0))


PHOTO["miksebord"] = miksebord


# --- hifi: the faceplate of a 1970s integrated amplifier, close up along the panel at a low angle -------------
def hifi_finish(m, brush=1.0, scuffs=0.0, spun=False, seed=0.0):
    """Add machining to a worn() metal: brush > 0 gives straight hairline brushing along world X (roughness
    streaks, a faint bump and an anisotropic tangent along X); spun gives concentric turning rings round the
    object's own Z axis instead; scuffs: a few dull, rubbed patches."""
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    g = Graph(nt)
    rl = p.inputs["Roughness"].links
    rgh = rl[0].from_socket if rl else p.inputs["Roughness"].default_value
    bump = g.n("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    if spun:
        tc = g.n("ShaderNodeTexCoord")
        flat = g.n("ShaderNodeVectorMath", operation="MULTIPLY")
        g.put(flat.inputs[0], tc.outputs["Object"])
        flat.inputs[1].default_value = (1.0, 1.0, 0.0)
        r = g.n("ShaderNodeVectorMath", operation="LENGTH")
        g.put(r.inputs[0], flat.outputs[0])
        rings = g.n("ShaderNodeTexNoise")
        cmb = g.n("ShaderNodeCombineXYZ")
        g.put(cmb.inputs[0], g.math("MULTIPLY", r.outputs["Value"], 60.0 * brush))
        g.put(cmb.inputs[1], g.math("MULTIPLY", r.outputs["Value"], 0.5))
        g.put(rings.inputs["Vector"], cmb.outputs[0])
        rings.inputs["Scale"].default_value = 1.5
        rings.inputs["Detail"].default_value = 4.0
        h = rings.outputs["Fac"]
        cross = g.n("ShaderNodeVectorMath", operation="CROSS_PRODUCT")
        cross.inputs[0].default_value = (0.0, 0.0, 1.0)
        g.put(cross.inputs[1], flat.outputs[0])
        tw = g.n("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD")
        g.put(tw.inputs[0], cross.outputs[0])
        tan = tw.outputs[0]
    else:
        fine = g.noise(g.pos(scale=(0.4 / brush, 90.0 * brush, 90.0 * brush)), 3.0, detail=6, rough=0.7)
        coarse = g.noise(g.pos(scale=(0.25 / brush, 12.0 * brush, 12.0 * brush)), 1.5, detail=4, rough=0.6)
        h = g.mix(0.55, fine, coarse)
        cmb = g.n("ShaderNodeCombineXYZ")
        cmb.inputs[0].default_value = 1.0
        tan = cmb.outputs[0]
    g.put(bump.inputs["Height"], h)
    rgh = g.math("ADD", rgh, g.mr(h, 0.3, 0.7, -0.07, 0.07), clamp=True)
    if scuffs:
        patch = None
        for k, a in enumerate((8, 31, -17)):
            v = g.pos(rot=a, scale=(0.25, 2.2, 2.2), offset=(seed * 3 + k * 7.3, k * 2.1, k * 1.3))
            s = g.mr(g.noise(v, 0.6, detail=5, rough=0.65), 0.66, 0.74)
            patch = s if patch is None else g.math("MAXIMUM", patch, s)
        rgh = g.math("ADD", rgh, g.math("MULTIPLY", patch, scuffs), clamp=True)
        col = p.inputs["Base Color"].links[0].from_socket if p.inputs["Base Color"].links else \
            p.inputs["Base Color"].default_value
        g.put(p.inputs["Base Color"], g.mix(g.math("MULTIPLY", patch, 0.35), col, srgb("#8d877d"), color=True))
    g.put(p.inputs["Roughness"], rgh)
    g.put(p.inputs["Normal"], bump.outputs["Normal"])
    g.put(p.inputs["Tangent"], tan)
    return m


def hifi_glow(name, color, glow, strength, centre=None, reach=1.0):
    """A lit surface; with centre, the light falls off over reach (cm) from that point, like a lamp behind it."""
    m = material(name, color, roughness=0.55)
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Emission Color"].default_value = srgb(glow)
    p.inputs["Emission Strength"].default_value = strength
    if centre:
        g = Graph(m.node_tree)
        d = g.n("ShaderNodeVectorMath", operation="DISTANCE")
        g.put(d.inputs[0], g.geo.outputs["Position"])
        d.inputs[1].default_value = centre
        g.put(p.inputs["Emission Strength"], g.mr(d.outputs["Value"], 0.0, reach, strength, strength * 0.2))
    return m


def hifi_wood(name, along="X", seed=0.0, **kw):
    """oiled_wood as real boards: the growth rings run round an axis along the grain, far off below the board, so
    every face of a slab, top and edge alike, shows long grain and not a cut through the bands."""
    m = oiled_wood(name, seed=seed, **kw)
    for nd in m.node_tree.nodes:
        if nd.bl_idname == "ShaderNodeTexWave":
            nd.wave_type = "RINGS"
            nd.rings_direction = along
            nd.inputs["Scale"].default_value = 0.5
        elif nd.bl_idname == "ShaderNodeVectorMath" and nd.operation == "MULTIPLY_ADD":
            nd.inputs[1].default_value = (0.0, 1.5, 1.5) if along == "X" else (1.5, 0.0, 1.5)
        elif nd.bl_idname == "ShaderNodeMapping":
            sc = nd.inputs["Scale"].default_value
            if along == "Y":
                nd.inputs["Scale"].default_value = (sc[1], sc[0], sc[2])
            if min(sc) < 0.1 and max(sc) > 0.2 and max(sc) < 1.0:     # the one that lays out the rings
                nd.inputs["Location"].default_value = (seed, seed * 3, 30.0 + seed)
    return m


def hifi():
    studio(top="#120e0b", bottom="#040303")
    random.seed(41)
    alu = hifi_finish(worn("hifi-panel", "#c4bdb0", 1.0, 0.36, aniso=0.5, smudge=0.05, smudge_scale=0.6,
                           scratch=0.2, scratch_scale=0.7, dust=0.5, dust_dist=0.25, seed=1),
                      scuffs=0.25, seed=1)
    knob_alu = hifi_finish(worn("hifi-knob", "#cfc9bf", 1.0, 0.2, aniso=0.9, edge="#efebe4", edge_metallic=1.0,
                                edge_rough=0.1, edge_width=0.06, edge_gain=9.0, edge_level=0.3, smudge=0.05,
                                smudge_scale=0.6, dust=0.4, dust_dist=0.08, seed=2), spun=True)
    chrome = worn("hifi-chrome", "#d6d1c8", 1.0, 0.12, smudge=0.05, scratch=0.15, dust=0.3, dust_dist=0.06, seed=3)
    fill = material("hifi-fill", "#141210", roughness=0.6)
    void = material("hifi-void", "#030303", roughness=0.8)
    shroud = material("hifi-shroud", "#0b0a09", roughness=0.7)
    ink = material("hifi-ink", "#1a1510", roughness=0.6)
    needle = material("hifi-needle", "#c13a1f", roughness=0.4)
    lamp = hifi_glow("hifi-lamp", "#e8a040", "#ff9a30", 14.0)
    pane = glass("hifi-glass")
    pane.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.04
    wood_top = hifi_wood("hifi-sleeve", "X", dark="#1e120a", light="#4a2c1a", rough=0.38, grain=2.6, seed=2)
    wood_side = hifi_wood("hifi-cheek", "Y", dark="#1e120a", light="#4a2c1a", rough=0.38, grain=2.6, seed=5)
    table = oiled_wood("hifi-table", dark="#140c07", light="#2c1b0e", rough=0.5, grain=1.0, seed=7)

    # the walnut sleeve round a 44 x 14 cm panel, on a dark table
    PW, PH, T = 44.0, 14.0, 1.8
    box("table", 0, 0, -4.0, 400, 400, 1.2, table)
    for sx in (-1, 1):
        for fy in (3.0, 28.0):
            cyl("foot", sx * 19.0, fy, -2.8, 1.4, 1.0, shroud, bevel=0.2)
    box("sleeve-top", 0, 15.6, PH, PW + 2 * T, 32.0, T, wood_top, bevel=0.25)
    box("sleeve-bottom", 0, 15.6, -T, PW + 2 * T, 32.0, T, wood_top, bevel=0.25)
    for sx in (-1, 1):
        box("sleeve-cheek", sx * (PW / 2 + T / 2), 15.6, -T, T, 32.0, PH + 2 * T, wood_side, bevel=0.25)
    # the panel, its face at y = 0, a little behind the front of the sleeve; the meter window cut through it
    mx, mz, mw, mh = 9.0, 10.0, 10.5, 4.4
    window = [(x + mx, y + mz - PH / 2) for x, y in reversed(rrect(mw, mh, 0.3))]
    prism("panel", rrect(PW - 0.1, PH - 0.1, 0.12), 0.8, alu, (0, 0.4, PH / 2), axis=(0, -1, 0), bevel=0.05,
          hole=window)
    box("chassis", 0, 17.0, 0.1, PW - 0.2, 27, PH - 0.3, shroud)

    def front(text, x, z, size, mat=fill, align="CENTER", spacing=1.1):
        engrave(text, x, -0.008, z, size, mat, rot=(90, 0, 0), depth=0.02, align=align, spacing=spacing)

    # the meter: the lit dial behind the window, a chrome bezel, glass
    dial = hifi_glow("hifi-dial", "#e6b04e", "#ffaa38", 1.7, centre=(mx, 0.9, mz - 2.0), reach=6.5)
    prism("bezel", rrect(mw + 0.5, mh + 0.5, 0.5), 0.22, chrome, (mx, -0.1, mz), axis=(0, -1, 0), bevel=0.08,
          hole=list(reversed(rrect(mw - 0.1, mh - 0.1, 0.28))))
    box("dial", mx, 0.95, mz - mh / 2 - 0.2, mw + 0.4, 0.1, mh + 0.4, dial)
    prism("meter-glass", rrect(mw - 0.05, mh - 0.05, 0.3), 0.12, pane, (mx, 0.15, mz), axis=(0, -1, 0))
    # the scale: an arc of ticks, the last stretch red, the needle resting a little left of zero
    cx, cz, R = mx, mz - 3.7, 4.7
    dy = 0.88
    arcs, red_arc = [], []
    vals = ["20", "10", "7", "5", "3", "0", "+3"]
    span = (140.0, 40.0)
    for k in range(41):
        a = math.radians(span[0] + (span[1] - span[0]) * k / 40)
        (red_arc if k >= 30 else arcs).append((cx + R * math.cos(a), dy, cz + R * math.sin(a)))
    wire("arc", [arcs], 0.03, ink, resolution=1)
    wire("arc-red", [red_arc], 0.07, needle, resolution=1)
    lines = []
    for k, v in enumerate(vals):
        a = math.radians(span[0] + (span[1] - span[0]) * k / 6)
        lines.append([(cx + R * math.cos(a), dy, cz + R * math.sin(a)),
                      (cx + (R + 0.35) * math.cos(a), dy, cz + (R + 0.35) * math.sin(a))])
        engrave(v, cx + (R + 0.65) * math.cos(a), dy + 0.01, cz + (R + 0.65) * math.sin(a), 0.42,
                needle if k >= 5 else ink, rot=(90, 0, 0), roll=math.degrees(a) - 90, depth=0.005)
    for k in range(25):
        a = math.radians(span[0] + (span[1] - span[0]) * k / 24)
        lines.append([(cx + R * math.cos(a), dy, cz + R * math.sin(a)),
                      (cx + (R + 0.18) * math.cos(a), dy, cz + (R + 0.18) * math.sin(a))])
    wire("scale", lines, 0.025, ink, resolution=1)
    engrave("VU", cx, dy + 0.01, cz + 2.6, 0.55, ink, rot=(90, 0, 0), depth=0.005)
    na = math.radians(104)
    wire("needle", [[(cx, 0.75, cz + 0.9), (cx + (R + 0.3) * math.cos(na), 0.75, cz + (R + 0.3) * math.sin(na))]],
         0.022, ink, resolution=1)
    front("SIGNAL LEVEL", mx, mz - mh / 2 - 0.65, 0.3)

    # the big knobs: fluted aluminium, spun faces, a black fill line for the pointer
    def big_knob(x, z, r, label, turn, scale=None):
        prism("knob-skirt", ring(r * 1.12, 192), 0.35, knob_alu, (x, -0.2, z), axis=(0, -1, 0),
              bevel=0.08)
        depth = r * 0.85
        prism("knob", ring(r, 320, teeth=36 if r > 2 else 30, depth=r * 0.045, sharp=2.0), depth, knob_alu,
              (x, -0.33 - depth / 2, z), axis=(0, -1, 0), bevel=min(0.22, r * 0.08))
        face_y = -0.33 - depth
        a = math.radians(90 - turn)
        cutline = turned(rrect(r * 0.6, 0.14, 0.06), math.degrees(a), (0, 0))
        prism("pointer", cutline, 0.03, fill,
              (x + r * 0.5 * math.cos(a), face_y - 0.005, z + r * 0.5 * math.sin(a)), axis=(0, -1, 0))
        tl = []
        for k in range(11):
            t = math.radians(90 + 135 - 27 * k)
            r0, r1 = r * 1.22, r * (1.34 if k % 5 else 1.42)
            tl.append([(x + r0 * math.cos(t), -0.006, z + r0 * math.sin(t)),
                       (x + r1 * math.cos(t), -0.006, z + r1 * math.sin(t))])
            if scale:
                engrave(scale[k] if k < len(scale) else "", x + r * 1.62 * math.cos(t), -0.008,
                        z + r * 1.62 * math.sin(t), 0.26, fill, rot=(90, 0, 0), depth=0.02)
        wire("knob-ticks", tl, 0.022, fill, resolution=1)
        front(label, x, z - r * 1.7 - 0.2, 0.34)

    kz = 6.0
    big_knob(15.0, kz, 2.7, "VOLUME", 38, scale=[str(v) for v in range(0, 11)])
    big_knob(4.6, kz, 2.1, "BALANCE", 2)
    big_knob(-11.0, kz, 1.75, "BASS", -12)
    big_knob(-16.6, kz, 1.75, "TREBLE", 24)
    front("L", 4.6 - 3.3, kz + 2.0, 0.3)
    front("R", 4.6 + 3.3, kz + 2.0, 0.3)

    # a row of chunky lever switches in chrome escutcheons
    def lever(x, z, up, top, bottom):
        prism("escutcheon", rrect(1.0, 1.9, 0.18), 0.16, chrome, (x, -0.06, z), axis=(0, -1, 0), bevel=0.05)
        prism("slot", rrect(0.62, 1.2, 0.12), 0.03, void, (x, -0.15, z), axis=(0, -1, 0))
        tilt = math.radians(28 if up else -28)
        ax = Vector((0, -math.cos(tilt), math.sin(tilt)))
        L = 2.1
        c = Vector((x, -0.1, z)) + ax * (L / 2)
        prism("lever", rrect(0.62, 0.36, 0.17), L, chrome, tuple(c), axis=tuple(ax), bevel=0.12, res=4)
        front(top, x, z + 1.55, 0.24)
        front(bottom, x, z - 1.55, 0.24)

    for i, (name, up) in enumerate((("LOUDNESS", True), ("LOW FILTER", False), ("HIGH FILTER", False),
                                    ("MONO", False), ("TAPE MON", True))):
        lever(-6.2 + i * 1.9, kz, up, name if i % 2 == 0 else "", "" if i % 2 == 0 else name)

    # the power switch: a chrome bat in a hex nut, the pilot lamp beside it, a headphone socket
    px, pz = -19.6, kz
    prism("nut", ring(0.55, 6), 0.3, chrome, (px, -0.15, pz), axis=(0, -1, 0), bevel=0.04, spin=30)
    tilt = math.radians(25)
    ax = Vector((0, -math.cos(tilt), math.sin(tilt)))
    prism("bat", ring(0.2, 48), 1.9, chrome, tuple(Vector((px, -0.3, pz)) + ax * 0.95), axis=tuple(ax), bevel=0.06)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.27, segments=48, ring_count=24,
                                         location=tuple(Vector((px, -0.3, pz)) + ax * 1.95))
    bpy.ops.object.shade_smooth()
    link(bpy.context.active_object, chrome)
    front("POWER", px, pz - 1.9, 0.3)
    front("ON", px, pz + 1.3, 0.24)
    prism("lamp-rim", ring(0.42, 96), 0.25, chrome, (px, -0.12, pz + 4.4), axis=(0, -1, 0), bevel=0.06,
          hole=list(reversed(ring(0.27, 96))))
    prism("lamp", ring(0.3, 96), 0.3, lamp, (px, -0.1, pz + 4.4), axis=(0, -1, 0), bevel=0.1)
    prism("phones", ring(0.55, 96), 0.25, chrome, (px + 4.2, -0.12, 10.6), axis=(0, -1, 0), bevel=0.06,
          hole=list(reversed(ring(0.22, 64))))
    prism("phones-hole", ring(0.25, 64), 0.05, void, (px + 4.2, 0.02, 10.6), axis=(0, -1, 0))
    front("PHONES", px + 4.2, 9.5, 0.26)

    # the maker's line along the top of the panel, and the screws that hold the panel
    front("STEREO  INTEGRATED  AMPLIFIER", -7.0, 12.4, 0.42, spacing=1.25)
    front("MODEL  740", -7.0, 11.5, 0.3, spacing=1.2)
    for sx in (-1, 1):
        for sz in (0.7, PH - 0.7):
            prism("screw", ring(0.22, 48), 0.08, chrome, (sx * (PW / 2 - 0.8), -0.04, sz), axis=(0, -1, 0),
                  bevel=0.03)
            box("slot", sx * (PW / 2 - 0.8), -0.12, sz - 0.03, 0.36, 0.04, 0.06, void,
                rot=0).rotation_euler[1] = math.radians(random.uniform(0, 180))

    target = (-4.0, 0.0, 6.0)
    lens((44, -24, 10), target, focal=55, fstop=3.2, focus=(13.5, -2.5, 7.0), shift=(-0.02, 0.08))
    softbox((-50, -70, 25), (6, 0, 6), 160, 70, level=0.3, spread=90)      # what the panel mirrors: a sheen
    softbox((-20, 10, 60), (6, 0, 6), 50, 30, level=0.5, spread=35)        # raking from above and behind
    softbox((50, -40, 35), target, 20, 20, level=0.25, spread=40)          # small, by the lens, for glints
    softbox((60, -10, 2), target, 40, 15, level=0.12, color=(0.85, 0.9, 1.0))


PHOTO["hifi"] = hifi


# --- skrivebord: the corner of a stitched leather desk pad on an oiled walnut desk ----------------------------
# The pad's visible corner is at the origin: the pad lies at x <= 0, y >= 0, its front edge along y = 0 and its
# right edge along x = 0. Its height is one function of (x, y) (skrivebord_top), so the stitches and the things
# lying on it sit where the leather is, the lifted corner included.
SKRIVEBORD = dict(rc=1.6, stitch=0.95, pitch=0.42, field=0.42, border=0.52, lift=1.0, crease=4.5, crease_ang=139.0)


def skrivebord_inward(x, y):
    """Distance from (x, y) in to the pad's outline: the two edges and the rounded corner between them."""
    rc = SKRIVEBORD["rc"]
    qx, qy = x + rc, rc - y
    return rc - math.hypot(max(qx, 0.0), max(qy, 0.0)) - min(max(qx, qy), 0.0)


def skrivebord_lift(x, y):
    """How far the corner has curled up off the desk: nothing behind a crease line across it, then rising
    towards the tip, a little faster at the very tip, with a hand-pressed wave in the front edge."""
    s = SKRIVEBORD
    a = math.radians(s["crease_ang"])
    t = (s["crease"] - (x * math.cos(a) + y * math.sin(a))) / s["crease"]
    t += 0.04 * math.sin(x * 0.9) * max(0.0, 1.0 - y / 3.0)
    if t <= 0:
        return 0.0
    w = 0.015                                    # how soft the crease is: a soft knee, not a fold
    k = w * math.log1p(math.exp(min(t / w, 50.0))) - w * math.log(2.0) if t < 0.5 else t
    return s["lift"] * (0.45 * k + 0.55 * t * t)


def skrivebord_top(x, y):
    """Height of the leather's upper face at (x, y): a padded border, a slightly lower field inside it, the
    half-round rolled edge, the curled corner."""
    s = SKRIVEBORD
    d = skrivebord_inward(x, y)
    th = s["border"] + (s["field"] - s["border"]) * min(max((d - 1.8) / 0.7, 0.0), 1.0) ** 2 * (
        3 - 2 * min(max((d - 1.8) / 0.7, 0.0), 1.0))
    rho = s["border"] / 2
    roll = math.sqrt(max(0.0, 1.0 - ((rho - d) / rho) ** 2)) if d < rho else 1.0
    return skrivebord_lift(x, y) + s["border"] / 2 + (th - s["border"] / 2) * roll


def skrivebord_offsets(span):
    """Grid lines measured in from an edge: dense through the rolled edge, finer near the stitching and the
    crease, coarse far inside."""
    rc = SKRIVEBORD["rc"]
    o = [0.26 * (1 - math.cos(math.pi / 2 * k / 14)) for k in range(15)]          # 0 .. 0.26, cosine-dense
    o += [0.26 + 0.04 * k for k in range(1, 9)]                                    # .. 0.58
    o += [0.58 + (rc - 0.58) * k / 8 for k in range(1, 9)]                          # .. rc
    v = rc
    while v < 16.0:
        v += 0.18
        o.append(v)
    while v < span:
        v = min(v * 1.12, span)
        o.append(v)
    return o


def skrivebord_pad(mat, span_x=95.0, span_y=70.0):
    """The pad as a closed slab: an upper face over a structured grid (its corner square mapped concentrically
    onto the rounded corner, so rows run parallel to the outline right round it) and a lower face, joined along
    the outline where both meet halfway up the rolled edge."""
    rc = SKRIVEBORD["rc"]
    ox, oy = skrivebord_offsets(span_x), skrivebord_offsets(span_y)
    xs = [-v for v in reversed(ox)]                       # -span .. 0
    ys = oy                                               # 0 .. span
    nx, ny = len(xs), len(ys)

    def place(x, y):
        a, b = x + rc, rc - y                              # outward from the corner's centre
        if a > 1e-9 and b > 1e-9:
            if a >= b:
                R, phi = a, math.pi / 4 * b / a
            else:
                R, phi = b, math.pi / 2 - math.pi / 4 * a / b
            x, y = -rc + R * math.cos(phi), rc - R * math.sin(phi)
        return x, y

    verts, faces = [], []
    for low in (False, True):
        base = len(verts)
        for j in range(ny):
            for i in range(nx):
                x, y = place(xs[i], ys[j])
                if low:
                    d = skrivebord_inward(x, y)
                    rho = SKRIVEBORD["border"] / 2
                    roll = math.sqrt(max(0.0, 1.0 - ((rho - d) / rho) ** 2)) if d < rho else 1.0
                    z = skrivebord_lift(x, y) + rho * (1 - roll) + 0.003 * roll
                else:
                    z = skrivebord_top(x, y)
                verts.append((x, y, z))
        for j in range(ny - 1):
            for i in range(nx - 1):
                q = (base + j * nx + i, base + j * nx + i + 1, base + (j + 1) * nx + i + 1, base + (j + 1) * nx + i)
                faces.append(q if not low else tuple(reversed(q)))
    me = bpy.data.meshes.new("pad")
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new("pad", me)
    scene.collection.objects.link(ob)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)   # the two faces meet along the outline
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    return link(ob, mat)


def skrivebord_leather(name, color="#5a140d", dark="#1e0604", seed=0.0):
    """Full-grain leather on the pad: pebbled grain whose valleys hold dye, a few longer tumble creases,
    pores; darker and burnished on the rolled edge where hands rest; a creaser's groove with the stitch
    holes punched along it; the crease where the corner has bent."""
    s = SKRIVEBORD
    m = material(name, color, roughness=0.5, coat=0.06)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Coat Roughness"].default_value = 0.4
    p.inputs["Sheen Weight"].default_value = 0.05
    p.inputs["Sheen Roughness"].default_value = 0.35
    p.inputs["Sheen Tint"].default_value = srgb("#d9a07a")
    g = Graph(nt)
    sep = g.n("ShaderNodeSeparateXYZ")
    g.put(sep.inputs[0], g.geo.outputs["Position"])
    x, y = sep.outputs["X"], sep.outputs["Y"]
    rc = s["rc"]
    # distance in from the outline (the rounded-box distance, corner centre at (-rc, rc))
    qx = g.math("ADD", x, rc)
    qy = g.math("SUBTRACT", rc, y)
    cl = g.n("ShaderNodeCombineXYZ")
    g.put(cl.inputs[0], g.math("MAXIMUM", qx, 0.0))
    g.put(cl.inputs[1], g.math("MAXIMUM", qy, 0.0))
    ln = g.n("ShaderNodeVectorMath", operation="LENGTH")
    g.put(ln.inputs[0], cl.outputs[0])
    d = g.math("SUBTRACT", g.math("SUBTRACT", rc, ln.outputs["Value"]),
               g.math("MINIMUM", g.math("MAXIMUM", qx, qy), 0.0))
    # arc length along the stitch line: the front edge, round the corner, up the right edge
    rp = rc - s["stitch"]
    theta = g.math("ARCTAN2", qx, qy)
    u_arc = g.math("MULTIPLY", theta, rp)
    u_right = g.math("ADD", y, rp * math.pi / 2 - rc)
    u = g.mix(g.math("LESS_THAN", qy, 0.0), u_arc, u_right)
    u = g.mix(g.math("LESS_THAN", qx, 0.0), u, g.math("ADD", x, rc))
    phase = g.math("FRACT", g.math("DIVIDE", u, s["pitch"]))
    along = g.math("MULTIPLY", g.math("MINIMUM", phase, g.math("SUBTRACT", 1.0, phase)), s["pitch"])
    across = g.math("SUBTRACT", d, s["stitch"])
    r2 = g.math("ADD", g.math("MULTIPLY", along, along), g.math("MULTIPLY", across, across))
    hole = g.math("EXPONENT", g.math("MULTIPLY", r2, -1.0 / 0.055 ** 2))
    groove = g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", across, across), -1.0 / 0.07 ** 2))
    # a second, fainter creased line just inside the stitching, as a border crease
    across2 = g.math("SUBTRACT", d, s["stitch"] + 0.5)
    line2 = g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", across2, across2), -1.0 / 0.035 ** 2))

    pos = g.pos(offset=(seed * 3.1, seed * 1.7, 0))
    # grain: pebbles between creased cell walls, the cells warped so they are not a honeycomb
    warp = g.n("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    wn = g.n("ShaderNodeTexNoise")
    g.put(wn.inputs["Vector"], pos)
    wn.inputs["Scale"].default_value = 3.0
    wn.inputs["Detail"].default_value = 3.0
    g.put(warp.inputs[0], wn.outputs["Color"])
    warp.inputs[1].default_value = (0.12, 0.12, 0.12)
    g.put(warp.inputs[2], pos)
    vor = g.n("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
    g.put(vor.inputs["Vector"], warp.outputs[0])
    vor.inputs["Scale"].default_value = 8.0
    vor.inputs["Randomness"].default_value = 1.0
    cells = g.mr(vor.outputs["Distance"], 0.0, 0.16)                 # 0 in the walls, 1 on the pebbles
    vor2 = g.n("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
    g.put(vor2.inputs["Vector"], warp.outputs[0])
    vor2.inputs["Scale"].default_value = 3.2
    walls2 = g.mr(vor2.outputs["Distance"], 0.0, 0.05)              # sparser, deeper creases
    tumble = g.mr(g.math("ABSOLUTE", g.math("SUBTRACT", g.noise(pos, 0.9, detail=4, rough=0.6, distortion=0.4),
                                            0.5)), 0.0, 0.025)     # long wandering creases
    pores = g.mr(g.noise(pos, 70.0, detail=1), 0.62, 0.7)
    grain = g.math("MULTIPLY", g.math("MULTIPLY", cells, g.math("ADD", g.math("MULTIPLY", walls2, 0.5), 0.5)),
                   g.math("ADD", g.math("MULTIPLY", tumble, 0.4), 0.6))
    grain = g.math("SUBTRACT", grain, g.math("MULTIPLY", pores, 0.15))

    # the corner's crease: a line across it, with fine wrinkles running along it
    a = math.radians(s["crease_ang"])
    lc = g.math("SUBTRACT", g.math("ADD", g.math("MULTIPLY", x, math.cos(a)), g.math("MULTIPLY", y, math.sin(a))),
                s["crease"])
    lc = g.math("ADD", lc, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(g.pos(scale=(0.6, 0.6, 0.6)), 1.0, 3), 0.5),
                                  0.5))                       # a wandering line, not a ruled one
    crease = g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", lc, lc), -1.0 / 0.18 ** 2))
    lcr = g.math("SUBTRACT", lc, 0.22)
    ridge = g.math("EXPONENT", g.math("MULTIPLY", g.math("MULTIPLY", lcr, lcr), -1.0 / 0.16 ** 2))
    wr = g.noise(g.pos(rot=s["crease_ang"], scale=(1.0, 9.0, 1.0)), 2.5, detail=2)
    crease = g.math("MULTIPLY", crease, g.mr(wr, 0.3, 0.7, 0.4, 1.0))

    # hands: the rolled edge darkened and burnished, a broad patch of the front edge where a wrist rests
    edge = g.mr(d, 0.15, 1.3)                                       # 0 on the rolled edge, 1 inside
    rest = g.math("MULTIPLY", g.mr(d, 0.0, 9.0), 1.0)
    wrist = g.math("MULTIPLY", g.mr(g.math("ABSOLUTE", g.math("ADD", x, 14.0)), 9.0, 2.0),
                   g.math("SUBTRACT", 1.0, rest))
    mottle = g.noise(g.pos(scale=(0.25, 0.25, 0.25), offset=(seed, 0, 0)), 1.0, detail=5, rough=0.6)
    tone = g.mr(mottle, 0.3, 0.7, 0.78, 1.12)
    base = g.mix(g.math("MULTIPLY", g.math("SUBTRACT", 1.0, edge), 0.85), srgb(color), srgb(dark), color=True)
    base = g.mix(g.math("MULTIPLY", wrist, 0.35), base, srgb(dark), color=True)
    tint = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    g.put(next(t for t in tint.inputs if t.name == "Factor" and t.type == "VALUE"), 1.0)
    g.put(next(t for t in tint.inputs if t.name == "A" and t.type == "RGBA"), base)
    cmb = g.n("ShaderNodeCombineXYZ")
    valley = g.math("ADD", g.math("MULTIPLY", grain, 0.35), 0.65)   # dye pooled in the grain's valleys
    for i in range(3):
        g.put(cmb.inputs[i], g.math("MULTIPLY", tone, valley))
    g.put(next(t for t in tint.inputs if t.name == "B" and t.type == "RGBA"), cmb.outputs[0])
    col = next(t for t in tint.outputs if t.type == "RGBA")
    col = g.mix(g.math("MULTIPLY", g.math("ADD", g.math("MULTIPLY", groove, 0.5), hole), 0.75), col, srgb("#120403"), color=True)
    col = g.mix(g.math("MULTIPLY", crease, 0.75), col, srgb("#220a07"), color=True)
    g.put(p.inputs["Base Color"], col)

    smear = g.noise(g.pos(scale=(0.5, 0.5, 0.5), offset=(seed, 3, 0)), 0.8, detail=6, rough=0.62)
    rgh = g.mr(smear, 0.3, 0.72, 0.4, 0.58)
    rgh = g.mix(g.math("SUBTRACT", 1.0, edge), rgh, 0.5)            # burnished edge
    rgh = g.mix(g.math("MULTIPLY", wrist, 0.6), rgh, 0.32)
    rgh = g.math("ADD", rgh, g.math("MULTIPLY", g.math("SUBTRACT", 1.0, cells), 0.1))   # dull valleys
    rgh = g.math("ADD", rgh, g.math("MULTIPLY", crease, 0.12), clamp=True)
    g.put(p.inputs["Roughness"], rgh)

    h = g.math("MULTIPLY", grain, 0.013)
    h = g.math("SUBTRACT", h, g.math("MULTIPLY", groove, 0.03))
    h = g.math("SUBTRACT", h, g.math("MULTIPLY", hole, 0.05))
    h = g.math("SUBTRACT", h, g.math("MULTIPLY", line2, 0.012))
    h = g.math("ADD", g.math("SUBTRACT", h, g.math("MULTIPLY", crease, 0.06)), g.math("MULTIPLY", ridge, 0.03))
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 1.0
    b.inputs["Distance"].default_value = 1.0
    g.put(b.inputs["Height"], h)
    g.put(p.inputs["Normal"], b.outputs["Normal"])
    return m


def skrivebord_thread(name="thread"):
    """Waxed linen thread: cream, a little glossy from the wax, the twist showing as fine diagonal ridges."""
    m = material(name, "#e4d6b2", roughness=0.42, coat=0.0)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Sheen Weight"].default_value = 0.3
    g = Graph(nt)
    wave = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL")
    g.put(wave.inputs["Vector"], g.geo.outputs["Position"])
    wave.inputs["Scale"].default_value = 9.0
    wave.inputs["Distortion"].default_value = 0.5
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.5
    g.put(b.inputs["Height"], wave.outputs["Fac"])
    g.put(p.inputs["Normal"], b.outputs["Normal"])
    dirt = g.noise(g.pos(scale=(0.4, 0.4, 0.4)), 1.0, detail=4)
    g.put(p.inputs["Base Color"], g.mix(g.mr(dirt, 0.4, 0.7, 0.0, 0.5), srgb("#e4d6b2"), srgb("#b59f78"),
                                        color=True))
    return m


def skrivebord_stitches(mat, x_from=-95.0, y_to=70.0):
    """Saddle stitches along the stitch line: one short slanted length of thread between each pair of holes,
    arched a hair above the leather and sunk into it at both ends."""
    s = SKRIVEBORD
    rc, rp, P = s["rc"], s["rc"] - s["stitch"], s["pitch"]
    arc = rp * math.pi / 2

    def at(u):
        """Point and direction on the stitch line at arc length u (0 where the front edge meets the corner)."""
        if u < 0:
            return (-rc + u, s["stitch"]), (1.0, 0.0)
        if u > arc:
            return (-rc + rp, rc + u - arc), (0.0, 1.0)
        t = u / rp
        return (-rc + rp * math.sin(t), rc - rp * math.cos(t)), (math.cos(t), math.sin(t))

    lines = []
    k0, k1 = int(x_from / P) - 1, int((y_to + arc) / P) + 1
    rnd = random.Random(12)
    slant = math.radians(12)
    for k in range(k0, k1):
        u = (k + 0.5) * P
        (cx, cy), (tx, ty) = at(u)
        if cx < x_from or cy > y_to:
            continue
        ca, sa = math.cos(slant), math.sin(slant)
        dx, dy = tx * ca - ty * sa, tx * sa + ty * ca          # turned towards the pad's inside
        half = P * 0.45 + rnd.uniform(-0.012, 0.012)
        lift_k = 0.06 + rnd.uniform(-0.01, 0.01)
        pts = []
        for i in range(7):
            f = -1 + 2 * i / 6
            x, y = cx + dx * half * f, cy + dy * half * f
            z = skrivebord_top(x, y) - 0.02 + lift_k * (1 - f * f) ** 0.6 - 0.04 * f ** 8
            pts.append((x, y, z))
        lines.append(pts)
    ob = wire("stitches", lines, 0.04, mat, resolution=3)
    ob.data.splines.foreach_set("use_smooth", [True] * len(ob.data.splines))
    return ob


def skrivebord_lathe(name, profile, mat, at, yaw, roll=0.0, pitch=0.0, segs=128, sharp=28):
    """A turned part: profile is (t, r) along the axis from t = 0, revolved segs times; it is laid along +X,
    turned roll about its own axis, tipped pitch, yawed about Z and moved to at."""
    verts, faces = [], []
    n = len(profile)
    for j in range(segs):
        a = 2 * math.pi * j / segs
        for t, r in profile:
            verts.append((t, r * math.cos(a), r * math.sin(a)))
    for j in range(segs):
        j2 = (j + 1) % segs
        for i in range(n - 1):
            faces.append((j * n + i, j * n + i + 1, j2 * n + i + 1, j2 * n + i))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)        # close the ends where r = 0
    bm.to_mesh(me)
    bm.free()
    ob.rotation_euler = (math.radians(roll), math.radians(pitch), math.radians(yaw))
    ob.location = at
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(sharp))
    ob.select_set(False)
    return link(ob, mat)


def skrivebord_round(pts, r=0.03, n=4):
    """Round the corners of a (t, r) profile with small arcs, so steps catch a thin highlight."""
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = Vector(pts[i - 1]), Vector(pts[i]), Vector(pts[i + 1])
        a, b = (p0 - p1), (p2 - p1)
        rr = min(r, a.length / 2.2, b.length / 2.2)
        A, B = p1 + a.normalized() * rr, p1 + b.normalized() * rr
        for k in range(n + 1):
            f = k / n
            q = A * (1 - f) ** 2 + p1 * 2 * f * (1 - f) + B * f * f
            out.append((q.x, q.y))
    out.append(pts[-1])
    return out


def skrivebord_pen(x, y, yaw, resin, brass, brass_worn, lift=0.0):
    """A capped fountain pen: a dark resin barrel with a rounded blind cap, a brass cap with two bands, a
    domed finial and a clip ending in a ball."""
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = 0.66                                                # the cap: the pen rests on it
    z0 = skrivebord_top(x + 7 * c, y + 7 * s_)
    body = skrivebord_round([(0.0, 0.0), (0.0, 0.3), (0.12, 0.47), (0.45, 0.55), (0.9, 0.57), (0.92, 0.6),
                             (6.6, 0.62), (6.62, 0.6), (6.9, 0.6), (6.9, 0.0)], r=0.06)
    body = [(0.0, 0.0)] + [(t, r) for t, r in body[1:-1]] + [(6.9, 0.0)]
    ax = (x, y, z0 + R + 0.005 + lift)
    tilt = -math.degrees(math.atan2(R - 0.62, 7.0))
    skrivebord_lathe("pen-body", body, resin, ax, yaw, pitch=tilt)
    cap = skrivebord_round([(6.62, 0.0), (6.62, 0.63), (6.75, R), (7.15, R), (7.17, 0.69), (7.55, 0.69),
                            (7.57, R), (13.2, 0.63), (13.25, 0.6), (13.5, 0.6), (13.52, 0.52), (13.7, 0.5),
                            (13.82, 0.42), (13.9, 0.3), (13.94, 0.0)], r=0.025)
    cap = [(6.62, 0.0)] + cap[1:-1] + [(13.94, 0.0)]
    skrivebord_lathe("pen-cap", cap, brass, ax, yaw, pitch=tilt)
    for t0 in (7.17, 13.25):
        band = skrivebord_round([(t0, 0.0), (t0, 0.695 if t0 < 10 else 0.62), (t0 + 0.06, 0.7 if t0 < 10 else
                                 0.625), (t0 + 0.32, 0.7 if t0 < 10 else 0.625), (t0 + 0.38, 0.695 if t0 < 10
                                 else 0.62), (t0 + 0.38, 0.0)], r=0.02)
        skrivebord_lathe("pen-band", band, brass_worn, ax, yaw, pitch=tilt)
    # the clip: a strip along the cap's top-left, standing off it, with a ball at its free end
    roll = 50.0
    cr = math.radians(roll + 90)
    pts = []
    for i in range(13):
        t = 13.3 - 5.6 * i / 12
        off = 0.69 + 0.1 + 0.05 * math.sin(math.pi * i / 12) - (0.08 if i == 0 else 0.0)
        pts.append((t, off))
    lines = [[(t, o * math.cos(cr), o * math.sin(cr)) for t, o in pts]]
    clip = wire("pen-clip", lines, 0.075, brass)
    clip.data.bevel_resolution = 4
    clip.scale = (1.0, 1.0, 1.0)
    clip.rotation_euler = (0, math.radians(tilt), math.radians(yaw))
    clip.location = ax
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.13, segments=48, ring_count=24,
                                         location=(7.75, 0.86 * math.cos(cr), 0.86 * math.sin(cr)))
    ball = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    link(ball, brass)
    ball.parent = clip
    clip.data.splines[0].use_smooth = True


def skrivebord_hand(lines, ink, seed, to3d):
    """Handwriting: for each (x, y, width) a line of joined loops advancing along x, letters at random heights,
    ascenders and descenders now and then, gaps between words; to3d puts a point of the page in space."""
    rnd = random.Random(seed)
    strokes = []
    for (x, y, w) in lines:
        pts = []
        t, u = 0.0, 0.0
        hgt, lean = 0.14, 0.04
        while u < w:
            if int(t) != int(t - 0.06):
                hgt = rnd.choice((0.17, 0.19, 0.2, 0.21, 0.22, 0.42, 0.45, -0.32))
                lean = rnd.uniform(0.02, 0.06)
            s = math.sin(2 * math.pi * t)
            hh = hgt if hgt > 0 or s < 0 else 0.2
            py = y + abs(hh) * (s * 0.5 + 0.5 if hh > 0 else s * 0.5) + 0.015 * math.sin(t * 0.4)
            px = x + u + 0.09 * math.cos(2 * math.pi * t) + lean * (py - y) / 0.2
            pts.append(to3d(px, py))
            t += 0.06
            u += 0.06 * 0.21
            if rnd.random() < 0.02 and len(pts) > 40:
                strokes.append(pts)
                pts = []
                u += 0.38
        if len(pts) > 2:
            strokes.append(pts)
    return wire("hand", strokes, 0.013, ink, resolution=1)


def skrivebord_paper(x, y, yaw, paper, ink):
    """A sheet folded once and opened again: the near half flat on the leather, the fold, the far half
    springing up off it at a shallow angle, its free corner curling; a letter in ink across both halves."""
    w, half = 10.0, 7.0
    fr, open_ = 0.1, math.radians(8)
    prof = [(half * k / 40, 0.0) for k in range(41)]     # (y, z) across the sheet, from the near edge
    for k in range(1, 9):                                  # the fold: a tight bend
        a = open_ * k / 8
        prof.append((half + fr * math.sin(a), fr * (1 - math.cos(a))))
    v0, z0 = prof[-1]
    for k in range(1, 41):                                 # the far half, its free edge sagging back a little
        f = k / 40
        L = half * f
        prof.append((v0 + L * math.cos(open_), z0 + L * math.sin(open_) * (1 - 0.18 * f * f)))
    arc = [0.0]                                            # distance along the sheet to each profile point
    for (y0, z0_), (y1, z1) in zip(prof, prof[1:]):
        arc.append(arc[-1] + math.hypot(y1 - y0, z1 - z0_))

    def surface(u, s):
        """Point of the sheet's upper face at u across (from its left edge) and s along it."""
        s = min(max(s, 0.0), arc[-1])
        k = next((i for i in range(1, len(arc)) if arc[i] >= s), len(arc) - 1)
        f = (s - arc[k - 1]) / max(arc[k] - arc[k - 1], 1e-9)
        v = prof[k - 1][0] + (prof[k][0] - prof[k - 1][0]) * f
        z = prof[k - 1][1] + (prof[k][1] - prof[k - 1][1]) * f
        g = s / arc[-1]
        sag = 0.04 * math.sin(math.pi * u / w) * g
        cockle = 0.012 * (2 + math.sin(0.9 * u + 0.5 * v) + math.sin(1.4 * v - 0.6 * u + 1.0)) * (0.4 + g)
        curl = 0.12 * max(0.0, (u - w + 2.5) / 2.5) ** 2 * g    # the free corner springs up a little
        return (u - w / 2, v - half, z + sag + cockle + curl)

    nu = 60
    verts, faces = [], []
    for i in range(nu + 1):
        for s_ in arc:
            verts.append(surface(w * i / nu, s_))
    n = len(arc)
    for i in range(nu):
        for j in range(n - 1):
            faces.append((i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1))
    me = bpy.data.meshes.new("paper")
    me.from_pydata(verts, [], faces)
    for f in me.polygons:
        f.use_smooth = True
    ob = bpy.data.objects.new("paper", me)
    scene.collection.objects.link(ob)
    sol = ob.modifiers.new("thick", "SOLIDIFY")
    sol.thickness = 0.014
    sol.offset = 1.0
    link(ob, paper)

    def page(px, py):
        """A point written on the page (py up the page, 0 at its far edge), lifted onto the sheet's face."""
        sx, sy, sz = surface(px + w / 2, arc[-1] + py)
        return (sx, sy, sz + 0.03)

    lines = []
    ys = [1.3, 2.25, 3.2, 4.15, 5.1, 6.05, 8.4, 9.35, 10.3, 11.25, 12.2]
    cut = [2.6, 0.2, 0.7, 0.0, 0.5, 0.3, 0.1, 0.8, 0.2, 3.6, 5.4]
    for k, py in enumerate(ys):
        lines.append((-w / 2 + 1.1 + (1.6 if k == 0 else 0.6 if k == 6 else 0.0), -py, w - 2.2 - cut[k]))
    pen = skrivebord_hand(lines, ink, 31, page)
    z = skrivebord_top(x, y)
    for o in (ob, pen):
        o.rotation_euler = (0, 0, math.radians(yaw))
        o.location = (x, y, z + 0.004)
    return ob


def skrivebord_paper_mat(name="paper"):
    m = material(name, "#d8ccb2", roughness=0.82)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Subsurface Weight"].default_value = 0.15
    p.inputs["Subsurface Radius"].default_value = (0.2, 0.15, 0.1)
    g = Graph(nt)
    fib = g.noise(g.pos(scale=(1.0, 6.0, 1.0)), 40.0, detail=4, rough=0.7)
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.08
    g.put(b.inputs["Height"], fib)
    g.put(p.inputs["Normal"], b.outputs["Normal"])
    tone = g.noise(g.pos(scale=(0.2, 0.2, 0.2)), 1.0, detail=3)
    g.put(p.inputs["Base Color"], g.mix(g.mr(tone, 0.35, 0.7, 0.0, 0.35), srgb("#dcd0b6"), srgb("#c6b48f"),
                                        color=True))
    return m


def skrivebord_walnut(name, dark="#1c110a", light="#3b2617", rough=0.38, seed=0.0):
    """Flat-sawn walnut seen close: long, gently drifting bands along X (not a wavy figure), broad changes in
    tone, fine open pores drawn out along the grain, satin oil with greasy patches."""
    m = material(name, dark, roughness=rough)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Specular IOR Level"].default_value = 0.25
    g = Graph(nt)
    drift = g.n("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    dn = g.n("ShaderNodeTexNoise")
    g.put(dn.inputs["Vector"], g.pos(scale=(0.03, 0.08, 0.08), offset=(seed, 0, 0)))
    dn.inputs["Scale"].default_value = 1.0
    dn.inputs["Detail"].default_value = 2.0
    g.put(drift.inputs[0], dn.outputs["Color"])
    drift.inputs[1].default_value = (0.0, 4.0, 0.0)
    g.put(drift.inputs[2], g.pos(scale=(0.012, 1.0, 1.0), offset=(seed * 7, 0, 0)))
    wave = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y")
    g.put(wave.inputs["Vector"], drift.outputs[0])
    wave.inputs["Scale"].default_value = 0.3
    wave.inputs["Distortion"].default_value = 3.0
    wave.inputs["Detail"].default_value = 4.0
    wave.inputs["Detail Scale"].default_value = 1.5
    wave.inputs["Detail Roughness"].default_value = 0.6
    streak = g.noise(g.pos(scale=(0.008, 1.0, 1.0), offset=(seed * 2, 0, 0)), 2.2, detail=8, rough=0.62)
    fig = g.math("ADD", g.math("MULTIPLY", wave.outputs["Fac"], 0.35), g.math("MULTIPLY", g.mr(streak, 0.3, 0.7), 0.65))
    ramp = g.n("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = srgb(dark)
    ramp.color_ramp.elements[1].color = srgb(light)
    ramp.color_ramp.elements[0].position = 0.15
    ramp.color_ramp.elements[1].position = 0.95
    g.put(ramp.inputs["Fac"], fig)
    pores = g.mr(g.noise(g.pos(scale=(0.3, 18.0, 18.0)), 5.0, detail=2), 0.62, 0.74)
    tone = g.mr(g.noise(g.pos(scale=(0.03, 0.12, 0.12), offset=(seed, 5, 0)), 1.0, detail=3), 0.3, 0.7, 0.7, 1.2)
    col = g.mix(g.math("MULTIPLY", pores, 0.6), ramp.outputs["Color"], srgb("#0e0805"), color=True)
    mul = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    g.put(next(t for t in mul.inputs if t.name == "Factor" and t.type == "VALUE"), 1.0)
    g.put(next(t for t in mul.inputs if t.name == "A" and t.type == "RGBA"), col)
    cmb = g.n("ShaderNodeCombineXYZ")
    for i in range(3):
        g.put(cmb.inputs[i], tone)
    g.put(next(t for t in mul.inputs if t.name == "B" and t.type == "RGBA"), cmb.outputs[0])
    g.put(p.inputs["Base Color"], next(t for t in mul.outputs if t.type == "RGBA"))
    sm = g.noise(g.pos(scale=(0.1, 0.1, 0.1), offset=(seed, 9, 0)), 0.9, detail=6, rough=0.65)
    g.put(p.inputs["Roughness"], g.math("ADD", g.mr(sm, 0.3, 0.75, rough - 0.1, rough + 0.14),
                                         g.math("MULTIPLY", pores, 0.15)))
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.12
    g.put(b.inputs["Height"], g.math("SUBTRACT", 1.0, pores))
    g.put(p.inputs["Normal"], b.outputs["Normal"])
    return m


def skrivebord():
    studio(top="#16110d", bottom="#050403", exposure=-0.15)
    random.seed(17)
    s = SKRIVEBORD
    box("desk", -40, 30, -4.0, 400, 300, 4.0, skrivebord_walnut("desk", seed=2.0))
    skrivebord_pad(skrivebord_leather("leather"))
    skrivebord_stitches(skrivebord_thread())

    resin = worn("pen-resin", "#160807", 0.0, 0.12, coat=0.6, smudge=0.06, smudge_scale=0.3, scratch=0.25,
                 scratch_scale=1.5, seed=5)
    brass = worn("pen-brass", "#c99a52", 1.0, 0.2, smudge=0.08, smudge_scale=0.3, scratch=0.2, scratch_scale=1.5,
                 dust=0.15, dust_dist=0.05, seed=6)
    brass_worn = worn("pen-brass-band", "#d8ad66", 1.0, 0.16, smudge=0.05, scratch=0.15, seed=7)
    skrivebord_pen(-3.2, 3.4, 127, resin, brass, brass_worn, lift=0.07)
    skrivebord_paper(-7.4, 17.5, 18, skrivebord_paper_mat(), material("ink", "#1c2233", roughness=0.35))

    target = (-10.0, 6.0, 0.5)
    lens((10, -60, 50), target, focal=85, fstop=3.5, focus=(-3.0, 5.0, 0.5))
    softbox((55, 60, 38), (-4, 8, 0), 60, 40, level=0.9, color=(1.0, 0.89, 0.74), spread=28)   # window, behind right
    softbox((70, -5, 25), (-4, 8, 0), 30, 30, level=0.12, color=(1.0, 0.92, 0.8), spread=35)
    softbox((-40, -55, 35), target, 40, 30, level=0.05, color=(0.85, 0.9, 1.0))


PHOTO["skrivebord"] = skrivebord


# --- bakelitt: a 1950s telephone dial, mottled bakelite in a stamped and painted steel case --------------------
def bakelitt_fillet(pts, radii, n=8):
    """A closed polygon with each corner i rounded to radius radii[i] (0 keeps it sharp)."""
    out = []
    m = len(pts)
    for i in range(m):
        p0, p1, p2 = Vector(pts[i - 1]), Vector(pts[i]), Vector(pts[(i + 1) % m])
        r = radii[i]
        if not r:
            out.append(tuple(p1))
            continue
        a, b = (p0 - p1).normalized(), (p2 - p1).normalized()
        half = math.acos(max(-1.0, min(1.0, a.dot(b)))) / 2
        t = r / math.tan(half)
        s, e = p1 + a * t, p1 + b * t
        c = p1 + (a + b).normalized() * (r / math.sin(half))
        a0 = math.atan2(s.y - c.y, s.x - c.x)
        a1 = math.atan2(e.y - c.y, e.x - c.x)
        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        for k in range(n + 1):
            ang = a0 + d * k / n
            out.append((c.x + r * math.cos(ang), c.y + r * math.sin(ang)))
    return out


def bakelitt_ccw(pts):
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 0 else list(reversed(pts))


def bakelitt_plate(name, outer, holes, h, mat, z0, bevel=0.0, res=3):
    """prism standing on z0 with any number of holes through it; the flat faces are kept flat-shaded."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "2D"
    cu.fill_mode = "BOTH"
    cu.extrude = max(h / 2 - bevel, 0.0)
    cu.bevel_depth = bevel
    cu.bevel_resolution = res
    for k, pts in enumerate([inset(outer, bevel) if bevel else outer] + holes):
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for pt, (x, y) in zip(sp.points, pts):
            pt.co = (x, y, 0, 1)
        sp.use_cyclic_u = True
        sp.use_smooth = True
    ob = bpy.data.objects.new(name, cu)
    ob.location = (0, 0, z0 + h / 2)
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
    ob.select_set(False)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for e in bm.edges:
        fl = [abs(f.normal.z) > 0.9999 for f in e.link_faces]
        if len(fl) == 2 and fl[0] != fl[1]:
            e.smooth = False
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def bakelitt_drill(ob, centres, r, bevel=0.08):
    """Drill round holes of radius r straight through ob along its z at centres, with rounded rims."""
    cutters = []
    for x, y in centres:
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=10.0, vertices=96, location=(x, y, ob.location.z))
        cutters.append(bpy.context.active_object)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for c in cutters:
        c.select_set(True)
    bpy.context.view_layer.objects.active = cutters[0]
    bpy.ops.object.join()
    cut = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    cut.select_set(False)
    mod = ob.modifiers.new("drill", "BOOLEAN")
    mod.object = cut
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    bv = ob.modifiers.new("rims", "BEVEL")
    bv.width = bevel
    bv.segments = 4
    bv.limit_method = "ANGLE"
    bv.angle_limit = math.radians(60)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.modifier_apply(modifier="drill")
    bpy.ops.object.modifier_apply(modifier="rims")
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
    ob.select_set(False)
    bpy.data.objects.remove(cut)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for e in bm.edges:
        fl = [abs(f.normal.z) > 0.9999 for f in e.link_faces]
        if len(fl) == 2 and fl[0] != fl[1]:
            e.smooth = False
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def bakelitt_frame(loc, rot, parent=None):
    """An empty to build a part in its own flat frame: what is made after it is hung on it by bakelitt_hang."""
    e = bpy.data.objects.new("frame", None)
    e.location = loc
    e.rotation_euler = [math.radians(a) for a in rot]
    scene.collection.objects.link(e)
    if parent:
        e.parent = parent
    return e, set(scene.objects)


def bakelitt_hang(frame):
    e, before = frame
    for ob in set(scene.objects) - before:
        if ob.parent is None:
            ob.parent = e


def bakelitt_enamel(name, color, fade="#a8946c", seed=0.0, chip=1.0, rust=1.0, edge_width=0.25):
    """Stamped steel under old enamel: yellowed and grimy in the hollows, chipped to dull steel on edges and
    corners, rust blooming in the seams and in some of the chips, a faint orange peel."""
    m = material(name, color, roughness=0.3, coat=0.25)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    g = Graph(nt)
    pos = g.pos(offset=(seed * 13.7, seed * 7.1, seed * 3.3))
    # grime: yellowed in broad patches, darker in hollows
    yel = g.mr(g.noise(pos, 0.25, detail=6, rough=0.6), 0.3, 0.75)
    col = g.mix(g.math("MULTIPLY", yel, 0.35), srgb(color), srgb(fade), color=True)
    ao = g.n("ShaderNodeAmbientOcclusion", samples=8)
    ao.inputs["Distance"].default_value = 0.6
    cav = g.mr(ao.outputs["AO"], 0.95, 0.45)
    col = g.mix(g.math("MULTIPLY", cav, 0.7), col, srgb("#4b3b28"), color=True)
    # chips: ambient occlusion looking into the metal finds convex edges and thin parts (they are where it is
    # close to the far side), broken up hard by noise, so they come as flakes
    aoi = g.n("ShaderNodeAmbientOcclusion", samples=8, inside=True, only_local=True)
    aoi.inputs["Distance"].default_value = edge_width
    e = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, aoi.outputs["AO"]), 2.2 * chip, clamp=True)
    flake = g.noise(g.pos(offset=(seed, seed * 2, 0)), 3.0, detail=12, rough=0.75, distortion=0.4)
    e = g.math("MULTIPLY", e, g.mr(flake, 0.35, 0.75, 0.0, 2.2))
    chipm = g.mr(e, 0.62, 0.66)
    rim = g.math("SUBTRACT", g.mr(e, 0.45, 0.62), chipm, clamp=True)
    col = g.mix(g.math("MULTIPLY", rim, 0.55), col, srgb("#3a2c1c"), color=True)
    # under the chips: dull grey steel, rusty in some
    rusty = g.mr(g.noise(g.pos(offset=(seed * 3, 0, 1)), 1.4, detail=6, rough=0.7), 0.56, 0.66)
    rcol = g.mix(g.mr(g.noise(pos, 9.0, detail=6), 0.3, 0.7), srgb("#5e2a12"), srgb("#9a5226"), color=True)
    under = g.mix(g.math("MULTIPLY", rusty, rust), srgb("#8a867e"), rcol, color=True)
    col = g.mix(chipm, col, under, color=True)
    met = g.mix(chipm, 0.0, g.mix(g.math("MULTIPLY", rusty, rust), 1.0, 0.0))
    # rust bloom in the seams: deep hollows, broken up
    bloom = g.math("MULTIPLY", g.mr(ao.outputs["AO"], 0.7, 0.3),
                   g.mr(g.noise(pos, 4.0, detail=8, rough=0.7), 0.42, 0.62), clamp=True)
    bloom = g.math("MULTIPLY", bloom, rust, clamp=True)
    col = g.mix(bloom, col, rcol, color=True)
    met = g.mix(bloom, met, 0.0)
    # roughness: smudged satin enamel, dull where it is chipped or rusty
    s = g.noise(g.pos(scale=(0.5, 0.5, 0.5), offset=(seed, 0, 0)), 0.8, detail=6, rough=0.62)
    rgh = g.mr(s, 0.3, 0.75, 0.14, 0.34)
    rgh = g.mix(chipm, rgh, g.mix(rusty, 0.34, 0.85))
    rgh = g.mix(bloom, rgh, 0.85)
    coat = g.mix(g.math("MAXIMUM", chipm, bloom), 0.25, 0.0)
    # height: orange peel, the step at the chip edge, rust grain
    hgt = g.math("ADD", g.math("MULTIPLY", g.noise(pos, 40.0, detail=2), 0.15),
                 g.math("MULTIPLY", g.math("SUBTRACT", 1.0, g.mr(e, 0.5, 0.66)), 1.0))
    hgt = g.math("ADD", hgt, g.math("MULTIPLY", bloom, g.noise(pos, 60.0, detail=4)))
    hgt = g.math("ADD", hgt, g.math("MULTIPLY", g.noise(pos, 0.18, detail=2), 6.0))   # the sheet's waviness
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.25
    b.inputs["Distance"].default_value = 0.01
    g.put(b.inputs["Height"], hgt)
    g.put(p.inputs["Normal"], b.outputs["Normal"])
    g.put(p.inputs["Base Color"], col)
    g.put(p.inputs["Metallic"], met)
    g.put(p.inputs["Roughness"], rgh)
    g.put(p.inputs["Coat Weight"], coat)
    return m


def bakelitt_bakelite(name, seed=0.0, polish=(2.4, 4.4)):
    """Mottled brown bakelite: dark, marbled with redder streaks, a glossy skin gone hazy with fine scratches,
    polished and a shade lighter in the band where fingers go round (polish: inner and outer radius, in the
    object's own frame)."""
    m = material(name, "#2a150b", roughness=0.32, coat=1.0)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    g = Graph(nt)
    tc = g.n("ShaderNodeTexCoord")
    obj = tc.outputs["Object"]
    mp = g.n("ShaderNodeMapping")
    g.put(mp.inputs["Vector"], obj)
    mp.inputs["Location"].default_value = (seed * 7.0, seed * 3.0, 0)
    v = mp.outputs[0]
    marble = g.noise(v, 0.45, detail=3, rough=0.5, distortion=0.8)
    marble = g.math("ADD", g.math("MULTIPLY", marble, 0.8), g.math("MULTIPLY", g.noise(v, 1.6, detail=2), 0.2))
    ramp = g.n("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.32, srgb("#0e0604")
    cr.elements[1].position, cr.elements[1].color = 0.72, srgb("#3e1f0f")
    for pos_, c in ((0.46, "#1c0e07"), (0.56, "#2a150a"), (0.63, "#211008")):
        el = cr.elements.new(pos_)
        el.color = srgb(c)
    g.put(ramp.inputs["Fac"], marble)
    col = ramp.outputs["Color"]
    fleck = g.mr(g.noise(v, 6.0, detail=3), 0.62, 0.7)
    col = g.mix(g.math("MULTIPLY", fleck, 0.5), col, srgb("#0b0503"), color=True)
    # the finger band
    sep = g.n("ShaderNodeSeparateXYZ")
    g.put(sep.inputs[0], obj)
    r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", sep.outputs[0], sep.outputs[0]),
                               g.math("MULTIPLY", sep.outputs[1], sep.outputs[1])))
    band = g.math("MULTIPLY", g.mr(r, polish[0] - 0.4, polish[0] + 0.4), g.mr(r, polish[1] + 0.3, polish[1] - 0.4))
    band = g.math("MULTIPLY", band, g.mr(g.noise(v, 0.8, detail=4), 0.3, 0.6, 0.6, 1.0))
    lift = g.n("ShaderNodeMix", data_type="RGBA", blend_type="SCREEN")
    g.put(next(s for s in lift.inputs if s.name == "Factor" and s.type == "VALUE"), g.math("MULTIPLY", band, 0.12))
    g.put(next(s for s in lift.inputs if s.name == "A" and s.type == "RGBA"), col)
    g.put(next(s for s in lift.inputs if s.name == "B" and s.type == "RGBA"), srgb("#6e4a30"))
    col = next(s for s in lift.outputs if s.type == "RGBA")
    # coat: hazy with hairline scratches, clear where polished
    lines = None
    for k, a in enumerate((17, 74, 121, 158)):
        vv = g.pos(rot=a + seed * 40, scale=(0.9, 60, 60), offset=(k * 3.1 + seed, k * 1.7, 0))
        hair = g.mr(g.noise(vv, 1.4, detail=1, rough=0.4), 0.69, 0.70)
        sparse = g.mr(g.noise(g.pos(offset=(k * 5.3, seed, 0)), 1.3, detail=1), 0.5, 0.66)
        vv = g.math("MULTIPLY", hair, sparse)
        lines = vv if lines is None else g.math("MAXIMUM", lines, vv)
    haze = g.mr(g.noise(v, 1.2, detail=6, rough=0.6), 0.3, 0.75, 0.04, 0.1)
    crg = g.mix(band, haze, 0.025)
    crg = g.math("ADD", crg, g.math("MULTIPLY", lines, 0.18), clamp=True)
    g.put(p.inputs["Coat Roughness"], crg)
    g.put(p.inputs["Roughness"], g.mix(band, 0.38, 0.22))
    g.put(p.inputs["Base Color"], col)
    b = g.n("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.04
    g.put(b.inputs["Height"], g.noise(v, 25.0, detail=3))
    g.put(p.inputs["Coat Normal"], b.outputs["Normal"])
    return m


def bakelitt_screw(x, y, z, r, head, slot):
    upright("screw", ring(r, 64), z, 0.14, head, x=x, y=y, bevel=0.06)
    box("slot", x, y, z + 0.1, 2 * r * 0.95, r * 0.24, 0.06, slot, rot=random.uniform(0, 180))


def bakelitt():
    studio(top="#120e0b", bottom="#040303")
    random.seed(19)
    enamel = bakelitt_enamel("enamel", "#1c1a17", fade="#2a2622", seed=1.0, chip=2.0, edge_width=1.0)
    boss_enamel = bakelitt_enamel("boss-enamel", "#1c1a17", fade="#2a2622", seed=8.0, chip=1.2, rust=0.6,
                                  edge_width=0.3)
    plate_enamel = worn("number-plate", "#e4d8bd", 0.0, 0.4, coat=0.2, smudge=0.08, dust=0.3, dust_dist=0.05,
                        seed=4)
    bake = bakelitt_bakelite("bakelite", seed=2.0)
    chrome = worn("bakelitt-chrome", "#d8d3ca", 1.0, 0.09, smudge=0.05, scratch=0.15, dust=0.35, dust_dist=0.1,
                  seed=5)
    card = worn("card", "#e6dbc0", 0.0, 0.75, smudge=0.06, dust=0.4, dust_dist=0.15, bump=("noise", 40.0, 0.05),
                seed=6)
    ink = material("bakelitt-ink", "#16120e", roughness=0.5)
    ink_red = material("bakelitt-red", "#8e2a1a", roughness=0.55)
    void = material("bakelitt-void", "#050403", roughness=0.7)
    cello = glass("celluloid")
    cp = cello.node_tree.nodes["Principled BSDF"]
    cp.inputs["Base Color"].default_value = srgb("#f2e6c8")
    cp.inputs["Roughness"].default_value = 0.06
    steel = worn("screw-steel", "#b3ada0", 1.0, 0.28, smudge=0.1, dust=0.5, dust_dist=0.06, seed=7)

    box("table", 0, 0, -2.0, 400, 400, 2.0,
        oiled_wood("bakelitt-desk", dark="#140c07", light="#2e1c0f", rough=0.5, grain=1.2, seed=3.0))

    # the case: a stamped steel shell, its side profile in (y, z) extruded along x
    Wd, Y0, Y1, ZF, ZB, YB = 21.0, -11.0, 11.0, 3.2, 12.0, -0.5
    prof = bakelitt_fillet([(Y0, 0.0), (Y1, 0.0), (Y1, ZB), (YB, ZB), (Y0, ZF)], [0.35, 0.35, 2.6, 3.4, 1.4])
    prism("case", bakelitt_ccw([(-z, y) for y, z in prof]), Wd, enamel, (0, 0, 0), axis=(1, 0, 0), bevel=1.0,
          res=6)
    # a stiffening panel pressed out of each end
    panel = inset(bakelitt_ccw([(-z, y) for y, z in prof]), 1.9)
    for sx in (-1, 1):
        prism("end-panel", panel, 3.0, enamel, (sx * (Wd / 2 - 1.38), 0, 0), axis=(1, 0, 0), bevel=0.14, res=4)
    # the rolled edge round the foot, and pressed ribs along the front and across the top
    foot = [(x, y, 0.32) for x, y in rrect(Wd + 0.35, Y1 - Y0 + 0.35, 1.2, 8)]
    wire("rolled-edge", [foot + foot[:1]], 0.32, enamel, resolution=4)
    bead = bakelitt_fillet([(-0.55, 0.0), (0.55, 0.0), (0.28, 0.3), (-0.28, 0.3)], [0, 0, 0.2, 0.2], 5)
    prism("rib-front", bakelitt_ccw([(-y, -z) for y, z in bead]), Wd - 3.0, enamel, (0, Y0 - 0.0, 1.6),
          axis=(1, 0, 0), bevel=0.08)
    for yy in (4.0, 7.2):
        prism("rib-top", bakelitt_ccw([(-z, y) for y, z in bead]), Wd - 4.0, enamel, (0, yy, ZB - 0.02),
              axis=(1, 0, 0), bevel=0.08)

    # the dial, built flat in the slope's own frame: x across, y up the slope, z out of it
    th = math.atan2(ZB - ZF, YB - Y0)
    t = 0.5
    cy, cz = Y0 + (YB - Y0) * t, ZF + (ZB - ZF) * t
    DX = -3.0
    nrm = Vector((0, -math.sin(th), math.cos(th)))
    bpy.context.view_layer.update()
    hit = scene.ray_cast(bpy.context.evaluated_depsgraph_get(), Vector((DX, cy, cz)) + nrm * 5, -nrm)
    cy, cz = hit[1].y, hit[1].z                                  # on the case's surface as it came out
    dial = bakelitt_frame((DX, cy, cz), (math.degrees(th), 0, 0))
    # the stamped boss round the dial, the number plate in its well
    bakelitt_plate("boss", ring(5.75, 192), [list(reversed(ring(5.35, 192)))], 0.75, boss_enamel, -0.4, bevel=0.3,
                   res=5)
    upright("plate", ring(5.15, 192), -0.2, 0.32, plate_enamel, bevel=0.04)
    R = 3.4
    angles = [math.radians(32 + 30 * k) for k in range(10)]
    for k, a in enumerate(angles):
        engrave("1234567890"[k], R * math.cos(a), R * math.sin(a), 0.12, 0.95, ink, depth=0.01)
    # the finger wheel
    wheel = bakelitt_plate("wheel", ring(4.65, 240), [list(reversed(ring(2.1, 160)))], 0.42, bake, 0.2, bevel=0.1,
                           res=4)
    bakelitt_drill(wheel, [(R * math.cos(a), R * math.sin(a)) for a in angles], 0.78, bevel=0.09)
    upright("hub", ring(2.1, 160), 0.12, 0.24, void)
    # the number card under a celluloid window, held by a chrome ring
    zc = 0.39
    upright("card", ring(1.98, 160), zc - 0.03, 0.03, card)
    engrave("TELEFON", 0, 0.95, zc, 0.3, ink, depth=0.004, spacing=1.25)
    engrave("44 18 27", 0, 0.05, zc, 0.62, ink, depth=0.004)
    wire("card-rule", [[(-1.35, -0.55, zc + 0.005), (1.35, -0.55, zc + 0.005)]], 0.012, ink_red, resolution=1)
    engrave("BRANN 001", 0, -0.98, zc, 0.24, ink_red, depth=0.004, spacing=1.1)
    upright("window", ring(2.02, 160), 0.4, 0.05, cello, bevel=0.02).visible_shadow = False
    bakelitt_plate("clip", ring(2.22, 192), [list(reversed(ring(1.94, 192)))], 0.2, chrome, 0.4, bevel=0.08)
    bakelitt_hang(dial)
    # the finger stop: a chrome strip screwed to the boss, arching over the wheel's rim into the finger path
    fs = bakelitt_frame((0, 0, 0), (0, 0, -24), dial[0])
    side = bakelitt_fillet([(5.8, 0.33), (5.8, 0.6), (5.15, 0.6), (4.75, 1.05), (2.85, 1.05), (2.85, 0.8),
                            (4.6, 0.8), (4.95, 0.33)], [0.08, 0.1, 0.25, 0.2, 0.1, 0.1, 0.15, 0.08], 5)
    prism("stop", bakelitt_ccw([(r, -z) for r, z in side]), 0.36, chrome, (0, 0, 0), axis=(0, 1, 0), bevel=0.1)
    bakelitt_screw(5.45, 0.0, 0.56, 0.2, steel, void)
    bakelitt_hang(fs)
    # two screws holding the boss, on the slope
    for sx in (-7.8, 7.8):
        f = bakelitt_frame((0, 0, 0), (0, 0, 0), dial[0])
        bakelitt_screw(sx, -3.4, -0.04, 0.38, steel, void)
        bakelitt_hang(f)

    target = (DX, cy, cz)
    d = Vector((-0.38, -0.85, 0.40)).normalized() * 80
    lens(tuple(Vector(target) + d), target, focal=90, fstop=2.2, focus=(DX, cy, cz + 0.8), shift=(-0.22, 0.13))
    sb = lambda v, dist: tuple(Vector(target) + Vector(v).normalized() * dist)
    key = softbox(sb((-0.42, -0.7, 0.58), 60), target, 20, 20, level=0.6, spread=16,
                  color=(1.0, 0.88, 0.72))                                             # warm key, front left
    glaze = softbox(sb((0.37, -0.02, 0.92), 70), target, 16, 5, level=0.03, spread=30,
            color=(1.0, 0.97, 0.92))                                                   # the glaze mirrored in the dial
    rim = softbox(sb((0.3, 0.8, 0.9), 70), (DX + 6, 4.0, 11.0), 40, 10, level=0.05, spread=25)  # rim along the top
    softbox(sb((0.8, -0.5, 0.2), 70), target, 30, 20, level=0.05, color=(0.85, 0.9, 1.0), spread=40)
    # key, glaze and rim light the telephone, not the desk round it: that only gets the faint cool fill
    lit = bpy.data.collections.new("bakelitt-lit")
    for ob in scene.objects:
        if ob.type in ("MESH", "CURVE", "FONT") and not ob.name.startswith("table"):
            lit.objects.link(ob)
    for li in (glaze, rim):
        li.light_linking.receiver_collection = lit


PHOTO["bakelitt"] = bakelitt


if MODE in PHOTO:
    random.seed(11)
    PHOTO[MODE]()
else:
    camera()
    {"instrument": instrument, "taster": taster, "arkiv": arkiv}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
