# Ped Skeuo: three wallpapers built from geometry and procedural materials (no image model, no image textures).
#
#   blender -b -P skeuo.py -- <instrument|taster|arkiv> <out.png> [width height samples supersample]
#
# instrument: a brushed-steel faceplate screwed to a walnut cabinet, two brass-rimmed glazed meters, a row of knobs.
# taster:     cream keycaps in a dark steel tray, one key held down, one amber key.
# arkiv:      a walnut desk with a leather pad, fanned ruled index cards, a brass paper clip and a pen.
# The light is Skeuo's: a low key from the upper left, contact shadows below and to the right. Camera orthographic,
# straight down. supersample N renders at N times the size and averages each N x N block down.

import math
import random
import sys

import bpy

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
for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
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
