# Ped Art Deco: the two procedural wallpapers, built from geometry alone (no image model, no textures).
#
#   blender -b -P art-deco.py -- <skjell|vifter> <out.png> [width height samples supersample]
#
# supersample N renders at N times the size and averages each N x N block down, for clean thin gold lines.
#
# skjell: shingled half-disc fans in staggered rows, each tilted a few degrees about its base so the row below
#         rests on it and casts a real shadow; gold rim, arcs and ribs on deep jade lacquer.
# vifter: a stepped (ziggurat) diamond lattice in gold wire, in every diamond a ribbed fan rising from a copper
#         cabochon over a small sunrise.
# Renders with Cycles on the GPU when one is there; the camera is orthographic and looks straight down.

import math
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "skjell"
OUT = args[1] if len(args) > 1 else f"/tmp/{MODE}.png"
W = int(args[2]) if len(args) > 2 else 1920
H = int(args[3]) if len(args) > 3 else 1200
SAMPLES = int(args[4]) if len(args) > 4 else 128
SS = int(args[5]) if len(args) > 5 else 1

VIEW_W = 19.2                      # world units across the picture
VIEW_H = VIEW_W * H / W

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
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"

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
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.004, 0.006, 0.006, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0


def srgb(hexstr):
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


def material(name, color, metallic=0.0, roughness=0.5, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = roughness
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.15
    return m


JADE = material("jade", "#0d2b27", roughness=0.42, coat=0.6)
JADE_DEEP = material("jade-deep", "#081a18", roughness=0.5, coat=0.4)
GOLD = material("gold", "#e0b25a", metallic=1.0, roughness=0.26)
GOLD_SOFT = material("gold-soft", "#c99a4a", metallic=1.0, roughness=0.38)
COPPER = material("copper", "#c8714a", metallic=1.0, roughness=0.22)
IVORY = material("ivory", "#efe3c8", roughness=0.35, coat=0.5)


def wire(name, polylines, radius, mat, resolution=2):
    """Polylines of (x, y, z) points as one round gold-wire curve object."""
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


def mesh(name, verts, faces, mat, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    return ob


def plane(z, mat, margin=2.0):
    w, h = VIEW_W / 2 + margin, VIEW_H / 2 + margin
    return mesh("ground", [(-w, -h, z), (w, -h, z), (w, h, z), (-w, h, z)], [(0, 1, 2, 3)], mat)


def camera():
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = VIEW_W
    ob = bpy.data.objects.new("cam", cam)
    ob.location = (0, 0, 30)
    scene.collection.objects.link(ob)
    scene.camera = ob


def light(kind, location, rotation, energy, size=1.0, color=(1.0, 0.96, 0.9)):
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


def arc(cx, cy, r, a0, a1, n, lift):
    """Points on a circle arc in the fan's own plane; lift(x, y) gives z for the tilt."""
    out = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        out.append((x, y, lift(y)))
    return out


# --- skjell: shingled fans ----------------------------------------------------------------------------------
def skjell():
    R = 0.62                 # fan radius
    ROW = 0.56 * R           # rise from one row to the next
    TILT = math.radians(7.5)
    RIBS = 17
    plane(-0.05, JADE_DEEP)

    discs_v, discs_f = [], []
    rims, arcs_, ribs = [], [], []
    rows = int(VIEW_H / ROW) + 6
    cols = int(VIEW_W / (2 * R)) + 4
    for j in range(rows):
        cy = -VIEW_H / 2 - 2 * R + j * ROW
        # Fans higher on the screen lie under the ones below them: each tilts up about its own base line,
        # so the next row down (whose top edge reaches over this one's base) rests on it.
        off = R if j % 2 else 0.0
        for i in range(-cols // 2, cols // 2 + 1):
            cx = i * 2 * R + off

            def lift(y, cy=cy):
                return (y - cy) * math.tan(TILT) - j * 1e-4

            # the fan's solid half-disc, with a thin rim edge down to the one beneath
            base = len(discs_v)
            n = 48
            discs_v.append((cx, cy, lift(cy)))
            for k in range(n + 1):
                a = math.pi * k / n
                x, y = cx + R * math.cos(a), cy + R * math.sin(a)
                discs_v.append((x, y, lift(y)))
            for k in range(n):
                discs_f.append((base, base + 1 + k, base + 2 + k))
            rims.append(arc(cx, cy, R * 0.985, 0, 180, 48, lambda y, l=lift: l(y) + 0.012))
            arcs_.append(arc(cx, cy, R * 0.88, 0, 180, 40, lambda y, l=lift: l(y) + 0.008))
            for k in range(1, RIBS):
                a = math.pi * k / RIBS
                p0 = (cx + 0.06 * R * math.cos(a), cy + 0.06 * R * math.sin(a))
                p1 = (cx + 0.84 * R * math.cos(a), cy + 0.84 * R * math.sin(a))
                ribs.append([(p0[0], p0[1], lift(p0[1]) + 0.006), (p1[0], p1[1], lift(p1[1]) + 0.006)])

    mesh("fans", discs_v, discs_f, JADE)
    wire("rims", rims, 0.016, GOLD)
    wire("arcs", arcs_, 0.007, GOLD_SOFT)
    wire("ribs", ribs, 0.0045, GOLD_SOFT, resolution=1)

    # Low warm key light from the top of the picture rakes across the tilted fans; a cool fill keeps the jade alive.
    light("SUN", (0, 0, 10), (58, 0, 180), 3.2, size=2.0)
    light("SUN", (0, 0, 10), (35, 0, -120), 0.5, size=10.0, color=(0.8, 0.95, 0.92))


# --- vifter: stepped diamond lattice with fans --------------------------------------------------------------
def vifter():
    DW, DH = 4.8, 5.6        # diamond width and height
    STEPS = 5
    LATTICE_R = 0.034
    plane(0.0, JADE)

    lattice = []
    centers = []
    for j in range(-3, 4):
        for i in range(-4, 5):
            for (ox, oy) in ((0.0, 0.0), (DW / 2, DH / 2)):
                centers.append((i * DW + ox, j * DH + oy))

    def stepped_edge(x0, y0, x1, y1):
        dx, dy = (x1 - x0) / STEPS, (y1 - y0) / STEPS
        pts = [(x0, y0, LATTICE_R)]
        for k in range(1, STEPS + 1):
            pts.append((x0 + k * dx, y0 + (k - 1) * dy, LATTICE_R))
            pts.append((x0 + k * dx, y0 + k * dy, LATTICE_R))
        return pts

    fans, fan_ribs, suns, rays = [], [], [], []
    cabochons = []
    for (cx, cy) in centers:
        top = (cx, cy + DH / 2)
        # Every lattice edge is the upper edge of exactly one diamond, so drawing the two upper edges of each
        # diamond draws every edge once.
        lattice.append(stepped_edge(top[0], top[1], cx - DW / 2, cy))
        lattice.append(stepped_edge(top[0], top[1], cx + DW / 2, cy))

        # the fan: a 110-degree sector opening upward from a point low in the diamond
        fx, fy = cx, cy - 0.06 * DH
        fr = 0.36 * DH
        a0, a1 = 58, 122
        fans.append(arc(fx, fy, fr, a0, a1, 40, lambda y: 0.018))
        fans.append(arc(fx, fy, fr * 0.62, a0, a1, 30, lambda y: 0.014))
        for k in range(15):
            a = math.radians(a0 + (a1 - a0) * k / 14)
            fan_ribs.append([(fx + 0.10 * math.cos(a), fy + 0.10 * math.sin(a), 0.0085),
                             (fx + fr * math.cos(a), fy + fr * math.sin(a), 0.0085)])
        cabochons.append((fx, fy))

        # the sunrise: a half circle and short rays under the fan
        sx, sy = cx, cy - 0.30 * DH
        suns.append(arc(sx, sy, 0.34, 0, 180, 24, lambda y: 0.014))
        for k in range(1, 8):
            a = math.pi * k / 8
            rays.append([(sx + 0.44 * math.cos(a), sy + 0.44 * math.sin(a), 0.009),
                         (sx + 0.62 * math.cos(a), sy + 0.62 * math.sin(a), 0.009)])

    wire("lattice", lattice, LATTICE_R, GOLD, resolution=3)
    wire("fans", fans, 0.018, GOLD)
    wire("fan-ribs", fan_ribs, 0.0085, GOLD_SOFT, resolution=1)
    wire("suns", suns, 0.014, GOLD)
    wire("rays", rays, 0.009, GOLD_SOFT, resolution=1)

    # copper cabochons: squashed spheres at each fan's root, ivory dots at each sun's centre
    for (x, y) in cabochons:
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.16, location=(x, y, 0.05), segments=32, ring_count=16)
        ob = bpy.context.active_object
        ob.scale = (1.0, 1.25, 0.45)
        ob.data.materials.append(COPPER)
        bpy.ops.object.shade_smooth()

    # A low warm sun from the upper left rakes across the lacquer, so every wire throws a shadow; a cool fill from
    # the opposite side keeps the shadow side of the gold from going dead.
    light("SUN", (0, 0, 10), (68, 0, -135), 4.0, size=1.5)
    light("SUN", (0, 0, 10), (40, 0, 45), 0.8, size=10.0, color=(0.82, 0.95, 0.9))


camera()
{"skjell": skjell, "vifter": vifter}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
