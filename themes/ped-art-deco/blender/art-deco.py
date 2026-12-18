# Ped Art Deco: six procedural wallpapers, built from geometry alone (no image model, no textures).
#
#   blender -b -P art-deco.py -- <skjell|vifter|soloppgang|metropol|krone|juv> <out.png>
#                                  [width height samples supersample]
#
# supersample N renders at N times the size and averages each N x N block down, for clean thin gold lines.
#
# skjell: shingled half-disc fans in staggered rows, each tilted a few degrees about its base so the row below
#         rests on it and casts a real shadow; gold rim, arcs and ribs on deep jade lacquer.
# vifter: a stepped (ziggurat) diamond lattice in gold wire, in every diamond a ribbed fan rising from a copper
#         cabochon over a small sunrise.
# soloppgang: one figure, not a pattern: a gold sun rising from the bottom edge out of a stepped lacquer
#         ziggurat with gold rims, gold rays fanning out long and short, the top of the picture left calm.
# These three are flat: the camera is orthographic and looks straight down. The next three are architecture in
# perspective, each with its own camera, sky and light:
# metropol: blue hour over an invented Art Deco city from a setback terrace 230 m up: a gilt sunburst finial and
#         a stepped parapet in front, floodlit crowns and needles in the middle distance, thousands of windows
#         lit or dark in varied warmth, a sodium street grid, two searchlights, and the far city dissolving into
#         the warm haze at the horizon. The towers are a few dozen generated meshes placed as linked copies.
# krone:  the crown of one tower in the last sun, close: four receding tiers, each face carrying a sunburst arch
#         of jade enamel, gilt ribs and rims and lit slots, in a stepped frame, gilt-capped corner piers, a
#         fluted lantern and a ringed needle; other crowns soft in the warm haze behind (depth of field).
# juv:    night, from the middle of an avenue looking steeply up: tower walls lean in from both sides toward a
#         strip of night sky, setbacks, gilt bands and floodlit crowns stepping inward overhead.
# Windows, street lights and floodlighting are procedural shaders (white noise per window cell), not images.
# Renders with Cycles on the GPU when one is there (RENDER_DEVICE=CPU keeps it on the CPU).

import math
import os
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


# --- soloppgang: one stepped sunrise --------------------------------------------------------------------------
def soloppgang():
    """Not a pattern but one figure: a sun rises from the bottom edge out of a stepped lacquer ziggurat, and gold
    rays fan out from it, long and short in turn, thinning out before they reach the top of the picture."""
    plane(0.0, JADE_DEEP)
    cx, cy = 0.0, -VIEW_H / 2 + 0.2
    tiers = [(6.4, 0.07), (5.15, 0.14), (3.95, 0.21), (2.85, 0.28)]       # (radius, top) from the base up
    for k, (r, top) in enumerate(tiers):
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=top, vertices=384, location=(cx, cy, top / 2))
        ob = bpy.context.active_object
        ob.data.materials.append(JADE if k % 2 == 0 else JADE_DEEP)
    rims = [arc(cx, cy, r + 0.0, 0, 180, 240, lambda y, t=top: t + 0.02) for (r, top) in tiers]
    wire("tier-rims", rims, 0.03, GOLD, resolution=3)

    # the sun: a gold disc on the top tier, copper rings on it and a ring of small ivory studs around it
    sun_r, sun_top = 2.0, 0.36
    bpy.ops.mesh.primitive_cylinder_add(radius=sun_r, depth=sun_top, vertices=384, location=(cx, cy, sun_top / 2))
    bpy.context.active_object.data.materials.append(GOLD_SOFT)
    rings = [arc(cx, cy, r, 0, 180, 200, lambda y: sun_top + 0.012) for r in (0.55, 1.0, 1.45, sun_r - 0.04)]
    wire("sun-rings", rings, 0.016, COPPER, resolution=2)
    for k in range(1, 18):
        a = math.pi * k / 18
        r = (tiers[2][0] + tiers[3][0]) / 2
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.07, location=(cx + r * math.cos(a), cy + r * math.sin(a),
                                                                   tiers[2][1] + 0.03), segments=24, ring_count=12)
        ob = bpy.context.active_object
        ob.scale = (1.0, 1.0, 0.55)
        ob.data.materials.append(IVORY)
        bpy.ops.object.shade_smooth()

    # rays: 35 of them across the half circle; every other one long, every fourth longest, each a slim stepped
    # pair of wires so the long ones read as bands and not as hairlines
    r0 = tiers[0][0] + 0.35
    long_rays, short_rays = [], []
    for k in range(1, 36):
        a = math.pi * k / 36
        reach = 10.0 if k % 4 == 0 else (8.9 if k % 2 == 0 else 8.1)
        reach -= 1.6 * abs(math.cos(a)) ** 3           # shorter towards the sides, so the corners stay calm
        dx, dy = math.cos(a), math.sin(a)
        px, py = -dy, dx
        for side in ((-0.06, 0.06) if k % 2 == 0 else (0.0,)):
            line = [(cx + r0 * dx + side * px, cy + r0 * dy + side * py, 0.02),
                    (cx + reach * dx + side * px, cy + reach * dy + side * py, 0.02)]
            (long_rays if k % 2 == 0 else short_rays).append(line)
        cap = 0.18 if k % 4 == 0 else 0.11                # a small diamond at the end of each long ray
        if k % 2 == 0:
            ex, ey = cx + (reach + cap) * dx, cy + (reach + cap) * dy
            long_rays.append([(ex - cap * dx, ey - cap * dy, 0.02), (ex + cap * 0.6 * px, ey + cap * 0.6 * py, 0.02),
                              (ex + cap * dx, ey + cap * dy, 0.02), (ex - cap * 0.6 * px, ey - cap * 0.6 * py, 0.02),
                              (ex - cap * dx, ey - cap * dy, 0.02)])
    wire("rays-long", long_rays, 0.02, GOLD, resolution=2)
    wire("rays-short", short_rays, 0.016, GOLD_SOFT, resolution=2)

    # the same low raking sun as vifter, and its cool fill
    light("SUN", (0, 0, 10), (68, 0, -135), 4.0, size=1.5)
    light("SUN", (0, 0, 10), (40, 0, 45), 0.8, size=10.0, color=(0.82, 0.95, 0.9))


# === perspective modes: metropol, krone, juv ================================================================
# Everything below is used only by the three perspective modes. Each sets its own colour management, world,
# perspective camera and lights; the flat modes above never call any of it.
import random


def persp_setup(exposure=0.0, look="AgX - Base Contrast"):
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = look
    scene.view_settings.exposure = exposure
    scene.cycles.max_bounces = 6
    scene.cycles.transparent_max_bounces = 16
    scene.cycles.volume_bounces = 0
    scene.cycles.volume_step_rate = 1.0


def nmath(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            nt.links.new(v, n.inputs[i])
    return n.outputs[0]


def between(nt, x, lo, hi):
    return nmath(nt, "MULTIPLY", nmath(nt, "GREATER_THAN", x, lo), nmath(nt, "LESS_THAN", x, hi))


def nsep(nt, vec):
    s = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(vec, s.inputs[0])
    return s.outputs


def ncomb(nt, x, y, z):
    c = nt.nodes.new("ShaderNodeCombineXYZ")
    for i, v in enumerate((x, y, z)):
        if isinstance(v, (int, float)):
            c.inputs[i].default_value = v
        else:
            nt.links.new(v, c.inputs[i])
    return c.outputs[0]


def nramp(nt, fac, stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(fac, r.inputs[0])
    els = r.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for el, (pos, col) in zip(els, stops):
        el.position = pos
        el.color = srgb(col) if isinstance(col, str) else col
    return r.outputs[0]


def nmix(nt, fac, a, b):
    """Colour mix; fac, a and b are sockets or plain values."""
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    for sock, v in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
        if isinstance(v, (int, float)):
            sock.default_value = v
        elif isinstance(v, tuple):
            sock.default_value = v
        else:
            nt.links.new(v, sock)
    return n.outputs[2]


def wnoise(nt, vec):
    n = nt.nodes.new("ShaderNodeTexWhiteNoise")
    n.noise_dimensions = "3D"
    nt.links.new(vec, n.inputs["Vector"])
    return n.outputs["Value"], n.outputs["Color"]


def nsepc(nt, col):
    s = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(col, s.inputs[0])
    return s.outputs


HAZE = {"color": "#6f7d80", "strength": 1.0, "dist": 2500.0, "max": 0.92, "low": 0.0, "low_h": 80.0}


def fogged(nt, shader):
    """Aerial perspective: mix the surface toward the haze colour by its distance from the camera, so the far
    city dissolves into the horizon sky instead of ending at a line. With HAZE["low"] the haze is that many
    times thicker at the ground, thinning out over HAZE["low_h"] metres, so the feet of the towers sink into
    it while their crowns stand clear."""
    cam = nt.nodes.new("ShaderNodeCameraData")
    depth = nmath(nt, "DIVIDE", cam.outputs["View Distance"], -HAZE["dist"])
    if HAZE["low"]:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        _, _, wz = nsep(nt, geo.outputs["Position"])
        low = nmath(nt, "EXPONENT", nmath(nt, "DIVIDE", nmath(nt, "MAXIMUM", wz, 0.0), -HAZE["low_h"]))
        depth = nmath(nt, "MULTIPLY", depth, nmath(nt, "ADD", 1.0, nmath(nt, "MULTIPLY", low, HAZE["low"])))
    f = nmath(nt, "SUBTRACT", 1.0, nmath(nt, "EXPONENT", depth))
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = srgb(HAZE["color"])
    em.inputs["Strength"].default_value = HAZE["strength"]
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(nmath(nt, "MULTIPLY", f, HAZE["max"]), mix.inputs[0])
    nt.links.new(shader, mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])


def pmat(name, color, metallic=0.0, roughness=0.5, coat=0.0, emit=None, emit_strength=0.0, fog=True):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = roughness
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.12
    if emit:
        p.inputs["Emission Color"].default_value = srgb(emit)
        p.inputs["Emission Strength"].default_value = emit_strength
    if fog:
        fogged(nt, p.outputs[0])
    return m


def facade(name, stone="#59606a", lit=0.45, cw=1.6, fh=3.8, glow=5.0, fog=True):
    """Office tower wall: a window per cell of a cw x fh grid on every vertical face, in object space so each
    linked copy keeps its grid. Each window is lit or dark by white noise on (column, floor, face, object), with a
    per-floor bias so whole floors go dark or stay lit together, and a warmth from cold fluorescent to amber."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    x, y, z = nsep(nt, tc.outputs["Object"])
    nx, ny, nz = nsep(nt, tc.outputs["Normal"])
    anx, any_, anz = (nmath(nt, "ABSOLUTE", v) for v in (nx, ny, nz))
    u = nmath(nt, "ADD", nmath(nt, "MULTIPLY", x, any_), nmath(nt, "MULTIPLY", y, anx))
    side = nmath(nt, "ADD", nmath(nt, "MULTIPLY", nx, 1.7), nmath(nt, "MULTIPLY", ny, 3.1))
    seed = nmath(nt, "ADD", nmath(nt, "MULTIPLY", oi.outputs["Random"], 137.0), side)
    uc, zc = nmath(nt, "DIVIDE", u, cw), nmath(nt, "DIVIDE", z, fh)
    cu, cz = nmath(nt, "FLOOR", uc), nmath(nt, "FLOOR", zc)
    fu, fz = nmath(nt, "FRACT", uc), nmath(nt, "FRACT", zc)
    col_in = between(nt, fu, 0.2, 0.8)
    win = nmath(nt, "MULTIPLY", nmath(nt, "MULTIPLY", col_in, between(nt, fz, 0.2, 0.86)),
                nmath(nt, "LESS_THAN", anz, 0.5))
    cell_v, cell_c = wnoise(nt, ncomb(nt, cu, cz, seed))
    floor_v, _ = wnoise(nt, ncomb(nt, nmath(nt, "FLOOR", nmath(nt, "DIVIDE", cu, 9.0)), cz,
                                  nmath(nt, "MULTIPLY", seed, 0.37)))
    score = nmath(nt, "ADD", nmath(nt, "MULTIPLY", cell_v, 0.55), nmath(nt, "MULTIPLY", floor_v, 0.45))
    thresh = nmath(nt, "SUBTRACT", 1.0, nmath(nt, "MULTIPLY", lit,
                                              nmath(nt, "ADD", 0.55, nmath(nt, "MULTIPLY", oi.outputs["Random"], 0.9))))
    on = nmath(nt, "MULTIPLY", win, nmath(nt, "GREATER_THAN", score, thresh))
    r, g, b = nsepc(nt, cell_c)
    warmth = nramp(nt, r, [(0.0, "#d6e6ee"), (0.3, "#fff0d0"), (0.65, "#ffc77e"), (1.0, "#ff9a4c")])
    bright = nmath(nt, "ADD", 0.25, nmath(nt, "MULTIPLY", nmath(nt, "POWER", g, 2.0), 1.4))
    p.inputs["Emission Strength"].default_value = 1.0
    nt.links.new(warmth, p.inputs["Emission Color"])
    nt.links.new(nmath(nt, "MULTIPLY", nmath(nt, "MULTIPLY", on, bright), glow), p.inputs["Emission Strength"])
    # stone piers between the window columns, darker spandrels between floors, dark glass in the windows
    tint = nramp(nt, nmath(nt, "FRACT", nmath(nt, "MULTIPLY", oi.outputs["Random"], 7.31)),
                 [(0.0, "#8f8676"), (0.33, "#6b5a49"), (0.66, "#3e4a4a"), (1.0, "#8f8676")])
    stone_col = nmix(nt, 0.5, srgb(stone), tint)
    wall = nmix(nt, col_in, stone_col, srgb("#2a2f35"))
    nt.links.new(nmix(nt, win, wall, srgb("#0b1214")), p.inputs["Base Color"])
    nt.links.new(nmath(nt, "ADD", 0.75, nmath(nt, "MULTIPLY", win, -0.65)), p.inputs["Roughness"])
    if fog:
        fogged(nt, p.outputs[0])
    return m


def fluted(name, color, pitch=0.7, depth=0.25):
    """Stone with shallow vertical flutes on its vertical faces (a bump, no geometry)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Roughness"].default_value = 0.6
    tc = nt.nodes.new("ShaderNodeTexCoord")
    x, y, _ = nsep(nt, tc.outputs["Object"])
    nx, ny, nz = nsep(nt, tc.outputs["Normal"])
    u = nmath(nt, "ADD", nmath(nt, "MULTIPLY", x, nmath(nt, "ABSOLUTE", ny)),
              nmath(nt, "MULTIPLY", y, nmath(nt, "ABSOLUTE", nx)))
    wave = nmath(nt, "ABSOLUTE", nmath(nt, "SINE", nmath(nt, "MULTIPLY", u, math.pi / pitch)))
    wave = nmath(nt, "MULTIPLY", wave, nmath(nt, "LESS_THAN", nmath(nt, "ABSOLUTE", nz), 0.5))
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = depth
    nt.links.new(nmath(nt, "POWER", wave, 0.5), bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    fogged(nt, p.outputs[0])
    return m


def crownlit(name, stone="#cdbb98", step=8.0, glow=1.6, share=0.55):
    """Floodlit crown stone: each step brightest at its foot, where the lamps on the ledge below stand, and
    fading upward; only some towers (by object random) have their floodlights on. The stone itself varies by
    tower between the given colour and a verdigris green."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = 0.7
    tc = nt.nodes.new("ShaderNodeTexCoord")
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    green = nmath(nt, "GREATER_THAN", nmath(nt, "FRACT", nmath(nt, "MULTIPLY", oi.outputs["Random"], 5.17)), 0.7)
    nt.links.new(nmix(nt, green, srgb(stone), srgb("#5e8a7c")), p.inputs["Base Color"])
    _, _, z = nsep(nt, tc.outputs["Object"])
    _, _, nz = nsep(nt, tc.outputs["Normal"])
    fade = nmath(nt, "POWER", nmath(nt, "SUBTRACT", 1.0, nmath(nt, "FRACT", nmath(nt, "DIVIDE", z, step))), 2.5)
    on = nmath(nt, "LESS_THAN", oi.outputs["Random"], share)
    vert = nmath(nt, "LESS_THAN", nmath(nt, "ABSOLUTE", nz), 0.5)
    s = nmath(nt, "MULTIPLY", nmath(nt, "MULTIPLY", nmath(nt, "ADD", 0.08, fade), on), vert)
    p.inputs["Emission Color"].default_value = srgb("#ffc985")
    nt.links.new(nmath(nt, "MULTIPLY", s, glow), p.inputs["Emission Strength"])
    fogged(nt, p.outputs[0])
    return m


class Geo:
    """Boxes, pyramids and flat polygons gathered into one mesh, each face with a material slot."""

    def __init__(self):
        self.v, self.f, self.mi = [], [], []

    def poly(self, pts, mi):
        b = len(self.v)
        self.v += pts
        self.f.append(tuple(range(b, b + len(pts))))
        self.mi.append(mi)

    def box(self, x0, x1, y0, y1, z0, z1, mi):
        b = len(self.v)
        self.v += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                   (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        for fc in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.f.append(tuple(b + i for i in fc))
            self.mi.append(mi)

    def frustum(self, cx, cy, w0, d0, w1, d1, z0, z1, mi):
        """A square-section taper from half sizes (w0, d0) at z0 to (w1, d1) at z1; w1 = d1 = 0 is a pyramid."""
        b = len(self.v)
        self.v += [(cx - w0, cy - d0, z0), (cx + w0, cy - d0, z0), (cx + w0, cy + d0, z0), (cx - w0, cy + d0, z0),
                   (cx - w1, cy - d1, z1), (cx + w1, cy - d1, z1), (cx + w1, cy + d1, z1), (cx - w1, cy + d1, z1)]
        for fc in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            self.f.append(tuple(b + i for i in fc))
            self.mi.append(mi)

    def build(self, name, mats, link=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in mats:
            me.materials.append(m)
        for p, i in zip(me.polygons, self.mi):
            p.material_index = i
        me.update()
        ob = bpy.data.objects.new(name, me)
        if link:
            scene.collection.objects.link(ob)
        return ob


FAC, STONE, GILT, CROWN, DARK = range(5)   # material slots of a tower mesh


def deco_tower(g, rng, w, d, h, kind, cw=1.6, step=8.0, pier=(0.35, 0.55)):
    """One Art Deco tower centred on the origin: a shaft of setback tiers with fluted stone piers and a gilt band
    at each setback, then a crown of kind 'stepped' (ziggurat steps and a needle), 'spire' (a long tapering
    spire on a short lantern), 'fan' (a sunburst half-disc on each face over the steps) or 'flat' (a parapet
    with corner pinnacles). Half sizes w, d snap to the window grid so the piers line up with the windows;
    pier is the half width and depth of each fluted pier."""
    pw, pd = pier
    def snap(v):
        return max(2 * cw, round(v / cw) * cw)
    w, d = snap(w), snap(d)
    crown_h = 0.0 if kind == "flat" else h * rng.uniform(0.16, 0.24)
    shaft = h - crown_h
    n = rng.choice((2, 3, 3, 4)) if shaft > 60 else 1
    cuts = sorted(rng.uniform(0.45, 0.95) for _ in range(n - 1))
    tops = [round(shaft * c / 3.8) * 3.8 for c in cuts] + [round(shaft / 3.8) * 3.8]
    z = 0.0
    for i, top in enumerate(tops):
        g.box(-w, w, -d, d, z, top, FAC)
        # fluted piers: every fourth window column a stone pier standing proud, running past the setback
        for (span, other, axis) in ((w, d, "x"), (d, w, "y")):
            k = int(span / (4 * cw))
            for j in range(-k, k + 1):
                a = j * 4 * cw
                for sgn in (-1, 1):
                    o = sgn * other
                    if axis == "x":
                        g.box(a - pw, a + pw, min(o, o + sgn * pd), max(o, o + sgn * pd), z, top + 1.4, STONE)
                    else:
                        g.box(min(o, o + sgn * pd), max(o, o + sgn * pd), a - pw, a + pw, z, top + 1.4, STONE)
        # the setback's parapet with a gilt band under its coping
        g.box(-w - 0.6, w + 0.6, -d - 0.6, d + 0.6, top - 1.0, top - 0.3, GILT)
        g.box(-w - 0.3, w + 0.3, -d - 0.3, d + 0.3, top - 0.3, top + 1.2, STONE)
        z = top
        if i < len(tops) - 1:
            f = rng.uniform(0.66, 0.84)
            w, d = snap(w * f), snap(d * f)
    if kind == "flat":
        for sx in (-1, 1):
            for sy in (-1, 1):
                g.frustum(sx * (w - 1.2), sy * (d - 1.2), 1.2, 1.2, 0.0, 0.0, z, z + 9.0, CROWN)
        return
    z0 = math.ceil(z / step) * step
    g.box(-w, w, -d, d, z, z0, STONE)
    z = z0
    steps = max(3, int(crown_h * (0.55 if kind != "spire" else 0.3) / step))
    dw = max(1.2, min(w, d) * 0.55 / steps)
    for s in range(steps):
        w1, d1 = w - dw * s, d - dw * s
        if w1 < 1.5 or d1 < 1.5:
            break
        g.box(-w1, w1, -d1, d1, z, z + step, CROWN)
        g.box(-w1 - 0.25, w1 + 0.25, -d1 - 0.25, d1 + 0.25, z + step - 0.6, z + step, GILT)
        if kind == "fan" and s == 0:
            # a gilt sunburst half-disc on each face, standing on the first step
            r = min(w1, d1) * 0.8
            for (ax, sgn) in (("x", -1), ("x", 1), ("y", -1), ("y", 1)):
                o = (d1 if ax == "x" else w1) + 0.3
                pts = []
                for q in range(25):
                    a = math.pi * q / 24
                    c, s_ = r * math.cos(a), z + step + r * math.sin(a)
                    pts.append((c, sgn * o, s_) if ax == "x" else (sgn * o, c, s_))
                g.poly(pts if sgn < 0 else pts[::-1], GILT)
        z += step
    wt = max(1.0, min(w, d) - dw * steps)
    if kind == "spire":
        g.frustum(0, 0, wt, wt, wt * 0.7, wt * 0.7, z, z + step * 1.5, GILT)
        g.frustum(0, 0, wt * 0.7, wt * 0.7, 0.0, 0.0, z + step * 1.5, h + crown_h * 0.25, GILT)
    elif kind == "stepped":
        g.frustum(0, 0, wt * 0.45, wt * 0.45, 0.0, 0.0, z, h + crown_h * 0.15, GILT)
    else:
        g.frustum(0, 0, wt * 0.6, wt * 0.6, 0.0, 0.0, z, h, STONE)


def tower_object(name, mats, seed, w, d, h, kind, **kw):
    g = Geo()
    deco_tower(g, random.Random(seed), w, d, h, kind, **kw)
    ob = g.build(name, mats, link=False)
    ob["height"] = h
    return ob


def place(proto, x, y, rot, s):
    ob = bpy.data.objects.new(proto.name + "-i", proto.data)     # linked copy: shares the mesh
    ob.location = (x, y, 0.0)
    ob.rotation_euler = (0.0, 0.0, rot)
    ob.scale = (s, s, s)
    scene.collection.objects.link(ob)
    return ob


def sky_world(stops, strength=1.0, glow_dir=(0.0, 1.0, 0.0), glow_col="#e0a066", glow=0.0, glow_pow=6.0):
    """A sky graded by elevation (stops are (sin elevation remapped to 0..1 from -0.1..1, colour)) with a warm
    lobe toward glow_dir, where the sun has just set or is about to."""
    nt = world.node_tree
    bg = nt.nodes["Background"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "NORMALIZE"
    nt.links.new(tc.outputs["Generated"], vm.inputs[0])
    _, _, z = nsep(nt, vm.outputs[0])
    fac = nmath(nt, "DIVIDE", nmath(nt, "ADD", z, 0.1), 1.1, clamp=True)
    col = nramp(nt, fac, stops)
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(vm.outputs[0], dot.inputs[0])
    gd = math.sqrt(sum(c * c for c in glow_dir))
    dot.inputs[1].default_value = tuple(c / gd for c in glow_dir)
    lobe = nmath(nt, "POWER", nmath(nt, "MAXIMUM", dot.outputs["Value"], 0.0), glow_pow)
    lobe = nmath(nt, "MULTIPLY", lobe, nmath(nt, "SUBTRACT", 1.0, nmath(nt, "MULTIPLY", fac, 1.6), clamp=True))
    add = nt.nodes.new("ShaderNodeMix")
    add.data_type = "RGBA"
    add.blend_type = "ADD"
    nt.links.new(nmath(nt, "MULTIPLY", lobe, glow), add.inputs[0])
    nt.links.new(col, add.inputs[6])
    add.inputs[7].default_value = srgb(glow_col)
    nt.links.new(add.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength


def pcamera(loc, rot, lens=28.0, dof=None):
    cam = bpy.data.cameras.new("pcam")
    cam.lens = lens
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.clip_start = 0.1
    cam.clip_end = 40000.0
    if dof:
        cam.dof.use_dof = True
        cam.dof.focus_distance, cam.dof.aperture_fstop = dof
    ob = bpy.data.objects.new("pcam", cam)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    scene.collection.objects.link(ob)
    scene.camera = ob
    return ob


def plight(kind, loc, rot, energy, size=1.0, color=(1.0, 0.95, 0.88), spot=None, glossy=True):
    """A light the camera never sees directly; glossy=False hides it from reflections too."""
    li = bpy.data.lights.new(kind, kind)
    li.energy = energy
    li.color = color
    if kind == "AREA":
        li.size = size
    elif kind == "SUN":
        li.angle = math.radians(size)
    else:
        li.shadow_soft_size = size
    if kind == "SPOT" and spot:
        li.spot_size, li.spot_blend = math.radians(spot[0]), spot[1]
    ob = bpy.data.objects.new(kind, li)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    ob.visible_camera = False
    ob.visible_glossy = glossy
    scene.collection.objects.link(ob)
    return ob


def streets(name, block, street, lamp_every=24.0, glow=1.0, x0=-20000, x1=20000, y0=-200, y1=30000):
    """The ground: dark blocks, faintly lit asphalt in a street grid and a sodium lamp every lamp_every metres
    along both kerbs, every fifth street an avenue lit brighter."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb("#101415")
    p.inputs["Roughness"].default_value = 0.85
    tc = nt.nodes.new("ShaderNodeTexCoord")
    x, y, _ = nsep(nt, tc.outputs["Object"])

    def kerb(a):
        t = nmath(nt, "FRACT", nmath(nt, "ADD", nmath(nt, "DIVIDE", a, block), 0.5))
        return nmath(nt, "MULTIPLY", nmath(nt, "MINIMUM", t, nmath(nt, "SUBTRACT", 1.0, t)), block)

    def avenue(a):
        t = nmath(nt, "FRACT", nmath(nt, "ADD", nmath(nt, "DIVIDE", a, block * 5), 0.5 / 5))
        near = nmath(nt, "MINIMUM", t, nmath(nt, "SUBTRACT", 1.0, t))
        return nmath(nt, "LESS_THAN", near, 0.5 / (block * 5) * street)

    dx, dy = kerb(x), kerb(y)
    half = street / 2
    road = nmath(nt, "MAXIMUM", nmath(nt, "LESS_THAN", dx, half), nmath(nt, "LESS_THAN", dy, half))
    lamp_x = nmath(nt, "MULTIPLY", between(nt, dx, half - 1.2, half - 0.4),
                   nmath(nt, "LESS_THAN", nmath(nt, "FRACT", nmath(nt, "DIVIDE", y, lamp_every)), 0.07))
    lamp_y = nmath(nt, "MULTIPLY", between(nt, dy, half - 1.2, half - 0.4),
                   nmath(nt, "LESS_THAN", nmath(nt, "FRACT", nmath(nt, "DIVIDE", x, lamp_every)), 0.07))
    lamps = nmath(nt, "MAXIMUM", lamp_x, lamp_y)
    av = nmath(nt, "MAXIMUM", avenue(x), avenue(y))
    s = nmath(nt, "ADD", nmath(nt, "MULTIPLY", road, nmath(nt, "ADD", 0.05, nmath(nt, "MULTIPLY", av, 0.12))),
              nmath(nt, "MULTIPLY", lamps, nmath(nt, "ADD", 2.5, nmath(nt, "MULTIPLY", av, 3.0))))
    p.inputs["Emission Color"].default_value = srgb("#ffb066")
    nt.links.new(nmath(nt, "MULTIPLY", s, glow), p.inputs["Emission Strength"])
    fogged(nt, p.outputs[0])
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(m)
    scene.collection.objects.link(ob)
    return ob


def beam(origin, yaw, pitch, length, r0, r1, strength=0.6, color="#cfe3e6"):
    """A searchlight beam faked as a glowing open cone: brightest along its core and at its source, fading out
    along its length; it adds light and hides nothing behind it."""
    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=r1, radius2=r0, depth=length, end_fill_type="NOTHING")
    ob = bpy.context.active_object
    m = bpy.data.materials.new("beam")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    _, _, gz = nsep(nt, tc.outputs["Generated"])
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    core = nmath(nt, "POWER", nmath(nt, "SUBTRACT", 1.0, lw.outputs["Facing"]), 3.0)
    along = nmath(nt, "POWER", gz, 2.2)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = srgb(color)
    nt.links.new(nmath(nt, "MULTIPLY", nmath(nt, "MULTIPLY", core, along), strength), em.inputs["Strength"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(tr.outputs[0], add.inputs[0])
    nt.links.new(em.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    ob.data.materials.append(m)
    ob.visible_shadow = False
    ob.visible_diffuse = False
    ob.visible_glossy = False
    # the cone's narrow end (top, +z) is the lamp: point the cone's -z along the beam, then move it so the
    # narrow end sits at the origin
    yaw_r, pitch_r = math.radians(yaw), math.radians(pitch)
    dvec = (math.cos(pitch_r) * math.sin(yaw_r), math.cos(pitch_r) * math.cos(yaw_r), math.sin(pitch_r))
    from mathutils import Vector
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(dvec).to_track_quat("-Z", "Y")
    ob.location = tuple(o + c * length / 2 for o, c in zip(origin, dvec))
    return ob


def low_mist(loc, size, density, color):
    """A box of scattering mist, thickest at the ground and gone at its top, lit by the streets below it."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    ob = bpy.context.active_object
    ob.scale = size
    m = bpy.data.materials.new("mist")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = srgb(color)
    vol.inputs["Anisotropy"].default_value = 0.3
    tc = nt.nodes.new("ShaderNodeTexCoord")
    _, _, gz = nsep(nt, tc.outputs["Generated"])
    d = nmath(nt, "MULTIPLY", nmath(nt, "POWER", nmath(nt, "SUBTRACT", 1.0, gz, clamp=True), 2.5), density)
    nt.links.new(d, vol.inputs["Density"])
    nt.links.new(vol.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    ob.data.materials.append(m)
    return ob


def tower_set(prefix, mats, specs, **kw):
    return [tower_object(f"{prefix}{i}", mats, seed, w, d, h, kind, **kw)
            for i, (seed, w, d, h, kind) in enumerate(specs)]


# --- metropol: the city at blue hour from a high terrace --------------------------------------------------
def metropol():
    """Blue hour over an invented Art Deco city, seen from the setback terrace of a tower 230 m up: a gilt sunburst
    finial and the stepped parapet in front, floodlit crowns and needles in the middle distance, a street grid
    of sodium light between thousands of windows, and the far city dissolving into the warm haze under the sky.
    Every tower is one of a few dozen meshes, placed as linked copies."""
    persp_setup()
    HAZE.update(color="#53675f", strength=0.32, dist=2600.0, max=1.0, low=4.5, low_h=90.0)
    sky_world([(0.0, "#53675f"), (0.0909, "#53675f"), (0.115, "#b58260"), (0.15, "#6f7468"), (0.23, "#2f4d5a"),
               (0.45, "#163440"), (1.0, "#08171d")], strength=0.36, glow_dir=(-0.6, 1.0, 0.0),
              glow_col="#e09a5c", glow=0.25, glow_pow=12.0)
    rng = random.Random(1925)

    fac = facade("facade", stone="#474c52", lit=0.3, glow=6.0)
    stone = pmat("stone", "#6a675f", roughness=0.7)
    gilt = pmat("gilt", "#e0b25a", metallic=1.0, roughness=0.3, emit="#ffcf8a", emit_strength=0.35)
    crown = crownlit("crown", share=0.35)
    dark = pmat("roof", "#1c2224", roughness=0.8)
    mats = [fac, stone, gilt, crown, dark]

    kinds = ("stepped", "spire", "fan", "flat")
    tall = tower_set("t", mats, [(s, rng.uniform(9, 20), rng.uniform(9, 20), rng.uniform(90, 240),
                                  rng.choice(kinds[:3])) for s in range(18)])
    low = tower_set("l", mats, [(100 + s, rng.uniform(12, 30), rng.uniform(12, 30), rng.uniform(16, 70), "flat")
                                for s in range(10)])
    heroes = tower_set("h", [fac, stone, gilt, crownlit("crown-hero", share=1.1), dark], [(500, 24, 22, 340, "spire"), (501, 26, 26, 330, "fan"),
                                   (502, 20, 24, 300, "stepped"), (503, 22, 18, 350, "spire")])

    streets("streets", 110.0, 22.0, x0=-80000, x1=80000, y1=80000)

    B = 110.0
    downtowns = [(-260.0, 1150.0, 650.0), (520.0, 2300.0, 800.0), (-1300.0, 2900.0, 700.0)]
    for by in range(1, 80):
        for bx in range(-60, 61):
            cx, cy = bx * B, by * B
            if abs(cx) > cy * 0.75 + 150:
                continue
            if by >= 42:                                          # the far city: sparse, only towers
                if rng.random() < 0.3:
                    proto = rng.choice(tall)
                    place(proto, cx, cy, rng.choice((0, 0.5, 1.0, 1.5)) * math.pi, rng.uniform(0.8, 1.25))
                continue
            if cy < 160 and abs(cx) < 60:
                continue                                          # our own tower's foot
            core = max(math.exp(-(math.hypot(cx - dx, cy - dy) / r) ** 2) for dx, dy, r in downtowns)
            lots = [(0, 0, 44.0)] if rng.random() < 0.35 + 0.4 * core else \
                [(qx * 22, qy * 22, 21.0) for qx in (-1, 1) for qy in (-1, 1)]
            for (ox, oy, room) in lots:
                if rng.random() < 0.12:
                    continue
                want = 25 + 230 * core * rng.random() ** 1.3 + 40 * rng.random()
                pool = tall if want > 85 else low
                proto = min(pool, key=lambda t: abs(t["height"] - want) + rng.uniform(0, 60))
                s = max(0.7, min(1.25, want / proto["height"]))
                place(proto, cx + ox + rng.uniform(-2, 2), cy + oy + rng.uniform(-2, 2),
                      rng.choice((0, 0.5, 1.0, 1.5)) * math.pi, s if room > 30 else min(s, 0.95))

    # the heroes stand clear in the middle distance
    for proto, (x, y) in zip(heroes, [(-150.0, 720.0), (260.0, 1050.0), (-620.0, 1500.0), (900.0, 1900.0)]):
        place(proto, x, y, 0.0, 1.0)

    # searchlights from two far crowns, crossing low over the skyline
    beam((-900.0, 2600.0, 300.0), 22.0, 48.0, 1100.0, 1.5, 50.0, strength=0.22)
    beam((700.0, 3000.0, 280.0), -28.0, 44.0, 1100.0, 1.5, 50.0, strength=0.2)

    # the terrace: parapet with stepped merlons, gilt band and coping, a sunburst finial at the left
    g = Geo()
    py = 12.0
    top = 224.0
    g.box(-30, 30, py, py + 0.7, 218.0, top - 0.35, STONE)
    g.box(-30, 30, py - 0.12, py + 0.82, top - 0.35, top, STONE)            # coping
    g.box(-30, 30, py - 0.04, py, top - 0.8, top - 0.5, GILT)
    for xi in range(-12, 13):
        x = xi * 0.55
        g.box(x - 0.09, x + 0.09, py - 0.1, py, 218.0, top - 0.9, STONE)    # flutes
    for x in (4.2, 9.6):
        for k, hw in enumerate((0.75, 0.5, 0.27)):
            g.box(x - hw, x + hw, py - 0.05 - 0.04 * k, py + 0.75, top + 0.45 * k, top + 0.45 * (k + 1), STONE)
            g.box(x - hw - 0.03, x + hw + 0.03, py - 0.1 - 0.04 * k, py + 0.8, top + 0.45 * (k + 1) - 0.08,
                  top + 0.45 * (k + 1), GILT)
    # the finial's pedestal, a pier of the tower rising past the parapet, and its stepped plinth
    fx, fy = -5.0, 15.0
    g.box(fx - 1.9, fx + 1.9, fy - 1.2, fy + 1.2, 150.0, top, STONE)
    g.box(fx - 1.98, fx + 1.98, fy - 1.28, fy + 1.28, top - 0.5, top - 0.3, GILT)
    for k, (hw, hd) in enumerate(((1.6, 0.9), (1.25, 0.7), (0.9, 0.5))):
        g.box(fx - hw, fx + hw, fy - hd, fy + hd, top + 0.4 * k, top + 0.4 * (k + 1), STONE)
        g.box(fx - hw - 0.04, fx + hw + 0.04, fy - hd - 0.04, fy + hd + 0.04, top + 0.4 * (k + 1) - 0.07,
              top + 0.4 * (k + 1), GILT)
    g.build("terrace", [fac, pmat("stone-near", "#16302c", roughness=0.25, coat=0.8, fog=False),
                        pmat("gilt-near", "#e0b25a", metallic=1.0, roughness=0.22, fog=False), crown, dark])
    # the sunburst: rays long and short, three arcs, a boss at the hub
    hub = (fx, fy, top + 1.25)
    rays, arcs_ = [], []
    R = 2.7
    for k in range(1, 26):
        a = math.pi * k / 26
        r1 = R * (1.0 if k % 2 == 0 else 0.82)
        rays.append([(hub[0] + 0.35 * math.cos(a), fy, hub[2] + 0.35 * math.sin(a)),
                     (hub[0] + r1 * math.cos(a), fy, hub[2] + r1 * math.sin(a))])
    for r in (0.7, 1.4, 2.1):
        arcs_.append([(hub[0] + r * math.cos(math.pi * q / 60), fy - 0.02, hub[2] + r * math.sin(math.pi * q / 60))
                      for q in range(61)])
    gold_near = bpy.data.materials["gilt-near"]
    wire("finial-rays", rays, 0.045, gold_near, resolution=2)
    wire("finial-arcs", arcs_, 0.03, gold_near, resolution=2)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.32, location=hub, segments=48, ring_count=24)
    boss = bpy.context.active_object
    boss.scale = (1.0, 0.5, 1.0)
    boss.data.materials.append(gold_near)
    bpy.ops.object.shade_smooth()

    # warm lamps on the terrace floor light the parapet and the finial from below
    plight("AREA", (0.0, 4.0, 219.0), (112, 0, 0), 700.0, size=14.0, color=(1.0, 0.78, 0.5), glossy=False)
    plight("AREA", (fx + 0.8, fy - 2.0, top + 3.5), (42, 0, 20), 120.0, size=2.0, color=(1.0, 0.8, 0.55))
    pcamera((0.0, 0.0, 230.0), (81.0, 0.0, 0.0), lens=28.0)


def look(cam_loc, target, lens, dof=None):
    from mathutils import Vector
    ob = pcamera(cam_loc, (0, 0, 0), lens=lens, dof=dof)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (Vector(target) - Vector(cam_loc)).to_track_quat("-Z", "Y")
    return ob


def varc(cx, cy, cz, r, axis, sgn, n=48, a0=0.0, a1=180.0, out=0.0):
    """Points on a vertical half circle on a tower face: axis 'x' runs along x at y = cy, 'y' along y at
    x = cx; out pushes the points off the face by that much (sgn gives the face's outward side)."""
    pts = []
    for q in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * q / n)
        c, z = r * math.cos(a), cz + r * math.sin(a)
        pts.append((cx + c, cy + sgn * out, z) if axis == "x" else (cx + sgn * out, cy + c, z))
    return pts


# --- krone: one crown at golden hour ------------------------------------------------------------------------
def krone():
    """The crown of one tower in the last sun: four receding tiers, each face of each tier carrying a sunburst
    arch (jade enamel half-disc, gilt ribs and rims, lit slots between the ribs, a copper boss) in a stepped
    frame, gilt-capped corner piers, a fluted lantern and a ringed needle on top. Other crowns stand soft in the
    warm haze behind it."""
    persp_setup(exposure=0.3, look="AgX - Punchy")
    HAZE.update(color="#d98a5e", strength=0.26, dist=2600.0, max=0.85)
    sky_world([(0.0, "#d98a5e"), (0.0909, "#d98a5e"), (0.13, "#e6a070"), (0.2, "#c89a88"), (0.32, "#6f8a96"),
               (0.55, "#2f5868"), (1.0, "#163240")], strength=0.26, glow_dir=(0.95, 0.1, 0.06),
              glow_col="#ffb36a", glow=1.5, glow_pow=10.0)
    rng = random.Random(1930)

    fac = facade("facade", stone="#b3a68b", lit=0.22, glow=3.0)
    stone = fluted("stone", "#c2b496")
    gilt = pmat("gilt", "#e8b04a", metallic=1.0, roughness=0.3, emit="#ffcf8a", emit_strength=0.12)
    crown = crownlit("crown", stone="#d9ccae", glow=0.35, share=0.3)
    dark = pmat("roof", "#2b2f2e", roughness=0.8)
    enamel = pmat("enamel", "#1d5752", roughness=0.18, coat=1.0)
    copper = pmat("copper-p", "#c8714a", metallic=1.0, roughness=0.2)
    slot = pmat("slot", "#20150c", roughness=0.4, emit="#ff8a3c", emit_strength=0.55)
    mats = [fac, stone, gilt, crown, dark, enamel, copper, slot]
    ENAMEL, COPPER_, SLOT = 5, 6, 7

    # the tower: two shaft tiers with fluted piers, then the crown, all built about the origin
    g = Geo()
    zs = 150.0
    w = 16.0
    g.box(-19.2, 19.2, -19.2, 19.2, 0.0, zs, FAC)
    g.box(-w, w, -w, w, zs, 238.0, FAC)
    for (z0, z1, hw) in ((0.0, zs, 19.2), (zs, 238.0, w)):
        k = int(hw / 3.2)
        for j in range(-k, k + 1):
            a = j * 3.2
            for sgn in (-1, 1):
                o = sgn * hw
                ya, yb = sorted((o, o + sgn * 0.5))
                g.box(a - 0.32, a + 0.32, ya, yb, z0, z1 + 1.6, STONE)
                g.box(ya, yb, a - 0.32, a + 0.32, z0, z1 + 1.6, STONE)
        g.box(-hw - 0.7, hw + 0.7, -hw - 0.7, hw + 0.7, z1 - 1.2, z1 - 0.4, GILT)
        g.box(-hw - 0.35, hw + 0.35, -hw - 0.35, hw + 0.35, z1 - 0.4, z1 + 1.6, STONE)

    ribs, rims, fine = [], [], []
    z = 238.0
    tiers = [(w, 14.0), (12.2, 12.0), (9.0, 10.5), (6.4, 9.0)]
    for t, (hw, th) in enumerate(tiers):
        g.box(-hw, hw, -hw, hw, z, z + th, STONE)
        r = min(hw * 0.8, th * 0.92)
        for (axis, sgn) in (("x", -1), ("x", 1), ("y", -1), ("y", 1)):
            face = sgn * hw
            # stepped frame around the arch: three nested ziggurat outlines standing off the face
            for s, (fw, fh, off) in enumerate(((r + 1.6, r + 1.2, 0.25), (r + 0.9, r + 0.6, 0.45))):
                if axis == "x":
                    y0, y1 = sorted((face, face + sgn * off))
                    g.box(-fw, -fw + 0.55, y0, y1, z, z + fh, STONE)
                    g.box(fw - 0.55, fw, y0, y1, z, z + fh, STONE)
                    g.box(-fw, fw, y0, y1, z + fh - 0.55, z + fh, STONE if s else GILT)
                else:
                    x0, x1 = sorted((face, face + sgn * off))
                    g.box(x0, x1, -fw, -fw + 0.55, z, z + fh, STONE)
                    g.box(x0, x1, fw - 0.55, fw, z, z + fh, STONE)
                    g.box(x0, x1, -fw, fw, z + fh - 0.55, z + fh, STONE if s else GILT)
            # the enamel half-disc, and lit slots between the ribs in its outer band
            o = 0.5
            n = 48
            disc = varc(0, 0, z + 0.3, r, axis, sgn, n=n, out=0.0)
            disc = [(p[0] + (sgn * (hw + o) if axis == "y" else 0), p[1] + (sgn * (hw + o) if axis == "x" else 0),
                     p[2]) for p in disc]
            g.poly(disc if sgn < 0 else disc[::-1], ENAMEL)
            nrib = 15
            hub = (0.0, sgn * (hw + o + 0.06), z + 0.3) if axis == "x" else (sgn * (hw + o + 0.06), 0.0, z + 0.3)
            for q in range(1, nrib):
                a = math.pi * q / nrib
                p0 = (0.18 * r * math.cos(a), 0.18 * r * math.sin(a))
                p1 = (0.97 * r * math.cos(a), 0.97 * r * math.sin(a))
                pts = [(hub[0] + c, hub[1], hub[2] + s_) if axis == "x" else (hub[0], hub[1] + c, hub[2] + s_)
                       for c, s_ in (p0, p1)]
                ribs.append(pts)
                # slot between this rib and the next: a thin wedge, lit from inside
                a1 = math.pi * (q + 0.5) / nrib
                for (ra, rb) in ((0.62, 0.9),):
                    da = 0.22 / nrib * math.pi
                    corners = [(ra * r * math.cos(a1 - da), ra * r * math.sin(a1 - da)),
                               (rb * r * math.cos(a1 - da * 0.8), rb * r * math.sin(a1 - da * 0.8)),
                               (rb * r * math.cos(a1 + da * 0.8), rb * r * math.sin(a1 + da * 0.8)),
                               (ra * r * math.cos(a1 + da), ra * r * math.sin(a1 + da))]
                    lift = 0.03 * sgn
                    pts = [(hub[0] + c, hub[1] + lift, hub[2] + s_) if axis == "x" else
                           (hub[0] + lift, hub[1] + c, hub[2] + s_) for c, s_ in corners]
                    g.poly(pts if sgn < 0 else pts[::-1], SLOT)
            cx, cy = (0.0, sgn * (hw + o + 0.08)) if axis == "x" else (sgn * (hw + o + 0.08), 0.0)
            rims.append(varc(cx, cy, z + 0.3, r, axis, 1, n=72))
            for q in range(1, 2 * nrib):
                a = math.pi * q / (2 * nrib)
                ro = r + (0.75 if q % 2 else 0.45)
                ribs.append([(cx + c, cy, z + 0.3 + s_) if axis == "x" else (cx, cy + c, z + 0.3 + s_)
                             for c, s_ in ((r * 1.03 * math.cos(a), r * 1.03 * math.sin(a)),
                                           (ro * math.cos(a), ro * math.sin(a)))])
            fine.append(varc(cx, cy, z + 0.3, r * 0.58, axis, 1, n=56))
            fine.append(varc(cx, cy, z + 0.3, r * 0.3, axis, 1, n=40))
            # copper boss at the hub
            if axis == "x":
                g.box(-0.9, 0.9, *sorted((sgn * (hw + o), sgn * (hw + o + 0.5))), z + 0.3, z + 1.6, COPPER_)
            else:
                g.box(*sorted((sgn * (hw + o), sgn * (hw + o + 0.5))), -0.9, 0.9, z + 0.3, z + 1.6, COPPER_)
        # corner piers with stepped gilt caps
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py_ = sx * (hw - 0.9), sy * (hw - 0.9)
                g.box(px - 1.3, px + 1.3, py_ - 1.3, py_ + 1.3, z, z + th + 1.0, STONE)
                for c, (cw_, ch) in enumerate(((1.0, 1.0), (0.65, 1.0), (0.3, 1.6))):
                    zc = z + th + 1.0 + c * 1.0
                    g.frustum(px, py_, cw_, cw_, cw_ * (0.95 if c < 2 else 0.0), cw_ * (0.95 if c < 2 else 0.0),
                              zc, zc + ch, GILT)
        g.box(-hw - 0.3, hw + 0.3, -hw - 0.3, hw + 0.3, z + th - 0.5, z + th, GILT)
        z += th
    # the lantern: fluted, an octagon of stone with gilt flutes, then the needle with gilt rings
    lw = 4.6
    g.box(-lw, lw, -lw, lw, z, z + 7.0, STONE)
    for j in range(-3, 4):
        a = j * 1.3
        for sgn in (-1, 1):
            g.box(a - 0.18, a + 0.18, *sorted((sgn * lw, sgn * (lw + 0.3))), z, z + 7.0, GILT)
            g.box(*sorted((sgn * lw, sgn * (lw + 0.3))), a - 0.18, a + 0.18, z, z + 7.0, GILT)
    z += 7.0
    g.frustum(0, 0, lw + 0.4, lw + 0.4, 3.2, 3.2, z, z + 2.0, GILT)
    z += 2.0
    for k in range(5):
        r0, r1 = 3.0 * (1 - k / 5), 3.0 * (1 - (k + 1) / 5)
        g.frustum(0, 0, r0, r0, r1 * 1.08, r1 * 1.08, z, z + 8.0, GILT)
        g.frustum(0, 0, r1 * 1.3, r1 * 1.3, r1 * 1.3, r1 * 1.3, z + 8.0, z + 9.0, STONE)
        z += 9.0
    g.frustum(0, 0, 0.5, 0.5, 0.0, 0.0, z, z + 8.0, GILT)
    tower = g.build("krone", mats)
    tower.rotation_euler = (0, 0, math.radians(38))
    gold_m = gilt
    for nm, pl, rad in (("ribs", ribs, 0.16), ("rims", rims, 0.28), ("fine", fine, 0.1)):
        wob = wire(nm, pl, rad, gold_m, resolution=2)
        wob.rotation_euler = tower.rotation_euler

    # other crowns, soft in the haze behind
    kinds = ("stepped", "spire", "fan")
    protos = tower_set("b", [fac, stone, gilt, crown, dark],
                       [(s, rng.uniform(12, 22), rng.uniform(12, 22), rng.uniform(230, 330), kinds[s % 3])
                        for s in range(9)])
    spots = [(260, 420), (520, 760), (140, 980), (860, 1300), (420, 1650), (-120, 1450), (-380, 900),
             (1150, 700), (700, 2100), (-260, 2300), (60, 2900), (1500, 1900), (330, 260), (640, 480),
             (980, 1050), (-520, 1600), (-760, 2400), (1300, 2500), (260, 2000), (-90, 650), (40, 1900)]
    for k, (x, y) in enumerate(spots):
        place(protos[k % len(protos)], x, y, rng.choice((0, 0.5, 1.0)) * math.pi, rng.uniform(0.85, 1.12))
    # and a lower city in front of them, whose crowns fill the bottom of the picture
    for k in range(40):
        x, y = rng.uniform(-900, 1500), rng.uniform(250, 1800)
        if abs(x) < 60 and y < 400:
            continue
        place(protos[k % len(protos)], x, y, rng.choice((0, 0.5, 1.0)) * math.pi, rng.uniform(0.5, 0.75))

    # the low sun from the right and a little in front, so the faces catch it at an angle
    plight("SUN", (0, 0, 0), (83, 0, 72), 8.0, size=1.0, color=(1.0, 0.52, 0.24))
    look((62.0, -112.0, 258.0), (22.0, 0.0, 288.0), lens=35.0, dof=(125.0, 2.8))


# --- juv: the street canyon, looking up --------------------------------------------------------------------
def juv():
    """Night, from the middle of an avenue looking steeply up: the walls of towers on both sides lean in toward
    a strip of night sky, every setback's gilt band and floodlit crown stepping inward overhead, windows lit
    warm, the street lamps washing the lower floors, one searchlight crossing the strip of sky."""
    persp_setup()
    HAZE.update(color="#2a3a3c", strength=0.6, dist=900.0, max=0.85)
    sky_world([(0.0, "#3a3a36"), (0.2, "#1f3036"), (0.45, "#0f2229"), (1.0, "#071318")], strength=0.6,
              glow_dir=(0.0, 1.0, 0.25), glow_col="#c88c5c", glow=0.4, glow_pow=4.0)
    rng = random.Random(1931)
    fac = facade("facade", stone="#4c4a46", lit=0.4, glow=4.5)
    stone = pmat("stone", "#9c968a", roughness=0.65)
    gilt = pmat("gilt", "#e0b25a", metallic=1.0, roughness=0.25, emit="#ffcf8a", emit_strength=0.8)
    crown = crownlit("crown", glow=2.2, share=0.8)
    dark = pmat("roof", "#1c2224", roughness=0.8)
    mats = [fac, stone, gilt, crown, dark]
    kinds = ("stepped", "spire", "fan", "stepped")
    protos = tower_set("j", mats, [(300 + s, rng.uniform(13, 19), rng.uniform(13, 19), rng.uniform(150, 320),
                                    kinds[s % 4]) for s in range(10)], pier=(0.6, 1.6))
    street = 24.0
    for side in (-1, 1):
        y = -30.0
        k = 0
        while y < 700:
            proto = protos[(k * 3 + (side > 0) * 5) % len(protos)]
            hw = 20.0
            place(proto, side * (street + hw), y + hw, rng.choice((0, 1)) * math.pi, rng.uniform(0.95, 1.1))
            y += 2 * hw + rng.uniform(2.0, 6.0)
            k += 1
    plane_me = bpy.data.meshes.new("road")
    plane_me.from_pydata([(-400, -200, 0), (400, -200, 0), (400, 2000, 0), (-400, 2000, 0)], [], [(0, 1, 2, 3)])
    road = bpy.data.objects.new("road", plane_me)
    road.data.materials.append(dark)
    scene.collection.objects.link(road)
    # sodium wash from the street up the lower floors, both sides
    for side in (-1, 1):
        for y in (0.0, 60.0, 140.0, 260.0):
            plight("AREA", (side * (street - 2.0), y, 1.5), (0, side * -162, 0), 6000.0, size=16.0,
                   color=(1.0, 0.7, 0.42))
    beam((60.0, 520.0, 330.0), -110.0, 70.0, 1800.0, 1.2, 60.0, strength=0.5)
    closer = tower_object("closer", mats, 777, 26, 26, 420, "spire", pier=(0.6, 1.6))
    place(closer, 0.0, 760.0, 0.0, 1.0)
    pcamera((0.0, 0.0, 2.0), (146.0, 0.0, 0.0), lens=20.0)


camera()
{"skjell": skjell, "vifter": vifter, "soloppgang": soloppgang,
 "metropol": metropol, "krone": krone, "juv": juv}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
