# Ped Nordlys: four wallpapers built in Blender from geometry and procedural shaders (no image model, no textures,
# no HDRI). The colours are the theme's own: green-black night, aurora green, cyan and violet.
#
#   blender -b -P nordlys.py -- <fjell|gardin|korona|dis> <out.png> [width height samples supersample]
#
# fjell:  the heavy one. Ridged mountains with snow and rock over a still lake that mirrors them, stars, and the
#         aurora as real volumetric curtains behind the peaks. Minutes per frame on the GPU.
# gardin: no ground; looking up at the arc two curtains draw as they run away from the viewer.
# korona: looking straight up into a corona: the curtains' rays converge towards the zenith.
# dis:    a quiet dark one for work: a low band of aurora seen through a lens focused close, every edge soft.
# The aurora is an emission-only volume: in each curtain box, a thin folded sheet whose lower edge is sharp and
# bright green and whose light fades upwards into violet, broken into vertical rays by stretched noise.
# supersample N renders at N times the size and averages each N x N block down. RENDER_DEVICE=CPU in the
# environment keeps the render off the GPU.

import math
import os
import sys

import bpy
from mathutils import Vector, noise

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "fjell"
OUT = args[1] if len(args) > 1 else f"/tmp/{MODE}.png"
W = int(args[2]) if len(args) > 2 else 1920
H = int(args[3]) if len(args) > 3 else 1200
SAMPLES = int(args[4]) if len(args) > 4 else 128
SS = int(args[5]) if len(args) > 5 else 1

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
scene.cycles.max_bounces = 6
scene.cycles.volume_bounces = 0
scene.cycles.volume_step_rate = 0.5
scene.cycles.volume_max_steps = 2048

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


def srgb(hexstr):
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


# --- node helpers -------------------------------------------------------------------------------------------
def plug(nt, value, socket):
    if isinstance(value, (int, float)):
        socket.default_value = value
    else:
        nt.links.new(value, socket)


def m(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    plug(nt, a, n.inputs[0])
    if b is not None:
        plug(nt, b, n.inputs[1])
    return n.outputs[0]


def xyz(nt, x, y, z):
    n = nt.nodes.new("ShaderNodeCombineXYZ")
    for i, v in enumerate((x, y, z)):
        plug(nt, v, n.inputs[i])
    return n.outputs[0]


def noise1(nt, vec, scale, detail=2.0, roughness=0.5):
    n = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(vec, n.inputs["Vector"])
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = roughness
    return n.outputs["Fac"]


def remap(nt, v, a, b, c=0.0, d=1.0, smooth=True):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
    plug(nt, v, n.inputs["Value"])
    n.inputs["From Min"].default_value = a
    n.inputs["From Max"].default_value = b
    n.inputs["To Min"].default_value = c
    n.inputs["To Max"].default_value = d
    return n.outputs["Result"]


def ramp(nt, fac, stops):
    n = nt.nodes.new("ShaderNodeValToRGB")
    cr = n.color_ramp
    while len(cr.elements) < len(stops):
        cr.elements.new(0.5)
    for el, (pos, col) in zip(cr.elements, stops):
        el.position = pos
        el.color = srgb(col) if isinstance(col, str) else col
    plug(nt, fac, n.inputs["Fac"])
    return n.outputs["Color"]


# --- sky ----------------------------------------------------------------------------------------------------
def sky(zenith="#030605", horizon="#0c1a16", stars=1.0, star_scale=260.0, glow=0.0):
    """Night sky: a gradient by height, a field of stars of varied brightness, an optional green glow low down."""
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    up = m(nt, "MAXIMUM", sep.outputs[2], 0.0)
    base = ramp(nt, m(nt, "POWER", up, 0.45), [(0.0, horizon), (1.0, zenith)])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = star_scale
    nt.links.new(tc.outputs["Generated"], vor.inputs["Vector"])
    dot = remap(nt, vor.outputs["Distance"], 0.0, 0.09, 1.0, 0.0)
    sepc = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(vor.outputs["Color"], sepc.inputs[0])
    bright = m(nt, "POWER", remap(nt, sepc.outputs[0], 0.45, 1.0, 0.0, 1.0, smooth=False), 3.0)
    star = m(nt, "MULTIPLY", m(nt, "MULTIPLY", dot, bright), 6.0 * stars)
    star = m(nt, "MULTIPLY", star, remap(nt, sep.outputs[2], 0.02, 0.25))      # fewer near the haze at the horizon
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "ADD"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(base, mix.inputs["A"])
    starc = nt.nodes.new("ShaderNodeCombineColor")
    for i, tint in enumerate((0.85, 0.95, 1.0)):
        nt.links.new(m(nt, "MULTIPLY", star, tint), starc.inputs[i])
    nt.links.new(starc.outputs[0], mix.inputs["B"])
    out = mix.outputs["Result"]
    if glow:
        g = m(nt, "MULTIPLY", m(nt, "POWER", m(nt, "SUBTRACT", 1.0, remap(nt, up, 0.0, 0.35, 0.0, 1.0)), 2.0), glow)
        gmix = nt.nodes.new("ShaderNodeMix")
        gmix.data_type = "RGBA"
        gmix.blend_type = "ADD"
        nt.links.new(g, gmix.inputs["Factor"])
        nt.links.new(out, gmix.inputs["A"])
        gmix.inputs["B"].default_value = srgb("#1f6b47")
        out = gmix.outputs["Result"]
    nt.links.new(out, bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0


# --- aurora -------------------------------------------------------------------------------------------------
def curtain(name, loc, size, rot_z=0.0, seed=0.0, fold=0.18, folds=1.6, width=0.035, base=0.12, decay=0.35,
            strength=60.0, rays=90.0, violet=0.55, halo=0.08, edge=(-0.012, 0.01), below=0.0, palette=None, ends=0.22):
    """A box of emission-only volume. Inside it, in the box's 0..1 coordinates (u along, v across, w up), a sheet
    folds across v as it runs along u; its lower edge (w = base, wavering) is sharp, and its light decays upwards
    and turns from green through teal into violet."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    ob.rotation_euler[2] = math.radians(rot_z)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    out = nt.nodes["Material Output"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    u, v, w = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    # the fold: a slow sine plus noise, both along u
    wave = m(nt, "SINE", m(nt, "ADD", m(nt, "MULTIPLY", u, 2 * math.pi * folds), seed))
    wob = m(nt, "SUBTRACT", noise1(nt, xyz(nt, u, seed, 0.0), 3.0, 3.0), 0.5)
    v0 = m(nt, "ADD", 0.5, m(nt, "ADD", m(nt, "MULTIPLY", wave, fold), m(nt, "MULTIPLY", wob, fold * 1.3)))
    d = m(nt, "DIVIDE", m(nt, "ABSOLUTE", m(nt, "SUBTRACT", v, v0)), width)
    sheet = m(nt, "EXPONENT", m(nt, "MULTIPLY", m(nt, "MULTIPLY", d, d), -1.0))
    halo = m(nt, "MULTIPLY", m(nt, "EXPONENT", m(nt, "MULTIPLY", d, -0.25)), halo)
    # the lower edge and the fall-off upwards
    wb = m(nt, "ADD", base, m(nt, "MULTIPLY", m(nt, "SUBTRACT", noise1(nt, xyz(nt, u, seed + 7.0, 1.0), 4.0, 2.0),
                                                0.5), 0.12))
    h = m(nt, "SUBTRACT", w, wb)
    edge = remap(nt, h, edge[0], edge[1])
    fall = m(nt, "EXPONENT", m(nt, "DIVIDE", m(nt, "MAXIMUM", h, 0.0), -decay))
    if below:                                                   # a glow that also fades downwards, no edge at all
        fall = m(nt, "MULTIPLY", fall, m(nt, "EXPONENT", m(nt, "DIVIDE", m(nt, "MINIMUM", h, 0.0), below)))
    top = remap(nt, w, 0.97, 0.75)                              # fade out before the box's own top and ends
    top = m(nt, "MULTIPLY", top, m(nt, "MULTIPLY", remap(nt, u, 0.0, ends), remap(nt, u, 1.0, 1.0 - ends)))
    top = m(nt, "MULTIPLY", top, m(nt, "MULTIPLY", remap(nt, v, 0.0, 0.12), remap(nt, v, 1.0, 0.88)))
    # vertical rays and slow pulses of brightness along the curtain
    ray = remap(nt, noise1(nt, xyz(nt, m(nt, "MULTIPLY", u, rays), m(nt, "MULTIPLY", w, 1.2), seed), 1.0, 2.0, 0.6),
                0.3, 0.75, 0.15, 1.0)
    pulse = remap(nt, noise1(nt, xyz(nt, m(nt, "MULTIPLY", u, 2.5), seed + 3.0, 0.0), 1.0, 1.0), 0.3, 0.7, 0.25, 1.0)
    dens = m(nt, "ADD", sheet, halo)
    dens = m(nt, "MULTIPLY", dens, m(nt, "MULTIPLY", edge, fall))
    dens = m(nt, "MULTIPLY", dens, m(nt, "MULTIPLY", m(nt, "MULTIPLY", ray, pulse), top))
    col = ramp(nt, m(nt, "DIVIDE", m(nt, "MAXIMUM", h, 0.0), 0.75), palette or [
        (0.0, "#b8ffd8"), (0.04, "#3fd67c"), (violet * 0.55, "#2fc28a"), (violet, "#5fd2bb"),
        (min(0.98, violet + 0.25), "#c98ad8"), (1.0, "#8a3f9e")])
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(col, em.inputs["Color"])
    nt.links.new(m(nt, "MULTIPLY", dens, strength), em.inputs["Strength"])
    nt.links.new(em.outputs[0], out.inputs["Volume"])
    ob.data.materials.append(mat)
    return ob


# --- terrain ------------------------------------------------------------------------------------------------
def terrain(name, x0, x1, y0, y1, nx, ny, height, mat):
    verts, faces = [], []
    for j in range(ny + 1):
        y = y0 + (y1 - y0) * j / ny
        for i in range(nx + 1):
            x = x0 + (x1 - x0) * i / nx
            verts.append((x, y, height(x, y)))
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append((a, a + 1, a + nx + 2, a + nx + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = True
    ob.data.materials.append(mat)
    return ob


def smooth(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def ridged(x, y, s, octaves=8):
    return noise.ridged_multi_fractal(Vector((x * s, y * s, 0.0)), 0.9, 2.1, octaves, 1.0, 2.2,
                                      noise_basis="PERLIN_NEW")


def snow_rock(name, snow="#d6e3dc", rock="#151816", snow_line=0.62, height_snow=None, blotch=0.5):
    """Snow where the slope is gentle, dark rock where it is steep, broken by noise; snow thins low down."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    p = nt.nodes["Principled BSDF"]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sepn = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], sepn.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n = noise1(nt, tc.outputs["Object"], 1.2, 10.0, 0.66)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.5, 2.5, 0.25)     # gullies: noise stretched down the fall line
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    gully = noise1(nt, mp.outputs["Vector"], 1.0, 6.0, 0.6)
    n = m(nt, "ADD", m(nt, "MULTIPLY", n, 0.6), m(nt, "MULTIPLY", gully, 0.4))
    slope = m(nt, "ADD", sepn.outputs[2], m(nt, "MULTIPLY", m(nt, "SUBTRACT", n, 0.5), blotch))
    fac = remap(nt, slope, snow_line, snow_line + 0.05)
    if height_snow:
        sepp = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geo.outputs["Position"], sepp.inputs[0])
        fac = m(nt, "MULTIPLY", fac, remap(nt, m(nt, "ADD", sepp.outputs[2], m(nt, "MULTIPLY", n, 3.0)),
                                           height_snow[0], height_snow[1]))
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(fac, mix.inputs["Factor"])
    mix.inputs["A"].default_value = srgb(rock)
    mix.inputs["B"].default_value = srgb(snow)
    nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.75
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    nt.links.new(noise1(nt, tc.outputs["Object"], 3.0, 6.0, 0.6), bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return mat


def water(name, swell=0.018, ripple=0.01):
    """Dark water: a long swell across the view and finer wind ripples on it, so the mirror image breaks into
    streaks the way a lake does on a night with a breath of wind."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb("#03100b")
    p.inputs["Roughness"].default_value = 0.03
    p.inputs["IOR"].default_value = 1.33
    tc = nt.nodes.new("ShaderNodeTexCoord")
    heights = []
    for scale, strength in (((0.12, 0.9, 1.0), swell), ((0.9, 5.0, 1.0), ripple)):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        heights.append(m(nt, "MULTIPLY", noise1(nt, mp.outputs["Vector"], 1.4, 6.0, 0.55), strength))
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = 1.0
    # calmer towards the far shore, so the mountains' feet still mirror cleanly at the waterline
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    calm = remap(nt, sep.outputs[1], 15.0, 70.0, 1.0, 0.15)
    nt.links.new(m(nt, "MULTIPLY", m(nt, "ADD", heights[0], heights[1]), calm), bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return mat


def mist(name, loc, size, density=0.01, color="#cfe8da"):
    """A layer of scattering haze, thickest at the bottom of its box and gone at the top."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = srgb(color)
    vol.inputs["Anisotropy"].default_value = 0.4
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    wisp = remap(nt, noise1(nt, tc.outputs["Object"], 0.04, 3.0), 0.35, 0.7, 0.3, 1.0)
    d = m(nt, "MULTIPLY", m(nt, "POWER", m(nt, "SUBTRACT", 1.0, sep.outputs[2]), 3.0), wisp)
    nt.links.new(m(nt, "MULTIPLY", d, density), vol.inputs["Density"])
    nt.links.new(vol.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
    ob.data.materials.append(mat)
    return ob


def plane(name, x0, x1, y0, y1, z, mat):
    terrain(name, x0, x1, y0, y1, 1, 1, lambda x, y: z, mat)


# --- camera and light ---------------------------------------------------------------------------------------
def camera(loc, rot, lens=24.0, dof=None):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.clip_end = 2000.0
    if dof:
        cam.dof.use_dof = True
        cam.dof.focus_distance, cam.dof.aperture_fstop = dof
    ob = bpy.data.objects.new("cam", cam)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    scene.collection.objects.link(ob)
    scene.camera = ob


def light(kind, loc, rot, energy, size=1.0, color=(1.0, 1.0, 1.0), camera_visible=False):
    """A light the camera does not see, nor any mirror: the lake must show the sky, not a lamp."""
    li = bpy.data.lights.new(kind, kind)
    li.energy = energy
    li.color = color
    if kind == "AREA":
        li.size = size
    if kind == "SUN":
        li.angle = math.radians(size)
    ob = bpy.data.objects.new(kind, li)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    ob.visible_camera = camera_visible
    ob.visible_glossy = camera_visible
    scene.collection.objects.link(ob)
    return ob


# --- fjell: mountains under the aurora, mirrored in a lake --------------------------------------------------
def fjell():
    sky(stars=1.0)

    # a few big massifs (pyramids warped by noise, so their ridgelines run crooked) and ridged detail on top
    massifs = [(-150, 150, 26, 60), (-75, 125, 34, 55), (8, 160, 46, 75), (85, 120, 28, 45), (165, 150, 38, 65),
               (240, 170, 24, 60)]

    def h(x, y):
        shore = 70.0 + 22.0 * noise.fractal(Vector((x * 0.012, 2.0, 0.0)), 0.8, 2.0, 4)
        rise = smooth(shore - 6.0, shore + 24.0, y)  # a crooked far shore, then the range
        wx = x + 14.0 * noise.fractal(Vector((x * 0.02, y * 0.02, 5.0)), 0.8, 2.0, 4)
        wy = y + 14.0 * noise.fractal(Vector((x * 0.02, y * 0.02, 9.0)), 0.8, 2.0, 4)
        top = 0.0
        for (px, py, a, r) in massifs:
            d = math.hypot(wx - px, (wy - py) * 0.8) / r
            top = max(top, a * max(0.0, 1.0 - d) ** 1.25)
        detail = ridged(x + 40.0, y, 0.03, 7)
        fine = ridged(x - 13.0, y + 7.0, 0.11, 5)
        return -0.4 + rise * (-3.0 + top * (0.62 + 0.38 * detail) + detail * 2.5 + fine * (0.4 + top * 0.04))
    terrain("range", -300, 300, 55, 240, 1800, 560, h, snow_rock("snow", rock="#2c3430", snow_line=0.7, height_snow=(6.0, 14.0),
                                                                     blotch=0.25))
    plane("lake", -500, 500, -20, 100, 0.0, water("water"))
    curtain("c1", (-20, 300, 133), (700, 160, 160), rot_z=-4, seed=1.3, fold=0.3, folds=3.0, width=0.03,
            base=0.1, decay=0.16, strength=0.32)
    curtain("c2", (120, 420, 190), (600, 160, 200), rot_z=12, seed=5.1, fold=0.28, folds=2.4, width=0.03,
            base=0.12, decay=0.2, strength=0.2, violet=0.4)
    # the aurora's light on the snow: a broad green panel high over the range, a faint cold moon from the left
    light("AREA", (0, 180, 140), (-35, 0, 0), 5.0e5, size=300.0, color=(0.45, 1.0, 0.65))
    light("SUN", (0, 0, 10), (70, 0, -70), 2.5, size=0.5, color=(0.75, 0.85, 1.0))
    # a soft, cold fill from behind the viewer, so the faces turned to the camera keep their form
    light("AREA", (0, -60, 50), (60, 0, 0), 2.5e5, size=200.0, color=(0.6, 0.8, 1.0))
    camera((0, 0, 1.2), (93.5, 0, 0), lens=22.0)


# --- gardin: curtains over a low horizon --------------------------------------------------------------------
def gardin():
    """No ground: the camera looks up at the arc the two curtains draw as they run away from it."""
    sky(stars=0.9, horizon="#040a08")
    # boxes twice as deep as the fold needs, so no sheet ever runs into a box's side and shows a straight cut
    curtain("c1", (-60, 300, 95), (1400, 280, 150), rot_z=30, seed=2.2, fold=0.11, folds=4.4, width=0.015, base=0.1,
            decay=0.22, strength=0.22, violet=0.5, ends=0.4)
    curtain("c2", (120, 300, 110), (600, 260, 170), rot_z=-48, seed=8.4, fold=0.1, folds=1.8, width=0.015,
            base=0.12, decay=0.28, strength=0.14, violet=0.42)
    camera((0, 0, 1.8), (126.0, 0, 9.0), lens=18.0)


# --- korona: looking up into the corona ---------------------------------------------------------------------
def korona():
    sky(stars=1.2, zenith="#020403", horizon="#06100c")
    # one folded ribbon sweeping across the sky overhead; its rays point towards the zenith
    for k, (rz, seed, s) in enumerate(((70, 4.0, 0.09),)):
        curtain(f"c{k}", (0, 0, 520), (2400, 1000, 500), rot_z=rz, seed=seed, fold=0.18, folds=1.4 + 0.5 * k,
                width=0.008, base=0.06, decay=0.45, strength=s * 2.5, rays=420.0, violet=0.35, halo=0.0)
    camera((0, 0, 0), (155, 0, 20), lens=18.0)


# --- dis: soft and dark --------------------------------------------------------------------------------------
def dis():
    """A low band of aurora seen through a lens focused close, so every edge goes soft: a quiet picture for work."""
    sky(stars=0.0, horizon="#050c09", zenith="#020403")
    # the box reaches well below the horizon and the lower edge fades over most of that depth: no hard line anywhere
    curtain("c1", (0, 320, 40), (700, 120, 220), rot_z=2, seed=3.3, fold=0.16, folds=1.4, width=0.05, base=0.42,
            decay=0.15, strength=0.1, edge=(-1.0, 0.0), below=0.1,
            palette=[(0.0, "#2aa86a"), (0.12, "#2fc28a"), (0.3, "#3f9f92"), (0.55, "#7a52a0"), (1.0, "#4a2560")])
    camera((0, 0, 2.0), (93.0, 0, 0), lens=35.0, dof=(0.6, 0.8))


{"fjell": fjell, "gardin": gardin, "korona": korona, "dis": dis}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
