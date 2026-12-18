# Ped Bauhaus: four wallpapers of painted solids on cream, built from geometry and procedural materials (no image
# model, no textures, no HDRI, no downloaded models). The same four motifs as the pictures the theme was chosen
# with, remade as real objects.
#
#   blender -b -P bauhaus.py -- <sirkel-trekant|halvsirkel|gul-sirkel|stabel> <out.png> [width height samples supersample]
#
# sirkel-trekant: a cream room corner ruled in black: a black cube, a red ball and a yellow triangular block stand
#                 on the floor along the ground line; each throws its soft shadow onto the next and onto the wall.
# halvsirkel:     a red half-disc stands on a low black beam, a small blue half-disc in front of it, at the foot of
#                 a wide empty cream wall; one black rule runs along the corner.
# gul-sirkel:     a yellow disc hangs off the wall on the left, a red block on the right, a black rod stands between
#                 them in front of the wall.
# stabel:         a blue block with a red triangle standing on it, a cut black disc behind them, all against a
#                 black rod that runs the height of the wall.
# Every surface is satin paint (Principled, roughness varied a little by noise); the black lines are real rods or
# strips set into the wall and floor. One large area light, far off and low from the upper left, gives the soft
# long shadows; the world is a dim neutral fill. Yellow is the theme's selection colour; the rest are its palette.
# The camera is a long lens, near frontal, turned a few degrees so sides and depth read. Layouts are written in
# the reference pictures' pixels (1920 x 1200, 80 px to a unit on the wall). The top of each picture stays quiet
# for the bar. supersample N renders at N times the size and averages each N x N block down.

import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "sirkel-trekant"
OUT = args[1] if len(args) > 1 else f"/tmp/{MODE}.png"
W = int(args[2]) if len(args) > 2 else 1920
H = int(args[3]) if len(args) > 3 else 1200
SAMPLES = int(args[4]) if len(args) > 4 else 256
SS = int(args[5]) if len(args) > 5 else 1

VIEW_W = 24.0                      # wall units across the picture: 80 reference pixels to a unit

# --- scene --------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 2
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


def srgb(hexstr):
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


def world(color="#d8d7d2", strength=0.22):
    """A dim, even warm fill: it lifts the shadows without casting any of its own."""
    w = bpy.data.worlds.new("fill")
    scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = srgb(color)
    bg.inputs["Strength"].default_value = strength


# --- materials ----------------------------------------------------------------------------------------------
def paint(name, color, rough=0.42, vary=0.06, scale=0.35):
    """Satin paint: a Principled surface whose roughness drifts by +-vary over broad noise, so a flat face picks
    up the light a little unevenly, like a brushed coat. No colour variation, no bump."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Specular IOR Level"].default_value = 0.45
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.3
    mr.inputs["From Max"].default_value = 0.7
    mr.inputs["To Min"].default_value = rough - vary
    mr.inputs["To Max"].default_value = rough + vary
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], p.inputs["Roughness"])
    return m


CREAM = paint("cream", "#eee8d9", rough=0.62, vary=0.08, scale=0.12)
CREAM_ROOM = paint("cream-room", "#ebe8df", rough=0.62, vary=0.08, scale=0.12)   # wall and floor light each other
                                                                                  # and warm up: start paler
BLACK = paint("black", "#1b1d1c", rough=0.52)
RED = paint("red", "#b62e25", rough=0.52)
YELLOW = paint("yellow", "#f0c419", rough=0.52)
BLUE = paint("blue", "#24508f", rough=0.52)
INK = paint("ink", "#202321", rough=0.55, vary=0.03)       # the rules and strips


# --- geometry helpers ---------------------------------------------------------------------------------------
def finish(ob, smooth_angle=35):
    """Apply the modifiers, then smooth by angle: flat faces stay flat, bevels and curves run smooth."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    for mod in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_angle))
    return ob


def bevel(ob, width, segments=3, angle=40):
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle)
    return mod


def slab(name, outline, y0, y1, mat, edge=0.035):
    """A flat shape in the wall's XZ plane (outline: (x, z) points, counter-clockwise seen from the front),
    extruded from y0 (front, nearer the camera) back to y1, its edges eased by a small bevel."""
    bm = bmesh.new()
    verts = [bm.verts.new((x, y1, z)) for x, z in outline]
    face = bm.faces.new(verts)
    bmesh.ops.recalc_face_normals(bm, faces=[face])
    ext = bmesh.ops.extrude_face_region(bm, geom=[face])
    moved = [v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=moved, vec=(0, y0 - y1, 0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    me.materials.append(mat)
    if edge:
        bevel(ob, edge, segments=3, angle=30)
    return finish(ob, smooth_angle=30)


def circle(cx, cz, r, a0=0.0, a1=360.0, n=256):
    pts = []
    for k in range(n + (0 if a1 - a0 >= 360 else 1)):
        a = math.radians(a0 + (a1 - a0) * k / n)
        pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts


def box(name, x0, x1, y0, y1, z0, z1, mat, edge=0.035):
    return slab(name, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1, mat, edge)


def ball(name, loc, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=192, ring_count=96, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


def rod(name, a, b, r, mat):
    """A round rod from point a to point b."""
    a, b = Vector(a), Vector(b)
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=d.length, vertices=48, location=(a + b) / 2)
    ob = bpy.context.active_object
    ob.name = name
    ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    ob.data.materials.append(mat)
    return finish(ob, smooth_angle=30)


def wall_strip(name, x0, z0, x1, z1, w=0.045, proud=0.012):
    """A black strip set into the wall (y = 0), standing just proud of it, from (x0, z0) to (x1, z1)."""
    if abs(z1 - z0) < 1e-6:
        return box(name, x0, x1, -proud, 0.02, z0 - w / 2, z0 + w / 2, INK, edge=0)
    return box(name, x0 - w / 2, x0 + w / 2, -proud, 0.02, z0, z1, INK, edge=0)


def floor_strip(name, x0, y0, x1, y1, w=0.045, proud=0.012):
    """A black strip set into the floor (z = 0)."""
    if abs(y1 - y0) < 1e-6:
        x0, x1 = min(x0, x1), max(x0, x1)
        ob = box(name, x0, x1, y0 - w / 2, y0 + w / 2, -0.02, proud, INK, edge=0)
    else:
        y0, y1 = min(y0, y1), max(y0, y1)
        ob = box(name, x0 - w / 2, x0 + w / 2, y0, y1, -0.02, proud, INK, edge=0)
    return ob


def room(floor=True):
    """The cream wall at y = 0 (facing the camera) and, if asked, the cream floor at z = 0 in front of it."""
    mat = CREAM_ROOM if floor else CREAM
    box("wall", -60, 60, 0.0, 1.0, -30 if not floor else 0.0, 60, mat, edge=0)
    if floor:
        box("floor", -60, 60, -60, 0.0, -1.0, 0.0, mat, edge=0)


def camera(target, yaw=6.0, pitch=6.0, lens=110.0, view_w=VIEW_W):
    """A long lens looking at `target` on the wall, from yaw degrees to the left and pitch degrees above, at the
    distance where the wall shows view_w units across."""
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.clip_end = 1000.0
    d = view_w * lens / 36.0
    y, p = math.radians(yaw), math.radians(pitch)
    v = Vector((-math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)))
    ob = bpy.data.objects.new("cam", cam)
    ob.location = Vector(target) + d * v
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    scene.camera = ob


def key(target, azimuth=-48.0, elevation=32.0, size=16.0, dist=48.0, energy=60000.0):
    """The one key: a large square area light, out of the camera's view, `azimuth` degrees round from the front
    (negative = from the left) and `elevation` up, aimed at target."""
    a, e = math.radians(azimuth), math.radians(elevation)
    v = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    li = bpy.data.lights.new("key", "AREA")
    li.energy = energy
    li.size = size
    li.color = (1.0, 0.99, 0.975)
    ob = bpy.data.objects.new("key", li)
    ob.location = Vector(target) + dist * v
    ob.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False
    scene.collection.objects.link(ob)


def px(x, y, zc):
    """A point in the reference picture's pixels to wall coordinates (x, z), picture centre at height zc."""
    return (x - 960) / 80.0, zc + (600 - y) / 80.0


# --- sirkel-trekant -----------------------------------------------------------------------------------------
def sirkel_trekant():
    zc = (968 - 600) / 80.0                      # the ground line (y 968 in the reference) is the floor, z = 0
    room()
    world()
    for gx in (468, 986, 1393):
        x, _ = px(gx, 0, zc)
        wall_strip(f"v{gx}", x, 0.0, x, 40.0)
        floor_strip(f"f{gx}", x, 0.0, x, -40.0)
    wall_strip("ground", -60, 0.022, 60, 0.022)
    floor_strip("ground-f", -60, -0.022, 60, -0.022)
    # black cube, its right face on the first rule
    x0, _ = px(262, 0, zc)
    x1, _ = px(468, 0, zc)
    s = x1 - x0
    box("cube", x0, x1, -0.8 - s, -0.8, 0.0, s * 0.82, BLACK)
    # red ball between the first two rules
    cx, _ = px(725, 0, zc)
    r = 253 / 80.0
    ball("ball", (cx, -r - 0.8, r), r, RED)
    # yellow triangular block, its apex on the third rule
    bx0, _ = px(990, 0, zc)
    bx1, _ = px(1765, 0, zc)
    ax, az = px(1395, 350, zc)
    slab("prism", [(bx0, 0.0), (bx1, 0.0), (ax, az)], -2.6, -0.8, YELLOW)
    key((0, 0, 3), azimuth=-60, elevation=23, size=40, dist=200, energy=486000)
    camera((0.0, 0.0, zc), yaw=5.0, pitch=5.0)


# --- halvsirkel ---------------------------------------------------------------------------------------------
def halvsirkel():
    zc = (1130 - 600) / 80.0                     # the rule at y 1130 is the floor
    room()
    world()
    x0, _ = px(177, 0, zc)
    x1, _ = px(1740, 0, zc)
    wall_strip("rule", x0, 0.022, x1, 0.022)
    floor_strip("rule-f", x0, -0.022, x1, -0.022)
    # the low black beam along the wall
    b0, _ = px(400, 0, zc)
    b1, _ = px(1248, 0, zc)
    beam = 0.2
    box("beam", b0, b1, -2.6, -0.3, 0.0, beam, BLACK, edge=0.02)
    # the red half-disc standing on it, its straight sides running a little below the arc
    cx, _ = px(951, 0, zc)
    r, h0 = 3.6, 0.75
    slab("red", [(cx - r, beam), (cx + r, beam)] + circle(cx, beam + h0, r, 0, 180), -2.25, -0.65, RED)
    # the small blue half-disc on the floor in front of it
    bx, _ = px(1247, 0, zc)
    rb = 1.34
    slab("blue", [(bx - rb, 0.0), (bx + rb, 0.0)] + circle(bx, 0.0, rb, 0, 180)[1:-1], -3.7, -2.8, BLUE)
    key((0, 0, 2), azimuth=-68, elevation=18, size=40, dist=200, energy=570000)
    camera((0.0, 0.0, zc - 0.9), yaw=5.0, pitch=7.0)


# --- gul-sirkel ---------------------------------------------------------------------------------------------
def gul_sirkel():
    zc = 10.0
    room(floor=False)
    world()
    cx, cz = px(470, 667, zc)
    slab("disc", circle(cx, cz, 285 / 80.0), -2.4, -1.8, YELLOW)
    # hidden standoff: a short dowel from the disc's back to the wall
    rod("dowel", (cx, -1.8, cz), (cx, 0.0, cz), 0.6, CREAM)
    rx, _ = px(1478, 0, zc)
    rod("rod", (rx, -0.55, -20.0), (rx, -0.55, 40.0), 0.065, BLACK)
    x0, z1 = px(1528, 521, zc)
    x1, z0 = px(1746, 731, zc)
    box("block", x0, x1, -(x1 - x0), 0.0, z0, z1, RED)
    key((0, 0, zc), azimuth=-52, elevation=26, size=40, dist=200, energy=525000)
    camera((0.0, 0.0, zc), yaw=6.0, pitch=5.0)


# --- stabel -------------------------------------------------------------------------------------------------
def stabel():
    zc = 10.0
    room(floor=False)
    world()
    lx = 0.0
    rod("rod", (lx, -0.3, -20.0), (lx, -0.3, 40.0), 0.045, BLACK)
    # the cut black disc, set back between the rod and the wall's plane
    cx, cz = px(897, 597, zc)
    r = 272 / 80.0
    a = math.degrees(math.acos((lx - cx) / r))
    slab("disc", circle(cx, cz, r, a, 360 - a, n=200), -0.95, -0.45, BLACK)
    # the blue block, and the red triangle standing on it
    x1, zj = px(1270, 752, zc)
    _, zb = px(0, 1000, zc)
    _, za = px(0, 255, zc)
    box("square", lx + 0.06, x1, -2.3, -0.6, zb, zj, BLUE)
    slab("triangle", [(lx + 0.06, zj), (x1, zj), (lx + 0.06, za)], -2.1, -0.8, RED)
    xr, _ = px(1360, 0, zc)
    xl, _ = px(794, 0, zc)
    # the two short rules are thin rods at the blocks' middle depth, running out of their sides
    rod("joint", (x1 - 0.2, -1.45, zj), (xr, -1.45, zj), 0.03, INK)
    rod("foot", (xl, -1.45, zb), (lx + 0.2, -1.45, zb), 0.03, INK)
    key((0, 0, zc), azimuth=-52, elevation=26, size=40, dist=200, energy=525000)
    camera((0.0, 0.0, zc), yaw=7.0, pitch=6.0)


MODES = {"sirkel-trekant": sirkel_trekant, "halvsirkel": halvsirkel, "gul-sirkel": gul_sirkel, "stabel": stabel}

MODES[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
