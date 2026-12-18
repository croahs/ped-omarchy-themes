# Ped Glass: four wallpapers of glass, built from geometry and procedural materials (no image model, no textures,
# no HDRI, no downloaded models).
#
#   blender -b -P glass.py -- <band|plater|natt|soyler> <out.png> [width height samples supersample]
#
# band:   calm. Two glass ribbons, one clear and one frosted, sweep through a pale blue field; a glass sphere
#         balances on the clear one.
# plater: colour. Frosted panes stand at staggered depths; soft coloured lights behind blur through the frost and
#         stay sharp in the gaps.
# natt:   dark. Frosted panes float in an ink-blue room; a teal ring of light runs between them, sharp in front of
#         the back pane and blurred behind the front ones.
# soyler: free. Clear glass rods with domed ends rise from below the picture in front of soft diagonal colour bands,
#         which each rod turns over.
# Glass is Cycles transmission (IOR 1.47-1.5); frosted glass is the same with roughness. The light is the world:
# a soft gradient plus edgeless softbox lobes beside and above the scene, so bevels and curves catch thin bright
# rims without a rectangle's reflection. One unit is 2 cm, so the lens's depth of field softens the back. The
# top of each picture stays quiet for the bar. supersample N renders at N times the size and averages each N x N
# block down. RENDER_DEVICE=CPU in the environment keeps the render off the GPU.

import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "band"
OUT = args[1] if len(args) > 1 else f"/tmp/{MODE}.png"
W = int(args[2]) if len(args) > 2 else 1920
H = int(args[3]) if len(args) > 3 else 1200
SAMPLES = int(args[4]) if len(args) > 4 else 256
SS = int(args[5]) if len(args) > 5 else 1

# --- scene --------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 48
scene.cycles.transmission_bounces = 48
scene.cycles.transparent_max_bounces = 24
scene.cycles.glossy_bounces = 8
scene.cycles.diffuse_bounces = 3
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.cycles.blur_glossy = 0.5
scene.render.resolution_x, scene.render.resolution_y = W * SS, H * SS
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = OUT
scene.view_settings.view_transform = "Standard"
scene.unit_settings.scale_length = 0.02      # one unit is 2 cm: a tabletop scene, so the lens's depth of field shows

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


def field(low, high, z0=-0.25, z1=0.25, strength=1.0, lobes=()):
    """A world that is a soft vertical gradient by view direction (`low` below, `high` above), plus soft light
    lobes: (direction, radius in degrees, strength, colour). A lobe is a softbox with no edge, so its reflection
    in curved glass is a smooth streak instead of a rectangle. Keep lobes out of the camera's view."""
    w = bpy.data.worlds.new("field")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = z0
    mr.inputs["From Max"].default_value = z1
    mr.interpolation_type = "SMOOTHSTEP"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = srgb(low)
    mix.inputs["B"].default_value = srgb(high)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
    color = mix.outputs["Result"]
    for d, radius, power, tint in lobes:
        dot = nt.nodes.new("ShaderNodeVectorMath")
        dot.operation = "DOT_PRODUCT"
        dot.inputs[1].default_value = Vector(d).normalized()
        nt.links.new(tc.outputs["Generated"], dot.inputs[0])
        fall = nt.nodes.new("ShaderNodeMapRange")
        fall.interpolation_type = "SMOOTHERSTEP"
        fall.inputs["From Min"].default_value = math.cos(math.radians(radius))
        fall.inputs["From Max"].default_value = 1.0
        fall.inputs["To Max"].default_value = power
        nt.links.new(dot.outputs["Value"], fall.inputs["Value"])
        add = nt.nodes.new("ShaderNodeMix")
        add.data_type = "RGBA"
        add.blend_type = "ADD"
        add.inputs["B"].default_value = srgb(tint)
        nt.links.new(fall.outputs["Result"], add.inputs["Factor"])
        nt.links.new(color, add.inputs["A"])
        color = add.outputs["Result"]
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = strength
    nt.links.new(color, bg.inputs["Color"])


def bloom(strength=0.6, threshold=1.0, size=0.6):
    """Compositor bloom: what is brighter than white spills a soft glow around it, as in a camera lens."""
    ng = bpy.data.node_groups.new("comp", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    gl = ng.nodes.new("CompositorNodeGlare")
    gl.inputs["Type"].default_value = "Bloom"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = threshold
    gl.inputs["Strength"].default_value = strength
    gl.inputs["Size"].default_value = size
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ng.links.new(gl.outputs["Image"], out.inputs[0])
    scene.compositing_node_group = ng


# --- materials ----------------------------------------------------------------------------------------------
def glass(name, rough=0.0, tint="#ffffff", ior=1.47, shadow=0.85):
    """Principled transmission. On shadow rays the glass is mostly see-through, so it casts a pale shadow
    without caustics (which are off: they are slow and noisy)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(tint)
    p.inputs["Transmission Weight"].default_value = 1.0
    p.inputs["Roughness"].default_value = rough
    p.inputs["IOR"].default_value = ior
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = srgb(tint)
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = shadow
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(p.outputs["BSDF"], mix.inputs[1])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m


def matte(name, color, rough=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Roughness"].default_value = rough
    return m


def painted(name, color, rough, blobs):
    """A matte backdrop with soft pools of light painted on it: blobs of (centre, radius, colour, strength),
    each falling off smoothly to nothing at its radius. Nothing to intersect, no outline."""
    m = matte(name, color, rough)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    total = None
    for centre, radius, tint, power in blobs:
        dist = nt.nodes.new("ShaderNodeVectorMath")
        dist.operation = "DISTANCE"
        dist.inputs[1].default_value = centre
        nt.links.new(tc.outputs["Object"], dist.inputs[0])
        fall = nt.nodes.new("ShaderNodeMapRange")
        fall.interpolation_type = "SMOOTHERSTEP"
        fall.inputs["From Min"].default_value = radius
        fall.inputs["From Max"].default_value = 0.0
        fall.inputs["To Max"].default_value = power
        nt.links.new(dist.outputs["Value"], fall.inputs["Value"])
        add = nt.nodes.new("ShaderNodeMix")
        add.data_type = "RGBA"
        add.blend_type = "ADD"
        add.inputs["B"].default_value = srgb(tint)
        nt.links.new(fall.outputs["Result"], add.inputs["Factor"])
        if total is None:
            add.inputs["A"].default_value = (0, 0, 0, 1)
        else:
            nt.links.new(total, add.inputs["A"])
        total = add.outputs["Result"]
    nt.links.new(total, p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = 1.0
    return m


def glow(name, color, strength, soft=1.5):
    """A soft emitter: full light where the surface faces the camera, fading to transparent at its silhouette
    (power `soft`; 0 gives a hard edge). On a sphere it reads as a glowing orb without an outline."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = srgb(color)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = soft
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], inv.inputs[1])
    nt.links.new(inv.outputs["Value"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
    return m


def glow_object(ob):
    """Glows light the room a little but cast no shadow."""
    ob.visible_shadow = False
    return ob


# --- geometry helpers ---------------------------------------------------------------------------------------
def from_bmesh(name, bm, mat):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    me.materials.append(mat)
    return ob


def finish(ob, smooth_angle=35):
    """Apply the modifiers, then smooth by angle: flat faces stay flat, bevels and curves run smooth."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    for mod in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(smooth_angle))
    return ob


def bevel(ob, width, segments=4, angle=40):
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle)
    mod.harden_normals = False
    return mod


def pane(name, w, h, t, r, mat, loc=(0, 0, 0), rot=(0, 0, 0), edge=None):
    """A rounded-corner glass pane in the XZ plane (w wide, h tall, t thick, corner radius r), bevelled rim."""
    bm = bmesh.new()
    pts = []
    n = 16
    for cx, cz, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180),
                       (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    front = [bm.verts.new((x, -t / 2, z)) for x, z in pts]
    back = [bm.verts.new((x, t / 2, z)) for x, z in pts]
    bm.faces.new(front)
    bm.faces.new(list(reversed(back)))
    N = len(pts)
    for i in range(N):
        j = (i + 1) % N
        bm.faces.new((front[j], front[i], back[i], back[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    bevel(ob, edge if edge is not None else t * 0.35, segments=5, angle=40)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    return finish(ob)


def frame(path, twist, t):
    """The ribbon's point, across direction and face normal at t."""
    p = path(t)
    d = (path(min(1, t + 1e-3)) - path(max(0, t - 1e-3))).normalized()
    side = d.cross(Vector((0, 0, 1))).normalized()
    nrm = side.cross(d).normalized()
    a = twist(t)
    across = side * math.cos(a) + nrm * math.sin(a)
    face = d.cross(across).normalized()
    return p, across, face if face.z >= 0 else -face


def ribbon(name, path, twist, width, thickness, mat, n=360, m=24):
    """A glass ribbon along path(t) -> Vector, turned about its own axis by twist(t) radians."""
    bm = bmesh.new()
    rows = []
    for i in range(n + 1):
        p, across, _ = frame(path, twist, i / n)
        rows.append([bm.verts.new(p + across * width * (j / m - 0.5)) for j in range(m + 1)])
    for i in range(n):
        for j in range(m):
            bm.faces.new((rows[i][j], rows[i][j + 1], rows[i + 1][j + 1], rows[i + 1][j]))
    ob = from_bmesh(name, bm, mat)
    sol = ob.modifiers.new("solid", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 0
    bevel(ob, thickness * 0.45, segments=4, angle=60)
    return finish(ob, smooth_angle=50)


def on_ribbon(path, twist, x, r, thickness, offset=0.0):
    """Where a sphere of radius r rests on the ribbon's upper face, near the point whose x is `x`."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if path(mid).x < x else (lo, mid)
    p, across, face = frame(path, twist, lo)
    return p + across * offset + face * (r + thickness / 2 + 0.01)


def sphere(name, loc, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=128, ring_count=64, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


def torus(name, loc, R, r, mat, rot=(90, 0, 0)):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=192, minor_segments=32,
                                     location=loc, rotation=[math.radians(a) for a in rot])
    ob = bpy.context.active_object
    ob.name = name
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


def cyc(name, mat, y_wall=8.0, radius=6.0, width=80.0, depth=40.0, height=40.0):
    """A photo studio's sweep: floor (z=0) that curves up into a back wall at y_wall, no corner to see."""
    prof = [(-depth, 0.0), (y_wall - radius, 0.0)]
    for k in range(1, 24):
        a = math.radians(-90 + 90 * k / 24)
        prof.append((y_wall - radius + radius * math.cos(a), radius + radius * math.sin(a)))
    prof.append((y_wall, radius))
    prof.append((y_wall, height))
    bm = bmesh.new()
    left = [bm.verts.new((-width / 2, y, z)) for y, z in prof]
    right = [bm.verts.new((width / 2, y, z)) for y, z in prof]
    for i in range(len(prof) - 1):
        bm.faces.new((left[i], right[i], right[i + 1], left[i + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    for f in ob.data.polygons:
        f.use_smooth = True
    return ob


def camera(loc, target, lens=50, fstop=4.0, focus=None):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.sensor_width = 36
    ob = bpy.data.objects.new("cam", cam)
    ob.location = loc
    scene.collection.objects.link(ob)
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.dof.use_dof = True
    cam.dof.focus_distance = focus if focus is not None else d.length
    cam.dof.aperture_fstop = fstop
    scene.camera = ob
    return ob


def area(name, loc, target, energy, size, color=(1, 1, 1)):
    """A soft square light the camera does not see."""
    li = bpy.data.lights.new(name, "AREA")
    li.energy = energy
    li.color = color
    li.size = size
    ob = bpy.data.objects.new(name, li)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False
    scene.collection.objects.link(ob)
    return ob


def orb(name, loc, r, color, strength, soft=1.5):
    """A glowing sphere with no outline (see glow)."""
    return glow_object(sphere(name, loc, r, glow(name, color, strength, soft)))


# --- band: calm ---------------------------------------------------------------------------------------------
def band():
    field("#b4c9e6", "#eef5fa", -0.22, 0.2, lobes=(
        ((-0.3, -1.0, 0.8), 30, 3.0, "#ffffff"),        # above and behind the camera: the key
        ((1.0, 0.35, 0.15), 14, 6.0, "#ffffff"),        # hard right, beside the scene: the rims
        ((-1.0, 0.6, 0.35), 12, 4.0, "#f3f8ff"),        # left, a little behind
        ((0.0, 0.2, 1.0), 25, 2.0, "#ffffff")))         # straight up
    orb("pool", (10.0, 22.0, -1.0), 6.5, "#a8d5dc", 1.0, 2.5)
    orb("haze", (-15.0, 30.0, -3.0), 7.0, "#ffffff", 0.97, 3.0)

    def path(t):
        x = -17 + 34 * t
        y = 2.5 * math.sin(t * math.pi * 1.4) - 1.5
        z = -2.8 + 1.8 * math.sin(t * math.pi * 1.6 - 0.5) + 3.2 * t
        return Vector((x, y, z))

    twist = lambda t: -0.39 + t * math.pi * 1.9          # face up (a cradle) near x = 3.4
    ribbon("band", path, twist, 3.8, 0.08, glass("band", 0.0, "#f6fbff"))

    def path2(t):
        x = -17 + 34 * t
        y = 7.0 - 3.0 * t
        z = -0.6 - 2.0 * math.sin(t * math.pi * 1.3 + 0.3) + 1.2 * t
        return Vector((x, y, z))

    ribbon("band2", path2, lambda t: 2.0 - t * math.pi * 1.3, 2.6, 0.07, glass("band2", 0.2, "#e6f2f6"))
    sphere("orb", on_ribbon(path, twist, 3.4, 1.9, 0.08), 1.9, glass("orb", 0.0, "#f8fcff", ior=1.5))
    sphere("far", (-7.5, 14.0, 3.6), 1.1, glass("far", 0.0, "#f8fcff", ior=1.5))
    camera((0, -28, 2.5), (0, 0, 1.2), lens=60, fstop=2.0, focus=28.0)


# --- plater: colour -----------------------------------------------------------------------------------------
def plater():
    field("#c9daee", "#eef5fa", -0.3, 0.25, lobes=(
        ((-0.4, -1.0, 0.9), 35, 2.0, "#ffffff"),
        ((1.0, 0.3, 0.3), 14, 6.0, "#ffffff"),
        ((-1.0, 0.3, 0.3), 14, 5.0, "#ffffff"),
        ((0.0, 0.3, 1.0), 25, 3.0, "#ffffff")))
    cyc("room", matte("room", "#d2e1f0", 0.85), y_wall=14, radius=10)
    # colour behind the panes: soft glowing orbs, sharp where the panes leave a gap
    orb("teal", (-2.6, 6.0, 4.2), 2.3, "#2a9aa6", 1.5, 1.2)
    orb("blue", (3.0, 7.5, 5.4), 2.7, "#4f7fd0", 1.4, 1.2)
    orb("violet", (7.6, 5.0, 2.6), 1.7, "#9a78c6", 1.5, 1.2)
    orb("peach", (-7.8, 7.0, 5.6), 2.0, "#f0b28a", 1.4, 1.2)
    orb("mint", (0.6, 4.0, 1.4), 1.2, "#7fd6c0", 1.5, 1.2)
    # five panes, front to back and overlapping, each turned a little
    specs = [(-6.4, 3.2, 3.4, 6.0, 0.22, 20), (-3.4, 0.4, 3.0, 8.4, 0.30, 8), (0.2, 2.6, 3.6, 6.4, 0.0, -4),
             (3.4, -0.8, 3.0, 8.8, 0.32, -14), (7.0, 3.0, 3.4, 5.4, 0.18, -26)]
    for i, (x, y, w, h, r, rz) in enumerate(specs):
        pane(f"pane{i}", w, h, 0.2, 0.45, glass(f"pane{i}", r, "#f3f9fc"), loc=(x, y, h / 2), rot=(0, 0, rz))
    area("key", (-9, -8, 13), (0, 1, 2), 900, 12, (1.0, 0.97, 0.93))
    camera((0.6, -24, 3.2), (0.3, 1, 4.2), lens=50, fstop=1.8, focus=24.0)


# --- natt: dark ---------------------------------------------------------------------------------------------
def natt():
    field("#07131d", "#0d2333", -0.3, 0.3, lobes=(
        ((1.0, 0.0, 0.08), 22, 10.0, "#bfe6ee"),        # what the right-hand bevels reflect
        ((-1.0, 0.0, 0.08), 22, 8.0, "#d8eef6"),        # the left-hand bevels
        ((0.0, -0.1, 1.0), 22, 6.0, "#cfe8f2")))        # the top bevels
    # a satin floor that holds the glow; deep blue and plum pools of light painted on the back wall
    cyc("room", painted("room", "#102838", 0.28, (((-8.0, 16.0, 5.0), 9.0, "#2f5f9e", 0.55),
                                                   ((9.0, 16.0, 3.5), 7.0, "#7a4f99", 0.5),
                                                   ((1.6, 16.0, 5.0), 8.0, "#17566c", 0.35))), y_wall=16, radius=10)
    # the ring runs between the layers: in front of the back pane, behind the two front ones
    torus("ring", (1.4, 1.4, 4.9), 3.8, 0.1, glow("ring", "#2f9fae", 1.3, 0.5))
    specs = [(-4.0, 3.6, 5.0, 6.4, 0.30, (3, 0, 14), 4.8), (0.4, -0.8, 3.8, 5.0, 0.16, (-2, 0, -8), 3.7),
             (4.8, -2.0, 2.8, 3.6, 0.22, (5, 0, -24), 5.6)]
    for i, (x, y, w, h, r, rot, z) in enumerate(specs):
        pane(f"pane{i}", w, h, 0.32, 0.55, glass(f"pane{i}", r, "#d8eef3"), loc=(x, y, z), rot=rot, edge=0.12)
    area("top", (0, -2, 16), (0, 2, 3), 250, 14, (0.75, 0.88, 1.0))
    bloom(0.6, 0.7, 0.7)
    camera((0, -24, 4.4), (0.6, 2, 4.4), lens=55, fstop=2.0, focus=24.0)


# --- soyler: free -------------------------------------------------------------------------------------------
def bands(name, colors, angle, period, strength, phase=0.0):
    """Soft diagonal colour bands (emission) in the object's own XY plane, repeating every `period` units
    along `angle` degrees."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    a = math.radians(angle)
    dot.inputs[1].default_value = (math.cos(a) / period, math.sin(a) / period, 0.0)
    shift = nt.nodes.new("ShaderNodeMath")
    shift.operation = "ADD"
    shift.inputs[1].default_value = phase
    frac = nt.nodes.new("ShaderNodeMath")
    frac.operation = "FRACT"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    els = ramp.color_ramp.elements
    n = len(colors)
    while len(els) < n + 1:
        els.new(0.5)
    for k in range(n + 1):
        els[k].position = k / n
        els[k].color = srgb(colors[k % n])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    nt.links.new(tc.outputs["Object"], dot.inputs[0])
    nt.links.new(dot.outputs["Value"], shift.inputs[0])
    nt.links.new(shift.outputs["Value"], frac.inputs[0])
    nt.links.new(frac.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    return m


def column(name, x, y, r, top, mat, base=-12.0):
    """A glass rod rising from below the picture to `top`, its end rounded into a low dome like a polished rod."""
    h = top - base
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, vertices=160, location=(x, y, base + h / 2))
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(mat)
    bevel(ob, r * 0.92, segments=18, angle=40)
    return finish(ob, smooth_angle=30)


def soyler():
    field("#d6e4f2", "#f2f7fb", -0.3, 0.25, lobes=(
        ((1.0, 0.0, 0.1), 20, 4.0, "#ffffff"),          # the columns' sides catch these as thin rims
        ((-1.0, 0.0, 0.1), 20, 4.0, "#ffffff"),
        ((0.0, -0.3, 1.0), 25, 4.0, "#ffffff")))
    # the wall behind: soft diagonal bands of the palette, far enough back to go soft in the lens
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 14, 0))
    wall = bpy.context.active_object
    wall.scale = (140, 90, 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    wall.rotation_euler = (math.radians(90), 0, 0)
    wall.data.materials.append(bands("bands", ["#e4eef8", "#bcd3ec", "#8fc4cf", "#2f8796", "#a9c6e8", "#eef5fa",
                                               "#f2cdb2", "#d4e3f3"], 58, 34.0, 1.0, 0.14))
    clear = glass("col", 0.0, "#f8fcff", ior=1.5)
    frost = glass("frost", 0.25, "#f4f9fc", ior=1.5)
    for k, (x, y, r, top) in enumerate(((-2.6, 1.6, 1.0, 1.4), (0.4, -0.6, 1.5, 4.0), (3.4, 2.4, 0.8, 6.0),
                                        (5.8, 0.2, 1.25, 2.6), (8.4, 2.8, 0.9, 4.8))):
        column(f"col{k}", x, y, r, top, frost if k == 2 else clear)
    camera((0, -30, 8.0), (0.6, 1, 2.2), lens=70, fstop=2.8, focus=30.5)


{"band": band, "plater": plater, "natt": natt, "soyler": soyler}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
