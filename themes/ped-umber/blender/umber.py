# Ped Umber: five wallpapers of arches and vaults in plaster, fired clay and umber stone, built from geometry and
# procedural materials (no image model, no textures, no HDRI, no downloaded models).
#
#   blender -b -P umber.py -- <hvelv|bue|glod|nisjer|kuppel> <out.png> [width height samples supersample]
#
# hvelv: light. A plastered barrel-vaulted cloister; a low warm sun rakes in through the arcade on the right and
#        lays arch-shaped patches on the plain wall and bars of light across the clay floor.
# bue:   light. One large tapering arc of dark umber clay stands on the pale floor of a pale studio; a low sun from
#        the left throws its shadow long across the floor as a second, stretched arch.
# glod:  dark. Arched walls recede one behind the other into near darkness; far back on a wet stone floor a heap of
#        coals glows ember-orange, lighting only the inner faces of the arches, in a thin haze.
# nisjer: light. A long plastered wall runs off at an angle; a row of arched niches lined in terracotta each holds
#        one clay vessel (bowls, jars, a tall amphora), lit by a soft low sun from the left.
# kuppel: light. Inside a pale plastered rotunda under its dome: arched blind niches round the wall, and the
#        oculus overhead throws one disc of sun onto a single clay vase standing on the floor.
# Light is a sun lamp (a small angle, so shadows soften with distance) and a world gradient for the sky, or in glod
# one point lamp over the coals. The view transform is AgX, so sun patches roll off instead of clipping. One unit
# is one metre. The top of each picture stays quiet for the bar. supersample N renders at N times the size and
# averages each N x N block down.

import math
import os
import sys

import bmesh
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
MODE = args[0] if args else "hvelv"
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
scene.cycles.max_bounces = 12
scene.cycles.diffuse_bounces = 6
scene.cycles.glossy_bounces = 4
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.cycles.blur_glossy = 1.0
scene.render.resolution_x, scene.render.resolution_y = W * SS, H * SS
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = OUT
scene.view_settings.view_transform = "AgX"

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


def sky(low, high, z0=-0.1, z1=0.6, strength=1.0):
    """A world that is a soft vertical gradient by view direction: `low` at the horizon, `high` overhead."""
    w = bpy.data.worlds.new("sky")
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
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = strength
    nt.links.new(mix.outputs["Result"], bg.inputs["Color"])


def bloom(strength=0.5, threshold=1.0, size=0.6):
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
def surface(name, color, rough=0.8, mottle=None, scale=1.5, bump=0.15, grain=40.0, spec=0.3, lumps=None,
            speck=None):
    """A matte mineral surface: plaster, clay or stone. `mottle` is a second colour that a soft noise blends in,
    so a wall is never one flat value; a fine noise roughens the surface through a bump (trowel marks, grain).
    `lumps` (scale, strength) adds a broad, hand-made unevenness under the grain; `speck` (colour, scale) strews
    small grains of another colour, as grog in fired clay."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Roughness"].default_value = rough
    p.inputs["Specular IOR Level"].default_value = spec
    tc = nt.nodes.new("ShaderNodeTexCoord")
    if mottle:
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = 6.0
        nz.inputs["Roughness"].default_value = 0.6
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.35
        mr.inputs["From Max"].default_value = 0.7
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["A"].default_value = srgb(color)
        mix.inputs["B"].default_value = srgb(mottle)
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(mix.outputs["Result"], p.inputs["Base Color"])
    else:
        p.inputs["Base Color"].default_value = srgb(color)
    if speck:
        vo = nt.nodes.new("ShaderNodeTexVoronoi")
        vo.feature = "DISTANCE_TO_EDGE"
        vo.inputs["Scale"].default_value = speck[1]
        dots = nt.nodes.new("ShaderNodeMapRange")              # far from every cell edge: a speck in the middle
        dots.inputs["From Min"].default_value = 0.36
        dots.inputs["From Max"].default_value = 0.42
        sp = nt.nodes.new("ShaderNodeMix")
        sp.data_type = "RGBA"
        sp.inputs["B"].default_value = srgb(speck[0])
        nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
        nt.links.new(vo.outputs["Distance"], dots.inputs["Value"])
        nt.links.new(dots.outputs["Result"], sp.inputs["Factor"])
        if mottle:
            nt.links.new(mix.outputs["Result"], sp.inputs["A"])
        else:
            sp.inputs["A"].default_value = srgb(color)
        nt.links.new(sp.outputs["Result"], p.inputs["Base Color"])
    normal = None
    if lumps:
        big = nt.nodes.new("ShaderNodeTexNoise")
        big.inputs["Scale"].default_value = lumps[0]
        big.inputs["Detail"].default_value = 2.0
        bb = nt.nodes.new("ShaderNodeBump")
        bb.inputs["Strength"].default_value = lumps[1]
        bb.inputs["Distance"].default_value = 0.05
        nt.links.new(tc.outputs["Object"], big.inputs["Vector"])
        nt.links.new(big.outputs["Fac"], bb.inputs["Height"])
        nt.links.new(bb.outputs["Normal"], p.inputs["Normal"])
        normal = bb.outputs["Normal"]
    if bump:
        fine = nt.nodes.new("ShaderNodeTexNoise")
        fine.inputs["Scale"].default_value = grain
        fine.inputs["Detail"].default_value = 8.0
        fine.inputs["Roughness"].default_value = 0.65
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.02
        nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
        nt.links.new(fine.outputs["Fac"], bp.inputs["Height"])
        if normal is not None:
            nt.links.new(normal, bp.inputs["Normal"])
        nt.links.new(bp.outputs["Normal"], p.inputs["Normal"])
    return m


def embers(name):
    """Glowing coals: an orange-hot emission broken by a dark crust where a noise is low."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0, 0, 0, 1)        # the coals sit in the lamp's own light: black,
    p.inputs["Specular IOR Level"].default_value = 0.0         # so only their glow shows
    p.inputs["Roughness"].default_value = 0.9
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[1].color = srgb("#ff6a1f")
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = 6.0
    return m


def haze(centre, size, density, color):
    """A box of thin air that scatters light, so a glow shows in the room and not only on the walls."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=centre)
    ob = bpy.context.active_object
    ob.name = "haze"
    ob.scale = size
    m = bpy.data.materials.new("haze")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Density"].default_value = density
    v.inputs["Color"].default_value = srgb(color)
    nt.links.new(v.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
    ob.data.materials.append(m)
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


def bevel(ob, width, segments=3, angle=40):
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle)
    mod.harden_normals = False
    return mod


def box(name, size, loc, mat, edge=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.data.materials.append(mat)
    if edge:
        bevel(ob, edge, segments=3)
    return finish(ob)


def arched_wall(name, wide, high, opening, spring, thick, mat, edge=0.04, n=48):
    """A wall in the XZ plane (x across, z up, `thick` along y, centred on y = 0) with one round-headed opening
    in it: `opening` wide, its arch springing at height `spring`. Built as one quad ring from the opening's
    outline out to the wall's rectangle, solidified and bevelled, so the reveal of the arch is real geometry."""
    a = opening / 2
    top = spring + a
    assert top < high and a < wide / 2
    # opening outline, anticlockwise from the bottom right, paired with a point on the outer rectangle
    inner, outer = [], []
    for k in range(9):                                       # right jamb, bottom up: outer is the right edge
        z = spring * k / 8
        inner.append((a, z))
        outer.append((wide / 2, z))
    corners = [math.atan2(high - spring, wide / 2), math.pi - math.atan2(high - spring, wide / 2)]
    angles = sorted(set([math.pi * k / n for k in range(1, n)] + corners))
    for t in angles:                                         # the arch: outer point is the ray hit on the rectangle
        c, s = math.cos(t), math.sin(t)
        inner.append((a * c, spring + a * s))
        hx = (wide / 2) / abs(c) if abs(c) > 1e-9 else 1e9
        hz = (high - spring) / s
        r = min(hx, hz)
        outer.append((r * c, spring + r * s))
    for k in range(9):                                       # left jamb, top down
        z = spring * (1 - k / 8)
        inner.append((-a, z))
        outer.append((-wide / 2, z))
    bm = bmesh.new()
    vi = [bm.verts.new((x, 0, z)) for x, z in inner]
    vo = [bm.verts.new((x, 0, z)) for x, z in outer]
    for i in range(len(inner) - 1):
        bm.faces.new((vi[i], vo[i], vo[i + 1], vi[i + 1]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    sol = ob.modifiers.new("solid", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = 0
    if edge:
        bevel(ob, edge, segments=3, angle=30)
    return finish(ob, smooth_angle=30)


def vault(name, radius, length, thick, mat, y0=0.0, z0=0.0, n=64):
    """A barrel vault: half a cylinder shell along y, springing at z0, inner radius `radius`."""
    bm = bmesh.new()
    rows = []
    for k in range(n + 1):
        t = math.pi * k / n
        rows.append((bm.verts.new((radius * math.cos(t), y0, z0 + radius * math.sin(t))),
                     bm.verts.new((radius * math.cos(t), y0 + length, z0 + radius * math.sin(t)))))
    for k in range(n):
        bm.faces.new((rows[k][0], rows[k][1], rows[k + 1][1], rows[k + 1][0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    for f in ob.data.polygons:
        f.use_smooth = True
    sol = ob.modifiers.new("solid", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = 1
    return finish(ob, smooth_angle=20)


def rib(name, radius, depth, width, mat, y, z0, n=64):
    """A transverse arch under a barrel vault: a half ring `depth` deep, `width` along y, its outer face on the
    vault at `radius`."""
    bm = bmesh.new()
    ring = []
    for k in range(n + 1):
        t = math.pi * k / n
        c, s = math.cos(t), math.sin(t)
        ring.append([bm.verts.new((r * c, y + dy, z0 + r * s)) for r, dy in
                     ((radius, -width / 2), (radius - depth, -width / 2), (radius - depth, width / 2),
                      (radius, width / 2))])
    for k in range(n):
        for j in range(4):
            bm.faces.new((ring[k][j], ring[k][(j + 1) % 4], ring[k + 1][(j + 1) % 4], ring[k + 1][j]))
    bm.faces.new(ring[0])
    bm.faces.new(ring[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    bevel(ob, 0.03, segments=3, angle=40)
    return finish(ob, smooth_angle=40)


def plane(name, size, loc, mat, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc, rotation=[math.radians(a) for a in rot])
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (size[0], size[1], 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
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


def sweep(name, path, section, mat, n=240, m=48):
    """A tube along path(t) -> Vector in the XZ plane; section(t, u) -> (across, out) gives the cross-section
    point at angle u, in the path's own frame (across: along y, out: the path's normal in XZ)."""
    bm = bmesh.new()
    rows = []
    for i in range(n + 1):
        t = i / n
        p = path(t)
        d = (path(min(1, t + 1e-3)) - path(max(0, t - 1e-3))).normalized()
        nrm = Vector((-d.z, 0, d.x))
        rows.append([bm.verts.new(p + Vector((0, a, 0)) + nrm * o)
                     for a, o in (section(t, 2 * math.pi * j / m) for j in range(m))])
    for i in range(n):
        for j in range(m):
            bm.faces.new((rows[i][j], rows[i][(j + 1) % m], rows[i + 1][(j + 1) % m], rows[i + 1][j]))
    bm.faces.new(rows[0])
    bm.faces.new(list(reversed(rows[-1])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    for f in ob.data.polygons:
        f.use_smooth = True
    return ob


def sun(direction, strength, color, angle=1.5):
    """A sun shining along `direction` (towards where the light goes)."""
    li = bpy.data.lights.new("sun", "SUN")
    li.energy = strength
    li.color = srgb(color)[:3]
    li.angle = math.radians(angle)
    ob = bpy.data.objects.new("sun", li)
    ob.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)
    return ob


def point(loc, energy, color, radius=0.1):
    li = bpy.data.lights.new("point", "POINT")
    li.energy = energy
    li.color = srgb(color)[:3]
    li.shadow_soft_size = radius
    ob = bpy.data.objects.new("point", li)
    ob.visible_camera = False
    ob.location = loc
    scene.collection.objects.link(ob)
    return ob


def camera(loc, target, lens=35, fstop=8.0, focus=None, shift_y=0.0):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.sensor_width = 36
    cam.shift_y = shift_y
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


# --- hvelv: light -------------------------------------------------------------------------------------------
def hvelv():
    R, WALL, BAY, N = 2.6, 4.3, 3.6, 11           # vault radius, wall height to the springing, bay length, bays
    plaster = surface("plaster", "#e4e3df", 0.9, mottle="#d6d0c9", scale=0.6, bump=0.08, grain=30,
                      lumps=(1.2, 0.12))
    ribmat = surface("rib", "#e0ddd8", 0.9, mottle="#d2ccc4", scale=0.8, bump=0.05, grain=30)
    floor = surface("floor", "#aaa29f", 0.5, mottle="#8e817d", scale=1.2, bump=0.1, grain=8, spec=0.4)
    length = BAY * N
    sky("#e4e6e4", "#d3dcdf", -0.05, 0.5, 0.6)
    # floor, the plain wall on the left, the vault over both
    plane("floor", (40, length + 20), (0, length / 2, 0), floor)
    box("left", (0.5, length + 4, WALL), (-R - 0.25, length / 2, WALL / 2), plaster)
    vault("vault", R, length + 4, 0.4, plaster, y0=-2, z0=WALL)
    # the arcade on the right: one arched bay per BAY, piers between, the sun comes through
    for k in range(N):
        ob = arched_wall(f"bay{k}", BAY, WALL + 0.02, BAY - 0.9, 2.5, 0.42, plaster, edge=0.05)
        ob.rotation_euler = (0, 0, math.radians(90))
        ob.location = (R + 0.21, BAY * (k + 0.5), 0)
    for k in range(N + 1):
        rib(f"rib{k}", R, 0.22, 0.5, ribmat, BAY * k, WALL)
        box(f"pilaster{k}", (0.24, 0.5, WALL), (-R + 0.12, BAY * k, WALL / 2), ribmat, edge=0.03)
        box(f"pier{k}", (0.24, 0.5, WALL), (R - 0.12, BAY * k, WALL / 2), ribmat, edge=0.03)
    # the far end: a wall with one bright doorway
    end = arched_wall("end", 2 * R + 2, WALL + R + 1, 1.6, 2.3, 0.5, plaster, edge=0.04)
    end.location = (0, length + 0.25, 0)
    sun((-1.0, 0.22, -0.3), 10.0, "#ffd8b0", angle=1.0)
    scene.view_settings.exposure = 0.35
    camera((-1.35, -1.2, 1.55), (0.35, 14, 2.35), lens=24, fstop=11)


# --- bue: light -------------------------------------------------------------------------------------------
def bue():
    sky("#efe6dc", "#dfe3e2", -0.1, 0.5, 0.55)
    cyc("room", surface("room", "#e2e4e2", 0.85, mottle="#d8d3cc", scale=0.15, bump=0.03, grain=20),
        y_wall=10, radius=7)
    clay = surface("clay", "#2e1a22", 0.55, mottle="#45282a", scale=2.2, bump=0.12, grain=260, spec=0.35,
                   lumps=(2.5, 0.25), speck=("#6e504a", 150))
    SPAN, RISE = 2.7, 4.6

    def path(t):                                      # a tall arch, its crown pushed a little to the right
        a = math.pi * (t - 0.5)
        x = SPAN * math.sin(a) * (1 + 0.08 * math.cos(a) ** 2) + 0.35 * math.cos(a) ** 2
        return Vector((x, 0, RISE * math.cos(a) ** 0.9 - 0.05))

    def section(t, u):                                # a rounded square, heavy at the feet, thin at the crown
        th = 0.24 + 0.34 * abs(2 * t - 1) ** 2.2 + 0.05 * t
        c, s = math.cos(u), math.sin(u)
        p = 4.0
        return (th * 0.9 * math.copysign(abs(c) ** (2 / p), c), th * math.copysign(abs(s) ** (2 / p), s))

    arc = sweep("bue", path, section, clay)
    arc.location = (-2.2, 1.0, 0)
    arc.rotation_euler = (0, 0, math.radians(-35))
    sun((0.84, 0.52, -0.28), 5.0, "#ffeedd", angle=1.5)
    scene.view_settings.exposure = 0.3
    camera((0.6, -15, 3.6), (1.4, 0, 2.5), lens=45, fstop=8)


# --- glod: dark ---------------------------------------------------------------------------------------------
def glod():
    sky("#000000", "#000000", strength=0.0)
    stone = surface("stone", "#8a7470", 0.75, mottle="#423534", scale=0.8, bump=0.12, grain=18)
    floor = surface("floor", "#3a2c2c", 0.42, mottle="#2c1f22", scale=1.0, bump=0.08, grain=6, spec=0.5)
    plane("floor", (60, 80), (0, 30, 0), floor)
    STEP = 3.2
    for k in range(9):
        ob = arched_wall(f"wall{k}", 22, 14, 3.4, 3.0, 0.9, stone, edge=0.06)
        ob.location = (0.0, STEP * k, 0)
    plane("ceiling", (60, 80), (0, 30, 9.5), stone, rot=(180, 0, 0))
    far = STEP * 8 + 4.0
    hot = embers("ember")
    for k, (dx, dy, r) in enumerate(((0.0, 0.0, 0.2), (0.28, 0.1, 0.14), (-0.22, 0.12, 0.12), (0.1, -0.2, 0.1),
                                     (-0.05, 0.3, 0.15), (0.36, -0.12, 0.08))):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=r, location=(0.3 + dx, far + dy, r * 0.55))
        ob = bpy.context.active_object
        ob.name = f"ember{k}"
        ob.scale = (1.0, 0.85, 0.7)
        ob.rotation_euler = (k * 0.7, k * 1.3, k * 2.1)
        ob.data.materials.append(hot)
        ob.visible_shadow = False
    point((0.3, far + 0.2, 1.0), 1400, "#ff7428", radius=0.6)
    haze(Vector((0, 15, 5)), Vector((24, 50, 10)), 0.02, "#ffffff")
    bloom(0.5, 0.9, 0.7)
    camera((-1.1, -7.5, 1.35), (0.5, far, 1.9), lens=40, fstop=4, focus=16)


# --- helpers for nisjer and kuppel --------------------------------------------------------------------------
def spline(pts, per=12):
    """A smooth curve through the (r, z) control points (Catmull-Rom), `per` points per span."""
    p = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(p) - 2):
        for k in range(per):
            t = k / per
            out.append(tuple(0.5 * (2 * p[i][j] + (-p[i - 1][j] + p[i + 1][j]) * t
                                    + (2 * p[i - 1][j] - 5 * p[i][j] + 4 * p[i + 1][j] - p[i + 2][j]) * t * t
                                    + (-p[i - 1][j] + 3 * p[i][j] - 3 * p[i + 1][j] + p[i + 2][j]) * t ** 3)
                             for j in (0, 1)))
    out.append(tuple(pts[-1]))
    return out


def lathe(name, prof, mat, n=96, smooth=True):
    """Turn the (r, z) profile once round the z axis, as a potter's wheel or a turned dome."""
    bm = bmesh.new()
    vs = [bm.verts.new((r, 0, z)) for r, z in prof]
    es = [bm.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
    bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=n,
                   use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = from_bmesh(name, bm, mat)
    for f in ob.data.polygons:
        f.use_smooth = smooth
    return ob


def vessel(name, outline, wall, mat, loc, turn=0.0):
    """A thrown pot: `outline` is the outside from the foot up to the lip as (r, z) control points; the inside
    follows it `wall` in, down to a floor `wall` thick."""
    out = spline(outline)
    inner = [(max(r - wall, 0.0), z) for r, z in reversed(out) if z > wall * 1.5]
    prof = [(0.0, 0.0)] + out + [(out[-1][0] - wall * 0.5, out[-1][1] + wall * 0.3)] + inner + [(0.0, wall)]
    ob = lathe(name, prof, mat, n=72)
    ob.location = loc
    ob.rotation_euler = (0, 0, turn)
    return ob


def tomb(name, wide, spring, depth, mat=None, n=24):
    """An arch-topped prism (a niche's shape): `wide` across x, flat sides up to `spring`, a half-round head;
    `depth` along y from 0 to depth."""
    a = wide / 2
    outline = [(a, 0.0)] + [(a * math.cos(math.pi * k / n), spring + a * math.sin(math.pi * k / n))
                            for k in range(n + 1)] + [(-a, 0.0)]
    bm = bmesh.new()
    f0 = bm.faces.new([bm.verts.new((x, 0, z)) for x, z in outline])
    f1 = bm.faces.new([bm.verts.new((x, depth, z)) for x, z in reversed(outline)])
    k = len(outline)
    v0, v1 = f0.verts, list(reversed(f1.verts))
    for i in range(k):
        bm.faces.new((v0[i], v1[i], v1[(i + 1) % k], v0[(i + 1) % k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return from_bmesh(name, bm, mat or bpy.data.materials.new(name))


# --- nisjer: light ------------------------------------------------------------------------------------------
def nisjer():
    sky("#efe6dc", "#dfe3e2", -0.1, 0.5, 0.6)
    plaster = surface("plaster", "#e6e0d9", 0.9, mottle="#d9cfc6", scale=0.5, bump=0.1, grain=30,
                      lumps=(1.4, 0.07))
    inner = surface("inner", "#c39684", 0.9, mottle="#b07f6e", scale=1.2, bump=0.08, grain=40, lumps=(3, 0.1))
    floor = surface("floor", "#bfb2ab", 0.6, mottle="#a8978f", scale=0.8, bump=0.08, grain=10, spec=0.35)
    clays = [surface(f"clay{k}", c, 0.5, mottle=m, scale=3.0, bump=0.1, grain=220, spec=0.4, lumps=(4, 0.15),
                     speck=(s, 160))
             for k, (c, m, s) in enumerate((("#2e1a22", "#45282a", "#6e504a"),
                                            ("#6e3f30", "#83503c", "#a77a62"),
                                            ("#4a2e2b", "#5b3a33", "#8a6a60")))]
    PITCH, OPEN, SPRING, THICK, SILL, HIGH, N = 1.7, 0.92, 0.95, 0.6, 0.85, 6.0, 9
    span = PITCH * N
    plane("floor", (60, 40), (0, -10, 0), floor)
    box("base", (span + 4, THICK + 0.3, SILL), (0, 0.15, SILL / 2), plaster, edge=0.02)
    # one wall over the base, the niches cut into it in one go, so no seam shows between them
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, SILL + (HIGH - SILL) / 2))
    wall = bpy.context.active_object
    wall.name = "wall"
    wall.scale = (span + 4, THICK, HIGH - SILL)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    wall.data.materials.append(plaster)
    cuts = []
    for k in range(N):
        c = tomb(f"cut{k}", OPEN, SPRING, THICK + 0.4)
        c.location = (PITCH * (k - (N - 1) / 2), -THICK / 2 - 0.2, SILL - 0.001)
        cuts.append(c)
    bpy.ops.object.select_all(action="DESELECT")
    for c in cuts:
        c.select_set(True)
    bpy.context.view_layer.objects.active = cuts[0]
    bpy.ops.object.join()
    cuts[0].hide_render = True
    boo = wall.modifiers.new("niches", "BOOLEAN")
    boo.operation = "DIFFERENCE"
    boo.object = cuts[0]
    boo.solver = "EXACT"
    bevel(wall, 0.03, segments=3, angle=30)
    finish(wall, smooth_angle=30)
    box("back", (span + 4, 0.2, HIGH), (0, THICK / 2 + 0.1, HIGH / 2), inner)
    # one thrown pot in each niche: amphora, bowl, bottle, jar ... in three clays
    shapes = [
        [(0.06, 0), (0.13, 0.08), (0.17, 0.28), (0.12, 0.5), (0.05, 0.6), (0.045, 0.7), (0.07, 0.74)],
        [(0.07, 0), (0.17, 0.06), (0.2, 0.16), (0.19, 0.2)],
        [(0.07, 0), (0.14, 0.12), (0.12, 0.3), (0.035, 0.42), (0.03, 0.56), (0.045, 0.58)],
        [(0.09, 0), (0.17, 0.14), (0.16, 0.34), (0.1, 0.42), (0.11, 0.46)],
        [(0.05, 0), (0.1, 0.1), (0.18, 0.36), (0.1, 0.62), (0.06, 0.7), (0.1, 0.8)],
        [(0.06, 0), (0.15, 0.04), (0.19, 0.1), (0.21, 0.14)],
        [(0.08, 0), (0.15, 0.18), (0.13, 0.38), (0.05, 0.48), (0.05, 0.62), (0.07, 0.64)],
        [(0.1, 0), (0.18, 0.2), (0.15, 0.4), (0.12, 0.44), (0.13, 0.47)],
        [(0.06, 0), (0.12, 0.1), (0.15, 0.3), (0.08, 0.5), (0.06, 0.62), (0.09, 0.66)],
    ]
    for k in range(N):
        vessel(f"pot{k}", [(r * 1.3, z * 1.3) for r, z in shapes[k]], 0.015, clays[(k * 2) % 3],
               (PITCH * (k - (N - 1) / 2) + 0.05 * math.sin(k * 2.3), 0.02, SILL), turn=k)
    sun((0.62, 0.6, -0.5), 7.0, "#ffe2c4", angle=1.0)
    scene.view_settings.exposure = -0.1
    camera((3.0, -6.4, 1.3), (-0.6, 0, 1.75), lens=38, fstop=5.6)


# --- kuppel: light ------------------------------------------------------------------------------------------
def kuppel():
    sky("#f3e7d8", "#cfdce2", -0.1, 0.6, 2.0)
    plaster = surface("plaster", "#e8e2db", 0.9, mottle="#dad1c8", scale=0.4, bump=0.08, grain=30,
                      lumps=(1.0, 0.14))
    trim = surface("trim", "#e2dbd3", 0.85, mottle="#d4cac0", scale=0.8, bump=0.05, grain=30)
    floor = surface("floor", "#c9a08f", 0.55, mottle="#b48978", scale=0.9, bump=0.1, grain=8, spec=0.4,
                    lumps=(2.0, 0.08))
    R, H, T, EYE = 5.0, 4.6, 0.8, math.radians(79)       # inner radius, drum height, wall, oculus edge angle
    plane("floor", (40, 40), (0, 0, 0), floor)
    drum = lathe("drum", [(R + T / 2, -0.1), (R + T / 2, H + 0.05)], plaster, n=128)
    sol = drum.modifiers.new("solid", "SOLIDIFY")
    sol.thickness = T
    sol.offset = 0
    # eight arched niches round the drum, cut in from inside: blind ahead, open to the sky behind the camera
    cutters = []
    for k in range(8):
        c = tomb(f"cut{k}", 1.5, 2.3, 0.8 if k < 4 else 2.0)
        a = 2 * math.pi * (k + 0.5) / 8
        c.location = (R - 0.45) * Vector((math.cos(a), math.sin(a), 0)) + Vector((0, 0, 0.7))
        c.rotation_euler = (0, 0, a - math.pi / 2)
        cutters.append(c)
    bpy.ops.object.select_all(action="DESELECT")
    for c in cutters:
        c.select_set(True)
    bpy.context.view_layer.objects.active = cutters[0]
    bpy.ops.object.join()
    cutter = cutters[0]
    cutter.hide_render = True
    cutter.display_type = "WIRE"
    boo = drum.modifiers.new("niches", "BOOLEAN")
    boo.operation = "DIFFERENCE"
    boo.object = cutter
    boo.solver = "EXACT"
    finish(drum, smooth_angle=30)
    # the dome: a hemisphere shell that stops at the oculus
    prof = [((R + 0.25) * math.cos(EYE * k / 64), H + (R + 0.25) * math.sin(EYE * k / 64))
            for k in range(65)]
    dome = lathe("dome", prof, plaster, n=128)
    sol = dome.modifiers.new("solid", "SOLIDIFY")
    sol.thickness = 0.5
    sol.offset = 0
    finish(dome, smooth_angle=60)
    ro = R * math.cos(EYE)
    lathe("collar", spline([(ro, H + R * math.sin(EYE) - 0.05), (ro - 0.06, H + R * math.sin(EYE) + 0.15),
                            (ro, H + R * math.sin(EYE) + 0.6)], per=6), trim, n=96)
    # a cornice at the springing and a plinth along the floor
    lathe("cornice", [(R + 0.02, H - 0.35), (R - 0.12, H - 0.3), (R - 0.14, H - 0.12), (R - 0.3, H - 0.02),
                      (R - 0.3, H + 0.06), (R + 0.02, H + 0.06)], trim, n=128, smooth=False)
    lathe("plinth", [(R + 0.02, 0.32), (R - 0.08, 0.3), (R - 0.1, 0.0)], trim, n=128, smooth=False)
    # sun through the oculus: its disc lands on the drum ahead, across a niche
    target = Vector((0.5, R - 0.4, 0.25))
    top = Vector((0, 0, H + R * math.sin(EYE)))
    sun(target - top, 9.0, "#ffe0bc", angle=0.8)
    # one tall clay jar stands where the light falls; its shadow climbs the wall inside the disc
    clay = surface("clay", "#4a2e2b", 0.5, mottle="#5b3a33", scale=3.0, bump=0.1, grain=220, spec=0.4,
                   lumps=(4, 0.15), speck=("#8a6a60", 160))
    vessel("jar", [(0.1, 0), (0.22, 0.2), (0.27, 0.55), (0.18, 0.95), (0.08, 1.1), (0.075, 1.22), (0.11, 1.27)],
           0.02, clay, (0.55, R - 0.75, 0), turn=0.4)
    scene.view_settings.exposure = 3.0
    bloom(0.2, 1.5, 0.7)
    camera((-0.4, -3.6, 1.5), (0.2, R, 3.1), lens=24, fstop=8)


{"hvelv": hvelv, "bue": bue, "glod": glod, "nisjer": nisjer, "kuppel": kuppel}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
