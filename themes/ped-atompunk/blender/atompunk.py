# Ped Atompunk: five wallpapers of the atomic age, built in Blender from geometry and procedural materials (no
# image model, no textures, no HDRI, no downloaded models).
#
#   blender -b -P atompunk.py -- <rakett|salong|atom|skilt|bumerang> <out.png> [width height samples supersample]
#
# rakett: blue hour. A chrome rocket on coral enamel fins stands on its pad beside a red launch gantry; floodlights
#         from below, the last amber light on the horizon, the first stars.
# salong: late afternoon. A 1958 lounge: low sun through the window lays its panes across a terrazzo floor and a
#         teal wall, over a boomerang table and under a brass starburst clock.
# atom:   night. A brass-and-enamel atom model hangs over a cracked dry lake bed; its glowing nucleus throws the
#         shadows of its orbit rings on the ground, under a sky of stars and a distant range.
# skilt:  sunset. A Googie roadside sign, a teal fin with a coral boomerang, "MOTELL" and a chrome starburst of
#         bulbs, by a desert road that runs to the horizon under a sky of lit clouds. A bold red enamel arrow with a
#         cream stripe grows out of a chrome hub on the fin, bends down towards the road and the motel, and is
#         edged with bulbs.
# bumerang: a 1950s laminate seen from just above: cream boomerangs, teal leaves and small orange eight-point stars,
#         raised and bevelled enamel pieces scattered with a fixed seed (no overlaps, any rotation) on bottle-green
#         laminate; a low warm light from the left gives each piece a small soft shadow. Even all over, for windows.
# One unit is a metre (in bumerang a decimetre). Skies are the world: an elevation gradient with soft sun lobes,
# optional stars and a cloud layer, so chrome and enamel reflect a sky rather than a void. The top of each picture
# stays quiet for the bar.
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
MODE = args[0] if args else "rakett"
OUT = args[1] if len(args) > 1 else f"/tmp/{MODE}.png"
W = int(args[2]) if len(args) > 2 else 1920
H = int(args[3]) if len(args) > 3 else 1200
SAMPLES = int(args[4]) if len(args) > 4 else 256
SS = int(args[5]) if len(args) > 5 else 1
random.seed(1957)

# --- scene --------------------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 8
scene.cycles.glossy_bounces = 4
scene.cycles.diffuse_bounces = 3
scene.cycles.transmission_bounces = 4
scene.cycles.caustics_reflective = False
scene.cycles.caustics_refractive = False
scene.cycles.blur_glossy = 1.0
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


def srgb(hexstr):
    h = hexstr.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c) + (1.0,)


def rgb(hexstr):
    return srgb(hexstr)[:3]


# --- node helpers -------------------------------------------------------------------------------------------
def node(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k.replace("_", " ")].default_value = v
    return n


def vmath(nt, op, a, b=None):
    """Vector math on sockets or constants (colours pass through as vectors)."""
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    for i, x in enumerate((a, b)):
        if x is None:
            continue
        if isinstance(x, (tuple, list)):
            n.inputs[i].default_value = x[:3]
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def scale(nt, vec, fac):
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = "SCALE"
    if isinstance(vec, (tuple, list)):
        n.inputs[0].default_value = vec[:3]
    else:
        nt.links.new(vec, n.inputs[0])
    if isinstance(fac, (int, float)):
        n.inputs["Scale"].default_value = fac
    else:
        nt.links.new(fac, n.inputs["Scale"])
    return n.outputs[0]


def lerp(nt, a, b, fac):
    """a + fac * (b - a) for colours, without the Mix node's duplicated sockets."""
    return vmath(nt, "ADD", a, scale(nt, vmath(nt, "SUBTRACT", b, a), fac))


def math_(nt, op, a, b=None):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    for i, x in enumerate((a, b)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


def remap(nt, value, f0, f1, t0=0.0, t1=1.0, interp="SMOOTHSTEP"):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.interpolation_type = interp
    n.clamp = True
    n.inputs["From Min"].default_value = f0
    n.inputs["From Max"].default_value = f1
    n.inputs["To Min"].default_value = t0
    n.inputs["To Max"].default_value = t1
    nt.links.new(value, n.inputs["Value"])
    return n.outputs["Result"]


def ramp(nt, value, stops, interp="LINEAR"):
    """A colour ramp from [(position, hex)]."""
    n = nt.nodes.new("ShaderNodeValToRGB")
    n.color_ramp.interpolation = interp
    els = n.color_ramp.elements                 # the ramp keeps its stops sorted: set the two ends, then add
    els[0].position, els[0].color = stops[0][0], srgb(stops[0][1])
    els[1].position, els[1].color = stops[-1][0], srgb(stops[-1][1])
    for pos, hexstr in stops[1:-1]:
        els.new(pos).color = srgb(hexstr)
    nt.links.new(value, n.inputs["Fac"])
    return n.outputs["Color"]


def sep(nt, vec):
    n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(vec, n.inputs[0])
    return n.outputs


# --- world --------------------------------------------------------------------------------------------------
def sky(stops, lobes=(), stars=0.0, strength=1.0, clouds=None, band=None):
    """The world by view direction. stops: [(elevation -1..1, hex)] up the sky. lobes: soft suns, (direction,
    radius in degrees, strength, hex). stars: brightness of a field of point stars above the horizon. clouds:
    (hex lit, hex shade, cover 0..1, scale, top elevation) for a flat layer of soft clouds seen in perspective. band: (normal,
    strength, hex) for a faint milky way along the great circle with that normal."""
    w = bpy.data.worlds.new("sky")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    d = vmath(nt, "NORMALIZE", tc.outputs["Generated"])
    z = sep(nt, d)[2]
    color = ramp(nt, remap(nt, z, -1.0, 1.0, interp="LINEAR"), [((e + 1) / 2, c) for e, c in stops])
    if clouds:
        lit, shade, cover, sc, top = clouds
        zc = math_(nt, "MAXIMUM", z, 0.035)
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(zc, comb.inputs[0])
        nt.links.new(zc, comb.inputs[1])
        comb.inputs[2].default_value = 1.0
        flat = vmath(nt, "DIVIDE", d, comb.outputs[0])          # where the ray meets a cloud deck at height 1
        flat = vmath(nt, "MULTIPLY", flat, (1.0, 2.6, 0.0))     # stretched along the view: streaks
        tex = node(nt, "ShaderNodeTexNoise", Scale=sc, Detail=6.0, Roughness=0.55)
        nt.links.new(flat, tex.inputs["Vector"])
        dens = remap(nt, tex.outputs["Fac"], 0.62 - cover * 0.2, 0.78 - cover * 0.2)
        fade = math_(nt, "MULTIPLY", remap(nt, z, 0.015, 0.06), remap(nt, z, top, top * 0.4))
        dens = math_(nt, "MULTIPLY", dens, fade)
        tone = ramp(nt, tex.outputs["Fac"], [(0.5, shade), (0.8, lit)])
        color = lerp(nt, color, tone, dens)
    for direction, radius, power, tint in lobes:
        dot = vmath(nt, "DOT_PRODUCT", d, tuple(Vector(direction).normalized()))
        fall = remap(nt, dot.node.outputs["Value"], math.cos(math.radians(radius)), 1.0, 0.0, power, "SMOOTHERSTEP")
        color = vmath(nt, "ADD", color, scale(nt, rgb(tint), fall))
    if stars:
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 420.0
        nt.links.new(d, vor.inputs["Vector"])
        pt = remap(nt, vor.outputs["Distance"], 0.09, 0.0)
        bright = math_(nt, "POWER", sep(nt, vor.outputs["Color"])[0], 6.0)
        s = math_(nt, "MULTIPLY", math_(nt, "MULTIPLY", pt, bright), stars)
        s = math_(nt, "MULTIPLY", s, remap(nt, z, 0.03, 0.25))
        color = vmath(nt, "ADD", color, scale(nt, rgb("#fff4dc"), s))
    if band:
        normal, power, tint = band
        dot = vmath(nt, "DOT_PRODUCT", d, tuple(Vector(normal).normalized()))
        near = remap(nt, math_(nt, "ABSOLUTE", dot.node.outputs["Value"]), 0.32, 0.0)
        tex = node(nt, "ShaderNodeTexNoise", Scale=3.5, Detail=8.0, Roughness=0.62)
        nt.links.new(d, tex.inputs["Vector"])
        g = math_(nt, "MULTIPLY", near, remap(nt, tex.outputs["Fac"], 0.42, 0.75, 0.0, power))
        g = math_(nt, "MULTIPLY", g, remap(nt, z, 0.02, 0.2))
        color = vmath(nt, "ADD", color, scale(nt, rgb(tint), g))
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = strength
    nt.links.new(color, bg.inputs["Color"])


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
def principled(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, m.node_tree.nodes["Principled BSDF"]


def enamel(name, color, rough=0.35, coat=1.0, coat_rough=0.03):
    """Vitreous enamel or lacquer: a coloured base under a hard clear coat."""
    m, nt, p = principled(name)
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = coat_rough
    return m


def metal(name, color, rough=0.08, aniso=0.0):
    m, nt, p = principled(name)
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = rough
    if aniso:
        p.inputs["Anisotropic"].default_value = aniso
    return m


def matte(name, color, rough=0.85):
    m, nt, p = principled(name)
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Roughness"].default_value = rough
    return m


def lamp(name, color, strength):
    """A lit bulb or neon tube: emission over a pale glassy base."""
    m, nt, p = principled(name)
    p.inputs["Base Color"].default_value = srgb(color)
    p.inputs["Roughness"].default_value = 0.2
    p.inputs["Emission Color"].default_value = srgb(color)
    p.inputs["Emission Strength"].default_value = strength
    return m


def glow(name, color, strength, soft=1.5):
    """A soft emitter that fades to transparent at its silhouette: a halo without an outline."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    em = node(nt, "ShaderNodeEmission", Color=srgb(color), Strength=strength)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    lw = node(nt, "ShaderNodeLayerWeight", Blend=0.5)
    f = math_(nt, "POWER", math_(nt, "SUBTRACT", 1.0, lw.outputs["Facing"]), soft)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(f, mix.inputs["Fac"])
    nt.links.new(tr.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
    return m


def ground(name, light, dark, scale_=0.4, rough=0.95, bump=0.3, fine=None, spec=0.5):
    """Sand or concrete: two tones in a slow noise, a fine grain in the bump."""
    m, nt, p = principled(name)
    p.inputs["Specular IOR Level"].default_value = spec
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = node(nt, "ShaderNodeTexNoise", Scale=scale_, Detail=6.0, Roughness=0.6)
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(ramp(nt, n1.outputs["Fac"], [(0.35, dark), (0.65, light)]), p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    n2 = node(nt, "ShaderNodeTexNoise", Scale=fine or 40.0, Detail=4.0, Roughness=0.7)
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    b = node(nt, "ShaderNodeBump", Strength=bump, Distance=0.02)
    nt.links.new(n2.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], p.inputs["Normal"])
    return m


def terrazzo(name, base, chips, rough=0.24):
    """Polished terrazzo: angular chips of coloured stone in a cream matrix, at two sizes, under a waxed sheen."""
    m, nt, p = principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    warp = node(nt, "ShaderNodeTexNoise", Scale=2.0, Detail=2.0)
    nt.links.new(tc.outputs["Object"], warp.inputs["Vector"])
    co = vmath(nt, "ADD", tc.outputs["Object"], scale(nt, vmath(nt, "SUBTRACT", warp.outputs["Color"],
                                                                 (0.5, 0.5, 0.5)), 0.06))
    color = None
    for sc, gap, keep in ((6.0, 0.07, 0.35), (16.0, 0.06, 0.5), (40.0, 0.08, 0.5)):
        v1 = nt.nodes.new("ShaderNodeTexVoronoi")
        v2 = nt.nodes.new("ShaderNodeTexVoronoi")
        v2.feature = "DISTANCE_TO_EDGE"
        for v in (v1, v2):
            v.inputs["Scale"].default_value = sc
            v.inputs["Randomness"].default_value = 1.0
            nt.links.new(co, v.inputs["Vector"])
        rnd = sep(nt, v1.outputs["Color"])
        mask = remap(nt, v2.outputs["Distance"], gap, gap + 0.025)
        mask = math_(nt, "MULTIPLY", mask, remap(nt, rnd[1], 1.0 - keep, 1.0 - keep + 0.001, interp="LINEAR"))
        chip = ramp(nt, rnd[0], [(k / len(chips), c) for k, c in enumerate(chips)], "CONSTANT")
        color = lerp(nt, color if color is not None else rgb(base), chip, mask)
    nt.links.new(color, p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = 0.35
    p.inputs["Coat Roughness"].default_value = 0.1
    return m


def walnut(name, rough=0.4):
    m, nt, p = principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wv = node(nt, "ShaderNodeTexWave", Scale=3.0, Distortion=7.0, Detail=4.0)
    wv.wave_type = "BANDS"
    wv.bands_direction = "X"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.25, 4.0, 4.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(ramp(nt, wv.outputs["Fac"], [(0.0, "#2a170d"), (0.5, "#5a3520"), (1.0, "#7a4a2a")]),
                 p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = 0.5
    p.inputs["Coat Roughness"].default_value = 0.12
    return m


def cracked(name, light, dark, crack):
    """A dry lake bed: plates of pale clay split by dark cracks, each plate a slightly different tone."""
    m, nt, p = principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    warp = node(nt, "ShaderNodeTexNoise", Scale=1.3, Detail=3.0)
    nt.links.new(tc.outputs["Object"], warp.inputs["Vector"])
    co = vmath(nt, "ADD", tc.outputs["Object"], scale(nt, vmath(nt, "SUBTRACT", warp.outputs["Color"],
                                                                 (0.5, 0.5, 0.5)), 0.35))
    v1 = nt.nodes.new("ShaderNodeTexVoronoi")
    v2 = nt.nodes.new("ShaderNodeTexVoronoi")
    v2.feature = "DISTANCE_TO_EDGE"
    for v in (v1, v2):
        v.inputs["Scale"].default_value = 1.1
        nt.links.new(co, v.inputs["Vector"])
    tone = ramp(nt, sep(nt, v1.outputs["Color"])[0], [(0.0, dark), (1.0, light)])
    edge = remap(nt, v2.outputs["Distance"], 0.0, 0.035)
    nt.links.new(lerp(nt, rgb(crack), tone, edge), p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.92
    curl = remap(nt, v2.outputs["Distance"], 0.0, 0.12, 1.0, 0.0)       # plate edges curl up a little
    fine = node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=3.0)
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    h = math_(nt, "ADD", math_(nt, "MULTIPLY", edge, 1.0), math_(nt, "MULTIPLY", curl, 0.4))
    h = math_(nt, "ADD", h, math_(nt, "MULTIPLY", fine.outputs["Fac"], 0.15))
    b = node(nt, "ShaderNodeBump", Strength=0.6, Distance=0.03)
    nt.links.new(h, b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], p.inputs["Normal"])
    return m


# --- geometry helpers ---------------------------------------------------------------------------------------
def link(ob):
    scene.collection.objects.link(ob)
    return ob


def from_bmesh(name, bm, mat):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    me.materials.append(mat)
    return ob


def finish(ob, angle=35):
    """Apply the modifiers, then smooth by angle: flat faces stay flat, bevels and curves run smooth."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    for mod in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))
    return ob


def bevel(ob, width, segments=3, angle=40):
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle)
    return mod


def lathe(name, prof, mat, seg=96, loc=(0, 0, 0), angle=40):
    """A solid of revolution about Z from a profile [(radius, z)] that runs from the bottom up on the outside;
    a radius of 0 closes the end at the axis."""
    bm = bmesh.new()
    rings = []
    for r, z in prof:
        if r < 1e-6:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * k / seg), r * math.sin(2 * math.pi * k / seg), z))
                          for k in range(seg)])
    for a, b in zip(rings, rings[1:]):
        for k in range(seg):
            k1 = (k + 1) % seg
            if len(a) == 1 and len(b) == 1:
                break
            if len(a) == 1:
                bm.faces.new((a[0], b[k1], b[k]))
            elif len(b) == 1:
                bm.faces.new((a[k], a[k1], b[0]))
            else:
                bm.faces.new((a[k], a[k1], b[k1], b[k]))
    ob = from_bmesh(name, bm, mat)
    ob.location = loc
    return finish(ob, angle)


def ccw(pts):
    a = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
    return pts if a > 0 else list(reversed(pts))


def slab(name, pts, depth, mat, bev=0.02, seg=3, loc=(0, 0, 0), rot=(0, 0, 0), angle=40):
    """A flat shape [(x, y)] extruded `depth` along local Z, edges bevelled. rot in degrees."""
    pts = ccw(list(pts))
    bm = bmesh.new()
    lo = [bm.verts.new((x, y, -depth / 2)) for x, y in pts]
    hi = [bm.verts.new((x, y, depth / 2)) for x, y in pts]
    bm.faces.new(hi)
    bm.faces.new(list(reversed(lo)))
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    ob = from_bmesh(name, bm, mat)
    if bev:
        bevel(ob, bev, seg, angle)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    finish(ob, angle)
    for f in ob.data.polygons:          # the two big faces shade flat, so a long ngon cannot carry a bent rim
        if abs(f.normal.z) > 0.9999:     # normal across the whole face and turn it into a mirror
            f.use_smooth = False
    return ob


def bezier(p0, p1, p2, n=24, end=True):
    pts = []
    for i in range(n + (1 if end else 0)):
        t = i / n
        pts.append(tuple((1 - t) ** 2 * a + 2 * (1 - t) * t * b + t * t * c for a, b, c in zip(p0, p1, p2)))
    return pts


def wire(name, polylines, radius, mat, res=3, smooth=False):
    """Polylines of points as one round tube curve object (rods, struts, neon)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = res
    cu.use_fill_caps = True
    for pts in polylines:
        if smooth:
            sp = cu.splines.new("NURBS")
            sp.points.add(len(pts) - 1)
            sp.use_endpoint_u = True
            sp.order_u = 3
            sp.resolution_u = 6
        else:
            sp = cu.splines.new("POLY")
            sp.points.add(len(pts) - 1)
        for p, (x, y, z) in zip(sp.points, pts):
            p.co = (x, y, z, 1)
    ob = link(bpy.data.objects.new(name, cu))
    ob.data.materials.append(mat)
    return ob


BALL = {}


def ball(name, loc, r, mat, seg=48):
    """A sphere; all spheres share a few meshes and take their material per object."""
    if seg not in BALL:
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=1.0)
        me = bpy.data.meshes.new(f"ball{seg}")
        bm.to_mesh(me)
        bm.free()
        for f in me.polygons:
            f.use_smooth = True
        me.materials.append(None)
        BALL[seg] = me
    ob = link(bpy.data.objects.new(name, BALL[seg]))
    ob.location = loc
    ob.scale = (r, r, r)
    ob.material_slots[0].link = "OBJECT"
    ob.material_slots[0].material = mat
    return ob


def ring(name, loc, R, r, mat, normal=(0, 0, 1)):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=192, minor_segments=24,
                                     location=loc)
    ob = bpy.context.active_object
    ob.name = name
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(normal).normalized())
    return ob


def box(name, lo, hi, mat, bev=0.0):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return slab(name, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z1 - z0, mat, bev=bev,
                loc=(0, 0, (z0 + z1) / 2))


def plane(name, size, mat, loc=(0, 0, 0), rot=(0, 0, 0)):
    sx, sy = size if isinstance(size, tuple) else (size, size)
    bm = bmesh.new()
    vs = [bm.verts.new((x * sx / 2, y * sy / 2, 0)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    bm.faces.new(vs)
    ob = from_bmesh(name, bm, mat)
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    return ob


def ridge(name, dist, width, hmax, mat, seed, x0=0.0, n=1500, base=-40.0, mesa=False):
    """A distant range as one sheet facing the camera: peaks from sines of 1400 m down to 40 m. mesa: flat tops
    and steep sides, the buttes of a desert."""
    rnd = random.Random(seed)
    waves = [(rnd.uniform(0.6, 1.0) * (lam / 1400) ** 0.7, rnd.uniform(0, 6.3), 2 * math.pi / lam)
             for lam in (1400, 700, 380, 200, 90, 40)]
    bm = bmesh.new()
    top, bot = [], []
    for i in range(n + 1):
        x = x0 - width / 2 + width * i / n
        h = sum(a * math.sin(f * x + ph) for a, ph, f in waves)
        if mesa:
            t = min(1.0, max(0.0, (h - 0.2) / 0.07))
            h = hmax * (t * t * (3 - 2 * t)) * (0.62 + 0.38 * math.sin(x / 260.0 + seed) ** 2)
            h *= 1.0 + 0.03 * math.sin(x / 9.0 + seed)
        else:
            h = hmax * max(0.0, 0.45 + 0.5 * h)
        top.append(bm.verts.new((x, dist, h)))
        bot.append(bm.verts.new((x, dist, base)))
    for i in range(n):
        bm.faces.new((bot[i], bot[i + 1], top[i + 1], top[i]))
    return from_bmesh(name, bm, mat)


def camera(loc, target, lens=35, fstop=8.0, focus=None, shift_y=0.0):
    cam = bpy.data.cameras.new("cam")
    cam.lens = lens
    cam.sensor_width = 36
    cam.shift_y = shift_y
    cam.clip_start, cam.clip_end = 0.05, 20000.0
    ob = link(bpy.data.objects.new("cam", cam))
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam.dof.use_dof = True
    cam.dof.focus_distance = focus if focus is not None else d.length
    cam.dof.aperture_fstop = fstop
    scene.camera = ob
    return ob


def light(kind, loc, target, energy, color="#ffffff", size=0.5, spot=60.0, blend=0.4, camera_sees=False):
    li = bpy.data.lights.new(kind, kind)
    li.energy = energy
    li.color = rgb(color)
    if kind == "SUN":
        li.angle = math.radians(size)
    elif kind == "AREA":
        li.size = size
    else:
        li.shadow_soft_size = size
    if kind == "SPOT":
        li.spot_size = math.radians(spot)
        li.spot_blend = blend
    ob = link(bpy.data.objects.new(kind, li))
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = camera_sees
    return ob


def fib(n):
    """n directions spread evenly over the sphere."""
    out = []
    g = math.pi * (3 - math.sqrt(5))
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(1 - z * z)
        out.append(Vector((r * math.cos(g * i), r * math.sin(g * i), z)))
    return out


# --- rakett: blue hour on the pad ---------------------------------------------------------------------------
CORAL = "#b84631"
TEAL = "#397f7d"
CREAM = "#f1e5c7"
AMBER = "#f3be65"


def rocket(cx, cy, z0, mats):
    chrome, fin, cream, dark, brass, glassy = mats
    lathe("nozzle", [(0, 0.45), (0.78, 0.22), (0.92, 0.0), (0.98, 0.04), (0.9, 0.45), (0.72, 0.95), (0.6, 1.35),
                     (0, 1.35)], dark, loc=(cx, cy, z0))
    body = [(0, 1.3), (1.05, 1.3), (1.12, 1.4)]
    for i in range(1, 13):                     # the boat tail swells into the body
        t = i / 12
        body.append((1.12 + 0.43 * math.sin(t * math.pi / 2), 1.4 + 3.2 * t))
    body.append((1.55, 17.0))
    for i in range(1, 49):                     # an ogive nose to a fine point
        t = i / 48
        body.append((1.55 * math.cos(t * math.pi / 2) ** 0.8 if t < 1 else 0.0, 17.0 + 10.5 * t))
    lathe("body", body, chrome, seg=128, loc=(cx, cy, z0), angle=30)
    lathe("band", [(1.53, 16.2), (1.585, 16.25), (1.585, 16.95), (1.53, 17.0)], fin, seg=128, loc=(cx, cy, z0))
    lathe("band2", [(1.53, 7.8), (1.575, 7.84), (1.575, 8.06), (1.53, 8.1)], cream, seg=128, loc=(cx, cy, z0))
    wire("needle", [[(cx, cy, z0 + 27.3), (cx, cy, z0 + 29.6)]], 0.035, chrome)
    ball("needle-tip", (cx, cy, z0 + 29.6), 0.09, chrome, 24)
    # portholes towards the camera: a brass rim round dark glass
    for z, a in ((13.2, -100), (11.3, -100)):
        n = Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0))
        p = Vector((cx, cy, z0 + z)) + n * 1.53
        ring(f"port{z}", p, 0.34, 0.07, brass, normal=n)
        ob = ball(f"glass{z}", p - n * 0.12, 0.34, glassy, 32)
        ob.scale = (0.34, 0.34, 0.34)
    # three swept fins that are also the legs
    lead = bezier((1.45, 10.5), (4.6, 6.8), (4.7, -0.6), 28)
    trail = bezier((4.15, -0.6), (3.0, 0.4), (1.2, 1.9), 16)
    shape = [(0.9, 1.9), (0.9, 10.6)] + lead + trail[1:]
    for k, a in enumerate((205, 325, 85)):
        slab(f"fin{k}", shape, 0.24, fin, bev=0.08, seg=4, loc=(cx, cy, z0), rot=(90, 0, a))
        tip = Vector((math.cos(math.radians(a)), math.sin(math.radians(a)), 0)) * 4.45
        ball(f"foot{k}", (cx + tip.x, cy + tip.y, z0 - 0.62), 0.22, dark, 32)


def gantry(gx, gy, h, mats):
    red, cream, dark, beacon = mats
    s = 1.7
    corners = [(gx - s, gy - s), (gx + s, gy - s), (gx + s, gy + s), (gx - s, gy + s)]
    posts = [[(x, y, 0), (x, y, h)] for x, y in corners]
    rails, braces = [], []
    levels = [0.4 + 2.6 * i for i in range(int(h / 2.6) + 1)]
    for z in levels:
        rails.append([(x, y, z) for x, y in corners + corners[:1]])
    for z0, z1 in zip(levels, levels[1:]):
        for (xa, ya), (xb, yb) in zip(corners, corners[1:] + corners[:1]):
            braces.append([(xa, ya, z0), (xb, yb, z1)])
            braces.append([(xb, yb, z0), (xa, ya, z1)])
    wire("posts", posts, 0.16, red, res=4)
    wire("rails", rails, 0.075, red)
    wire("braces", braces, 0.05, cream)
    for z in (h * 0.45, h * 0.78):          # service platforms
        box(f"deck{z}", (gx - s - 0.3, gy - s - 0.3, z - 0.12), (gx + s + 0.3, gy + s + 0.3, z + 0.12), dark, 0.03)
    box("cab", (gx - s, gy - s, h), (gx + s, gy + s, h + 2.2), cream, 0.06)
    lathe("cab-roof", [(0, h + 2.2), (s * 1.75, h + 2.2), (s * 1.8, h + 2.4), (0.4, h + 2.9), (0, h + 2.9)], red,
          loc=(gx, gy, 0))
    ball("beacon", (gx, gy, h + 3.1), 0.25, beacon, 24)
    return levels


def rakett():
    sky([(-1.0, "#16120f"), (0.0, "#f0a56c"), (0.025, "#e48d70"), (0.07, "#9b6f74"), (0.16, "#3f6168"),
         (0.34, "#1b4548"), (0.7, "#0c2a2c"), (1.0, "#081e1d")],
        lobes=(((-0.9, 1.0, 0.0), 26, 1.4, "#ffb070"), ((-0.9, 1.0, 0.0), 8, 3.0, "#ffd19a"),
               ((0.4, -1.0, 0.5), 60, 0.12, "#8fd6cf")),
        stars=6.0, strength=1.0, clouds=("#f2a37e", "#3c4f58", 0.1, 0.9, 0.2))
    chrome = metal("chrome", "#eef1f0", 0.05)
    fin = enamel("coral", CORAL, 0.3)
    cream = enamel("cream", CREAM, 0.35)
    dark = metal("gunmetal", "#3a3c3c", 0.32)
    brass = metal("brass", "#e0b25a", 0.18)
    glassy = enamel("porthole", "#0b1b1d", 0.05)
    plane("desert", 6000, ground("sand", "#8a6f55", "#5d4a3a", 0.08, bump=0.4, fine=12.0))
    lathe("pad", [(0, 0), (11.0, 0), (11.0, 0.45), (10.8, 0.6), (0, 0.6)], ground("concrete", "#9e9890", "#7a756e",
                                                                                     0.5, 0.8, 0.2, 30.0), seg=128)
    rx, ry = 0.0, 0.0
    rocket(rx, ry, 0.6 + 0.84, (chrome, fin, cream, dark, brass, glassy))
    gantry(rx + 6.2, ry + 3.6, 25.5, (enamel("red", "#9e3826", 0.4), cream, dark, lamp("beacon", "#ff5a3c", 40)))
    # swing arms from the gantry to the rocket
    arms = []
    for z in (12.2, 20.0):
        arms += [[(rx + 4.5, ry + 2.2, z), (rx + 1.4, ry + 0.6, z)], [(rx + 4.5, ry + 3.4, z + 0.9),
                                                                      (rx + 1.5, ry + 0.9, z + 0.9)]]
        arms += [[(rx + 4.5, ry + 2.2, z), (rx + 1.5, ry + 0.9, z + 0.9)]]
    wire("arms", arms, 0.09, enamel("red2", "#9e3826", 0.4))
    # far off: two spherical tanks on legs and a blockhouse, then the ranges
    tank = enamel("tank", "#d9cdb0", 0.4)
    for k, (x, y, r) in enumerate(((-62, 140, 5.0), (-48, 150, 4.0))):
        ball(f"tank{k}", (x, y, r * 1.6), r, tank, 64)
        wire(f"legs{k}", [[(x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), 0),
                           (x + r * 0.8 * math.cos(a), y + r * 0.8 * math.sin(a), r * 1.6)]
                          for a in (0.4, 2.0, 3.6, 5.2)], 0.25, dark)
    box("blockhouse", (-30, 70, 0), (-18, 78, 3.2), ground("concrete2", "#7a756e", "#5f5a54", 0.5), 0.3)
    for k, (dist, hmax, col, em) in enumerate(((1400, 70, "#2a3540", 0.35), (900, 40, "#1e262b", 0.15))):
        m, nt, p = principled(f"range{k}")
        p.inputs["Base Color"].default_value = srgb(col)
        p.inputs["Emission Color"].default_value = srgb("#6b5f66")
        p.inputs["Emission Strength"].default_value = em
        ridge(f"range{k}", dist, 5000, hmax, m, 11 + k, mesa=k == 1)
    # floodlight masts: a bank of lamps on each, aimed at the rocket
    pole = metal("pole", "#6d716f", 0.4)
    face = lamp("flood", "#ffe2b8", 60.0)
    for k, (fx, fy, fh, aim, power) in enumerate(((rx - 8, ry + 6, 7.5, 16, 16000), (rx + 11, ry - 6, 6.0, 11, 15000))):
        wire(f"mast{k}", [[(fx, fy, 0), (fx, fy, fh)]], 0.12, pole)
        to = (Vector((rx, ry, aim)) - Vector((fx, fy, fh))).normalized()
        side = to.cross(Vector((0, 0, 1))).normalized()
        up = side.cross(to).normalized()
        for i in range(-1, 2):
            for j in range(2):
                c = Vector((fx, fy, fh + 0.5)) + side * (0.55 * i) + up * (0.5 * j)
                ob = lathe(f"can{k}{i}{j}", [(0, -0.35), (0.2, -0.35), (0.24, 0.0), (0, 0.0)], pole, seg=32, loc=tuple(c))
                ob.rotation_mode = "QUATERNION"
                ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(to)
                ob = ball(f"lens{k}{i}{j}", tuple(c + to * 0.01), 0.2, face, 24)
                ob.scale = (0.2, 0.2, 0.2)
        box(f"rack{k}", (fx - 0.9, fy - 0.15, fh + 0.05), (fx + 0.9, fy + 0.15, fh + 0.2), pole, 0.02)
        light("SPOT", (fx, fy, fh + 0.7), (rx, ry, aim), power, "#ffd9a8", size=0.8, spot=30, blend=0.5)
    light("SPOT", (rx - 10, ry - 9, 1.0), (rx, ry, 15), 16000, "#ffd9a8", size=0.8, spot=28, blend=0.5)
    # umbilical cables sag from the gantry to the rocket
    cables = []
    for z, dy in ((9.0, 0.3), (9.6, -0.2), (17.6, 0.1)):
        a, b = Vector((rx + 4.5, ry + 2.6 + dy, z)), Vector((rx + 1.3, ry + 0.5 + dy, z - 0.6))
        cables.append([tuple(a.lerp(b, t) - Vector((0, 0, 0.9 * math.sin(math.pi * t)))) for t in
                       (i / 12 for i in range(13))])
    wire("cables", cables, 0.045, enamel("cable", "#141414", 0.5), smooth=True)
    # a service road in to the pad
    plane("road", (6.0, 400), ground("asphalt", "#3a3836", "#2a2827", 0.3, 0.7, 0.3, 50.0), loc=(rx - 9, ry - 205, 0.01),
          rot=(0, 0, -8))
    light("SPOT", (rx + 6, ry + 3, 27), (rx, ry, 8), 12000, "#fff1dc", size=0.4, spot=35, blend=0.6)
    light("AREA", (rx - 30, ry - 20, 4), (rx, ry, 10), 8000, "#8fb8c0", size=30)   # cool sky fill on the left
    fog = bpy.data.materials.new("haze")
    fog.use_nodes = True
    nt = fog.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    vol = node(nt, "ShaderNodeVolumePrincipled", Color=srgb("#d8d0c8"), Density=0.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = node(nt, "ShaderNodeTexNoise", Scale=0.08, Detail=3.0)
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    height = sep(nt, tc.outputs["Object"])[2]
    dens = math_(nt, "MULTIPLY", remap(nt, height, 1.0, -1.0), remap(nt, nz.outputs["Fac"], 0.35, 0.7, 0.002, 0.016))
    nt.links.new(dens, vol.inputs["Density"])
    nt.links.new(vol.outputs["Volume"], nt.nodes["Material Output"].inputs["Volume"])
    box("haze", (rx - 60, ry - 40, 0.02), (rx + 60, ry + 60, 4.0), fog)
    bpy.data.objects["haze"].location.z = 2.0
    bloom(0.4, 1.0, 0.6)
    camera((rx - 16, ry - 33, 1.4), (rx - 5.5, ry, 12.5), lens=24, fstop=5.6, focus=36)


# --- salong: a lounge in 1958, late sun ---------------------------------------------------------------------
def starburst_clock(cx, cy, cz, mats):
    brass, face, black = mats
    n = 24
    rods, tips = [], []
    for k in range(n):
        a = 2 * math.pi * k / n + 0.05
        L = (0.52 if k % 2 == 0 else 0.34) * (1.08 if k % 4 == 0 else 1.0)
        rods.append([(cx + 0.16 * math.cos(a), cy - 0.03, cz + 0.16 * math.sin(a)),
                     (cx + L * math.cos(a), cy - 0.03, cz + L * math.sin(a))])
        if k % 2 == 0:
            tips.append((cx + L * math.cos(a), cy - 0.03, cz + L * math.sin(a)))
    wire("clock-rods", rods, 0.0065, brass, res=2)
    for i, p in enumerate(tips):
        ball(f"clock-tip{i}", p, 0.022, brass, 24)
    lathe("clock-face", [(0, -0.02), (0.15, -0.02), (0.16, 0.0), (0.155, 0.012), (0, 0.016)], face, seg=96,
          loc=(cx, cy - 0.06, cz)).rotation_euler = (math.radians(90), 0, 0)
    ring("clock-bezel", (cx, cy - 0.07, cz), 0.158, 0.012, brass, normal=(0, -1, 0))
    for k in range(12):
        a = 2 * math.pi * k / 12
        ball(f"clock-dot{k}", (cx + 0.12 * math.cos(a), cy - 0.08, cz + 0.12 * math.sin(a)), 0.008, brass, 16)
    for name, ang, L, w in (("hour", 62, 0.08, 0.012), ("minute", -38, 0.125, 0.008)):
        a = math.radians(ang)
        slab(f"hand-{name}", [(-0.015, -w / 2), (L, -w * 0.2), (L, w * 0.2), (-0.015, w / 2)], 0.003, black,
             bev=0, loc=(cx, cy - 0.084, cz), rot=(90, -ang, 0))
    ball("clock-pin", (cx, cy - 0.086, cz), 0.009, brass, 16)


def boomerang_table(x, y, turn, mats):
    top_mat, edge, leg, brass = mats
    # the top: a swept centre line, wide at the elbow, tapering to round ends
    def centre(t):
        return Vector((0.9 * t, 0.62 * t * t))

    def half(t):
        return 0.33 - 0.13 * t * t

    left, right = [], []
    n = 40
    for i in range(n + 1):
        t = -1 + 2 * i / n
        tang = (centre(min(1, t + 1e-3)) - centre(max(-1, t - 1e-3))).normalized()
        nrm = Vector((-tang.y, tang.x))
        left.append(centre(t) + nrm * half(t))
        right.append(centre(t) - nrm * half(t))
    def cap(t, sign):
        tang = (centre(min(1, t + 1e-3)) - centre(max(-1, t - 1e-3))).normalized() * sign
        nrm = Vector((-tang.y, tang.x))
        return [centre(t) + (nrm * math.cos(a) + tang * math.sin(a)) * half(t)
                for a in (math.pi * k / 12 for k in range(1, 12))]
    outline = left + cap(1, 1) + list(reversed(right)) + cap(-1, -1)
    pts = [(v.x, v.y) for v in outline]
    h = 0.42
    slab("table-top", pts, 0.034, top_mat, bev=0.012, seg=3, loc=(x, y, h), rot=(0, 0, turn))
    inner = [(px * 0.97, py * 0.97) for px, py in pts]
    slab("table-edge", inner, 0.014, edge, bev=0.004, loc=(x, y, h - 0.024), rot=(0, 0, turn))
    r = math.radians(turn)

    def world(v):
        return Vector((x + v.x * math.cos(r) - v.y * math.sin(r), y + v.x * math.sin(r) + v.y * math.cos(r)))

    mid = Vector((0, 0.25))
    for k, t in enumerate((-0.78, 0.0, 0.78)):
        top = centre(t) + (Vector((0, -0.12)) if t == 0 else Vector((0, 0)))
        out = (top - mid).normalized() * 0.17
        a, f = world(top), world(top + out)
        wire(f"leg{k}", [[(a.x, a.y, h - 0.03), ((a.x * 0.45 + f.x * 0.55), (a.y * 0.45 + f.y * 0.55), h * 0.45),
                          (f.x, f.y, 0.05)]], 0.018, leg, res=3, smooth=True)
        lathe(f"ferrule{k}", [(0, 0.0), (0.012, 0.0), (0.015, 0.065), (0, 0.065)], brass, seg=32,
              loc=(f.x, f.y, 0.0))


def floor_lamp(x, y, mats):
    """A tripod floor lamp with three enamel cones on brass arms."""
    leg, brass, shades = mats
    feet = [(x + 0.32 * math.cos(a), y + 0.32 * math.sin(a), 0.0) for a in (0.3, 2.4, 4.5)]
    wire("tripod", [[f, (x, y, 0.62)] for f in feet], 0.012, leg)
    wire("pole", [[(x, y, 0.6), (x, y, 1.5)]], 0.011, brass)
    for k, (a, tilt, length, mat) in enumerate(((0.4, 35, 0.32, shades[0]), (2.5, 50, 0.26, shades[1]),
                                                 (4.4, 25, 0.38, shades[2]))):
        d = Vector((math.cos(a) * math.sin(math.radians(tilt)), math.sin(a) * math.sin(math.radians(tilt)),
                    math.cos(math.radians(tilt))))
        root = Vector((x, y, 1.22 + 0.1 * k))
        tip = root + d * length
        wire(f"arm{k}", [[tuple(root), tuple(tip)]], 0.007, brass)
        ob = lathe(f"cone{k}", [(0.0, -0.3), (0.165, -0.3), (0.17, -0.294), (0.035, 0.0), (0.0, 0.0)], mat, seg=64,
                   loc=tuple(tip + d * 0.02))
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(d)


def salong():
    sky([(-1.0, "#6a5a48"), (0.0, "#f2d6a8"), (0.2, "#9fc6cf"), (1.0, "#5e9fb4")],
        lobes=(((-0.9, -0.4, 0.22), 4, 60.0, "#fff0d0"),), strength=1.0)
    # the room: terrazzo floor, teal wall, cream left wall with a window, walls and ceiling all round
    plane("floor", (14, 14), terrazzo("terrazzo", "#e8dfcb", ["#4d8682", "#b8553f", "#2a3433", "#cfae78", "#a9bfb2",
                                                              "#f2ece0", "#8a7a68"]), loc=(0, 0, 0))
    wall = matte("teal-wall", "#2f6b69", 0.8)
    plane("back", (9, 3.2), wall, loc=(1.5, 4.0, 1.6), rot=(90, 0, 0))
    plane("ceiling", (14, 14), matte("ceiling", "#e9e0cc", 0.9), loc=(0, 0, 3.0), rot=(180, 0, 0))
    plane("front", (14, 3.2), matte("front", "#e9e0cc"), loc=(0, -6.0, 1.6), rot=(-90, 0, 0))
    plane("right", (14, 3.2), wall, loc=(6.0, 0, 1.6), rot=(90, 0, 90))
    plane("lawn", (200, 200), ground("lawn", "#6f8a4a", "#4f6a38", 0.6, 0.9, 0.3, 30.0), loc=(-103.2, 0, -0.02))
    hedge = ground("hedge", "#4f6e34", "#2f4a22", 1.5, 0.9, 1.0, 9.0)
    box("hedge", (-12.0, -20.0, 0.0), (-9.5, 20.0, 2.4), hedge, 0.4)
    side = matte("cream-wall", "#e6dcc4", 0.85)
    wx = -3.0
    y0, y1, z0, z1 = -1.6, 2.9, 0.55, 2.55      # the window opening
    box("wall-lo", (wx - 0.2, -6, 0), (wx, 4.0, z0), side)
    box("wall-hi", (wx - 0.2, -6, z1), (wx, 4.0, 3.0), side)
    box("wall-front", (wx - 0.2, -6, z0), (wx, y0, z1), side)
    box("wall-back", (wx - 0.2, y1, z0), (wx, 4.0, z1), side)
    frame = enamel("frame", "#f4ecd8", 0.4)
    for k in range(4):                     # mullions
        yy = y0 + (y1 - y0) * k / 3
        box(f"mull{k}", (wx - 0.12, yy - 0.035, z0), (wx - 0.04, yy + 0.035, z1), frame, 0.008)
    for zz in (z0, z0 + 1.25, z1):
        box(f"tran{zz}", (wx - 0.12, y0, zz - 0.035), (wx - 0.04, y1, zz + 0.035), frame, 0.008)
    box("sill", (wx - 0.05, y0 - 0.1, z0 - 0.04), (wx + 0.16, y1 + 0.1, z0), frame, 0.01)
    box("skirting", (-3.0, 3.96, 0), (6.0, 4.0, 0.1), frame, 0.005)
    # sideboard: walnut box on tapered legs, cream and coral sliding doors, a lamp on top
    wood = walnut("walnut")
    sx0, sx1 = 1.2, 4.4
    box("sb-body", (sx0, 3.45, 0.2), (sx1, 3.95, 0.74), wood, 0.012)
    for k, col in enumerate(("#efe3c6", CORAL, "#efe3c6", TEAL)):
        a = sx0 + 0.05 + k * (sx1 - sx0 - 0.1) / 4
        box(f"door{k}", (a + 0.01, 3.43, 0.25), (a + (sx1 - sx0 - 0.1) / 4 - 0.01, 3.46, 0.69),
            enamel(f"door{k}", col, 0.45, 0.4), 0.006)
    brass = metal("brass", "#d8aa55", 0.2)
    for k, x in enumerate((sx0 + 0.15, sx1 - 0.15)):
        for y in (3.55, 3.85):
            wire(f"sb-leg{k}{y}", [[(x, y, 0.2), (x + (0.05 if k else -0.05), y - 0.03, 0.0)]], 0.018,
                 enamel("black", "#141414", 0.4))
    lathe("lamp-base", [(0, 0.74), (0.11, 0.74), (0.14, 0.82), (0.12, 0.95), (0.06, 1.05), (0.03, 1.12),
                        (0, 1.12)], enamel("lamp-teal", "#3f8f8a", 0.25), loc=(2.95, 3.7, 0))
    wire("lamp-stem", [[(2.95, 3.7, 1.1), (2.95, 3.7, 1.28)]], 0.01, brass)
    lathe("lamp-shade", [(0.30, 1.22), (0.295, 1.225), (0.11, 1.5), (0, 1.5)],
          enamel("shade", "#f3e7c9", 0.6, 0.0), loc=(2.95, 3.7, 0))
    # boomerang table with a vase and an ashtray
    boomerang_table(0.35, 0.55, -8, (enamel("formica", "#f0e4c6", 0.4, 0.6), metal("chrome", "#e8ecec", 0.08),
                                enamel("leg", "#1a1612", 0.35), brass))
    lathe("vase", [(0, 0.44), (0.05, 0.44), (0.09, 0.52), (0.1, 0.62), (0.06, 0.78), (0.04, 0.9), (0.055, 0.96),
                   (0.0, 0.96)], enamel("vase", CORAL, 0.2), loc=(-0.25, 0.85, 0))
    lathe("bowl", [(0, 0.445), (0.06, 0.445), (0.14, 0.47), (0.17, 0.5), (0.16, 0.505), (0.12, 0.48),
                   (0, 0.475)], enamel("bowl", TEAL, 0.2), loc=(0.45, 0.45, 0))
    floor_lamp(-1.75, 2.6, (enamel("tripod", "#1a1612", 0.35), brass, (enamel("cone0", CORAL, 0.3),
                                                                        enamel("cone1", "#f1e5c7", 0.3),
                                                                        enamel("cone2", TEAL, 0.3))))
    starburst_clock(0.0, 3.98, 1.92, (brass, enamel("face", "#f3ead6", 0.5), enamel("hands", "#111111", 0.4)))
    # the sun, low through the window, and the window as a portal for the sky
    light("SUN", (0, 0, 0), (0.9, 0.4, -0.22), 7.0, "#ffd8a8", size=0.6)
    por = light("AREA", (wx - 0.3, (y0 + y1) / 2, (z0 + z1) / 2), (wx + 3, (y0 + y1) / 2, (z0 + z1) / 2), 1.0,
                size=1.0)
    por.data.shape = "RECTANGLE"
    por.data.size, por.data.size_y = y1 - y0, z1 - z0
    try:
        por.data.cycles.is_portal = True
    except AttributeError:
        por.data.is_portal = True
    light("AREA", (2.0, -5.5, 2.6), (0.5, 2.5, 0.8), 120, "#ffe9cc", size=3.0)    # a little bounce from behind
    camera((2.7, -3.1, 1.65), (0.0, 2.3, 0.7), lens=30, fstop=4.0, focus=4.2)


# --- atom: a model over a dry lake at night -----------------------------------------------------------------
def atom():
    sky([(-1.0, "#05090a"), (0.0, "#4f817c"), (0.04, "#2a5555"), (0.12, "#0e2729"), (0.4, "#061517"),
         (1.0, "#030a0b")],
        lobes=(((-0.25, 1.0, 0.22), 0.6, 30.0, "#f8f0dc"), ((-0.25, 1.0, 0.22), 6, 0.08, "#8fb6b4")),
        stars=14.0, band=((0.6, 0.3, 0.75), 0.06, "#bcd6d0"))
    plane("playa", 6000, cracked("playa", "#b9ae98", "#8f8674", "#3a3328"))
    for k, (dist, hmax, col) in enumerate(((1800, 120, "#10292a"), (1100, 60, "#081616"))):
        m, nt, p = principled(f"range{k}")
        p.inputs["Base Color"].default_value = srgb(col)
        p.inputs["Roughness"].default_value = 1.0
        ridge(f"range{k}", dist, 7000, hmax, m, 3 + k * 7, mesa=True)
    brass = metal("brass", "#e3b45e", 0.12)
    c = Vector((3.2, 13.0, 4.1))
    R = 3.0
    colours = (CORAL, TEAL, CREAM)
    for k in range(3):
        a = math.radians(90 + 60 * k + 15)
        p_ = Vector((-math.sin(a), 0, math.cos(a)))
        n = Vector((0, 1, 0)) * math.cos(math.radians(70)) + p_ * math.sin(math.radians(70))
        ring(f"orbit{k}", c, R, 0.075, brass, normal=n)
        d = Vector((math.cos(a), 0, math.sin(a)))
        e = n.cross(d).normalized()
        t = math.radians(40 + 110 * k)
        ball(f"electron{k}", c + (d * math.cos(t) + e * math.sin(t)) * R, 0.24, enamel(f"el{k}", colours[k], 0.25), 64)
    # the nucleus: enamel balls lit from within by a point light they do not shadow
    pts = [Vector((0, 0, 0))] + [v * 0.42 for v in fib(12)]
    for i, v in enumerate(pts):
        m, nt, p = principled(f"nuc{i}")
        p.inputs["Base Color"].default_value = srgb(CORAL if i % 2 else CREAM)
        p.inputs["Roughness"].default_value = 0.3
        p.inputs["Coat Weight"].default_value = 1.0
        p.inputs["Emission Color"].default_value = srgb("#ffb35c")
        p.inputs["Emission Strength"].default_value = 0.6
        ob = ball(f"nuc{i}", c + v, 0.3, m, 48)
        ob.visible_shadow = False
    li = light("POINT", tuple(c), tuple(c + Vector((0, 0, -1))), 4200, "#ffb766", size=0.12)
    light("SUN", (0, 0, 0), (0.25, -1.0, -0.22), 0.4, "#b8d2e2", size=0.6)
    bloom(0.5, 0.9, 0.6)
    camera((-1.2, -3.0, 1.35), (1.6, 13.0, 3.9), lens=32, fstop=4.0, focus=16.5)


# --- skilt: a Googie sign by a desert road at sunset --------------------------------------------------------
FONT = []


def text(body, mat, size, loc, rot, extrude=0.06, bev=0.01):
    if not FONT:
        FONT.append(bpy.data.fonts.load("<builtin>"))
    cu = bpy.data.curves.new("text", "FONT")
    cu.body = body
    cu.font = FONT[0]
    cu.size = size
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.extrude = extrude
    cu.bevel_depth = bev
    cu.space_character = 1.05
    ob = link(bpy.data.objects.new("text", cu))
    ob.location = loc
    ob.rotation_euler = [math.radians(a) for a in rot]
    ob.data.materials.append(mat)
    return ob


def googie_arrow(ox, oy, oz, bulb, chrome):
    """A bold enamel arrow that grows out of the fin's face at (ox, oy, oz): a thick shaft bends right and down to
    a large head aimed at the road, edged by a ring of bulbs that opens where the shaft leaves the fin; a chrome
    hub fixes it to the fin."""
    path = bezier((0.0, 0.0), (4.2, 0.9), (6.0, -2.7), 32)
    w, hw, hl = 0.66, 1.65, 2.1                    # shaft half-width, head half-width, head length
    left, right, nrms = [], [], []
    for i, (x, z) in enumerate(path):
        a, b = path[max(0, i - 1)], path[min(len(path) - 1, i + 1)]
        t = Vector((b[0] - a[0], b[1] - a[1])).normalized()
        nrms.append(Vector((-t.y, t.x)))
        left.append(Vector((x, z)) + nrms[-1] * w)
        right.append(Vector((x, z)) - nrms[-1] * w)
    end, t = Vector(path[-1]), (Vector(path[-1]) - Vector(path[-3])).normalized()
    nrm = Vector((-t.y, t.x))
    head = [end + nrm * hw, end + t * hl, end - nrm * hw]
    outline = left + head + list(reversed(right))
    red = enamel("arrow-red", "#c63d2b", 0.3, 1.0, 0.05)
    p = red.node_tree.nodes["Principled BSDF"]
    p.inputs["Emission Color"].default_value = srgb("#e0533a")
    p.inputs["Emission Strength"].default_value = 0.35      # lit from the bulbs round it, so it reads in the shade
    slab("arrow", [tuple(v) for v in outline], 0.46, red, bev=0.1, seg=4, loc=(ox, oy - 0.2, oz), rot=(90, 0, 0))
    # a cream stripe down the middle of the shaft, ending in a small cream head inside the red one
    inset = [Vector(q) + n * 0.17 for q, n in zip(path, nrms)][:-2]
    inset_r = [Vector(q) - n * 0.17 for q, n in zip(path, nrms)][:-2]
    stripe = inset + [end + nrm * 0.75 - t * 0.05, end + t * 1.05, end - nrm * 0.75 - t * 0.05] + list(reversed(inset_r))
    slab("arrow-stripe", [tuple(v) for v in stripe], 0.06, lamp("arrow-cream", "#f6ead0", 0.8), bev=0.02,
         loc=(ox, oy - 0.45, oz), rot=(90, 0, 0))
    # the ring of bulbs, a little inside the red rim, none under the hub or on the fin
    lo = [Vector(q) + n * (w - 0.24) for q, n in zip(path, nrms)]
    ro = [Vector(q) - n * (w - 0.24) for q, n in zip(path, nrms)]
    hi = [end + nrm * (hw - 0.42) + t * 0.2, end + t * (hl - 0.5), end - nrm * (hw - 0.42) + t * 0.2]
    ring_pts = lo + hi + list(reversed(ro))
    dots, carry = [], 0.0
    for a, b in zip(ring_pts, ring_pts[1:]):
        seg_len = (b - a).length
        s = carry
        while s < seg_len:
            dots.append(a.lerp(b, s / seg_len))
            s += 0.46
        carry = s - seg_len
    for k, v in enumerate(dots):
        if v.x > 1.5:
            ball(f"ab{k}", (ox + v.x, oy - 0.5, oz + v.y), 0.1, bulb, 16)
    # a domed chrome hub on the fin's face, where the shaft starts
    lathe("arrow-hub", [(0, 0), (0.86, 0), (0.9, 0.05), (0.82, 0.14), (0.62, 0.24), (0.34, 0.3), (0, 0.32)],
          metal("hub-chrome", "#dfe3e2", 0.22), seg=64,
          loc=(ox, oy - 0.42, oz)).rotation_euler = (math.radians(90), 0, 0)


def skilt():
    sky([(-1.0, "#2a1d16"), (0.0, "#ffc27a"), (0.03, "#f59c6e"), (0.09, "#d0767a"), (0.2, "#7c5f78"),
         (0.36, "#2d5c63"), (0.7, "#123a3c"), (1.0, "#0c2c2c")],
        lobes=(((0.14, 1.0, 0.06), 0.8, 160.0, "#fff0c8"), ((0.14, 1.0, 0.06), 9, 1.0, "#ffb36a"),
               ((0.14, 1.0, 0.06), 40, 0.07, "#ff9a6a")),
        clouds=("#ffc49a", "#6c4a60", 0.3, 1.4, 0.45), strength=1.0)
    plane("desert", 6000, ground("sand", "#b07a52", "#7a5238", 0.05, bump=0.5, fine=10.0, spec=0.15))
    # the road to the horizon, with a dashed centre line
    road = ground("asphalt", "#3a3836", "#2a2827", 0.3, 0.7, 0.3, 50.0)
    plane("road", (8.0, 6000), road, loc=(3.0, 2990, 0.01))
    paint = enamel("paint", "#f0d9a0", 0.6, 0.0)
    for k in range(120):
        y = 2 + k * 9.0
        plane(f"dash{k}", (0.16, 3.0), paint, loc=(3.0, y, 0.015))
    for k, (dist, hmax, col, em) in enumerate(((2600, 90, "#5a4a5c", 0.5), (1500, 45, "#3a2f3a", 0.25))):
        m, nt, p = principled(f"range{k}")
        p.inputs["Base Color"].default_value = srgb(col)
        p.inputs["Emission Color"].default_value = srgb("#c27a74")
        p.inputs["Emission Strength"].default_value = em
        ridge(f"range{k}", dist, 9000, hmax, m, 21 + k * 5)
    # telephone poles along the far side of the road, wires sagging between them
    wood = matte("pole-wood", "#4a3a2e", 0.8)
    tops = []
    for k in range(16):
        y = 30.0 + k * 45.0
        x = -2.2 - 0.02 * k
        wire(f"tpole{k}", [[(x, y, 0), (x, y, 8.0)]], 0.13, wood)
        wire(f"tarm{k}", [[(x - 1.0, y, 7.4), (x + 1.0, y, 7.4)]], 0.07, wood)
        tops.append((x, y))
    sag = []
    for off in (-0.9, 0.9):
        for (x0, y0), (x1, y1) in zip(tops, tops[1:]):
            sag.append([(x0 + off + (x1 - x0) * t, y0 + (y1 - y0) * t, 7.5 - 0.8 * math.sin(math.pi * t))
                        for t in (i / 10 for i in range(11))])
    wire("lines", sag, 0.012, enamel("line", "#1a1614", 0.5), res=1, smooth=True)
    # the sign: a tall teal fin
    sx, sy = -4.5, 20.0
    teal = enamel("teal", "#3a8a86", 0.3, 1.0, 0.08)
    coral = enamel("coral", CORAL, 0.3)
    cream = enamel("cream", CREAM, 0.35)
    chrome = metal("chrome", "#eef1f0", 0.05)
    bulb = lamp("bulb", "#ffd58a", 18.0)
    neon = lamp("neon", "#ff9ec0", 7.0)
    lead = bezier((0.4, 0.0), (2.6, 9.0), (5.2, 16.4), 30)
    back = bezier((3.2, 17.2), (-1.0, 9.5), (-2.0, 0.0), 30)
    fin = [p for p in lead] + [p for p in back]
    slab("fin", fin, 0.5, teal, bev=0.12, seg=4, loc=(sx, sy, 0), rot=(90, 0, 0))
    wire("fin-neon", [[(sx + x, sy - 0.34, z) for x, z in bezier((-1.75, 0.6), (-0.9, 9.6), (3.2, 16.9), 40)]],
         0.05, neon, res=3)
    # the boomerang board across the fin, with letters and a ring of bulbs
    bx, bz = sx + 1.0, 9.6
    outer = bezier((-5.4, -0.7), (0.4, 3.2), (5.8, 1.1), 30) + bezier((6.1, -0.8), (0.6, 0.4), (-5.2, -2.3), 30)
    slab("board", outer, 0.42, coral, bev=0.1, seg=4, loc=(bx, sy - 0.55, bz), rot=(90, 0, 0))
    inner = [(x * 0.93, y * 0.86 + 0.02) for x, y in outer]
    lightbox = lamp("lightbox", "#f6ead0", 1.1)
    slab("board-face", inner, 0.1, lightbox, bev=0.03, seg=3, loc=(bx, sy - 0.8, bz), rot=(90, 0, 0))
    word = text("MOTELL", coral, 1.15, (bx + 0.2, sy - 0.88, bz + 0.15), (90, 0, 0), extrude=0.08, bev=0.015)
    for k in range(0, len(outer), 2):
        x, z = outer[k]
        ball(f"bb{k}", (bx + x * 0.985, sy - 0.8, bz + z * 0.985), 0.07, bulb, 16)
    googie_arrow(sx + 0.4, sy, 5.3, bulb, chrome)
    # the sputnik starburst on top
    top = Vector((sx + 4.1, sy, 17.6))
    ball("sputnik", top, 0.55, chrome, 64)
    rods = []
    for k, v in enumerate(fib(26)):
        L = 1.6 + 0.9 * (k % 3 == 0)
        rods.append([tuple(top + v * 0.4), tuple(top + v * L)])
        ball(f"sb{k}", tuple(top + v * L), 0.11, bulb, 16)
    wire("sputnik-rods", rods, 0.035, chrome)
    wire("mast", [[(sx + 3.8, sy, 16.4), tuple(top)]], 0.08, chrome)
    lathe("footing", [(0, 0), (1.9, 0), (1.9, 0.5), (1.7, 0.6), (0, 0.6)], ground("concrete", "#a29a8e", "#857c70",
                                                                                   0.5, 0.8, 0.2, 30.0),
          seg=64, loc=(sx + 0.0, sy, 0))
    wall = enamel("motel", "#e9dcc0", 0.5, 0.2)
    win = lamp("window", "#ffc27a", 3.0)
    roof = enamel("roof", "#2c6a67", 0.4, 0.4)
    box("motel", (10.0, 52.0, 0), (46.0, 60.0, 3.4), wall, 0.05)
    slab("roof", [(9.0, 50.5), (47.0, 50.5), (47.0, 61.0), (9.0, 61.0)], 0.3, roof, bev=0.08,
         loc=(0, 0, 3.6), rot=(0, 0, 0))
    for k in range(9):
        x = 12.0 + k * 3.9
        box(f"door{k}", (x, 51.94, 0.1), (x + 1.0, 52.0, 2.2), enamel(f"door{k}", (CORAL, TEAL, AMBER)[k % 3], 0.4), 0)
        box(f"win{k}", (x + 1.5, 51.94, 1.0), (x + 3.0, 52.0, 2.2), win, 0)
    light("SUN", (0, 0, 0), (-0.14, -1.0, -0.06), 4.0, "#ffc690", size=1.2)
    light("AREA", (sx - 30, sy - 2, 14), (sx + 1, sy, 8), 9000, "#c8b8c0", size=16)     # sky fill on the shade side
    bloom(0.25, 1.2, 0.6)
    camera((9.0, -18.0, 1.5), (-2.0, 20.0, 7.5), lens=30, fstop=8.0, focus=40)


# --- bumerang: a 1950s laminate pattern as raised enamel pieces ---------------------------------------------
def laminate(name, base, fleck, rough=0.32):
    """Bottle-green laminate: a faint mottle and fine flecks under a satin coat, so a raking light finds a sheen."""
    m, nt, p = principled(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mot = node(nt, "ShaderNodeTexNoise", Scale=0.35, Detail=4.0, Roughness=0.5)
    nt.links.new(tc.outputs["Object"], mot.inputs["Vector"])
    color = lerp(nt, rgb(base), vmath(nt, "MULTIPLY", rgb(base), (1.08, 1.06, 1.05)), remap(nt, mot.outputs["Fac"],
                                                                                         0.3, 0.7))
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 26.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    dot = math_(nt, "MULTIPLY", remap(nt, vor.outputs["Distance"], 0.16, 0.08),
                remap(nt, sep(nt, vor.outputs["Color"])[0], 0.7, 0.71, interp="LINEAR"))
    nt.links.new(lerp(nt, color, rgb(fleck), math_(nt, "MULTIPLY", dot, 0.35)), p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = 0.5
    p.inputs["Coat Roughness"].default_value = 0.18
    fine = node(nt, "ShaderNodeTexNoise", Scale=90.0, Detail=2.0)
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    b = node(nt, "ShaderNodeBump", Strength=0.05, Distance=0.01)
    nt.links.new(fine.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], p.inputs["Normal"])
    return m


def boomerang_outline(rnd):
    """Three points joined by inward-bowed curves: two long swept arms and a short elbow, the 1950s boomerang."""
    a1, a2 = rnd.uniform(0.44, 0.52), rnd.uniform(0.36, 0.44)
    spread = math.radians(rnd.uniform(95, 115))
    tips = [Vector((a1, 0.0)), Vector((a2 * math.cos(spread), a2 * math.sin(spread))),
            Vector((math.cos(spread / 2 + math.pi), math.sin(spread / 2 + math.pi))) * rnd.uniform(0.08, 0.11)]
    c = (tips[0] + tips[1] + tips[2]) / 3
    pts = []
    for p0, p2 in zip(tips, tips[1:] + tips[:1]):
        mid = (p0 + p2) / 2
        pts += bezier(tuple(p0), tuple(mid.lerp(c, 0.92)), tuple(p2), 14, end=False)
    return [(x - c.x, y - c.y) for x, y in pts]


def leaf_outline(rnd):
    L, Wd = rnd.uniform(0.2, 0.23), rnd.uniform(0.095, 0.11)
    out = []
    for k in range(36):
        a = 2 * math.pi * k / 36
        s = math.sin(a)
        out.append((L * math.cos(a), Wd * s * (1 - 0.18 * math.cos(a))))    # a little fuller at one end
    return out


def star_outline(r=0.1):
    return [((r if k % 2 == 0 else r * 0.42) * math.cos(math.pi * k / 8),
             (r if k % 2 == 0 else r * 0.42) * math.sin(math.pi * k / 8)) for k in range(16)]


def bumerang():
    sky([(-1.0, "#0c1412"), (0.0, "#26302c"), (1.0, "#2c4440")], strength=0.25)
    scene.view_settings.exposure = 0.9
    plane("laminate", (60, 40), laminate("laminate", "#003231", "#4f7d72"))
    cream = enamel("cream", "#f4e6c0", 0.4, 0.8, 0.12)
    leafm = enamel("leaf", "#2a9a88", 0.35, 0.8, 0.12)
    starm = enamel("star", "#d9743c", 0.38, 0.8, 0.12)
    rnd = random.Random(1958)
    X, Y = 10.4, 6.8                                    # half the scattered field, past the frame on every side
    placed = []                                         # (x, y, radius)

    def scatter(count, radius, gap, tries=60000):
        out = []
        for _ in range(tries):
            if len(out) >= count:
                break
            x, y = rnd.uniform(-X, X), rnd.uniform(-Y, Y)
            if all((x - px) ** 2 + (y - py) ** 2 > (radius + pr + gap(pr)) ** 2 for px, py, pr in placed):
                placed.append((x, y, radius))
                out.append((x, y))
        return out

    # boomerangs first, then leaves and stars in the gaps; each kind keeps a wider berth from its own kind, so
    # no kind bunches up and the field stays even
    boom = scatter(190, 0.42, lambda pr: 0.3 if pr > 0.4 else 0.1)
    leaves = scatter(110, 0.23, lambda pr: 0.5 if pr == 0.23 else 0.22)
    stars = scatter(130, 0.14, lambda pr: 0.6 if pr == 0.14 else 0.18)
    h = 0.035
    for k, (x, y) in enumerate(boom):
        slab(f"boom{k}", boomerang_outline(rnd), h, cream, bev=0.012, seg=3, loc=(x, y, h / 2),
             rot=(0, 0, rnd.uniform(0, 360)), angle=50)
    for k, (x, y) in enumerate(leaves):
        slab(f"leaf{k}", leaf_outline(rnd), h, leafm, bev=0.012, seg=3, loc=(x, y, h / 2),
             rot=(0, 0, rnd.uniform(0, 360)), angle=50)
    for k, (x, y) in enumerate(stars):
        slab(f"star{k}", star_outline(rnd.uniform(0.12, 0.14)), h * 0.8, starm, bev=0.008, seg=2,
             loc=(x, y, h * 0.4), rot=(0, 0, rnd.uniform(0, 360)), angle=50)
    print("bumerang:", len(boom), "boomerangs,", len(leaves), "leaves,", len(stars), "stars")
    light("SUN", (0, 0, 0), (0.86, 0.38, -0.34), 4.5, "#ffe0b0", size=10.0)     # low and warm from the left
    light("AREA", (0, 0, 30), (0, 0, 0), 1200, "#cfe0dc", size=40)                # soft cool skylight
    camera((0.0, -2.6, 22.0), (0.0, 0.0, 0.0), lens=50, fstop=16.0)


{"rakett": rakett, "salong": salong, "atom": atom, "skilt": skilt, "bumerang": bumerang}[MODE]()
bpy.ops.render.render(write_still=True)
if SS > 1:
    img = bpy.data.images.load(OUT)
    img.scale(W, H)
    img.filepath_raw = OUT
    img.file_format = "PNG"
    img.save()
print("wrote", OUT)
