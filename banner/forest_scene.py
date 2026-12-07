import json, math, sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

cfg = json.loads(Path(sys.argv[-1]).read_text())
A = Path(cfg["assets"])
OUT = Path(cfg["out"])
LIB = A / "fir_trees.blend"
geo = np.load(OUT / "geo.npz")


def mix(nt, kind, a, b, fac=1.0):
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.blend_type = kind
    for sock, v in ((m.inputs[0], fac), (m.inputs[6], a), (m.inputs[7], b)):
        if hasattr(v, "node"):
            nt.links.new(v, sock)
        elif isinstance(v, (int, float)):
            sock.default_value = v
        else:
            sock.default_value = (*v, 1)
    return m.outputs[2]


def math_(nt, op, a, b=None, c=None, clamp=False):
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = op
    m.use_clamp = clamp
    for sock, v in ((m.inputs[0], a), (m.inputs[1], b), (m.inputs[2], c)):
        if v is None:
            continue
        if hasattr(v, "node"):
            nt.links.new(v, sock)
        else:
            sock.default_value = v
    return m.outputs[0]


def snow_fac(nt, lo, hi, scale):
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs[0])
    up = nt.nodes.new("ShaderNodeMapRange")
    up.interpolation_type = "SMOOTHSTEP"
    up.inputs[1].default_value, up.inputs[2].default_value = lo, hi
    nt.links.new(sep.outputs["Z"], up.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 3
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    amt = nt.nodes.new("ShaderNodeValue")
    amt.name = amt.label = "snow"
    amt.outputs[0].default_value = 0
    th = math_(nt, "SUBTRACT", 1.15, math_(nt, "MULTIPLY", amt.outputs[0], 1.1))
    patch = nt.nodes.new("ShaderNodeMapRange")
    patch.interpolation_type = "SMOOTHSTEP"
    nt.links.new(nz.outputs[0], patch.inputs[0])
    nt.links.new(math_(nt, "SUBTRACT", th, .22), patch.inputs[1])
    nt.links.new(math_(nt, "ADD", th, .22), patch.inputs[2])
    return math_(nt, "MULTIPLY", up.outputs[0], patch.outputs[0], clamp=True)


def build_library():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(A / "fir_tree_01" / "fir_tree_01_1k.gltf"))
    for o in [o for o in bpy.data.objects if o.name.startswith("fir_tree_01_a")]:
        me = o.data
        bpy.data.objects.remove(o)
        bpy.data.meshes.remove(me)
    alpha = bpy.data.images.load(str(A / "fir_tree_01" / "textures" / "alpha.png"))
    alpha.colorspace_settings.name = "Non-Color"
    alpha.pack()
    for m in bpy.data.materials:
        nt = m.node_tree
        b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b is None:
            continue
        for l in list(b.inputs["Metallic"].links):
            nt.links.remove(l)
        b.inputs["Metallic"].default_value = 0
        b.inputs["Specular IOR Level"].default_value = .25
        twig = "twig" in m.name.lower() and b.inputs["Base Color"].links
        col = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].links else None
        if col is None:
            continue
        tex = col.node
        if twig:
            b.inputs["Specular IOR Level"].default_value = .04
            for l in list(b.inputs["Roughness"].links):
                nt.links.remove(l)
            b.inputs["Roughness"].default_value = .85
            col = mix(nt, "MULTIPLY", col, (.42, .72, .4))
            rnd = nt.nodes.new("ShaderNodeObjectInfo").outputs["Random"]
            var = nt.nodes.new("ShaderNodeCombineColor")
            nt.links.new(math_(nt, "MULTIPLY_ADD", rnd, .5, .72), var.inputs[0])
            nt.links.new(math_(nt, "MULTIPLY_ADD", rnd, .32, .8), var.inputs[1])
            nt.links.new(math_(nt, "MULTIPLY_ADD", rnd, -.25, 1.05), var.inputs[2])
            col = mix(nt, "MULTIPLY", col, var.outputs[0])
        sf = snow_fac(nt, .05, .75, 2.2) if twig else snow_fac(nt, .3, .85, 1.2)
        col = mix(nt, "MIX", col, (.86, .88, .92), sf)
        nt.links.new(col, b.inputs["Base Color"])
        if not twig:
            continue
        at = nt.nodes.new("ShaderNodeTexImage")
        at.image = alpha
        if tex.inputs[0].links:
            nt.links.new(tex.inputs[0].links[0].from_socket, at.inputs[0])
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(col, tr.inputs["Color"])
        ms = nt.nodes.new("ShaderNodeMixShader")
        ms.inputs[0].default_value = .25
        nt.links.new(b.outputs[0], ms.inputs[1])
        nt.links.new(tr.outputs[0], ms.inputs[2])
        cut = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(at.outputs["Color"], cut.inputs[0])
        nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], cut.inputs[1])
        nt.links.new(ms.outputs[0], cut.inputs[2])
        for l in list(b.inputs["Alpha"].links):
            nt.links.remove(l)
        nt.links.new(cut.outputs[0], out.inputs["Surface"])
    for key in ("fir_tree_01_c", "fir_tree_01_b"):
        col = bpy.data.collections.new(key)
        bpy.context.scene.collection.children.link(col)
        for o in [o for o in bpy.data.objects if o.name.startswith(key)]:
            for c in o.users_collection:
                c.objects.unlink(o)
            o.location = (0, 0, 0)
            col.objects.link(o)
    for im in bpy.data.images:
        if im.filepath and not im.packed_file:
            im.pack()
    bpy.ops.wm.save_as_mainfile(filepath=str(LIB), compress=True)


if not LIB.exists():
    build_library()

bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(LIB), link=False) as (src, dst):
    dst.collections = [c for c in src.collections if c.startswith("fir_tree_01")]
trees = list(dst.collections)
for m in bpy.data.materials:
    n = m.node_tree.nodes.get("snow") if m.node_tree else None
    if n:
        n.outputs[0].default_value = cfg["tree_snow"]

sc = bpy.context.scene
sc.render.engine = "CYCLES"
cy = sc.cycles
cy.device = "CPU"
cy.samples = cfg["samples"]
cy.use_adaptive_sampling = True
cy.adaptive_threshold = .02
cy.use_denoising = True
cy.denoiser = "OPENIMAGEDENOISE"
cy.max_bounces = 5
cy.diffuse_bounces = 3
cy.glossy_bounces = 1
cy.transparent_max_bounces = 32
cy.sample_clamp_indirect = 4
if cfg["threads"]:
    sc.render.threads_mode = "FIXED"
    sc.render.threads = cfg["threads"]
sc.render.resolution_x, sc.render.resolution_y = cfg["res"]
sc.render.resolution_percentage = 100
sc.render.film_transparent = True
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_mode = "RGBA"
sc.render.image_settings.color_depth = "32"

gv = geo["ground"]
ny, nx = gv.shape[:2]
me = bpy.data.meshes.new("ground")
idx = np.arange(ny * nx).reshape(ny, nx)
quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
me.from_pydata(gv.reshape(-1, 3).tolist(), [], quads.tolist())
me.update()
me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
ground = bpy.data.objects.new("ground", me)
sc.collection.objects.link(ground)

mat = bpy.data.materials.new("ground")
nt = mat.node_tree
b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
tc = nt.nodes.new("ShaderNodeTexCoord")
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (.5,) * 3
nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(str(A / "tex" / "leafy_grass" / "diff.jpg"))
tex.projection = "BOX"
nt.links.new(mp.outputs[0], tex.inputs[0])
grass = mix(nt, "MULTIPLY", tex.outputs[0], cfg["tint"])


def noise(scale, detail=4.0):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    return n.outputs[0]


cover = nt.nodes.new("ShaderNodeMapRange")
cover.interpolation_type = "SMOOTHSTEP"
th = 1.1 - cfg["snow"] * 1.2
cover.inputs[1].default_value, cover.inputs[2].default_value = th - .08, th + .08
nt.links.new(noise(.04, 6.0), cover.inputs[0])
white = mix(nt, "MIX", (.8, .83, .88), (.9, .91, .93), noise(.9, 5.0))
nt.links.new(mix(nt, "MIX", grass, white, cover.outputs[0]), b.inputs["Base Color"])
b.inputs["Roughness"].default_value = .7
b.inputs["Specular IOR Level"].default_value = .2
bump = nt.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = .5
bump.inputs["Distance"].default_value = .35
nt.links.new(math_(nt, "ADD", noise(.5, 3.0), math_(nt, "MULTIPLY", noise(6.0, 3.0), .12)), bump.inputs["Height"])
nt.links.new(bump.outputs[0], b.inputs["Normal"])
ground.data.materials.append(mat)


def scatter(name, pts):
    me = bpy.data.meshes.new(name)
    me.from_pydata(pts[:, :3].tolist(), [], [])
    sa = me.attributes.new("s", "FLOAT", "POINT")
    ra = me.attributes.new("r", "FLOAT", "POINT")
    ia = me.attributes.new("idx", "INT", "POINT")
    sa.data.foreach_set("value", pts[:, 3].astype(np.float32))
    ra.data.foreach_set("value", pts[:, 4].astype(np.float32))
    ia.data.foreach_set("value", pts[:, 5].astype(np.int32))
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    parent = bpy.data.collections.new(name + "_set")
    for c in trees:
        parent.children.link(c)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, Lk = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2p = N.new("GeometryNodeMeshToPoints")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = parent
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True

    def named(n, kind="FLOAT"):
        x = N.new("GeometryNodeInputNamedAttribute")
        x.data_type = kind
        x.inputs["Name"].default_value = n
        return x.outputs["Attribute"]

    rot = N.new("ShaderNodeCombineXYZ")
    Lk.new(named("r"), rot.inputs["Z"])
    Lk.new(gi.outputs[0], m2p.inputs["Mesh"])
    Lk.new(m2p.outputs[0], iop.inputs["Points"])
    Lk.new(ci.outputs[0], iop.inputs["Instance"])
    Lk.new(named("idx", "INT"), iop.inputs["Instance Index"])
    Lk.new(rot.outputs[0], iop.inputs["Rotation"])
    Lk.new(named("s"), iop.inputs["Scale"])
    Lk.new(iop.outputs[0], go.inputs[0])
    ob.modifiers.new("scatter", "NODES").node_group = ng
    return ob


sets = {k: scatter(k, geo[k]) for k in ("far", "mid", "near")}


def direction(alt, rel_az):
    e, a = math.radians(alt), math.radians(rel_az)
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))


world = bpy.data.worlds.new("world")
sc.world = world
wn = world.node_tree
wc = wn.nodes.new("ShaderNodeTexCoord")
sep = wn.nodes.new("ShaderNodeSeparateXYZ")
wn.links.new(wc.outputs["Generated"], sep.inputs[0])
ramp = wn.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = .42
ramp.color_ramp.elements[0].color = (*cfg["low"], 1)
ramp.color_ramp.elements[1].position = .52
ramp.color_ramp.elements[1].color = (*cfg["horizon"], 1)
e = ramp.color_ramp.elements.new(1.0)
e.color = (*cfg["zenith"], 1)
mz = wn.nodes.new("ShaderNodeMapRange")
mz.inputs[1].default_value, mz.inputs[2].default_value = -1, 1
wn.links.new(sep.outputs["Z"], mz.inputs[0])
wn.links.new(mz.outputs[0], ramp.inputs[0])
bg = next(n for n in wn.nodes if n.type == "BACKGROUND")
bg.inputs["Strength"].default_value = 1
wn.links.new(ramp.outputs[0], bg.inputs[0])

for key in ("sun", "moon"):
    k = max(cfg[key])
    if k <= 1e-5:
        continue
    ob = bpy.data.objects.new(key, bpy.data.lights.new(key, "SUN"))
    sc.collection.objects.link(ob)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = direction(cfg[key + "_alt"], cfg[key + "_rel_az"]).to_track_quat("Z", "Y")
    ob.data.energy = k * math.pi
    ob.data.color = [v / k for v in cfg[key]]
    ob.data.angle = math.radians(cfg[key + "_angle"])

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.rotation_euler = (math.radians(90), 0, 0)
cam.data.sensor_fit = "HORIZONTAL"
cam.data.angle = math.radians(cfg["hfov"])
cam.data.shift_y = cfg["shift_y"]
cam.data.clip_start = 1
cam.data.clip_end = 10_000

w, h = cfg["res"]
for key in sets:
    for k, ob in sets.items():
        ob.visible_camera = k == key
    ground.is_holdout = key != "far"
    sc.render.filepath = str(OUT / f"{key}.exr")
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(sc.render.filepath)
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    np.save(OUT / f"{key}.npy", a.reshape(h, w, 4)[::-1])
    bpy.data.images.remove(im)
