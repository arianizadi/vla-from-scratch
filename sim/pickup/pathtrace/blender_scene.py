"""Blender side of the path-traced re-render: run inside Blender (headless), never imported by the training code.

  blender -b --factory-startup --python sim/pickup/pathtrace/blender_scene.py -- --jobs <jobs.json>

A job is one exported episode (export.py: every visible geom's pose per frame, the cameras' poses and field of view)
and a look (looks.py: HDRI, lights, materials, camera settings, drawn from the episode's look seed). The scene is built
once from the first job's geoms and meshes; each job re-animates it (one keyframe per control step, linear between
them, so that motion blur sees the motion of the 50 ms around each frame), dresses it in its look and renders every
frame from each camera. Output per job: an .npz with the linear (scene-referred) RGB of every frame, float16,
(T, H, W, 3) per camera; the camera pipeline (exposure, white balance, noise, lens distortion, JPEG) is post.py's.

With --mode ids the job is rendered with every geom an emitter of its own colour (no lights, no blur, no depth of
field, the pixel filter shrunk to the pixel's centre): the object index of every pixel, for the alignment check
against MuJoCo's segmentation (align.py).
"""

import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

FLOOR_HALF = 6.0  # metres: the floor of a room; the HDRI's own room beyond it
FLOOR_FAR = 50.0  # ids mode: the floor scaled out to MuJoCo's far plane (300 m), as its infinite plane is drawn
NEAR_CLIP = 0.001  # metres: a real lens sees the table 3 cm away (MuJoCo's near plane, 5 cm, clips it)
MJ_PLANE, MJ_SPHERE, MJ_CAPSULE, MJ_ELLIPSOID, MJ_CYLINDER, MJ_BOX, MJ_MESH = 0, 2, 3, 4, 5, 6, 7


# ------------------------------------------------------------------------------------------------ colour helpers
def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def kelvin_rgb(k):
    """Approximate linear RGB of a black body at k kelvin, normalised to max 1 (Tanner Helland's fit, then linear)."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    rgb = srgb_to_linear(np.clip([r, g, b], 0, 255) / 255.0)
    return tuple(rgb / rgb.max())


# ------------------------------------------------------------------------------------------------ geometry
def mesh_from_arrays(name, verts, faces):
    me = bpy.data.meshes.new(name)
    verts, faces = np.asarray(verts, np.float32), np.asarray(faces, np.int32)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    return me


def primitive_mesh(name, gtype, size):
    """A MuJoCo primitive as a Blender mesh in the geom's frame (sizes are MuJoCo's: half-extents, radius,
    half-length)."""
    import bmesh

    bm = bmesh.new()
    if gtype == MJ_BOX:
        bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.scale(bm, vec=tuple(size), verts=bm.verts)
    elif gtype in (MJ_SPHERE, MJ_ELLIPSOID):
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
        s = (size[0],) * 3 if gtype == MJ_SPHERE else tuple(size)
        bmesh.ops.scale(bm, vec=s, verts=bm.verts)
    elif gtype == MJ_CYLINDER:
        bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=size[0], radius2=size[0], depth=2 * size[1])
    elif gtype == MJ_CAPSULE:
        r, h = size[0], size[1]
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
        for v in bm.verts:  # stretch the sphere's halves apart: a capsule
            v.co.z += h if v.co.z > 1e-9 else (-h if v.co.z < -1e-9 else 0.0)
    elif gtype == MJ_PLANE:
        half = FLOOR_HALF  # MuJoCo's plane of size 0 is infinite: a room's floor (ids mode: to the far plane)
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=half)
    else:
        raise ValueError(f"geom type {gtype} not supported")
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


class Scene:
    """The simulator's scene in Blender: one object per visible geom, the two cameras."""

    def __init__(self, static, meshes):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = bpy.context.scene
        self.static = static
        self.objects = []
        cache = {}
        for i in range(len(static["geoms"])):
            gtype, dataid = int(static["gtype"][i]), int(static["dataid"][i])
            size = tuple(np.round(static["size"][i].astype(float), 6))
            key = (gtype, dataid) if gtype == MJ_MESH else (gtype, size)
            if key not in cache:
                if gtype == MJ_MESH:
                    me = mesh_from_arrays(f"mesh{dataid}", meshes[f"vert{dataid}"], meshes[f"face{dataid}"])
                else:
                    me = primitive_mesh(f"prim{gtype}_{len(cache)}", gtype, size)
                # smooth shading where the surface is smooth (the silhouette is the mesh's own), sharp past 35 degrees
                for p in me.polygons:
                    p.use_smooth = gtype not in (MJ_BOX, MJ_PLANE)
                if gtype == MJ_MESH:
                    me.set_sharp_from_angle(angle=math.radians(35))
                if not me.materials:
                    me.materials.append(None)
                cache[key] = me
            ob = bpy.data.objects.new(str(static["geom_names"][i]), cache[key])
            ob.rotation_mode = "QUATERNION"
            ob.pass_index = i + 1
            self.scene.collection.objects.link(ob)
            ob.material_slots[0].link = "OBJECT"  # a material per object, the mesh shared
            self.objects.append(ob)
        self.focus = bpy.data.objects.new("focus", None)
        self.scene.collection.objects.link(self.focus)
        self.cameras = []
        for c, name in enumerate(static["cameras"]):
            cam = bpy.data.cameras.new(str(name))
            cam.lens_unit = "FOV"
            cam.sensor_fit = "VERTICAL"
            cam.angle_y = math.radians(float(static["cam_fovy"][c]))
            cam.clip_start = NEAR_CLIP
            cam.clip_end = float(static["zfar"])
            ob = bpy.data.objects.new(str(name), cam)
            ob["fovy"] = cam.angle_y
            ob.rotation_mode = "QUATERNION"
            self.scene.collection.objects.link(ob)
            self.cameras.append(ob)

    def animate(self, ep):
        """One keyframe per frame (Blender frame t + 1 is the episode's frame t), linear in between."""
        T = ep["pos"].shape[0]
        self.scene.frame_start, self.scene.frame_end = 1, T
        frames = np.arange(1, T + 1, dtype=np.float32)

        def keys(ob, pos, mats, hidden=None):
            ob.animation_data_clear()
            quats = np.array([np.array(Matrix(m.tolist()).to_quaternion()) for m in mats])
            for t in range(1, T):  # the same rotation, the sign that interpolates the short way
                if np.dot(quats[t], quats[t - 1]) < 0:
                    quats[t] = -quats[t]
            action = bpy.data.actions.new(ob.name + "_act")
            for path, values in (("location", pos), ("rotation_quaternion", quats)):
                for k in range(values.shape[1]):
                    fc = action.fcurves.new(path, index=k)
                    fc.keyframe_points.add(T)
                    co = np.empty(2 * T, dtype=np.float32)
                    co[0::2], co[1::2] = frames, values[:, k]
                    fc.keyframe_points.foreach_set("co", co)
                    fc.keyframe_points.foreach_set("interpolation", [1] * T)  # LINEAR
                    fc.update()
            if hidden is not None:
                for path in ("hide_render",):
                    fc = action.fcurves.new(path)
                    fc.keyframe_points.add(T)
                    co = np.empty(2 * T, dtype=np.float32)
                    co[0::2], co[1::2] = frames, hidden.astype(np.float32)
                    fc.keyframe_points.foreach_set("co", co)
                    fc.keyframe_points.foreach_set("interpolation", [0] * T)  # CONSTANT
                    fc.update()
            # assigned once its curves exist; Blender 4.4+ (slotted actions) needs the slot the curves were made in
            ad = ob.animation_data_create()
            ad.action = action
            if hasattr(ad, "action_slot") and ad.action_slot is None and len(action.slots):
                ad.action_slot = action.slots[0]

        for i, ob in enumerate(self.objects):
            parked = ep["parked"][:, i]
            ob.hide_render = bool(parked.all())
            if parked.all():
                ob.animation_data_clear()
                continue
            keys(ob, ep["pos"][:, i], ep["mat"][:, i], parked if parked.any() else None)
        for c, ob in enumerate(self.cameras):
            keys(ob, ep["cam_pos"][:, c], ep["cam_mat"][:, c])
        keys(self.focus, ep["target"], np.repeat(np.eye(3, dtype=np.float32)[None], T, 0))


# ------------------------------------------------------------------------------------------------ materials
def _nodes(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return nt, out


def _principled(nt, out):
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    return b


IMAGES = {}


def _image(path, colour):
    key = (path, colour)
    if key not in IMAGES:
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        IMAGES[key] = img
    return IMAGES[key]


def _box_tex(nt, coord, path, colour):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = _image(path, colour)
    t.projection = "BOX"
    t.projection_blend = 0.25
    nt.links.new(coord, t.inputs["Vector"])
    return t


def textured(name, spec, root, tile, tint=None, metal=False):
    """A PBR texture set (ambientCG maps) on box-projected object coordinates, `tile` metres per repeat."""
    mat = bpy.data.materials.new(name)
    nt, out = _nodes(mat)
    b = _principled(nt, out)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / tile, 1 / tile, 1 / tile)
    mp.inputs["Rotation"].default_value = (0, 0, spec.get("tex_rot", 0.0))
    mp.inputs["Location"].default_value = tuple(spec.get("tex_offset", (0, 0, 0)))
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    coord = mp.outputs["Vector"]
    maps = spec["maps"]
    if spec.get("base_colour") is not None:  # the set's relief and roughness, a colour of our own
        b.inputs["Base Color"].default_value = (*spec["base_colour"], 1)
        col = None
    else:
        col = _box_tex(nt, coord, os.path.join(root, maps["Color"]), True)
    if col is None:
        pass
    elif tint is not None:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(col.outputs["Color"], mix.inputs[6])
        mix.inputs[7].default_value = (*tint, 1)
        nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    else:
        nt.links.new(col.outputs["Color"], b.inputs["Base Color"])
    if "Roughness" in maps:
        r = _box_tex(nt, coord, os.path.join(root, maps["Roughness"]), False)
        if spec.get("roughness_range"):  # the map's variation, remapped into a range
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = spec["roughness_range"]
            nt.links.new(r.outputs["Color"], mr.inputs["Value"])
            nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
        else:
            nt.links.new(r.outputs["Color"], b.inputs["Roughness"])
    else:
        b.inputs["Roughness"].default_value = spec.get("roughness", 0.5)
    if metal and spec.get("base_colour") is not None:
        b.inputs["Metallic"].default_value = 1.0
    elif metal:
        if "Metalness" in maps:
            mm = _box_tex(nt, coord, os.path.join(root, maps["Metalness"]), False)
            nt.links.new(mm.outputs["Color"], b.inputs["Metallic"])
        else:
            b.inputs["Metallic"].default_value = 1.0
    if "Displacement" in maps:
        d = _box_tex(nt, coord, os.path.join(root, maps["Displacement"]), False)
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = spec.get("bump", 0.15)
        bump.inputs["Distance"].default_value = 0.002 * tile
        nt.links.new(d.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return mat


def plain(name, colour, metallic=0.0, roughness=0.5, coat=0.0, aniso=0.0, noise_bump=0.0, sss=0.0, transmission=0.0):
    mat = bpy.data.materials.new(name)
    nt, out = _nodes(mat)
    b = _principled(nt, out)
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Anisotropic"].default_value = aniso
    if sss > 0:  # leaves and stems: light through the tissue
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.3, 1.0, 0.25)
        b.inputs["Subsurface Scale"].default_value = 0.004
    if transmission > 0:
        b.inputs["Transmission Weight"].default_value = transmission
    if noise_bump > 0:  # print lines, orange peel, machining marks: a fine noise bump
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 900.0
        nz.inputs["Detail"].default_value = 2.0
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = noise_bump
        bump.inputs["Distance"].default_value = 0.0003
        nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return mat


def cutting_mat(name, colour, line_colour, pitch):
    """A self-healing cutting mat: a matte base and a printed grid every `pitch` metres, a heavier line every five."""
    mat = bpy.data.materials.new(name)
    nt, out = _nodes(mat)
    b = _principled(nt, out)
    b.inputs["Roughness"].default_value = 0.75
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    def line(axis, period, width):
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = "PINGPONG"  # distance to the nearest line, in units of half a period
        m1.inputs[1].default_value = period / 2
        nt.links.new(sep.outputs[axis], m1.inputs[0])
        m2 = nt.nodes.new("ShaderNodeMath")
        m2.operation = "LESS_THAN"
        m2.inputs[1].default_value = width / 2
        nt.links.new(m1.outputs[0], m2.inputs[0])
        return m2.outputs[0]

    acc = None
    for axis in ("X", "Y"):
        for period, width in ((pitch, 0.0006), (5 * pitch, 0.0012)):
            o = line(axis, period, width)
            if acc is None:
                acc = o
            else:
                mx = nt.nodes.new("ShaderNodeMath")
                mx.operation = "MAXIMUM"
                nt.links.new(acc, mx.inputs[0])
                nt.links.new(o, mx.inputs[1])
                acc = mx.outputs[0]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(acc, mix.inputs["Factor"])
    mix.inputs[6].default_value = (*colour, 1)
    mix.inputs[7].default_value = (*line_colour, 1)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    return mat


def emission(name, colour, cull_backfaces=False):
    mat = bpy.data.materials.new(name)
    nt, out = _nodes(mat)
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*colour, 1)
    e.inputs["Strength"].default_value = 1.0
    if cull_backfaces:  # as OpenGL draws: a surface seen from behind is not there
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        clear = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
        nt.links.new(e.outputs["Emission"], mix.inputs[1])
        nt.links.new(clear.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(e.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_material(spec, root):
    kind = spec["kind"]
    name = spec.get("name", kind)
    if kind == "textured":
        return textured(name, spec, root, spec["tile"], spec.get("tint"), spec.get("metal", False))
    if kind == "cutting_mat":
        return cutting_mat(name, spec["colour"], spec["line_colour"], spec["pitch"])
    if kind == "plain":
        keys = ("metallic", "roughness", "coat", "aniso", "noise_bump", "sss", "transmission")
        return plain(name, spec["colour"], **{k: spec[k] for k in keys if k in spec})
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ the look
def clear_look():
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob)
    for coll in (bpy.data.lights, bpy.data.materials, bpy.data.worlds):
        for x in list(coll):
            if x.users == 0:
                coll.remove(x)


def every_feature(sc, root, look):
    """A 1 mm cube 100 m under the floor with a material that uses every shader feature the looks use (image
    textures, bump, math, map range, noise, subsurface, transmission, coat, anisotropy, metal), and a dim area light:
    Cycles compiles its OptiX kernels for the features a scene uses, so without it every new combination of looks
    stopped a Blender process for minutes to compile again. Nothing of it reaches a camera."""
    name = "every_feature"
    if name not in bpy.data.objects:
        me = primitive_mesh(name, MJ_BOX, (0.0005, 0.0005, 0.0005))
        me.materials.append(None)
        ob = bpy.data.objects.new(name, me)
        sc.scene.collection.objects.link(ob)
        # always moving: the first frame of an episode has no motion of its own, and a scene without object motion
        # is another kernel (compiled again whenever the motion comes and goes)
        ob.location = (0, 0, -100)
        ob.keyframe_insert("location", frame=-100000)
        ob.location = (1000, 0, -100)
        ob.keyframe_insert("location", frame=100000)
        for fc in ob.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"
    ob = bpy.data.objects[name]
    bench = next((m for m in look["materials"].values() if m.get("kind") == "textured"), None)
    mats = [make_material(dict(kind="cutting_mat", colour=(0.1, 0.2, 0.1), line_colour=(0.7, 0.7, 0.7), pitch=0.01),
                          root),
            plain("ef_plain", (0.5, 0.5, 0.5), metallic=1.0, roughness=0.4, coat=0.2, aniso=0.3, noise_bump=0.1,
                  sss=0.3, transmission=0.1)]
    if bench is not None:
        mats.append(make_material(dict(bench, base_colour=None, roughness_range=[0.3, 0.6], metal=True), root))
    me = ob.data
    while len(me.materials) < len(mats):
        me.materials.append(None)
    for i, m in enumerate(mats):
        me.materials[i] = m
    for i, poly in enumerate(me.polygons):
        poly.material_index = i % len(mats)
    ld = bpy.data.lights.new("every_feature_light", "AREA")
    ld.energy = 1e-6
    lo = bpy.data.objects.new("every_feature_light", ld)
    lo.location = (0, 0, -99)
    sc.scene.collection.objects.link(lo)


def dress(sc, look, root):
    """Materials per geom (by role), HDRI world, area lights, camera optics and motion blur."""
    clear_look()
    every_feature(sc, root, look)
    made = {}
    for ob, role in zip(sc.objects, sc.static["roles"], strict=True):
        spec = look["materials"].get(str(role)) or look["materials"]["default"]
        key = json.dumps(spec, sort_keys=True)
        if key not in made:
            made[key] = make_material(spec, root)
        ob.material_slots[0].material = made[key]
    world = bpy.data.worlds.new("world")
    sc.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = _image(os.path.join(root, look["hdri"]["file"]), True)
    env.image.colorspace_settings.name = "Linear Rec.709"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, look["hdri"]["rotation"])
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = look["hdri"]["strength"]
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    for i, L in enumerate(look["lights"]):
        ld = bpy.data.lights.new(f"area{i}", "AREA")
        ld.shape = "RECTANGLE"
        ld.size, ld.size_y = L["size"]
        ld.energy = L["power"]
        ld.color = kelvin_rgb(L["kelvin"])
        ob = bpy.data.objects.new(f"area{i}", ld)
        ob.location = L["pos"]
        # aimed at the point given: a light's -z is its direction
        d = np.array(L["aim"]) - np.array(L["pos"])
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = (-Vector(d)).to_track_quat("Z", "Y")
        sc.scene.collection.objects.link(ob)
    r = sc.scene.render
    r.use_motion_blur = look["shutter"] > 0
    r.motion_blur_shutter = look["shutter"]
    r.motion_blur_position = "END"  # the exposure ends at the frame: the image of the state the policy is given


def set_camera_optics(cam_ob, optics, focus_ob):
    """Sensor size (for the depth of field), aperture, and focus on the target (an empty that follows it: the
    wrist camera's autofocus, the front camera set on the work area)."""
    cam = cam_ob.data
    cam.sensor_height = optics["sensor_mm"]
    cam.angle_y = cam_ob["fovy"]  # Blender keeps the focal length when the sensor changes: the field of view again
    cam.dof.use_dof = optics["fstop"] > 0
    if cam.dof.use_dof:
        cam.dof.aperture_fstop = optics["fstop"]
        cam.dof.focus_object = focus_ob


# ------------------------------------------------------------------------------------------------ rendering
def setup_cycles(scene, device, samples, size, denoise=True):
    scene.render.engine = "CYCLES"
    c = scene.cycles
    if device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == device
        c.device = "GPU"
    else:
        c.device = "CPU"
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    c.use_denoising = denoise
    c.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 6, 3, 3, 4
    c.caustics_reflective = c.caustics_refractive = False
    c.blur_glossy = 1.0
    c.use_light_tree = True
    scene.render.use_persistent_data = True
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "NONE"
    scene.render.use_compositing = False
    scene.render.use_sequencer = False


def _load_exr(path):
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1, :, :3]  # Blender's rows run bottom-up


def render_frames(scene, frames, tmpdir):
    """Linear RGB of the scene's camera at each frame (0-based episode frames). Runs of consecutive frames are one
    animation render (one Cycles session, its data kept from frame to frame); others are single renders."""
    out = {}
    runs, start = [], frames[0]
    for a, b in zip(frames, frames[1:] + [None]):
        if b != a + 1:
            runs.append((start, a))
            start = b
    for a, b in runs:
        scene.frame_start, scene.frame_end = a + 1, b + 1
        scene.render.filepath = os.path.join(tmpdir, "f_####")
        bpy.ops.render.render(animation=True)
        for t in range(a, b + 1):
            path = os.path.join(tmpdir, f"f_{t + 1:04d}.exr")
            out[t] = _load_exr(path)
            os.remove(path)
    return [out[t] for t in frames]


def ids_mode(sc):
    """Every geom an emitter of its own index (exact in float32 up to 2^24), nothing else lit; drawn as MuJoCo's
    OpenGL renderer draws: back faces culled, the camera's near plane at MuJoCo's, the floor out to the far plane."""
    clear_look()
    for i, ob in enumerate(sc.objects):
        ob.material_slots[0].material = emission(f"id{i}", (float(i + 1), 0.0, 0.0), cull_backfaces=True)
        ob.scale = (FLOOR_FAR,) * 3 if str(sc.static["roles"][i]) == "floor" else (1, 1, 1)
    for cam in sc.cameras:
        cam.data.clip_start = float(sc.static["znear"])
    world = bpy.data.worlds.new("black")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    sc.scene.world = world
    c = sc.scene.cycles
    c.samples, c.use_adaptive_sampling, c.use_denoising = 1, False, False
    c.max_bounces = 0
    c.pixel_filter_type = "BOX"
    c.filter_width = 0.01  # the sample at the pixel's centre, as a rasteriser takes it
    c.seed = 0
    sc.scene.render.use_motion_blur = False
    for cam in sc.cameras:
        cam.data.dof.use_dof = False


def film(sc, job, frames):
    """A film job: each camera at its own resolution (the vertical field of view kept, so a wider frame shows more
    of the scene at the sides), the frames left as EXR files in job["film"]["dir"]/<camera>/ for the film's own
    camera pipeline; with "orbit", a camera circling the scene frozen at one frame, without motion blur."""
    f = job["film"]
    r = sc.scene.render
    sc.scene.cycles.samples = f.get("samples", 64)
    for c, cam in enumerate(sc.cameras):
        name = str(sc.static["cameras"][c])
        if name not in f["sizes"]:
            continue
        r.resolution_x, r.resolution_y = f["sizes"][name]
        sc.scene.camera = cam
        set_camera_optics(cam, job["look"]["optics"][name], sc.focus)
        out = os.path.join(f["dir"], name)
        os.makedirs(out, exist_ok=True)
        sc.scene.frame_start, sc.scene.frame_end = frames[0] + 1, frames[-1] + 1
        r.filepath = os.path.join(out, "f_####")
        bpy.ops.render.render(animation=True)
    if "orbit" in f:
        o = f["orbit"]
        r.resolution_x, r.resolution_y = o["size"]
        r.use_motion_blur = False
        sc.scene.frame_set(o["frame"] + 1)
        cd = bpy.data.cameras.new("orbit")
        cd.lens_unit, cd.sensor_fit = "FOV", "VERTICAL"
        cd.angle_y = math.radians(o.get("fovy", 40))
        cd.clip_start = 0.01
        ob = bpy.data.objects.new("orbit", cd)
        sc.scene.collection.objects.link(ob)
        sc.scene.camera = ob
        out = os.path.join(f["dir"], "orbit")
        os.makedirs(out, exist_ok=True)
        target = Vector(o["target"])
        for i in range(o["n"]):
            a = o["start"] + o["sweep"] * i / max(1, o["n"] - 1)
            pos = target + Vector((o["radius"] * math.cos(a), o["radius"] * math.sin(a), o["height"]))
            ob.location = pos
            ob.rotation_mode = "QUATERNION"
            ob.rotation_quaternion = (target - pos).to_track_quat("-Z", "Y")
            r.filepath = os.path.join(out, f"f_{i:04d}.exr")
            bpy.ops.render.render(write_still=True)


def run(args):
    jobs = json.loads(open(args.jobs).read())
    meshes = dict(np.load(jobs["meshes"]))
    sc = None
    tmp = os.path.join(args.tmp, f"pt_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    t_all = time.time()
    for k, job in enumerate(jobs["jobs"]):
        if os.path.exists(job["out"]):
            continue
        t0 = time.time()
        ep = dict(np.load(job["episode"]))
        if sc is None:
            sc = Scene(ep, meshes)
            setup_cycles(sc.scene, args.device, jobs.get("samples", 32), jobs.get("size", 224))
            print(f"[blender] scene built in {time.time() - t0:.1f}s", flush=True)
        ta = time.time()
        sc.animate(ep)
        print(f"[blender] animated in {time.time() - ta:.1f}s", flush=True)
        if args.mode == "ids":
            ids_mode(sc)
        else:
            look = job["look"]
            dress(sc, look, jobs["assets"])
            sc.scene.cycles.seed = int(look["seed"]) % (2**31)
        t_setup = time.time() - t0
        T = ep["pos"].shape[0]
        frames = job.get("frames") or list(range(T))
        if "film" in job:
            film(sc, job, frames)
            open(job["out"], "w").write("done")
            print(f"[blender] film job {k + 1}/{len(jobs['jobs'])} in {time.time() - t0:.0f}s", flush=True)
            continue
        images = {}
        for c, cam in enumerate(sc.cameras):
            sc.scene.camera = cam
            name = str(sc.static["cameras"][c])
            if args.mode != "ids":
                set_camera_optics(cam, job["look"]["optics"][name], sc.focus)
            images[name] = render_frames(sc.scene, list(frames), tmp)
        dt = time.time() - t0
        out = {c: np.stack(v).astype(np.float32 if args.mode == "ids" else np.float16) for c, v in images.items()}
        np.savez(job["out"] + ".tmp.npz", frames=np.array(frames), seconds=dt, setup_seconds=t_setup, **out)
        os.replace(job["out"] + ".tmp.npz", job["out"])
        n = len(frames) * len(sc.cameras)
        print(f"[blender] job {k + 1}/{len(jobs['jobs'])}: {n} images in {dt:.1f}s ({dt / n:.3f} s/image, "
              f"setup {t_setup:.1f}s)", flush=True)
    os.rmdir(tmp)
    print(f"[blender] done in {time.time() - t_all:.0f}s", flush=True)


def serve(args):
    """Render on request, for closed-loop evaluation with path tracing in the loop (pt_eval.py): a client sends the
    scene once, a look per episode, then each frame's poses (with the previous frame's, for motion blur) and gets the
    linear images of every camera back."""
    from multiprocessing.connection import Listener

    tmp = os.path.join(args.tmp, f"pt_{os.getpid()}")
    os.makedirs(tmp, exist_ok=True)
    sc, root = None, None
    with Listener(args.serve, family="AF_UNIX", authkey=b"pathtrace") as listener:
        print(f"[blender] serving on {args.serve}", flush=True)
        with listener.accept() as conn:
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                kind = msg[0]
                if kind == "init":
                    _, static, meshes_path, root, samples, size = msg
                    sc = Scene(static, dict(np.load(meshes_path)))
                    setup_cycles(sc.scene, args.device, samples, size)
                    conn.send("ok")
                elif kind == "look":
                    look = msg[1]
                    dress(sc, look, root)
                    sc.scene.cycles.seed = int(look["seed"]) % (2**31)
                    sc.look = look
                    conn.send("ok")
                elif kind == "frame":  # two frames of poses: the previous and the one to draw
                    ep = msg[1]
                    t0 = time.time()
                    sc.animate(ep)
                    images = {}
                    for c, cam in enumerate(sc.cameras):
                        sc.scene.camera = cam
                        name = str(sc.static["cameras"][c])
                        set_camera_optics(cam, sc.look["optics"][name], sc.focus)
                        images[name] = render_frames(sc.scene, [ep["pos"].shape[0] - 1], tmp)[0].astype(np.float16)
                    conn.send((images, time.time() - t0))
                elif kind == "close":
                    break
    os.rmdir(tmp)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=None)
    ap.add_argument("--serve", default=None, help="a unix socket to serve renders on (pt_eval.py)")
    ap.add_argument("--device", default="OPTIX", choices=["OPTIX", "CUDA", "CPU"])
    ap.add_argument("--mode", default="beauty", choices=["beauty", "ids"])
    ap.add_argument("--tmp", default="/dev/shm")
    a = ap.parse_args(argv)
    serve(a) if a.serve else run(a)
