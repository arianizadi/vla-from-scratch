"""The look of a path-traced episode, drawn once per episode from its look seed: which room (HDRI) lights it and from
which side, which ceiling panels, the bench's and the floor's surfaces, the arm's and the objects' finishes, each
camera's optics and the camera pipeline (post.py). `split` "train" draws only the training HDRIs and materials,
"test" only the held-out ones (fetch_assets.py fixes the split).

What never changes: the geometry and every pose (MuJoCo's), and each object's hue, which the instruction names ("the
blue hex nut"): an object keeps its simulator colour, converted to linear and jittered a little in brightness and
saturation only.
"""

import colorsys
import json

import numpy as np

# real cameras' optics: the wrist camera is an OAK-D S2 colour camera (IMX378, 1/2.3": 4.55 mm sensor height for the
# square crop's vertical field), the front camera a small-sensor USB camera
OPTICS = {
    "wrist": dict(sensor_mm=4.55, fstop=(1.8, 2.8), focus=(0.7, 1.4)),
    "front": dict(sensor_mm=3.6, fstop=(2.0, 5.6), focus=(0.85, 1.15)),
}


def srgb_to_linear(c):
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _jitter_colour(rng, rgb, value=0.12, sat=0.10, hue=0.0):
    h, s, v = colorsys.rgb_to_hsv(*np.clip(rgb, 0, 1))
    h = (h + rng.uniform(-hue, hue)) % 1.0
    s = float(np.clip(s * rng.uniform(1 - sat, 1 + sat), 0, 1))
    v = float(np.clip(v * rng.uniform(1 - value, 1 + value), 0, 1))
    return tuple(float(x) for x in srgb_to_linear(colorsys.hsv_to_rgb(h, s, v)))


def _pick(rng, items):
    return items[int(rng.integers(len(items)))]


def _textured(rng, mat, tile, **extra):
    return dict(kind="textured", name=mat["name"], maps=mat["maps"], tile=float(tile),
                tex_rot=float(rng.uniform(0, np.pi)), tex_offset=[float(x) for x in rng.uniform(0, 5, 3)], **extra)


def bench_material(rng, pool):
    r = rng.random()
    if r < 0.15:  # a cutting mat over the whole top
        base = _pick(rng, [(0.05, 0.25, 0.12), (0.06, 0.10, 0.22), (0.12, 0.12, 0.13), (0.30, 0.30, 0.30)])
        base = tuple(float(x) * rng.uniform(0.8, 1.2) for x in base)
        line = tuple(float(x) for x in rng.uniform(0.5, 0.8, 3))
        return dict(kind="cutting_mat", colour=base, line_colour=line, pitch=float(_pick(rng, [0.01, 0.0127])))
    if r < 0.25:  # a plain laminate (a painted or plastic-coated board)
        h, s, v = rng.uniform(0, 1), rng.uniform(0, 0.25), rng.uniform(0.25, 0.9)
        return dict(kind="plain", colour=tuple(float(x) for x in srgb_to_linear(colorsys.hsv_to_rgb(h, s, v))),
                    roughness=float(rng.uniform(0.3, 0.7)), noise_bump=0.05)
    return _textured(rng, _pick(rng, pool), rng.uniform(0.5, 1.5), bump=float(rng.uniform(0.05, 0.3)))


def arm_material(rng, part, rgba, metal_pool):
    """Finishes of a desktop arm's parts: anodised or bare aluminium links, printed or moulded plastic covers, black
    motors and jaws, rubber pads."""
    lin = srgb_to_linear(rgba[:3])
    lum = float(np.dot(lin, [0.2126, 0.7152, 0.0722]))
    if part == "pad":
        return dict(kind="plain", colour=(0.02, 0.02, 0.02), roughness=float(rng.uniform(0.6, 0.9)))
    if part in ("jaw", "camera") or lum < 0.02:  # black anodised parts and plastic
        if rng.random() < 0.5:
            return dict(kind="plain", colour=(0.03, 0.03, 0.033), metallic=1.0, roughness=float(rng.uniform(0.4, 0.6)))
        return dict(kind="plain", colour=(0.02, 0.02, 0.022), roughness=float(rng.uniform(0.35, 0.7)), noise_bump=0.1)
    hsv = colorsys.rgb_to_hsv(*np.clip(rgba[:3], 0, 1))
    if hsv[1] > 0.3:  # a coloured part: anodised aluminium in the simulator's hue
        return dict(kind="plain", colour=_jitter_colour(rng, rgba[:3], 0.15, 0.1, 0.02), metallic=1.0,
                    roughness=float(rng.uniform(0.2, 0.45)), aniso=float(rng.uniform(0, 0.5)))
    if lum > 0.3:  # a white part: powder coat or printed plastic
        return dict(kind="plain", colour=_jitter_colour(rng, rgba[:3], 0.1, 0.3), roughness=float(rng.uniform(0.3, 0.6)),
                    coat=float(rng.uniform(0, 0.3)), noise_bump=float(rng.uniform(0, 0.15)))
    # grey: bead-blasted or brushed aluminium (a metal texture set gives its roughness and relief, never its colour:
    # the sets include painted and rusted metal)
    grey = float(rng.uniform(0.55, 0.8))
    colour = (grey, grey, grey * float(rng.uniform(0.98, 1.03)))
    if metal_pool and rng.random() < 0.5:
        return _textured(rng, _pick(rng, metal_pool), rng.uniform(0.05, 0.2), metal=True, bump=0.05,
                         base_colour=colour, roughness_range=[0.3, 0.6])
    return dict(kind="plain", colour=colour, metallic=1.0, roughness=float(rng.uniform(0.3, 0.6)),
                aniso=float(rng.uniform(0.0, 0.4)))


def object_material(rng, mesh, rgba):
    col = _jitter_colour(rng, rgba[:3], 0.12, 0.1, 0.01)
    if mesh in ("can_lid", "can_base"):  # steel ends
        return dict(kind="plain", colour=col, metallic=1.0, roughness=float(rng.uniform(0.15, 0.35)))
    if mesh == "hex":  # an anodised nut
        return dict(kind="plain", colour=col, metallic=float(rng.choice([0.0, 1.0])),
                    roughness=float(rng.uniform(0.2, 0.5)))
    # painted wood, moulded or printed plastic
    return dict(kind="plain", colour=col, roughness=float(rng.uniform(0.25, 0.7)), coat=float(rng.uniform(0, 0.4)),
                noise_bump=float(rng.uniform(0, 0.1)))


def plant_material(rng, rgba):
    return dict(kind="plain", colour=_jitter_colour(rng, rgba[:3], 0.15, 0.15), roughness=float(rng.uniform(0.35, 0.6)),
                sss=float(rng.uniform(0.2, 0.5)), coat=0.2)


def area_lights(rng):
    lights = []
    for _ in range(int(rng.integers(0, 4))):  # ceiling panels or a desk lamp
        lights.append(
            dict(
                pos=[float(rng.uniform(-0.6, 1.4)), float(rng.uniform(-1.2, 1.2)), float(rng.uniform(1.0, 2.4))],
                aim=[float(rng.uniform(0.1, 0.6)), float(rng.uniform(-0.3, 0.3)), 0.0],
                size=[float(rng.uniform(0.2, 1.2)), float(rng.uniform(0.2, 1.2))],
                power=float(10 ** rng.uniform(1.3, 2.6)),
                kelvin=float(rng.uniform(2700, 6500)),
            )
        )
    return lights


def camera_pipeline(rng, camera):
    """post.py's settings for one camera of one episode (a camera's AE, AWB and noise are drawn once per episode)."""
    p = dict(
        ev=float(rng.normal(0.0, 0.35)),  # auto-exposure's error, stops
        wb=[float(x) for x in np.exp(rng.normal(0, 0.06, 3))],  # auto-white-balance's error per channel
        iso_gain=float(10 ** rng.uniform(0, 0.9)),  # how much the sensor's signal is amplified (noise)
        read_noise=float(rng.uniform(0.001, 0.004)),
        vignette=float(rng.uniform(0.0, 0.35)),
        gamma=float(rng.uniform(2.0, 2.4)),
        contrast=float(rng.uniform(0.0, 0.25)),
        jpeg=int(rng.integers(80, 96)),
        k1=0.0,
        k2=0.0,
    )
    if camera == "wrist":  # the OAK-D S2's wide lens: barrel distortion that its calibration leaves
        p["k1"], p["k2"] = float(rng.uniform(-0.10, -0.02)), float(rng.uniform(0.0, 0.02))
    return p


def draw_look(seed, split, static, manifest, cameras=("front", "wrist")):
    rng = np.random.default_rng(seed)
    hdris = [h for h in manifest["hdri"] if h["split"] == split]
    mats = {role: [m for m in manifest["materials"] if m["role"] == role and m["split"] == split]
            for role in ("bench", "floor", "metal")}
    look = dict(seed=int(seed), split=split)
    hdri = _pick(rng, hdris)
    look["hdri"] = dict(name=hdri["name"], file=hdri["file"], rotation=float(rng.uniform(0, 2 * np.pi)),
                        strength=float(10 ** rng.uniform(-0.2, 0.25)))
    look["lights"] = area_lights(rng)
    materials = {"bench": bench_material(rng, mats["bench"]),
                 "floor": _textured(rng, _pick(rng, mats["floor"]), rng.uniform(0.8, 2.5), bump=0.2),
                 "default": dict(kind="plain", colour=(0.5, 0.5, 0.5), roughness=0.5)}
    arm = {}  # one finish per arm material and part, shared by every link that uses it
    for role, rgba in zip(static["roles"], static["rgba"], strict=True):
        role = str(role)
        if role in materials:
            continue
        if role == "pad":
            materials[role] = arm_material(rng, "pad", rgba, mats["metal"])
        elif role.startswith("arm:"):
            _, mat, part = role.split(":")
            key = (mat, part if part != "link" else "link")
            if key not in arm:
                arm[key] = arm_material(rng, part, rgba, mats["metal"])
            materials[role] = arm[key]
        elif role.startswith("object:"):
            materials[role] = object_material(rng, role.split(":")[2], rgba)
        elif role == "leaf":
            materials[role] = plant_material(rng, rgba)
    look["materials"] = materials
    shutter_s = float(rng.uniform(0.004, 0.025))  # exposure time: motion blur over this much of the 50 ms step
    look["shutter"] = shutter_s * 20.0
    look["optics"] = {}
    look["post"] = {}
    for c in cameras:
        o = OPTICS[c]
        look["optics"][c] = dict(sensor_mm=o["sensor_mm"], fstop=float(rng.uniform(*o["fstop"])),
                                 focus_scale=float(rng.uniform(*o["focus"])))
        look["post"][c] = camera_pipeline(rng, c)
    return json.loads(json.dumps(look))  # plain types only
