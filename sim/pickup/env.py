"""MuJoCo tabletop environment: a robot arm with a two-jaw gripper (robot.py: the Annin AR4 by default, or the Franka
Panda) and Blender-authored objects.

Observation: two RGB cameras (front, wrist) + the state (the arm's joint angles, then the jaws' opening in [0, 1]).
Action:      absolute targets: the arm's joint position targets, then a gripper command (1 = open, 0 = shut).
             The AR4 has six joints (7-D state and action), the Panda seven (8-D). env.state_dim / env.action_dim.
Control runs at 20 Hz (25 physics substeps of 2 ms).

The scene is the Panda's, moved toward the robot for the AR4 (SHIFT: the plant, the stand, the objects' area, the
cameras), with the objects to pick scaled to fit between the AR4's jaws, which open 28 mm (OBJECT_SCALE).

Tasks
  pick_cube    one red cube; "pick up the red cube"
  pick_target  three of four objects on the table; "pick up the <object>" names the target
  prune_one / prune_turn / prune  a potted plant on a turntable with two push buttons; grip each side shoot at its grip
               point, which pinches it off, without damaging the flower or the main stem (see TASKS)
  prune_named / prune_named_heldout  the same plant; grip only the shoot the instruction names (lowest / middle /
               highest), in training phrasings or in phrasings never used for training (phrasings.py)
  reason_<kind> / reason_<kind>_heldout / reason_mix / reason_mix_heldout  the same plant; the shoots to grip follow
               from the instruction and what is seen (ordinal, conditional, exclusion) or was seen (hidden: a card in
               the pot names the shoot); see reasoning.py
  aim_<drill> / aim_mix / aim_each  the aim range (aim.py): short motor drills on the bare table, apart from any
               task (touch, pose, hold, track, flick, press, pinch); "touch the red dot", "press the blue button"
  avoid_<drill> / avoid_mix / avoid_each  avoidance drills (avoid.py): the same with obstacles and a keep-out zone
               (box, shelf, gap, wall, hot, turn); touching an obstacle or entering the zone fails
  (the aim range, the avoidance drills and the stem-cutting tasks cut_stem and cut_one are built for the Panda only)

A grip (the test of the AR4's gripper, in place of the Panda-era cut): the gripper is commanded shut on the target, the
target lies between the jaws inside its grip zone, and both jaw pads touch it, for GRIP_STEPS control steps in a row.
Every grip records its error, the jaws' centre from the intended grip point, in mm (grip_error). (In the code a grip of
a shoot is still called a cut where the name is internal: env.cut is the set of shoots gripped and pinched off.)

Scenarios (scenarios.py) change the world or the task on top of any of these: PickupEnv("prune", scenario="wind").
"""

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import phrasings, reasoning  # noqa: E402
from . import rig  # noqa: E402
from . import robot as robot_lib  # noqa: E402
from .robot import ARM_KIND, PANDA_XML  # noqa: E402, F401

ASSETS = Path(__file__).resolve().parent / "assets"

# The scene against the Panda's, for the arm in use: the plant, the stand, the table layout and the cameras may be
# scaled by SCALE about the robot's base (1 for both arms: the plant was sized for a hand as large as the AR4's with its
# wrist camera's bracket, and at 0.7 to 0.9 the AR4 found no way in to most shoots); the objects to pick by OBJECT_SCALE
# (the AR4's jaws open 28 mm, the Panda's 80). PICKUP_SCENE_SCALE overrides SCALE (for measuring reach).
SCALE = float(os.environ.get("PICKUP_SCENE_SCALE") or 1.0)
OBJECT_SCALE = 1.0 if ARM_KIND == "panda" else 0.45
# The work area moved toward the robot (metres along x) after scaling: the AR4 reaches less far than the Panda (the
# plant's stand 45 cm out instead of 55). PICKUP_SCENE_SHIFT overrides it.
SHIFT = float(os.environ.get("PICKUP_SCENE_SHIFT") or (0.0 if ARM_KIND == "panda" else rig.WORKSPACE_SHIFT))
# Episode limits against the Panda's: the AR4 moves its joints at most 1.2 rad/s (arm.AR4Arm.JOINT_SPEED) and turns the
# plant a little more often to find a way in (expert.TURN_TRIES), so its episodes get half as long again
EPISODE_SCALE = 1.0 if ARM_KIND == "panda" else 1.5


def _s(*values):
    """Lengths of the scene, scaled (one value, or a tuple)."""
    out = tuple(v * SCALE for v in values)
    return out[0] if len(out) == 1 else out


STEEL = (0.75, 0.76, 0.78, 1)
# Body frame conventions match the Blender export origins (see assets/build_assets_blender.py).
# visual: (mesh, rgba, z offset). collision: (type, size, z offset). rest_z: body-origin height when resting.
# grasp_sym: yaw symmetry of a valid top-down grasp (None = any yaw); grasp_axis: finger closing axis offset.
OBJECTS = {
    "cube": dict(
        label="red cube",
        visual=[("cube", (0.80, 0.08, 0.06, 1), 0.0)],
        collision=[("box", (0.0225, 0.0225, 0.0225), 0.0)],
        rest_z=0.0225,
        grasp_sym=np.pi / 2,
        grasp_axis=0.0,
    ),
    "can": dict(
        label="green can",
        visual=[("can_body", (0.10, 0.55, 0.18, 1), 0.0), ("can_lid", STEEL, 0.040), ("can_base", STEEL, -0.040)],
        collision=[("cylinder", (0.023, 0.042), 0.0)],
        rest_z=0.042,
        grasp_sym=None,
        grasp_axis=0.0,
    ),
    "hex": dict(
        label="blue hex nut",
        visual=[("hex", (0.08, 0.22, 0.80, 1), 0.0)],
        collision=[("cylinder", (0.0235, 0.020), 0.0)],
        rest_z=0.020,
        grasp_sym=None,
        grasp_axis=0.0,
    ),
    "tblock": dict(
        label="yellow T block",
        visual=[("tblock", (0.95, 0.72, 0.05, 1), 0.0)],
        collision=[("box", (0.015, 0.015, 0.0225), 0.0), ("box", (0.035, 0.015, 0.0075), 0.030)],
        rest_z=0.0225,
        grasp_sym=np.pi,
        grasp_axis=np.pi / 2,  # fingers close along the object's local y (the 30 mm stem width)
    ),
}
# Look-alikes: the red cube's shape in colours a small step apart, as flowers of one plant are. Only the
# instruction's colour word tells them apart.
for _name, _label, _rgba in (
    ("cube_orange", "orange cube", (0.88, 0.32, 0.04, 1)),
    ("cube_pink", "pink cube", (0.85, 0.20, 0.42, 1)),
    ("cube_dark", "dark red cube", (0.42, 0.03, 0.03, 1)),
):
    OBJECTS[_name] = dict(OBJECTS["cube"], label=_label, visual=[("cube", _rgba, 0.0)])
# Flowers on stems (flower-trimming step 4): a heavy base, a thin stem and a flower head, built from primitives.
# The flower on top blocks a grasp from above, so the stem is taken from the side ("side"), inside a band of
# heights on the stem ("band": the gripper's centre point, metres above the table).
STEM_GREEN = (0.20, 0.50, 0.15, 1)
POT = (0.35, 0.22, 0.14, 1)
FLOWER_COLOURS = (
    ("red", (0.86, 0.10, 0.12, 1)),
    ("orange", (0.93, 0.47, 0.08, 1)),
    ("pink", (0.93, 0.45, 0.70, 1)),
    ("purple", (0.46, 0.22, 0.72, 1)),
)
for _colour, _rgba in FLOWER_COLOURS:
    OBJECTS[f"flower_{_colour}"] = dict(
        label=f"{_colour} flower",
        visual=[],
        prim_visual=[
            ("cylinder", (0.035, 0.008), POT, 0.0),
            ("capsule", (0.005, 0.07), STEM_GREEN, 0.083),
            ("sphere", (0.021,), _rgba, 0.172),
        ],
        collision=[
            ("cylinder", (0.035, 0.008), 0.0, 8000),
            ("capsule", (0.005, 0.07), 0.083, 600),
            ("sphere", (0.021,), 0.172, 150),
        ],
        rest_z=0.008,
        grasp="side",
        band=(0.07, 0.11),
        grasp_sym=None,
        grasp_axis=0.0,
    )


def _scale_object(obj, k):
    """An object `k` times its size: collision and drawn shapes, their heights, its rest height and its band."""
    out = dict(obj, scale=k, rest_z=obj["rest_z"] * k)
    out["collision"] = [(t, tuple(v * k for v in size), z * k, *rest) for t, size, z, *rest in obj["collision"]]
    out["visual"] = [(mesh, rgba, z * k) for mesh, rgba, z in obj["visual"]]
    out["prim_visual"] = [(t, tuple(v * k for v in size), rgba, z * k) for t, size, rgba, z in obj.get("prim_visual", [])]
    if "band" in obj:
        out["band"] = tuple(v * k for v in obj["band"])
    return out


# the objects to pick scaled to fit the jaws (OBJECT_SCALE); the flowers on stems with the scene (SCALE)
OBJECTS = {n: _scale_object(o, SCALE if o.get("grasp") == "side" else OBJECT_SCALE) for n, o in OBJECTS.items()}
# pick_target_novel: phrasings of "pick up the {label}" never used for training (the object's name unchanged)
NOVEL_PICK = (
    "grab the {label}",
    "lift the {label}",
    "take the {label}",
    "could you pick up the {label}?",
    "the {label}, please pick it up",
    "I need the {label}",
    "get me the {label}",
    "pick the {label} up",
)
TASKS = {
    "pick_cube": dict(pool=["cube"], num_objects=1),
    "pick_target": dict(pool=["cube", "can", "hex", "tblock"], num_objects=3),
    # pick_target's layouts and targets for the same seed, the instruction in a phrasing never used for training
    # (NOVEL_PICK): the test of an instruction reader that has learned the one phrasing rather than the object's name
    "pick_target_novel": dict(pool=["cube", "can", "hex", "tblock"], num_objects=3, phrasings="novel"),
    "pick_lookalike": dict(pool=["cube", "cube_orange", "cube_pink", "cube_dark"], num_objects=3),
    # Clutter and occlusion: four objects, look-alikes among them, and upright "leaves" that hide them from
    # the front camera. The leaves are seen but not touched (no collision): this task is about seeing.
    "pick_clutter": dict(
        pool=["cube", "can", "hex", "tblock", "cube_orange", "cube_pink", "cube_dark"], num_objects=4, leaves=3
    ),
    # Step 5: the same scene; closing the jaws on a stem inside its band cuts it, and the part above falls.
    # Cutting any other stem ends the episode as a failure.
    "cut_stem": dict(
        pool=["flower_red", "flower_orange", "flower_pink", "flower_purple"],
        num_objects=3,
        instruction="cut the stem of the {label}",
        cut=True,
    ),
    # Step 5a: the motor half of step 5 on its own. One flower, so there is no wrong stem to pick.
    "cut_one": dict(
        pool=["flower_red", "flower_orange", "flower_pink", "flower_purple"],
        num_objects=1,
        instruction="cut the stem of the {label}",
        cut=True,
    ),
    # Control for the look-alike result: the clutter scenes without the leaves.
    "pick_mixed": dict(pool=["cube", "can", "hex", "tblock", "cube_orange", "cube_pink", "cube_dark"], num_objects=4),
    # Step 4: three flowers on stems; grasp the named one by its stem, from the side, inside its band.
    "grasp_stem": dict(
        pool=["flower_red", "flower_orange", "flower_pink", "flower_purple"],
        num_objects=3,
        instruction="grasp the stem of the {label}",
    ),
    # Pruning (toward steps 6-8): a potted plant on a motorised turntable with two push buttons. Cut every side
    # shoot off the main stem, keep the main stem and its flower. Holding a shoot between the shut jaws inside its
    # cut zone for CUT_STEPS steps cuts it; touching the flower, pushing hard on the main stem or cutting it is
    # damage and fails the episode. prune_one: one shoot already facing the robot. prune_turn: one shoot facing
    # anywhere, so the arm presses a button to turn the plant first when it faces away. prune: 2-3 shoots.
    "prune_one": dict(
        plant=True,
        shoots=(1, 1),
        facing=True,
        num_objects=1,
        max_steps=300,
        instruction="cut the side shoot off the stem, keep the flower",
    ),
    "prune_turn": dict(
        plant=True,
        shoots=(1, 1),
        num_objects=1,
        max_steps=450,
        instruction="cut the side shoot off the stem, keep the flower",
    ),
    "prune": dict(
        plant=True,
        shoots=(2, 3),
        num_objects=3,
        max_steps=1000,
        instruction="cut the side shoots off the stem, keep the flower",
    ),
    # Step 9, named shoots: the plant of `prune` (2-3 shoots at any angles, the same plant for the same seed), and the
    # instruction names one shoot by its height on the main stem: the lowest, the middle one or the highest
    # (phrasings.py). Cut that shoot only, turning the plant first if it points away; the episode ends with that cut.
    # Cutting another shoot ends it as a failure (wrong_object), as does damage. prune_named draws the instruction from
    # the training phrasings; prune_named_heldout gives the same layouts and the same named shoots with phrasings that
    # no demonstration uses.
    "prune_named": dict(plant=True, shoots=(2, 3), num_objects=3, max_steps=450, named="train"),
    "prune_named_heldout": dict(plant=True, shoots=(2, 3), num_objects=3, max_steps=450, named="heldout"),
}
# Reasoning tasks (reasoning.py): the plant of `prune` for the same seed (2-3 shoots at any angles), and an instruction
# whose shoots follow from what is seen (ordinal, conditional, exclusion) or was seen (hidden: a card in the pot, which
# may face away, names the shoot). Cut exactly the shoots meant, in any order; cutting another ends the episode as a
# failure (wrong_object), as does damage. The episode limit is the kind's (reasoning.MAX_STEPS). reason_mix draws the
# kind per episode (the training data); the _heldout tasks draw held-out instructions. Every reasoning task builds the
# card into the model and parks it out of sight unless the kind is hidden, so all of them render alike.
for _kind in (*reasoning.KINDS, "mix"):
    for _split in ("train", "heldout"):
        TASKS[f"reason_{_kind}" + ("_heldout" if _split == "heldout" else "")] = dict(
            plant=True, shoots=(2, 3), num_objects=3, reason=(_kind, _split), label=True
        )
# The aim range (aim.py): short motor drills on the bare table, each with its own success rule and time budget
# (aim.BUDGET); aim_mix draws one per episode (training data), aim_each takes them in turn (evaluation). PickupEnv(task)
# returns an aim.AimEnv for these; the model gets the drills' dots, buttons and cubes.
for _drill in ("touch", "pose", "hold", "track", "flick", "press", "pinch", "mix", "each"):
    TASKS[f"aim_{_drill}"] = dict(aim=_drill, num_objects=1)
# Avoidance drills (avoid.py): the aim range with obstacles and a keep-out zone; touching either fails the drill.
for _drill in ("box", "shelf", "gap", "wall", "hot", "turn", "mix", "each"):
    TASKS[f"avoid_{_drill}"] = dict(aim="avoid", avoid=_drill, num_objects=1)
MAX_LEAVES = 4
LEAF_HALF = _s(0.035, 0.0015, 0.065)  # metres: a plate 7 cm wide and 13 cm tall (Panda scale)
LEAF_RGBA = (0.22, 0.52, 0.16, 1)
if ARM_KIND == "panda":
    FRONT_CAMERA_POS, FRONT_CAMERA_AIM, FRONT_CAMERA_FOVY = np.array(_s(1.15, -0.55, 0.62)), np.array(_s(0.42, 0.0, 0.10)), 45.0
else:  # the AR4 rig's guesses (rig.py)
    FRONT_CAMERA_POS, FRONT_CAMERA_AIM = np.array(rig.FRONT_CAMERA_POS), np.array(rig.FRONT_CAMERA_AIM)
    FRONT_CAMERA_FOVY = rig.FRONT_CAMERA_FOVY
FRONT_CAMERA_XY = FRONT_CAMERA_POS[:2]

HOME_Q = robot_lib.home_pose()  # the arm's home joints, from the model (robot.py)
NJ = len(HOME_Q)  # the arm's joints: 6 for the AR4, 7 for the Panda
CONTROL_HZ = 20
TIMESTEP = 0.002
SUBSTEPS = int(round(1.0 / (CONTROL_HZ * TIMESTEP)))
SPAWN_X = (_s(0.38) + SHIFT, _s(0.62) + SHIFT)
SPAWN_Y = _s(-0.22, 0.22)
SPAWN_GAP = _s(0.11)  # least distance between two objects' centres
LIFT_HEIGHT = _s(0.08)  # metres above rest height that counts as "lifted"
HOLD_STEPS = 10  # consecutive lifted control steps required for success
CONTACT_SOLREF = [0.004, 1.0]
CONTACT_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
CUT_GAP = 0.0015  # cut_stem: half the gap a cut leaves between the ends (rounded caps included) of the two stem pieces
CUT_STEPS = 3  # consecutive control steps of a grip (both pads on the target, between the jaws) that count it
GRIP_STEPS = CUT_STEPS
SPLIT_Z = _s(0.09)  # cut_stem: where a flower's top part meets its base until a cut (metres above the base frame)

# Pruning: the plant stand, the plant and its side shoots (meshes and their frames: assets/build_plant_blender.py).
PLANT_MESHES = (
    "plant_pot",
    "plant_soil",
    "plant_main_stem",
    "plant_flower_petals",
    "plant_flower_centre",
    "plant_flower_sepals",
    "plant_leaf",
    "plant_stand_base",
    "plant_stand_plate",
    "plant_stand_plate_marks",
    "plant_button",
    "plant_arrow_cw",
    "plant_arrow_ccw",
)
STAND_XY = (_s(0.55) + SHIFT, 0.0)  # the stand's axis on the table; its control panel faces the robot (-x)
STAND_JITTER = _s(0.015)  # metres, uniform in x and y per episode
PLATE_Z, PLATE_TOP = _s(0.030, 0.012)  # plate bottom in the stand frame; plate thickness (the pot stands on top)
STEM_BASE, STEM_H, STEM_R = _s(0.068, 0.240, 0.005)  # main stem: base above the pot bottom, length, collision radius
# Buttons in the stand frame: (x, y) of the cap centre and the plate's turning direction while held down.
# Seen from the robot, the left (+y, blue) button turns the plant counter-clockwise (seen from above).
BUTTONS = {"ccw": (_s(-0.145, 0.045), +1), "cw": (_s(-0.145, -0.045), -1)}
BUTTON_Z, BUTTON_H, BUTTON_R = _s(0.026, 0.010, 0.016)  # recess floor (cap bottom at rest), cap height, cap radius
BUTTON_TRAVEL = _s(0.006)  # metres a button can be pushed down
PRESS_TRAVEL = _s(0.003)  # metres of travel that switch the motor on
TURN_SPEED = 0.7  # rad/s of the plate while a button is held down
MAX_SHOOTS = 3
# The card of the hidden kind: stuck upright in the soil near the pot's rim, facing out, coloured on its face and
# brown on its back (reasoning.LABEL_MEANS). Plant frame: the pot's bottom centre.
LABEL_RADIUS, LABEL_Z = _s(0.0365, 0.088)  # its centre: distance from the stem's axis, height (the soil is at 0.0685)
LABEL_HALF = _s(0.0015, 0.019, 0.016)  # thickness, width, height (half sizes): 38 x 32 mm
LABEL_RGBA = {"white": (0.95, 0.95, 0.93, 1), "yellow": (0.96, 0.84, 0.10, 1), "cyan": (0.15, 0.78, 0.90, 1)}
LABEL_BACK = (0.40, 0.30, 0.20, 1)
LABEL_VIEW = np.radians(50)  # the card can be read while it faces within this of the front camera, seen from above
SHOOT_R = 0.003  # a shoot's radius: not scaled (a real shoot's thickness)
SHOOT_SPLIT = _s(0.015)  # where a shoot's stub (on the plant) meets its outer part until a cut, from the stem's axis
CUT_ZONE = _s(0.02, 0.05)  # the grip zone: a grip counts with the jaws' centre this far out along the shoot from the
# stem's axis (the name is the Panda era's, when closing the jaws there cut the shoot)
GRIP_ZONE = CUT_ZONE
CUT_MID = _s(0.035)  # the outer part's frame: on the shoot's axis, this far out (env.object_pos of a shoot)
# where shoots leave the main stem (above its base), and their least spacing. The highest stays low enough for the
# open jaws to cut it without touching the flower, the lowest high enough for them to clear the pot's rim.
SHOOT_HEIGHTS, SHOOT_GAP = _s(0.07, 0.155), _s(0.035)
SHOOT_ELEVATION, SHOOT_LENGTH = (np.radians(15), np.radians(35)), _s(0.07, 0.09)
SHOOT_SPREAD = np.radians(100)  # least angle between two shoots, seen from above
REACH_AZIMUTH = np.pi  # a shoot pointing this way (toward the robot) is in reach without turning the plant
FACING_SPREAD = np.radians(20)  # prune_one: the shoot points within this of REACH_AZIMUTH
LEAF_SCALE = 0.8 * SCALE
STEM_PUSH_LIMIT = 5.0  # newtons: summed normal force of the robot on the main stem above which it is damaged
TERRACOTTA, SOIL = (0.72, 0.36, 0.20, 1), (0.22, 0.15, 0.09, 1)
HOUSING, PLATE_RGBA, MARKS = (0.13, 0.13, 0.14, 1), (0.40, 0.40, 0.43, 1), (0.92, 0.92, 0.92, 1)
BUTTON_RGBA = {"ccw": (0.10, 0.32, 0.88, 1), "cw": (0.95, 0.48, 0.06, 1)}
FLOWER_CENTRE, LEAF_GREEN = (0.36, 0.20, 0.05, 1), (0.18, 0.50, 0.13, 1)


def _look_at_quat(pos, target, up=(0, 0, 1)):
    """Quaternion for a MuJoCo camera (looks along -z, +y up) at `pos` aimed at `target`."""
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    mat = np.stack([r, u, -f], axis=1).reshape(-1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


def _split_stem(entries, z_at, split):
    """Split a flower's geoms at height `split`: (base part, top part). The stem capsule is cut in two; anything
    whose centre lies above the split goes to the top. `z_at` is the index of the height in each entry."""
    base, top = [], []
    for entry in entries:
        entry = list(entry)
        if entry[0] == "capsule":
            radius, half = entry[1]
            lo, hi = entry[z_at] - half, entry[z_at] + half
            base.append([*entry[:1], (radius, (split - lo) / 2), *entry[2:z_at], (lo + split) / 2, *entry[z_at + 1 :]])
            top.append([*entry[:1], (radius, (hi - split) / 2), *entry[2:z_at], (split + hi) / 2, *entry[z_at + 1 :]])
        else:
            (top if entry[z_at] > split else base).append(entry)
    return base, top


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(-1))
    return q


def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _shoot_frame(d):
    """Frame of a shoot pointing along `d` (unit): z along the shoot, y horizontal, x upward (perpendicular)."""
    y = np.cross(d, [0.0, 0.0, 1.0])
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, d), y, d], axis=1)


GEOM_TYPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    "mesh": mujoco.mjtGeom.mjGEOM_MESH,
}


def _solid(body, name, gtype, size, pos=(0, 0, 0), quat=(1, 0, 0, 0), density=600, contype=1, conaffinity=3):
    """A collision geom (hidden: group 3). conaffinity bit 2 lets fallen leaves rest on it."""
    return body.add_geom(
        name=name,
        type=GEOM_TYPES[gtype],
        size=list(size) + [0] * (3 - len(size)),
        pos=list(pos),
        quat=list(quat),
        group=3,
        density=density,
        friction=[1.5, 0.01, 0.0002],
        condim=4,
        contype=contype,
        conaffinity=conaffinity,
        solref=list(CONTACT_SOLREF),
        solimp=list(CONTACT_SOLIMP),
    )


def _look(body, name, rgba, mesh=None, gtype="mesh", size=(0, 0, 0), pos=(0, 0, 0), quat=(1, 0, 0, 0)):
    """A visual-only geom (no contacts, no mass)."""
    return body.add_geom(
        name=name,
        type=GEOM_TYPES[gtype],
        meshname=mesh or "",
        size=list(size) + [0] * (3 - len(size)),
        pos=list(pos),
        quat=list(quat),
        rgba=list(rgba),
        contype=0,
        conaffinity=0,
        group=2,
        density=0,
    )


def _add_plant(spec, label=False):
    """The plant stand (fixed housing with two spring-loaded push buttons, a plate on a motorised hinge), the potted
    plant on the plate, and MAX_SHOOTS side shoots. Each shoot is a stub on the plant and an outer part (a free body
    welded to the plant, not colliding with it while attached). Shoot geometry is set per episode (env.reset).
    `label`: also the card of the reasoning tasks, on the plant (placed per episode, parked inside the pot when
    unused)."""
    wb = spec.worldbody
    stand = wb.add_body(name="stand", pos=[STAND_XY[0], STAND_XY[1], 0])  # static: welded to the table
    _look(stand, "stand_vis", HOUSING, "plant_stand_base")
    _solid(stand, "stand_col0", "cylinder", _s(0.11, 0.015), (0, 0, _s(0.015)))
    _solid(stand, "stand_col1", "box", _s(0.06, 0.066, 0.0115), (_s(-0.12), 0, _s(0.0145)))  # panel, top at the recess floor
    for name, ((bx, by), _) in BUTTONS.items():
        button = stand.add_body(name=f"button_{name}", pos=[bx, by, BUTTON_Z])
        button.add_joint(
            name=f"button_{name}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-BUTTON_TRAVEL, 0],
            limited=mujoco.mjtLimited.mjLIMITED_TRUE,
            stiffness=400.0,  # N/m, preloaded 2 mm against its upper stop: 0.8 N at rest, 3.2 N fully down
            springref=_s(0.002),
            damping=1.0,
            armature=0.001,
            solref_limit=[0.004, 1],
        )
        _solid(button, f"button_{name}_col", "cylinder", (BUTTON_R, BUTTON_H / 2), (0, 0, BUTTON_H / 2), density=1000)
        _look(button, f"button_{name}_vis", BUTTON_RGBA[name], "plant_button")
        _look(button, f"button_{name}_arrow", MARKS, f"plant_arrow_{name}", pos=(0, 0, _s(0.0094)))
    plate = stand.add_body(name="plate", pos=[0, 0, PLATE_Z])
    plate.add_joint(name="plate_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.02, armature=0.005)
    _look(plate, "plate_vis", PLATE_RGBA, "plant_stand_plate")
    _look(plate, "plate_marks", MARKS, "plant_stand_plate_marks")
    _solid(plate, "plate_col", "cylinder", (_s(0.1), PLATE_TOP / 2), (0, 0, PLATE_TOP / 2), density=1500)
    motor = spec.add_actuator(name="turntable", target="plate_hinge", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    kv = 1.0  # a velocity servo: holds the plate still (control 0) against the arm, up to the force range
    motor.gaintype, motor.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    motor.gainprm[0], motor.biasprm[2] = kv, -kv
    motor.ctrlrange, motor.forcerange = [-1, 1], [-3, 3]
    motor.ctrllimited = motor.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE

    plant = plate.add_body(name="plant", pos=[0, 0, PLATE_TOP])  # origin: the pot's bottom centre
    _look(plant, "pot_vis", TERRACOTTA, "plant_pot")
    _look(plant, "soil_vis", SOIL, "plant_soil")
    _solid(plant, "pot_col0", "cylinder", _s(0.041, 0.020), (0, 0, _s(0.020)))
    _solid(plant, "pot_col1", "cylinder", _s(0.0475, 0.0143), (0, 0, _s(0.0543)))  # up to the soil, z = 0.0685
    for i in range(16):  # the rim above the soil, as a ring of blocks
        a = 2 * np.pi * i / 16
        _solid(
            plant,
            f"pot_rim{i}",
            "box",
            _s(0.003, 0.0095, 0.0033),
            _s(0.0468 * np.cos(a), 0.0468 * np.sin(a), 0.0717),
            _quat(_rot("z", a)),
        )
    _look(plant, "stem_vis", STEM_GREEN, "plant_main_stem", pos=(0, 0, STEM_BASE))
    _solid(plant, "stem_col", "capsule", (STEM_R, STEM_H / 2), (0, 0, STEM_BASE + STEM_H / 2))
    top = STEM_BASE + STEM_H
    for part, rgba in (("petals", FLOWER_COLOURS[0][1]), ("centre", FLOWER_CENTRE), ("sepals", STEM_GREEN)):
        _look(plant, f"flower_{part}", rgba, f"plant_flower_{part}", pos=(0, 0, top))
    tilt = _rot("y", np.radians(15))  # the head leans 15 degrees toward the plant's +x
    _solid(plant, "flower_col", "cylinder", _s(0.034, 0.011), [0, 0, top] + tilt @ [0, 0, _s(0.011)], _quat(tilt))
    if label:
        _solid(plant, "label_col", "box", LABEL_HALF, density=800)
        _look(plant, "label_face", LABEL_RGBA["white"], gtype="box", size=(0.0006, LABEL_HALF[1], LABEL_HALF[2]))
        _look(
            plant, "label_back", LABEL_BACK, gtype="box", size=(0.0006, LABEL_HALF[1] + 0.0004, LABEL_HALF[2] + 0.0004)
        )
    for k in range(MAX_SHOOTS):
        _solid(plant, f"stub{k}_col", "capsule", (SHOOT_R, _s(0.005)))
        _look(plant, f"stub{k}_vis", STEM_GREEN, gtype="capsule", size=(SHOOT_R, _s(0.005)))
    for k in range(MAX_SHOOTS):
        shoot = wb.add_body(name=f"shoot{k}", pos=[2.0 + 0.3 * k, -2.5, -0.75])
        shoot.add_freejoint()
        _solid(shoot, f"shoot{k}_col", "capsule", (SHOOT_R, _s(0.03)), (0, 0, _s(0.01)), density=500, conaffinity=1)
        _look(shoot, f"shoot{k}_vis", STEM_GREEN, gtype="capsule", size=(SHOOT_R, _s(0.03)), pos=(0, 0, _s(0.01)))
        for j in range(2):  # leaves: a thin box under each blade; solid to the arm, the table and the plant, but
            # not to each other (contype 2, conaffinity 1)
            _look(shoot, f"shoot{k}_leaf{j}", LEAF_GREEN, "plant_leaf")
            _solid(
                shoot, f"shoot{k}_leaf{j}_col", "box", _s(0.019, 0.008, 0.0015), density=300, contype=2, conaffinity=1
            )
        exclude = spec.add_exclude()
        exclude.bodyname1, exclude.bodyname2 = "plant", f"shoot{k}"
        weld = spec.add_equality()
        weld.name, weld.type, weld.objtype = f"shoot{k}_weld", mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
        weld.name1, weld.name2 = f"shoot{k}", "plant"
        weld.data = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]  # the relative pose is set per episode
        weld.solref = [0.005, 1]
        weld.active = False
    for other in ("plate", "button_ccw", "button_cw"):  # parts of the stand that touch the housing
        exclude = spec.add_exclude()
        exclude.bodyname1, exclude.bodyname2 = "stand", other


def build_model(
    cut_stems: bool = False, plant: bool = False, label: bool = False, scenarios=(), aim: bool = False
) -> mujoco.MjModel:
    """`cut_stems`: build each flower as a base and a top part held together by a weld that a cut releases.
    `plant`: add the plant stand and the potted plant of the pruning tasks. `label`: with `plant`, also the card of
    the reasoning tasks. `scenarios`: scenarios.Scenario instances whose build() changes the model. `aim`: add the
    dots, buttons and small cubes of the aim range (aim.py); "avoid": also the obstacles of the avoidance drills."""
    if aim and ARM_KIND != "panda":
        raise ValueError("the aim range and the avoidance drills are built for the Panda only (PICKUP_ARM=panda)")
    spec = robot_lib.load_spec(_look_at_quat)  # the arm, its tool site and wrist camera (robot.py)
    spec.option.timestep = TIMESTEP
    spec.option.impratio = 10
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    # Stiff contacts: with MuJoCo's default soft contacts (time constant 0.02 s) the arm's position actuators
    # pressed the hand 11 mm into the table and a finger 24 mm into a flower. 0.004 s is the stiffest the 2 ms
    # step allows (at least two steps).
    spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE
    spec.option.o_solref = CONTACT_SOLREF
    spec.option.o_solimp = CONTACT_SOLIMP
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]

    mesh_names = {v[0] for o in OBJECTS.values() for v in o["visual"]} | {"table_top"}
    if plant:
        mesh_names |= set(PLANT_MESHES)
        # Shoot geometry moves per episode, so the static bounding-volume tree MuJoCo builds at compile time for
        # bodies with several geoms would be stale: no mid-phase (the broad phase and exact tests remain).
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 540  # room for a wide 960x540 view
    for name in sorted(mesh_names):
        mesh = spec.add_mesh()
        mesh.name = name
        mesh.file = str(ASSETS / "meshes" / f"{name}.obj")
        if name == "plant_leaf":
            mesh.scale = [LEAF_SCALE] * 3
        elif name in PLANT_MESHES:
            mesh.scale = [SCALE] * 3
        elif name != "table_top":
            mesh.scale = [OBJECT_SCALE] * 3

    wb = spec.worldbody
    wb.add_light(pos=[0.4, -0.3, 1.6], dir=[0, 0.15, -1], diffuse=[0.5, 0.5, 0.5], castshadow=True)
    wb.add_light(pos=[0.9, 0.6, 1.2], dir=[-0.4, -0.4, -1], diffuse=[0.25, 0.25, 0.25], castshadow=False)
    wb.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, -0.76], rgba=[0.30, 0.32, 0.36, 1]
    )
    # Table: top surface is z=0, the robot base sits on it.
    wb.add_geom(
        name="table_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="table_top",
        pos=[0.35, 0, -0.02],
        rgba=[0.62, 0.45, 0.28, 1],
        contype=0,
        conaffinity=0,
        group=2,
        density=0,
    )
    table = wb.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.4, 0.6, 0.02],
        pos=[0.35, 0, -0.02],
        group=3,
        friction=[1.0, 0.005, 0.0001],
    )
    if plant:
        table.conaffinity = 3  # fallen leaves (contype 2) rest on it
    if ARM_KIND != "panda" and not plant and not aim:  # the AR4's pick-up tasks: the camera framed for small objects
        cam_pos, cam_aim, cam_fovy = np.array(rig.PICK_CAMERA_POS), np.array(rig.PICK_CAMERA_AIM), rig.PICK_CAMERA_FOVY
    else:
        cam_pos, cam_aim, cam_fovy = FRONT_CAMERA_POS, FRONT_CAMERA_AIM, FRONT_CAMERA_FOVY
    wb.add_camera(name="front", pos=list(cam_pos), quat=_look_at_quat(cam_pos, cam_aim), fovy=cam_fovy)

    for i in range(MAX_LEAVES):  # moved into place at reset by tasks that use them, parked out of view otherwise
        leaf = wb.add_body(name=f"leaf{i}", mocap=True, pos=[2.0 + 0.3 * i, -2.0, -0.7])
        leaf.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(LEAF_HALF),
            rgba=list(LEAF_RGBA),
            contype=0,
            conaffinity=0,
            group=2,
        )


    geom_types = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
    }

    def add_collision(body, prefix, entries):
        for j, (gtype, size, z, *density) in enumerate(entries):
            body.add_geom(
                name=f"{prefix}_col{j}",
                type=geom_types[gtype],
                size=list(size) + [0] * (3 - len(size)),
                pos=[0, 0, z],
                group=3,
                density=density[0] if density else 600,
                friction=[1.5, 0.01, 0.0002],
                condim=4,
                solref=[0.004, 1],
                solimp=[0.95, 0.99, 0.001, 0.5, 2],
            )

    def add_prim_visual(body, prefix, entries):
        for j, (gtype, size, rgba, z) in enumerate(entries):
            body.add_geom(
                name=f"{prefix}_vis{j}",
                type=geom_types[gtype],
                size=list(size) + [0] * (3 - len(size)),
                pos=[0, 0, z],
                rgba=list(rgba),
                contype=0,
                conaffinity=0,
                group=2,
                density=0,
            )

    for i, (name, obj) in enumerate(OBJECTS.items()):
        pos = [2.0 + 0.3 * i, 2.0, -0.76 + obj["rest_z"]]
        body = wb.add_body(name=name, pos=pos)
        body.add_freejoint()
        collision, prim_visual = obj["collision"], obj.get("prim_visual", [])
        split = cut_stems and obj.get("grasp") == "side"
        if split:
            collision, top_collision = _split_stem(collision, 2, SPLIT_Z)
            prim_visual, top_visual = _split_stem(prim_visual, 3, SPLIT_Z)
        add_collision(body, name, collision)
        add_prim_visual(body, name, prim_visual)
        if split:
            top = wb.add_body(name=f"{name}_top", pos=pos)  # same frame as the base: the weld's pose is identity
            top.add_freejoint()
            add_collision(top, f"{name}_top", top_collision)
            add_prim_visual(top, f"{name}_top", top_visual)
            exclude = spec.add_exclude()
            exclude.bodyname1, exclude.bodyname2 = name, f"{name}_top"
            weld = spec.add_equality()
            weld.name, weld.type, weld.objtype = f"{name}_weld", mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
            weld.name1, weld.name2 = f"{name}_top", name
            weld.data = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0]
            weld.solref = [0.005, 1]
        for mesh_name, rgba, z in obj["visual"]:
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                pos=[0, 0, z],
                rgba=list(rgba),
                contype=0,
                conaffinity=0,
                group=2,
                density=0,
            )
    if plant:
        _add_plant(spec, label=label)
    for scenario in scenarios:
        scenario.build(spec)
    if aim:
        from . import aim as aim_range  # imported here: it imports this module

        aim_range.add_to_spec(spec)
        if aim == "avoid":  # the avoidance drills' obstacles, keep-out zone and cube as well
            from . import avoid as avoid_drills

            avoid_drills.add_to_spec(spec)
    model = spec.compile()
    if ARM_KIND != "panda":
        # MuJoCo's near clip plane is a fraction of the model's extent (5.4 cm here by default), and it culls back faces:
        # with the wrist camera within 5 cm of the bench (every grip) the wrist image showed the floor through the bench.
        model.vis.map.znear = rig.NEAR_CLIP_M / model.stat.extent
    return model


class PickupEnv:
    camera_names = ("front", "wrist")
    state_dim = NJ + 1  # the arm's joints and the jaws' opening
    action_dim = NJ + 1  # the arm's joint targets and the gripper command

    def __new__(cls, task: str = "pick_cube", *args, **kwargs):
        """An aim-range task (TASKS entry `aim`) gets its own environment, aim.AimEnv."""
        if cls is PickupEnv and TASKS.get(task, {}).get("avoid"):
            from .avoid import AvoidEnv  # imported here: it imports this module

            cls = AvoidEnv
        elif cls is PickupEnv and TASKS.get(task, {}).get("aim"):
            from .aim import AimEnv

            cls = AimEnv
        return super().__new__(cls)

    def __init__(
        self,
        task: str = "pick_cube",
        image_size: int = 224,
        max_steps: int | None = None,
        scenario=None,
        leaf_fix: bool = False,
        park_reset: bool = False,
    ):
        """`max_steps`: episode length limit; by default the task's own (200 unless TASKS says otherwise).
        `scenario`: test situations applied on top of the task (scenarios.py), e.g. "wind" or "lighting:dusk,bump".
        `leaf_fix`: draw each leaf of the plant where its collision box is (see _pose_leaf). Off by default, so that
        evaluations stay comparable with the policies trained on the leaves as they were drawn before.
        `park_reset`: a side shoot that an episode's plant does not use is put back as built (see _park_shoot), so that
        an episode does not depend on the ones the environment ran before it. Off by default, so that datasets and
        evaluations made before stay reproducible."""
        assert task in TASKS, f"unknown task {task}; choose from {list(TASKS)}"
        if ARM_KIND != "panda" and TASKS[task].get("cut"):
            raise ValueError(f"{task} cuts flower stems with the Panda; with the AR4 use grasp_stem (a grip)")
        self.task = task
        self.leaf_fix = leaf_fix
        self.park_reset = park_reset
        self.image_size = image_size
        self.max_steps = max_steps if max_steps is not None else int(TASKS[task].get("max_steps", 200) * EPISODE_SCALE)
        self._max_steps_given = max_steps  # reasoning tasks: else the episode limit is set per episode, by kind
        self.cut_task = bool(TASKS[task].get("cut"))
        self.plant_task = bool(TASKS[task].get("plant"))
        self.named = TASKS[task].get("named")  # named shoots: the phrasing set ("train" or "heldout"), else None
        self.target_label = ""  # named shoots: "lowest", "middle" or "highest"
        self.phrasing_kind = ""  # named shoots: "train", or the kind of held-out phrasing (phrasings.KINDS)
        # reasoning tasks: (kind, split) from TASKS; this episode's reasoning.Task, kind, and shoots to cut
        self.reason = TASKS[task].get("reason")
        self.reason_task: reasoning.Task | None = None
        self.reason_kind = ""
        self.targets: list[str] = []
        self.label_colour: str | None = None  # hidden kind: the card's colour; None when there is no card
        self.label_azimuth = 0.0  # the direction the card faces, in the plant's frame (radians)
        # scenarios: the instances in use; what each drew this episode; markers for the expert ("sticky", "home",
        # "ordered"), set per episode; things that happened during the last step ("bumped")
        # pick tasks: the named object trades places with another at every reset (_swap_target); set by collect.py
        # --swap_positions and eval.py --swap_positions
        self.swap_positions = False
        self.swapped_with: str | None = None
        self.scenarios = []
        if scenario:
            from . import scenarios as scenario_lib  # imported here: it imports this module

            self.scenarios = scenario_lib.parse(scenario)
        self.scenario_info: dict[str, dict] = {}
        self.flags: set[str] = set()
        self.events: set[str] = set()
        self.model = build_model(
            cut_stems=self.cut_task,
            plant=self.plant_task,
            label=bool(TASKS[task].get("label")),
            scenarios=self.scenarios,
            aim=TASKS[task].get("aim") or False,
        )
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, image_size, image_size)
        self.robot = robot_lib.Robot(self.model)  # joints, gripper and tool site of the arm in use (robot.py)
        self.nj = self.robot.nj
        self.tcp_id = self.robot.tcp_id
        self.ctrl_lo = self.model.actuator_ctrlrange[: self.nj, 0].copy()
        self.ctrl_hi = self.model.actuator_ctrlrange[: self.nj, 1].copy()
        self.grip_errors: dict[str, dict] = {}  # each grip of this episode: its error (grip_error), by target
        self.obj_qadr = {n: self.model.joint(self.model.body(n).jntadr[0]).qposadr[0] for n in OBJECTS}
        self.obj_vadr = {n: self.model.joint(self.model.body(n).jntadr[0]).dofadr[0] for n in OBJECTS}
        self.leaf_mocap = [int(self.model.body(f"leaf{i}").mocapid[0]) for i in range(MAX_LEAVES)]
        self.finger_bodies = self.robot.finger_bodies  # the bodies of the two jaws' pads (fingers)
        self.obj_body = {n: self.model.body(n).id for n in OBJECTS}
        # cut_stem: each flower's top part, its weld, and its two stem pieces (resized at a cut)
        self.stems = [n for n in OBJECTS if self.cut_task and OBJECTS[n].get("grasp") == "side"]
        m = self.model
        self.top_body = {n: m.body(f"{n}_top").id for n in self.stems}
        self.top_qadr = {n: m.joint(m.body(f"{n}_top").jntadr[0]).qposadr[0] for n in self.stems}
        self.top_vadr = {n: m.joint(m.body(f"{n}_top").jntadr[0]).dofadr[0] for n in self.stems}
        self.weld = {n: m.equality(f"{n}_weld").id for n in self.stems}
        self.stem_pieces = {
            n: [
                g
                for g in range(m.ngeom)
                if m.geom_bodyid[g] in (self.obj_body[n], self.top_body[n])
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
            ]
            for n in self.stems
        }
        self._geom_defaults = (m.geom_size.copy(), m.geom_pos.copy(), m.geom_rbound.copy(), m.geom_aabb.copy())
        # While a flower is whole its two stem pieces overlap and must not collide (an exclusion); once cut they
        # are apart and do collide, so the top cannot slide down through the base.
        self._exclude_defaults = m.exclude_signature.copy()
        self.exclude_index = {
            n: int(np.flatnonzero(m.exclude_signature == (min(b, t) << 16) + max(b, t))[0])
            for n in self.stems
            for b, t in [(self.obj_body[n], self.top_body[n])]
        }
        self.cut: set[str] = set()
        self.hold_counts: dict[str, int] = {}
        if self.plant_task:
            self._init_plant()
        self.leaves: list[list[float]] = []  # [x, y, yaw] of each leaf in use
        self.active: list[str] = []
        self.target: str = ""
        self.instruction: str = ""
        self.rest_z: dict[str, float] = {}
        self._max_steps_base = self.max_steps
        for s in self.scenarios:
            s.check(self)
            s.init(self)
            s.restore(self)

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int, target_index: int | None = None, scenario_seed: int | None = None):
        """Build the layout of `seed`. `target_index` names one of the layout's objects (0, 1, ...) as
        the target instead of the seed's own choice, which gives the same scene with another instruction.
        `scenario_seed`: draw the scenarios' variation from this seed instead of `seed` (the same layout in another
        look, as rerender.py does)."""
        rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        if getattr(self, "depth_noise", None) is not None:  # a new calibration error and noise stream per episode
            self.depth_noise.reset(seed)
        mujoco.mj_resetData(m, d)
        if getattr(self, "_arm", None) is not None:
            self._arm.reset()  # its scratch data and caches (arm.Arm.reset): an episode must not depend on the last one
        nj = self.nj
        q0 = HOME_Q + rng.normal(0, 0.03, nj)
        d.qpos[:nj] = q0
        d.qpos[nj : nj + 2] = self.robot.jaw_q(1.0)
        d.ctrl[:nj] = q0
        d.ctrl[nj] = self.robot.gripper_ctrl(1.0)
        self.grip_target = 1.0  # the gripper command in force (1 open, 0 shut)
        self.closes: list[dict] = []  # every time the jaws were commanded shut this episode: the approach (approach())
        self.grip_errors = {}

        cfg = TASKS[self.task]
        if self.plant_task:
            self.active = []
            self._reset_plant(rng)
            if self.named:
                self._name_shoot(seed, target_index)
            elif self.reason:
                self._set_reason(seed)
        else:
            self.active = list(rng.choice(cfg["pool"], size=cfg["num_objects"], replace=False))
            self.target = str(rng.choice(self.active))  # always drawn, so the layout does not depend on target_index
            if target_index is not None:
                self.target = str(self.active[target_index])
            template = cfg.get("instruction", "pick up the {label}")
            if cfg.get("phrasings") == "novel":  # its own stream: the layout and target are pick_target's
                template = NOVEL_PICK[int(np.random.default_rng([seed, 37]).integers(len(NOVEL_PICK)))]
            self.instruction = template.format(label=OBJECTS[self.target]["label"])

        placed = []
        for i, name in enumerate(OBJECTS):
            adr = self.obj_qadr[name]
            if name in self.active:
                for _ in range(200):
                    xy = np.array([rng.uniform(*SPAWN_X), rng.uniform(*SPAWN_Y)])
                    if all(np.linalg.norm(xy - p) > SPAWN_GAP for p in placed):
                        break
                placed.append(xy)
                yaw = rng.uniform(-np.pi, np.pi)
                d.qpos[adr : adr + 3] = [xy[0], xy[1], OBJECTS[name]["rest_z"] + 0.002]
                d.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            else:  # parked on the floor, far outside both camera views
                d.qpos[adr : adr + 3] = [2.0 + 0.3 * i, 2.0, -0.76 + OBJECTS[name]["rest_z"]]
                d.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
        self.swapped_with = None
        if getattr(self, "swap_positions", False) and not self.plant_task and len(self.active) > 1:
            self._swap_target(seed)
        self._place_leaves(rng, placed, cfg.get("leaves", 0))  # draws only for tasks with leaves
        if self.cut_task:  # whole flowers again: stem pieces back to their first length, welds on, tops in place
            m.geom_size[:], m.geom_pos[:], m.geom_rbound[:], m.geom_aabb[:] = self._geom_defaults
            m.exclude_signature[:] = self._exclude_defaults
            for n in self.stems:
                d.eq_active[self.weld[n]] = 1
                self._sync_top(n)
            self.cut, self.hold_counts = set(), {}
        if self.plant_task:
            self._place_shoots()
        if self.scenarios:
            self._reset_scenarios(seed if scenario_seed is None else scenario_seed)
        mujoco.mj_forward(m, d)
        for _ in range(100):  # let objects settle
            mujoco.mj_step(m, d)
        self.rest_z = {n: float(d.qpos[self.obj_qadr[n] + 2]) for n in self.active}
        self.last_action = np.concatenate([d.ctrl[:nj], [1.0]]).astype(np.float32)
        self.steps = 0
        self.lift_count = 0
        return self.get_obs()

    def _swap_target(self, seed):
        """swap_positions: the named object and one of the others (drawn from the seed's own stream, [seed, 31], so the
        layout is otherwise the seed's) trade places on the table, each keeping its own turn. The same instruction then
        needs another action in a scene that looks different: the counterpart of a demonstration (counterfactual.py)
        and the swapped-position evaluation split."""
        others = [n for n in self.active if n != self.target]
        other = str(others[int(np.random.default_rng([seed, 31]).integers(len(others)))])
        a, b = self.obj_qadr[self.target], self.obj_qadr[other]
        xy_a, xy_b = self.data.qpos[a : a + 2].copy(), self.data.qpos[b : b + 2].copy()
        self.data.qpos[a : a + 2], self.data.qpos[b : b + 2] = xy_b, xy_a
        self.swapped_with = other

    # ------------------------------------------------------------------- step
    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        nj = self.nj
        self.data.ctrl[:nj] = np.clip(action[:nj], self.ctrl_lo, self.ctrl_hi)
        was_open = self.grip_target >= 0.5
        self.grip_target = float(np.clip(action[nj], 0.0, 1.0))
        if was_open and self.grip_target < 0.5:  # the jaws commanded shut: how the hand came at what it closes on
            self.closes.append(dict(approach(self), step=self.steps))
        grip_ctrl, grip_step = self.robot.gripper_ctrl(self.grip_target), self.robot.gripper_ctrl_rate * TIMESTEP
        # pruning: the next shoot is named once the step after a cut begins (named shoots: the named one stays named;
        # reasoning tasks: the next shoot of those to cut)
        # (a scenario that gives an order sets self.targets on a pruning task as well)
        if self.plant_task and not self.named and self.target in self.cut:
            pool = self.targets if self.targets else self.active
            self.target = next((n for n in pool if n not in self.cut), self.target)
        if self.scenarios:
            self.events = set()
            self._scenario_call("before_step", action)
        for _ in range(SUBSTEPS):
            if self.plant_task:
                self._drive_turntable()
            if self.scenarios:
                self._scenario_call("substep")
            # the gripper's servo moves toward the command at its own speed (robot.Robot.gripper_ctrl_rate)
            self.data.ctrl[nj] += np.clip(grip_ctrl - self.data.ctrl[nj], -grip_step, grip_step)
            mujoco.mj_step(self.model, self.data)
            if self.plant_task:
                self._check_damage()
        self.last_action = np.concatenate([self.data.ctrl[:nj], [self.gripper_command()]]).astype(np.float32)
        self.steps += 1
        if self.scenarios:
            self._scenario_call("after_step")
        if self.plant_task:
            obs, done, info = self._plant_result()
            for s in self.scenarios:
                if s.applied:
                    done, info = s.result(self, done, info)
            return obs, done, info

        if OBJECTS[self.target].get("grasp") == "side":
            # A stem counts as taken while env.holds_stem holds; success needs HOLD_STEPS steps in a row.
            held = [n for n in self.active if self.holds_stem(n)]
            target_up = self.target in held
            if self.cut_task:
                for n in self.active:
                    self.hold_counts[n] = self.hold_counts.get(n, 0) + 1 if n in held else 0
                    if self.hold_counts[n] >= CUT_STEPS and n not in self.cut:
                        self._cut(n)
                wrong = any(n != self.target for n in self.cut)
                success = self.target in self.cut and not wrong
                done = success or wrong or self.steps >= self.max_steps
                info = dict(success=success, lifted=held, wrong_object=wrong, cut=sorted(self.cut))
                return self.get_obs(), done, info
            self.lift_count = self.lift_count + 1 if target_up else 0
            success = self.lift_count >= HOLD_STEPS
            done = success or self.steps >= self.max_steps
            info = dict(success=success, lifted=held, wrong_object=bool(held) and not target_up)
            return self.get_obs(), done, info
        lifted = self.lifted_objects()
        target_up = self.target in lifted
        self.lift_count = self.lift_count + 1 if target_up else 0
        success = self.lift_count >= HOLD_STEPS
        done = success or self.steps >= self.max_steps
        info = dict(success=success, lifted=lifted, wrong_object=bool(lifted) and not target_up)
        return self.get_obs(), done, info

    # -------------------------------------------------------------- scenarios
    def _reset_scenarios(self, seed):
        """Undo the last episode's scenario changes, then let each scenario draw this episode's variation."""
        self.flags, self.events = set(), set()
        if not self.reason:  # reasoning tasks set both per episode themselves
            self.targets = []
            self.max_steps = self._max_steps_base
        self.scenario_info = {s.name: s.reset(self, seed) for s in self.scenarios}

    def _scenario_call(self, hook, *args):
        for s in self.scenarios:
            if s.applied:
                getattr(s, hook)(self, *args)

    # ---------------------------------------------------------------- queries
    def holds_stem(self, name):
        """The gripper has closed on `name`: the gripper is commanded shut, the stem lies between the fingers and
        inside the fingertips' depth, and a finger presses on it; the gripper's centre is inside the stem's band,
        and the stem still stands (< 20 degrees). The fingers are coupled, so on a stem that cannot slide to the
        middle they stop when the first one touches it; for a cut, a stem caught between the jaws is enough."""
        d = self.data
        bodies = (self.obj_body[name], self.top_body[name]) if name in self.top_body else (self.obj_body[name],)
        touching = any(
            {self.model.geom_bodyid[d.contact[i].geom1], self.model.geom_bodyid[d.contact[i].geom2]} == {f, body}
            for i in range(d.ncon)
            for f in self.finger_bodies
            for body in bodies
        )
        lo, hi = OBJECTS[name]["band"]
        tcp = self.tcp_pos()
        R = d.site_xmat[self.tcp_id].reshape(3, 3)
        base = self.object_pos(name)
        rel = R.T @ (np.array([base[0], base[1], tcp[2]]) - tcp)  # the stem's axis at the gripper's height, hand frame
        opening = self.robot.jaw_width(self.robot.opening(d.qpos))
        between = abs(rel[1]) < opening / 2 and self._within_depth(rel[2], OBJECTS[name]["collision"][1][1][0])
        closed = self.gripper_command() < 0.5
        adr = self.obj_qadr[name]
        x, y = d.qpos[adr + 4], d.qpos[adr + 5]
        upright = 1 - 2 * (x * x + y * y) > np.cos(np.radians(20))  # the body's z axis against the world's
        return bool(touching and between and closed and lo <= tcp[2] <= hi and upright)

    def lifted_objects(self):
        return [n for n in self.active if self.object_pos(n)[2] - self.rest_z[n] > LIFT_HEIGHT]

    def object_pos(self, name):
        adr = self.obj_qadr[name]
        return self.data.qpos[adr : adr + 3].copy()

    def object_yaw(self, name):
        adr = self.obj_qadr[name]
        w, x, y, z = self.data.qpos[adr + 3 : adr + 7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def set_arm(self, q):
        """Put the arm in joint configuration `q` at rest, holding it (used to start an episode somewhere
        other than the home pose). Returns the new observation."""
        nj = self.nj
        self.data.qpos[:nj] = q
        self.data.qvel[: nj + 2] = 0
        self.data.ctrl[:nj] = q
        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.concatenate([self.data.ctrl[:nj], [self.gripper_command()]]).astype(np.float32)
        return self.get_obs()

    def _place_leaves(self, rng, placed, count):
        """Stand `count` leaves on the table, each between an object and the front camera, roughly facing it."""
        d = self.data
        self.leaves = []
        for i in range(MAX_LEAVES):
            mid = self.leaf_mocap[i]
            if i >= count:
                d.mocap_pos[mid] = [2.0 + 0.3 * i, -2.0, -0.7]
                d.mocap_quat[mid] = [1, 0, 0, 0]
                continue
            obj = placed[int(rng.integers(len(placed)))]
            to_cam = FRONT_CAMERA_XY - obj
            to_cam /= np.linalg.norm(to_cam)
            side = np.array([-to_cam[1], to_cam[0]])
            xy = obj + to_cam * rng.uniform(0.045, 0.08) + side * rng.uniform(-0.035, 0.035)
            yaw = float(np.arctan2(to_cam[1], to_cam[0]) + np.pi / 2 + rng.uniform(-0.5, 0.5))
            d.mocap_pos[mid] = [xy[0], xy[1], LEAF_HALF[2]]
            d.mocap_quat[mid] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.leaves.append([float(xy[0]), float(xy[1]), yaw])

    def move_object(self, name, xy, yaw=None):
        """Put an object down somewhere else on the table, upright and at rest: a disturbance, used to
        test how a policy copes and to record demonstrations of recovery. Yaw is kept unless given."""
        adr, vadr = self.obj_qadr[name], self.obj_vadr[name]
        if yaw is None:
            yaw = self.object_yaw(name)
        self.data.qpos[adr : adr + 2] = xy
        self.data.qpos[adr + 2] = self.rest_z[name] + 0.002
        self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qvel[vadr : vadr + 6] = 0
        if name in self.top_body and name not in self.cut:
            self._sync_top(name)
        mujoco.mj_forward(self.model, self.data)

    def _sync_top(self, name):
        """Put a flower's top part back on its base (same pose, at rest)."""
        adr, top = self.obj_qadr[name], self.top_qadr[name]
        self.data.qpos[top : top + 7] = self.data.qpos[adr : adr + 7]
        self.data.qvel[self.top_vadr[name] : self.top_vadr[name] + 6] = 0

    def _cut(self, name):
        """Cut a stem where the jaws are: the base keeps the stem below, the top part keeps the stem above and
        is let go (its weld is switched off)."""
        m = self.model
        lo, hi = OBJECTS[name]["band"]
        z = float(np.clip(self.tcp_pos()[2], lo, hi) - self.object_pos(name)[2])  # in the flower's frame
        for g in self.stem_pieces[name]:
            radius, half, centre = m.geom_size[g][0], m.geom_size[g][1], m.geom_pos[g][2]
            # collision capsules end CUT_GAP from the cut including their rounded caps, so the pieces never overlap;
            # the visible stem keeps a thin gap
            end = CUT_GAP + radius if m.geom_contype[g] or m.geom_conaffinity[g] else 0.002
            if m.geom_bodyid[g] == self.obj_body[name]:
                bottom, top = centre - half, z - end
            else:
                bottom, top = z + end, centre + half
            half = max((top - bottom) / 2, 0.001)
            m.geom_size[g][1], m.geom_pos[g][2] = half, (top + bottom) / 2
            m.geom_rbound[g] = radius + half
            m.geom_aabb[g] = [0, 0, 0, radius, radius, half + radius]
        self.data.eq_active[self.weld[name]] = 0
        # the pieces collide from now on: point the exclusion at a body pair that does not exist (body 65535),
        # keeping the list sorted for MuJoCo's lookup
        i = self.exclude_index[name]
        m.exclude_signature[i] = (m.exclude_signature[i] >> 16 << 16) + 0xFFFF
        self.cut.add(name)
        mujoco.mj_forward(m, self.data)

    # ---------------------------------------------------------------- pruning
    def _init_plant(self):
        m = self.model
        self.stand_body, self.plant_body = m.body("stand").id, m.body("plant").id
        self.plate_qadr = m.joint("plate_hinge").qposadr[0]
        self.plate_vadr = m.joint("plate_hinge").dofadr[0]
        self.button_qadr = {n: m.joint(f"button_{n}").qposadr[0] for n in BUTTONS}
        self.turntable = m.actuator("turntable").id
        self.petals_geom, self.stem_geom = m.geom("flower_petals").id, m.geom("stem_col").id
        self.flower_geom = m.geom("flower_col").id
        root = m.body(self.robot.root).id
        self.robot_bodies = np.array([b for b in range(m.nbody) if m.body_rootid[b] == root])
        self.shoot_names = [f"shoot{k}" for k in range(MAX_SHOOTS)]
        for n in self.shoot_names:
            body = m.body(n)
            self.obj_qadr[n] = m.joint(body.jntadr[0]).qposadr[0]
            self.obj_vadr[n] = m.joint(body.jntadr[0]).dofadr[0]
            self.obj_body[n] = body.id
        self.stub_geoms = {
            n: (m.geom(f"stub{k}_col").id, m.geom(f"stub{k}_vis").id) for k, n in enumerate(self.shoot_names)
        }
        self.outer_geoms = {n: (m.geom(f"{n}_col").id, m.geom(f"{n}_vis").id) for n in self.shoot_names}
        self.leaf_geoms = {
            n: [(m.geom(f"{n}_leaf{j}").id, m.geom(f"{n}_leaf{j}_col").id) for j in range(2)] for n in self.shoot_names
        }
        self.shoot_weld = {n: m.equality(f"{n}_weld").id for n in self.shoot_names}
        # park_reset: each shoot's outer part and leaves as built, to put an unused shoot back to
        self._shoot_built = {}
        for n in self.shoot_names:
            geoms = [*self.outer_geoms[n], *(g for pair in self.leaf_geoms[n] for g in pair)]
            fields = ("geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb", "geom_group", "geom_contype")
            self._shoot_built[n] = dict(
                geoms=geoms,
                arrays={f: getattr(m, f)[geoms].copy() for f in (*fields, "geom_conaffinity")},
                ipos=m.body_ipos[self.obj_body[n]].copy(),
                eq=m.eq_data[self.shoot_weld[n]].copy(),
            )
        # the card of the reasoning tasks (only in models built with it): collision box, coloured face, brown back
        self.label_geoms = [m.geom(f"label_{p}").id for p in ("col", "face", "back")] if self.reason else []
        if self.label_geoms:
            m.geom_sameframe[self.label_geoms] = 0
        # Geoms moved per episode: the compiler marks a geom placed at its body's frame as "same frame" and the
        # kinematics then ignores its geom_pos; likewise a body's inertial frame. Clear those marks.
        for n in self.shoot_names:
            moved = [*self.stub_geoms[n], *self.outer_geoms[n], *(g for pair in self.leaf_geoms[n] for g in pair)]
            m.geom_sameframe[moved] = 0
            m.body_sameframe[self.obj_body[n]] = 0
        plant = self.plant_body
        self._shoot_exclusion = {
            n: (min(plant, self.obj_body[n]) << 16) + max(plant, self.obj_body[n]) for n in self.shoot_names
        }
        self._fixed_exclusions = [s for s in m.exclude_signature if s not in self._shoot_exclusion.values()]
        assert len(self._fixed_exclusions) + MAX_SHOOTS == m.nexclude
        self.shoots: dict[str, dict] = {}  # per episode: shoot geometry in the plant frame
        self.stem_h = STEM_H  # the main stem's length (a scenario may grow a taller or shorter plant: heights)
        self.damaged: str | None = None
        self.stem_hold = 0
        self.max_stem_push = 0.0  # largest summed normal force of the robot on the main stem this episode (N)
        self.step_stem_push = 0.0  # the same, within the current control step

    def _reset_plant(self, rng):
        """Draw this episode's stand position, plate angle, flower colour and shoots (geometry only; the outer parts
        are put in place by _place_shoots once the plate's pose is known)."""
        m, d = self.model, self.data
        cfg = TASKS[self.task]
        m.body_pos[self.stand_body][:2] = np.array(STAND_XY) + rng.uniform(-STAND_JITTER, STAND_JITTER, 2)
        theta = rng.uniform(-np.pi, np.pi)
        d.qpos[self.plate_qadr] = theta
        self.flower_colour, rgba = FLOWER_COLOURS[int(rng.integers(len(FLOWER_COLOURS)))]
        m.geom_rgba[self.petals_geom] = rgba
        n = int(rng.integers(cfg["shoots"][0], cfg["shoots"][1] + 1))
        # uniform over the spacings allowed: sorted draws on a shortened range, then spread by the least gap
        free = SHOOT_HEIGHTS[1] - SHOOT_HEIGHTS[0] - (n - 1) * SHOOT_GAP
        heights = SHOOT_HEIGHTS[0] + np.sort(rng.uniform(0, free, n)) + SHOOT_GAP * np.arange(n)
        for _ in range(1000):  # seen from above, in the world
            if cfg.get("facing"):
                azimuths = REACH_AZIMUTH + rng.uniform(-FACING_SPREAD, FACING_SPREAD, n)
            else:
                azimuths = rng.uniform(-np.pi, np.pi, n)
            gaps = [abs(_wrap_angle(a - b)) for i, a in enumerate(azimuths) for b in azimuths[i + 1 :]]
            if min(gaps, default=np.pi) >= SHOOT_SPREAD:
                break
        self.shoots = {}
        for k, name in enumerate(self.shoot_names):
            if k >= n:
                self._park_shoot(name)
                continue
            a, e = azimuths[k] - theta, rng.uniform(*SHOOT_ELEVATION)
            direction = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            shoot = dict(
                origin=np.array([0.0, 0.0, STEM_BASE + heights[k]]),
                dir=direction,
                frame=_shoot_frame(direction),
                length=float(rng.uniform(*SHOOT_LENGTH)),
            )
            self.shoots[name] = shoot
            self._shape_shoot(name, SHOOT_SPLIT, SHOOT_SPLIT)
            count = int(rng.integers(1, 3))
            yaws = [rng.uniform(-0.25, 0.25)] if count == 1 else [s * rng.uniform(0.5, 0.85) for s in (-1, 1)]
            tip = shoot["length"] - CUT_MID
            base = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=float)  # leaf blade along the shoot, face up
            for j, (vis, col) in enumerate(self.leaf_geoms[name]):
                used = j < count
                m.geom_group[vis] = 2 if used else 3
                m.geom_contype[col], m.geom_conaffinity[col] = (2, 1) if used else (0, 0)
                if not used:
                    if self.park_reset:  # an unused leaf back as built too (it is not drawn and does not collide,
                        self._unpark_leaf(name, j)  # but where it is still changes how contacts are found)
                    continue
                R = base @ _rot("z", yaws[j]) @ _rot("y", rng.uniform(0.25, 0.5)) @ _rot("x", rng.uniform(-0.25, 0.25))
                self._pose_leaf(vis, col, np.array([0.0, 0.0, tip - 0.001]), R)
            # The weld: anchored at the outer part's origin (CUT_MID out along the shoot, given in the plant's frame),
            # where the outer part's own origin must stay; its orientation relative to the plant is the shoot's frame.
            # (Anchored at the plant's origin, 25 cm away, a small angular give of the weld moved the shoot by mm.)
            data = m.eq_data[self.shoot_weld[name]]
            data[:3], data[3:6], data[6:10] = shoot["origin"] + direction * CUT_MID, 0, _quat(shoot["frame"].T)
        self.active = [n for n in self.shoot_names if n in self.shoots]  # from the lowest shoot up
        self.target = self.active[0]
        self.instruction = cfg.get("instruction", "")  # named shoots: set by _name_shoot
        self.cut, self.hold_counts = set(), {}
        self.damaged, self.stem_hold, self.max_stem_push, self.step_stem_push = None, 0, 0.0, 0.0
        d.ctrl[self.turntable] = 0.0
        self._set_exclusions()

    def _pose_leaf(self, vis, col, pos, R):
        """A leaf at the shoot's tip: the blade's mesh frame (petiole at its origin, blade along +x, upper side +z) at
        (pos, R) in the outer part's frame, and its collision box along the blade.

        MuJoCo's compiler moves a mesh's frame to its centre of mass and principal axes (mesh_pos, mesh_quat), so a
        geom whose mesh frame should be at (pos, R) needs geom_pos = pos + R @ mesh_pos, geom_quat = R * mesh_quat.
        Without `leaf_fix` the pose is written as it was before that was noticed: the blade is then drawn centred on
        the tip and turned on its side, up to 6 cm from its collision box."""
        m = self.model
        if self.leaf_fix:
            mid = m.geom_dataid[vis]
            Rm = np.zeros(9)
            mujoco.mju_quat2Mat(Rm, m.mesh_quat[mid])
            m.geom_pos[vis], m.geom_quat[vis] = pos + R @ m.mesh_pos[mid], _quat(R @ Rm.reshape(3, 3))
        else:
            m.geom_pos[vis], m.geom_quat[vis] = pos, _quat(R)
        m.geom_pos[col], m.geom_quat[col] = pos + R @ np.array(_s(0.028, 0, 0.002)), _quat(R)

    def _name_shoot(self, seed, target_index=None):
        """Named shoots: choose the shoot to cut and phrase the instruction, from a stream of their own, so that the
        plant is the one `prune` draws for `seed`, and prune_named and prune_named_heldout name the same shoot.
        `target_index` (0 = the lowest shoot, taken modulo the number of shoots) names a given shoot instead."""
        rng = np.random.default_rng([seed, 29])
        count = len(self.active)  # from the lowest shoot up
        index = int(rng.integers(count))  # always drawn, so the phrasing does not depend on target_index
        if target_index is not None:
            index = target_index % count
        self.target = self.active[index]
        self.target_label = phrasings.position_name(index, count)
        self.instruction, self.phrasing_kind = phrasings.sample(self.target_label, self.named, rng)

    def _set_reason(self, seed):
        """Reasoning tasks: the kind (reason_mix: drawn), the instruction, the shoots to cut and, for the hidden kind,
        the card's colour and the way it faces. Drawn from a stream of their own, so that the plant is the one `prune`
        draws for `seed`."""
        rng = np.random.default_rng([seed, 31])
        kind, split = self.reason
        if kind == "mix":
            kind = reasoning.KINDS[int(rng.integers(len(reasoning.KINDS)))]
        task = reasoning.draw(kind, split, len(self.active), self.flower_colour, rng)  # self.active: lowest first
        self.reason_task, self.reason_kind = task, kind
        self.targets = [self.active[i] for i in task.targets]
        self.target = self.targets[0]
        self.target_label = ",".join(task.target_positions)
        self.instruction, self.phrasing_kind = task.instruction, task.phrasing
        self.label_colour = task.params.get("label")
        self.label_azimuth = float(rng.uniform(-np.pi, np.pi)) if self.label_colour else 0.0
        self._place_label()
        if self._max_steps_given is None:
            self.max_steps = int(reasoning.MAX_STEPS[kind] * EPISODE_SCALE)

    def _place_label(self):
        """The card, facing `label_azimuth` (plant frame), or parked inside the pot (hidden, not colliding)."""
        m = self.model
        col, face, back = self.label_geoms
        if self.label_colour is None:
            for g in self.label_geoms:
                m.geom_pos[g], m.geom_quat[g] = [0.0, 0.0, 0.02], [1, 0, 0, 0]
            m.geom_group[[face, back]] = 3
            m.geom_contype[col] = m.geom_conaffinity[col] = 0
            return
        a = self.label_azimuth
        out, q = np.array([np.cos(a), np.sin(a), 0.0]), _quat(_rot("z", a))
        for g, r in ((col, LABEL_RADIUS), (face, LABEL_RADIUS + 0.0009), (back, LABEL_RADIUS - 0.0009)):
            m.geom_pos[g], m.geom_quat[g] = out * r + [0, 0, LABEL_Z], q
        m.geom_rgba[face] = LABEL_RGBA[self.label_colour]
        m.geom_group[[face, back]] = 2
        m.geom_contype[col], m.geom_conaffinity[col] = 1, 3

    def camera_azimuth(self):
        """Direction from the plant's axis to the front camera, seen from above (radians)."""
        base = self.data.xpos[self.stand_body]
        return float(np.arctan2(FRONT_CAMERA_XY[1] - base[1], FRONT_CAMERA_XY[0] - base[0]))

    def label_turn_needed(self):
        """Hidden kind: the turn of the plate (radians, + counter-clockwise) that turns the card to the front camera."""
        return float(_wrap_angle(self.camera_azimuth() - (self.label_azimuth + self.plate_angle())))

    def label_visible(self):
        """Hidden kind: the card faces within LABEL_VIEW of the front camera (False when there is no card)."""
        return self.label_colour is not None and abs(self.label_turn_needed()) < LABEL_VIEW

    def label_hidden_at_reach(self, name=None):
        """Hidden kind: would the card be out of view once shoot `name` (default: the first to cut) points at the
        robot? Turning the plant to read the card and then to bring the shoot round leaves the card where this says;
        when it is out of view a policy that does not remember what it read has nothing to go on."""
        if self.label_colour is None:
            return False
        name = name or self.targets[0]
        turn = _wrap_angle(REACH_AZIMUTH - self.shoot_azimuth(name))
        return abs(_wrap_angle(self.label_turn_needed() - turn)) >= LABEL_VIEW

    def plate_speed(self):
        return float(self.data.qvel[self.plate_vadr])

    def _place_shoots(self):
        """Outer parts on their stubs (welded, at rest), at the plant's pose for this episode."""
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        Rp, pp = d.xmat[self.plant_body].reshape(3, 3), d.xpos[self.plant_body]
        for name, shoot in self.shoots.items():
            adr, vadr = self.obj_qadr[name], self.obj_vadr[name]
            d.qpos[adr : adr + 3] = pp + Rp @ (shoot["origin"] + shoot["dir"] * CUT_MID)
            d.qpos[adr + 3 : adr + 7] = _quat(Rp @ shoot["frame"])
            d.qvel[vadr : vadr + 6] = 0
            d.eq_active[self.shoot_weld[name]] = 1

    def _park_shoot(self, name):
        m, d = self.model, self.data
        k = self.shoot_names.index(name)
        adr, vadr = self.obj_qadr[name], self.obj_vadr[name]
        d.qpos[adr : adr + 7] = [2.0 + 0.3 * k, -2.5, -0.75, 1, 0, 0, 0]
        d.qvel[vadr : vadr + 6] = 0
        d.eq_active[self.shoot_weld[name]] = 0
        for g in self.stub_geoms[name]:  # a tiny stub hidden inside the main stem
            self._set_capsule(g, [0, 0, STEM_BASE + 0.05], np.eye(3), 0.001)
        m.geom_group[self.stub_geoms[name][1]] = 3
        if self.park_reset:
            # Without this the parked outer part keeps the last episode's shape, centre of mass and leaves (whose
            # collision boxes may still be live) on the floor, which changes the contacts and the solver a little, and
            # the next episodes' physics drifts apart from what a fresh environment gives within a few hundred steps.
            built = self._shoot_built[name]
            for f, values in built["arrays"].items():
                getattr(m, f)[built["geoms"]] = values
            m.body_ipos[self.obj_body[name]] = built["ipos"]
            m.eq_data[self.shoot_weld[name]] = built["eq"]

    def _unpark_leaf(self, name, j):
        """park_reset: leaf j of a shoot back to its pose as built."""
        built = self._shoot_built[name]
        for g in self.leaf_geoms[name][j]:
            i = built["geoms"].index(g)
            for f in ("geom_pos", "geom_quat"):
                getattr(self.model, f)[g] = built["arrays"][f][i]

    def _set_capsule(self, g, centre, R, half):
        m = self.model
        m.geom_pos[g], m.geom_quat[g] = centre, _quat(R)
        m.geom_size[g][:2] = SHOOT_R, half
        m.geom_rbound[g] = SHOOT_R + half
        m.geom_aabb[g] = [0, 0, 0, SHOOT_R, SHOOT_R, half + SHOOT_R]

    def _shape_shoot(self, name, stub_end, outer_start):
        """The stub along the shoot from the stem's axis to `stub_end`, the outer part from `outer_start` to the tip
        (distances along the shoot's axis; the capsules' rounded caps reach SHOOT_R beyond)."""
        shoot = self.shoots[name]
        o, d, F, length = shoot["origin"], shoot["dir"], shoot["frame"], shoot["length"]
        for g in self.stub_geoms[name]:
            self._set_capsule(g, o + d * stub_end / 2, F, stub_end / 2)
        self.model.geom_group[self.stub_geoms[name][1]] = 2
        centre = (outer_start + length) / 2 - CUT_MID
        for g in self.outer_geoms[name]:
            self._set_capsule(g, [0, 0, centre], np.eye(3), (length - outer_start) / 2)
        self.model.body_ipos[self.obj_body[name]] = [0, 0, centre]

    def _set_exclusions(self):
        """The plant and an attached outer part overlap where they meet and must not collide; a cut or unused shoot
        has no exclusion (its slot points at a body pair that does not exist). MuJoCo looks pairs up by bisection,
        so the list stays sorted."""
        attached = {n for n in self.shoots if n not in self.cut}
        signatures = list(self._fixed_exclusions) + [
            self._shoot_exclusion[n] if n in attached else 0x7FFFFFFF for n in self.shoot_names
        ]
        self.model.exclude_signature[:] = np.sort(np.array(signatures, dtype=self.model.exclude_signature.dtype))

    def plate_angle(self):
        return float(self.data.qpos[self.plate_qadr])

    def button_travel(self, name):
        """How far (metres) a button is pushed down."""
        return float(-self.data.qpos[self.button_qadr[name]])

    def button_top(self, name):
        """World position of the centre of a button's cap top, at rest."""
        (bx, by), _ = BUTTONS[name]
        base = self.data.xpos[self.stand_body]
        return np.array([base[0] + bx, base[1] + by, base[2] + BUTTON_Z + BUTTON_H])

    def _drive_turntable(self):
        """The motor turns the plate at TURN_SPEED while exactly one button is held down past PRESS_TRAVEL."""
        turn = sum(sign for name, (_, sign) in BUTTONS.items() if self.button_travel(name) > PRESS_TRAVEL)
        self.data.ctrl[self.turntable] = TURN_SPEED * turn

    def stem_axis(self):
        """World position of the main stem's base and its (unit) direction."""
        R, p = self.data.xmat[self.plant_body].reshape(3, 3), self.data.xpos[self.plant_body]
        return p + R @ [0, 0, STEM_BASE], R[:, 2].copy()

    def shoot_axis(self, name):
        """World position where a shoot leaves the main stem's axis and its (unit) direction, as grown."""
        shoot = self.shoots[name]
        R, p = self.data.xmat[self.plant_body].reshape(3, 3), self.data.xpos[self.plant_body]
        return p + R @ shoot["origin"], R @ shoot["dir"]

    def shoot_azimuth(self, name):
        """World direction a shoot points to, seen from above (radians)."""
        _, d = self.shoot_axis(name)
        return float(np.arctan2(d[1], d[0]))

    def _segment_held(self, bodies, a, d, s_range, both=False, radius=SHOOT_R):
        """The jaws hold a stem segment (axis from `a` along unit `d`, `radius` thick): the gripper is commanded shut,
        the axis passes between the jaws within the pads' depth at a point s in `s_range` along it, the segment crosses
        the jaws (not along the closing axis), and a jaw pad touches one of `bodies` (`both`: each of the two pads
        does: a grip)."""
        d_ = self.data
        if self.gripper_command() >= 0.5:
            return False
        tcp = self.tcp_pos()
        R = d_.site_xmat[self.tcp_id].reshape(3, 3)
        s = float((tcp - a) @ d)
        if not s_range[0] <= s <= s_range[1]:
            return False
        rel = R.T @ (a + s * d - tcp)
        width = self.robot.jaw_width(self.robot.opening(d_.qpos))
        if abs(rel[1]) >= width / 2 or not self._within_depth(rel[2], radius) or abs(d @ R[:, 1]) > np.cos(np.radians(45)):
            return False
        touching = self.pads_touching(bodies)
        return len(touching) == 2 if both else bool(touching)

    def pads_touching(self, bodies):
        """The jaw pads (finger bodies) that touch any of `bodies` now."""
        d_ = self.data
        n = d_.ncon
        b1 = self.model.geom_bodyid[d_.contact.geom1[:n]]
        b2 = self.model.geom_bodyid[d_.contact.geom2[:n]]
        return {
            f
            for f in self.finger_bodies
            if np.any((b1 == f) & np.isin(b2, bodies)) or np.any((b2 == f) & np.isin(b1, bodies))
        }

    def _within_depth(self, depth, radius):
        """Is something `radius` thick, `depth` along the tool axis from the tcp, within the jaw pads' reach along it?
        (The Panda: 15 mm either way, its fingertips' pads; the AR4: the pads' extent, from the model.)"""
        lo, hi = self.robot.pad_depth
        return lo - radius < depth < hi + radius

    def gripper_command(self):
        """The gripper command (1 open, 0 shut) in force: the last action's (the servo may still be on its way)."""
        return self.grip_target

    @property
    def gripped(self):
        """The shoots gripped (and pinched off) this episode: env.cut under its user-facing name."""
        return self.cut

    def holds_shoot(self, name):
        """A grip of shoot `name`: shut on it inside its grip zone, both pads on it."""
        a, d = self.shoot_axis(name)
        return self._segment_held([self.obj_body[name]], a, d, CUT_ZONE, both=True)

    def holds_main_stem(self):
        a, d = self.stem_axis()
        return self._segment_held([self.plant_body], a, d, (0.0, self.stem_h), radius=STEM_R)

    def _check_damage(self):
        """After every physics step: the robot touching the flower head damages the plant at once; the normal force
        the robot presses on the main stem with (summed over its contacts) is recorded for _plant_result."""
        m, d = self.model, self.data
        n = d.ncon
        if n == 0:
            return
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        robot1, robot2 = np.isin(m.geom_bodyid[g1], self.robot_bodies), np.isin(m.geom_bodyid[g2], self.robot_bodies)
        other = np.where(robot1, g2, np.where(robot2, g1, -1))
        if np.any(other == self.flower_geom) and self.damaged is None:
            self.damaged = "flower touched"
        push = 0.0
        force = np.zeros(6)
        for i in np.flatnonzero(other == self.stem_geom):
            mujoco.mj_contactForce(m, d, int(i), force)
            push += force[0]
        self.max_stem_push = max(self.max_stem_push, push)
        self.step_stem_push = max(self.step_stem_push, push)

    def _cut_shoot(self, name):
        """Cut a shoot where the jaws are: the stub keeps the shoot up to the cut, the outer part the rest, and the
        outer part is let go (its weld is switched off, it collides with the plant from now on)."""
        a, d = self.shoot_axis(name)
        s = float(np.clip((self.tcp_pos() - a) @ d, *CUT_ZONE))
        end = CUT_GAP + SHOOT_R  # the capsules' caps end CUT_GAP from the cut, so the pieces never overlap
        self.shoots[name]["cut_s"] = s
        # where the jaws were, before the piece comes free, and how the hand came at it (approach)
        self.grip_errors[name] = dict(grip_error(self, name), **approach(self))
        self._shape_shoot(name, s - end, s + end)
        self.data.eq_active[self.shoot_weld[name]] = 0
        self.cut.add(name)
        self._set_exclusions()
        mujoco.mj_forward(self.model, self.data)

    def _plant_result(self):
        held = [n for n in self.active if n not in self.cut and self.holds_shoot(n)]
        stem_held = self.holds_main_stem()
        # Pressing on the main stem with more than STEM_PUSH_LIMIT newtons during this control step damages it, unless
        # the stem is between the shut jaws: that is a cut of the main stem, counted below after CUT_STEPS steps.
        if self.step_stem_push > STEM_PUSH_LIMIT and not stem_held and self.damaged is None:
            self.damaged = "main stem pushed"
        self.step_stem_push = 0.0
        for n in self.active:
            self.hold_counts[n] = self.hold_counts.get(n, 0) + 1 if n in held else 0
            if self.hold_counts[n] >= CUT_STEPS and n not in self.cut:
                self._cut_shoot(n)
        self.stem_hold = self.stem_hold + 1 if stem_held else 0
        if self.stem_hold >= CUT_STEPS and self.damaged is None:
            self.damaged = "main stem cut"
        if self.reason:  # cut exactly the shoots meant, in any order; any other cut ends the episode (wrong_object)
            wrong = sorted(n for n in self.cut if n not in self.targets)
            success = self.damaged is None and all(n in self.cut for n in self.targets) and not wrong
            done = success or bool(wrong) or self.damaged is not None or self.steps >= self.max_steps
            info = dict(
                success=success,
                lifted=held + (["stem"] if stem_held else []),
                wrong_object=bool(wrong),
                gripped=sorted(self.cut),
                damaged=self.damaged,
                wrong_shoots=wrong,
            )
            return self.get_obs(), done, info
        if self.named:  # only the named shoot may be cut; any other cut ends the episode (wrong_object)
            wrong = sorted(n for n in self.cut if n != self.target)
            success = self.damaged is None and self.target in self.cut and not wrong
            done = success or bool(wrong) or self.damaged is not None or self.steps >= self.max_steps
            info = dict(
                success=success,
                lifted=held + (["stem"] if stem_held else []),
                wrong_object=bool(wrong),
                gripped=sorted(self.cut),
                damaged=self.damaged,
                wrong_shoots=wrong,
            )
            return self.get_obs(), done, info
        success = self.damaged is None and len(self.cut) == len(self.active)
        done = success or self.damaged is not None or self.steps >= self.max_steps
        info = dict(
            success=success,
            lifted=held + (["stem"] if stem_held else []),
            wrong_object=self.damaged is not None,
            gripped=sorted(self.cut),
            damaged=self.damaged,
        )
        return self.get_obs(), done, info

    def on_table(self, name):
        """Is the object still resting at table height (not lifted, not carried)?"""
        return bool(self.object_pos(name)[2] - self.rest_z[name] < 0.01)

    def tcp_pos(self):
        return self.data.site_xpos[self.tcp_id].copy()

    def tcp_yaw(self):
        """World yaw of the finger closing axis (the tcp site's y axis)."""
        R = self.data.site_xmat[self.tcp_id].reshape(3, 3)
        return float(np.arctan2(R[1, 1], R[0, 1]))

    def state(self):
        d = self.data
        return np.concatenate([d.qpos[: self.nj], [self.robot.opening(d.qpos)]]).astype(np.float32)

    def render(self, camera: str, size: int | None = None):
        if size is not None and size != self.image_size:
            with mujoco.Renderer(self.model, size, size) as r:
                r.update_scene(self.data, camera=camera)
                return r.render().copy()
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def get_obs(self):
        obs = {cam: self.render(cam) for cam in self.camera_names}
        for s in self.scenarios:
            if s.applied:
                obs = {cam: s.image(self, cam, img) for cam, img in obs.items()}
        obs["state"] = self.state()
        if getattr(self, "points_enabled", False):  # depth-lifted patches (depth.py), for a policy with 4D positions
            if getattr(self, "_patch_points", None) is None:
                from .depth import PatchPoints

                self._patch_points = PatchPoints(self.model, self.image_size)
            # a stereo camera's errors on the depth (depth_noise.DepthNoise, eval.py --depth_noise; reset per episode)
            self._patch_points.noise = getattr(self, "depth_noise", None)
            for cam in self.camera_names:
                # a scenario that draws something the simulator does not (scenarios_room: a generated room) gives the
                # depth of what it drew
                depth = next(
                    (s.points_depth[cam] for s in self.scenarios if s.applied and cam in getattr(s, "points_depth", {})),
                    None,
                )
                points = self._patch_points(self.data, cam) if depth is None else self._patch_points.lift(self.data, cam, depth)
                if cam in getattr(self, "points_off", ()):  # eval.py --points_off: this camera's depth is missing
                    points = np.zeros_like(points)
                obs[f"points_{cam}"] = points.reshape(-1)
        return obs

    def close(self):
        self.renderer.close()
        if getattr(self, "_patch_points", None) is not None:
            self._patch_points.close()


def grip_error(env, name) -> dict:
    """Where the jaws' centre is against the intended grip point of shoot `name` (on its axis as grown, CUT_MID out from
    the main stem's axis), in mm: in all (error_mm); along the shoot (along_mm, + outward); across it, split into height
    (z_mm: at right angles to the shoot in its vertical plane, + up) and lateral (lat_mm: level and at right angles to
    it); and the same offset in the hand's frame: along the closing jaws (jaws_mm), across them (side_mm) and the way
    the hand points (depth_mm)."""
    a, d = env.shoot_axis(name)
    v = env.tcp_pos() - (a + d * CUT_MID)
    along = float(v @ d)
    across = v - along * d
    b1 = np.cross(d, [0.0, 0.0, 1.0])
    b1 = b1 / np.linalg.norm(b1) if np.linalg.norm(b1) > 1e-6 else np.array([0.0, 1.0, 0.0])
    b2 = np.cross(b1, d)
    b2 /= np.linalg.norm(b2)
    h = env.data.site_xmat[env.tcp_id].reshape(3, 3).T @ across

    def mm(x):
        return round(1000 * float(x), 1)

    return dict(
        error_mm=mm(np.linalg.norm(v)),
        along_mm=mm(along),
        z_mm=mm(across @ b2),
        lat_mm=mm(across @ b1),
        jaws_mm=mm(h[1]),
        side_mm=mm(h[0]),
        depth_mm=mm(h[2]),
    )


APPROACH_BINS = ("top", "tilted", "side", "below")


def approach(env) -> dict:
    """How the hand is turned now, in bins a report can count (the AR4's full range of grip approaches):
    `bin` by the angle of the tool's axis from pointing straight down (`tilt_deg`): top (under 20 degrees), tilted
    (20 to 70), side (70 to 110: level), below (over 110: pointing up, the hand under its target); `flip` the wrist's
    branch (joint 5's sign: the same hand reached with the wrist bent either way); `roll_deg` the jaws' closing axis
    about the tool's axis (0 to 180: the jaws are alike), against the vertical plane through the tool's axis, or for a
    hand pointing straight down against the robot's x axis, binned in 45-degree steps (`roll_bin`)."""
    R = env.data.site_xmat[env.tcp_id].reshape(3, 3)
    z, y = R[:, 2], R[:, 1]
    tilt = float(np.degrees(np.arccos(np.clip(-z[2], -1.0, 1.0))))
    b = "top" if tilt < 20 else "tilted" if tilt < 70 else "side" if tilt <= 110 else "below"
    up = np.array([0.0, 0.0, 1.0])
    ref = up - (up @ z) * z
    if np.linalg.norm(ref) < 1e-3:
        ref = np.array([1.0, 0.0, 0.0]) - z[0] * z
    ref /= np.linalg.norm(ref)
    other = np.cross(z, ref)
    roll = float(np.degrees(np.arctan2(y @ other, y @ ref))) % 180.0
    flip = "wrist+" if env.data.qpos[min(4, env.nj - 1)] >= 0 else "wrist-"
    return dict(bin=b, tilt_deg=round(tilt, 1), flip=flip, roll_deg=round(roll, 1), roll_bin=int(roll // 45) * 45)
