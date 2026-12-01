"""The robot the environment loads: which MuJoCo model, its joints, its gripper, its home pose and its tool frame.

Two kinds, chosen per process with the environment variable PICKUP_ARM:

  ar4    (default) the Annin AR4 MK3 with its two-jaw servo gripper: six joints and the gripper, a 7-D action.
  panda  the Franka Panda of mujoco_menagerie and its parallel gripper (the arm of everything before the AR4 port):
         seven joints and the gripper, an 8-D action.

PICKUP_ARM_XML names the model file (default: the real AR4's calibrated model, assets/ar4_calibrated/ar4.xml, in the
arm's firmware joint frame; the upstream stand-in, assets/third_party/annin_ar4/ar4.xml, in the URDF's frame; or the
menagerie Panda). An AR4 model must have joints joint_1 .. joint_6 with position actuators, a position actuator named
`gripper` on the first jaw's slide joint (the second jaw coupled to it), jaw pads named left_jaw_pad and right_jaw_pad,
a `tcp` site between the fingertips (tool +z out of the gripper), a `wrist` camera and a keyframe named `home`. Its
joint limits, home pose and gripper travel are read from the model, never copied into this code.

What the rest of the code sees, the same for both kinds:

  - the action: the joint targets, then one gripper value in 0..1, 1 = jaws fully open, 0 = shut (for the AR4 the
    model's gripper actuator runs the other way, 0 = open; `gripper_ctrl` maps it);
  - the state: the joint angles, then the jaws' opening as a fraction of their travel (1 = fully open);
  - the tool frame: a site whose z axis points out of the gripper and whose y axis is the jaws' closing axis (the
    Panda's `tcp`; for the AR4 a site `grip` added at the model's `tcp`, turned so that its y axis is the jaw joint's
    axis);
  - the world: the robot's base frame, the base at the origin on the table (z = 0), the work area in front of it along
    +x (for the AR4, where joint 1 at zero points the arm: square to the base's front). The home pose may point
    elsewhere (the real AR4's points to the side, clear of the work area); episodes start there or at random starts.
"""

import os
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
PANDA_XML = ASSETS / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"
AR4_XML = ASSETS / "ar4_calibrated" / "ar4.xml"  # the real arm's calibrated model (firmware joint frame)
AR4_STANDIN_XML = ASSETS / "third_party" / "annin_ar4" / "ar4.xml"  # the URDF transcription (not a real arm's frame)

ARM_KIND = os.environ.get("PICKUP_ARM", "ar4").strip().lower()
if ARM_KIND not in ("ar4", "panda"):
    raise ValueError(f"PICKUP_ARM={ARM_KIND!r}: choose ar4 or panda")
ARM_XML = Path(os.environ.get("PICKUP_ARM_XML") or (AR4_XML if ARM_KIND == "ar4" else PANDA_XML))

PANDA_HOME = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
AR4_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
AR4_PADS = ("left_jaw_pad", "right_jaw_pad")
AR4_JAWS = ("left_jaw", "right_jaw")
NOSLIP_ITERATIONS = 4
from .rig import GRIPPER_CLOSE_S  # noqa: E402  (seconds from open to shut: assumed, rig.py)


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(-1))
    return q


def _home_from_spec(spec):
    """The keyframe `home`'s arm joints (radians), and the spec with every keyframe removed (the environment adds
    bodies, which a keyframe written for the bare arm would no longer fit)."""
    keys = {k.name: np.array(k.qpos, dtype=float) for k in spec.keys}
    if "home" not in keys:
        raise ValueError(
            f"{ARM_XML}: no keyframe named 'home'. The AR4 model must carry the arm's home pose as "
            '<keyframe><key name="home" qpos="..."/></keyframe> (joint_1 .. joint_6 first, radians).'
        )
    for k in list(spec.keys):
        spec.delete(k)
    return keys["home"][: len(AR4_JOINTS)]


@lru_cache(maxsize=1)
def _ar4_layout():
    """What the bare AR4 model says, worked out once per process: the home pose; the base's turn about z that puts
    the gripper at home on the +x axis; the grip site's frame on the tcp's body (y along the jaw joint's axis)."""
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    home = _home_from_spec(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    for i, n in enumerate(AR4_JOINTS):
        d.qpos[m.joint(n).qposadr[0]] = home[i]
    mujoco.mj_kinematics(m, d)
    tcp = m.site("tcp").id
    # the jaw's closing axis in the tcp site's frame
    jaw = m.joint(AR4_JAWS[0])
    axis_world = d.xmat[jaw.bodyid[0]].reshape(3, 3) @ m.jnt_axis[jaw.id]
    R_tcp = d.site_xmat[tcp].reshape(3, 3)
    y = R_tcp.T @ axis_world
    y = y - y[2] * np.array([0.0, 0.0, 1.0])  # at right angles to the tool axis
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, 1.0])
    R_grip = np.stack([np.cross(y, z), y, z], axis=1)  # in the tcp site's frame
    body = m.body(m.site_bodyid[tcp]).name
    return dict(
        home=home,
        body=body,
        site_pos=m.site_pos[tcp].copy(),
        site_quat=_quat(_quat_to_mat(m.site_quat[tcp]) @ R_grip),
    )


def _quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def model_digest() -> str:
    """The SHA-256 of the arm's model file (datasets record it; rerender.py checks that it has not changed)."""
    import hashlib

    return hashlib.sha256(ARM_XML.read_bytes()).hexdigest()


def home_pose() -> np.ndarray:
    """The arm's home joints (radians): the model's keyframe for the AR4, the menagerie pose for the Panda."""
    return _ar4_layout()["home"].copy() if ARM_KIND == "ar4" else PANDA_HOME.copy()


def load_spec(look_at):
    """The robot's MjSpec, ready for the world to be added: for the Panda the menagerie model with a `tcp` site and a
    `wrist` camera on its hand (as before); for the AR4 the model with its keyframes removed, its base turned so the
    home pose points along +x, and the `grip` site. `look_at(pos, target, up)` gives a camera quaternion."""
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    if ARM_KIND == "panda":
        hand = spec.body("hand")
        hand.add_site(name="tcp", pos=[0, 0, 0.1034], size=[0.004, 0.004, 0.004], rgba=[0, 0, 0, 0])
        hand.add_camera(
            name="wrist", pos=[0.075, 0, 0.035], quat=look_at([0.075, 0, 0.035], [0, 0, 0.17], (1, 0, 0)), fovy=80
        )
        return spec
    lay = _ar4_layout()
    _home_from_spec(spec)
    # The AR4's servos are stiff and strongly damped on light joints (kv up to 80 on an armature of 0.01): explicit
    # integration of their damping is unstable at the environment's 2 ms step (the joints chatter at the force limit
    # and the hand sags 11 mm). Implicit-in-velocity integration takes the damping implicitly and is stable.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Its pads are 6 mm tall and squeeze a 5 g object with up to 24 N: MuJoCo's soft contacts then let the object creep
    # down the pads (a 20 mm cube slid 11 mm in half a second of lifting and fell out). The no-slip pass removes the
    # creep.
    spec.option.noslip_iterations = NOSLIP_ITERATIONS
    spec.body(lay["body"]).add_site(
        name="grip", pos=list(lay["site_pos"]), quat=list(lay["site_quat"]), size=[0.003] * 3, rgba=[0, 0, 0, 0]
    )
    return spec


class Robot:
    """The robot inside a compiled environment model: joint and actuator indices, the gripper's mapping between the
    action's opening (1 open, 0 shut) and the actuator, the jaws' width, the bodies that grip, and the tool site.
    The robot's joints are the model's first: qpos[:nj] are the arm's joints, qpos[nj:nj + 2] the two jaws (or
    fingers), and ctrl[:nj], ctrl[nj] the arm's and the gripper's actuators."""

    def __init__(self, model: mujoco.MjModel):
        m = self.model = model
        self.kind = ARM_KIND
        if ARM_KIND == "panda":
            self.nj, self.root, self.tcp_site = 7, "link0", "tcp"
            self.finger_body_names = ("left_finger", "right_finger")
            self.check_links = ("link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger")
            self.home = PANDA_HOME.copy()
            self._ctrl_open, self._ctrl_shut = 255.0, 0.0
            self.width_open, self.width_shut = 0.08, 0.0
            self._q_open, self._q_shut = 0.04, 0.0
        else:
            self.nj, self.root, self.tcp_site = 6, m.body(m.body("link_1").parentid[0]).name, "grip"
            pads = [m.geom(n).id for n in AR4_PADS]
            self.pad_geoms = pads
            self.finger_body_names = tuple(m.body(m.geom_bodyid[g]).name for g in pads)
            # every link from the forearm out: what a way in must keep clear (arm.Arm.clearance)
            self.check_links = ("link_3", "link_4", "link_5", "link_6", *self._subtree_names("link_6"))
            self.home = _ar4_layout()["home"].copy()
            act = m.actuator("gripper")
            gear = float(m.actuator_gear[act.id][0])
            lo, hi = m.actuator_ctrlrange[act.id]
            g, b0, b1 = m.actuator_gainprm[act.id][0], m.actuator_biasprm[act.id][0], m.actuator_biasprm[act.id][1]

            def target(c):  # the jaw joint's set-point at control c (a position or affine servo: force 0 there)
                return -(g * c + b0) / b1 / gear

            qa, qb = target(lo), target(hi)  # the jaw joint's targets at the ends of the gripper's control range
            wa, wb = self._jaw_gap(qa), self._jaw_gap(qb)
            (self._ctrl_open, self._q_open, self.width_open), (self._ctrl_shut, self._q_shut, self.width_shut) = (
                ((lo, qa, wa), (hi, qb, wb)) if wa > wb else ((hi, qb, wb), (lo, qa, wa))
            )
            self.width_shut = max(self.width_shut, 0.0)
        # how fast the gripper's servo may move its control (control units per second): the AR4's closes its whole
        # travel in GRIPPER_CLOSE_S; an unlimited servo slams its light jaws shut in a few milliseconds, faster than
        # contacts with a 6 mm shoot can stop them (the pads passed through it)
        span = abs(self._ctrl_open - self._ctrl_shut)
        self.gripper_ctrl_rate = np.inf if ARM_KIND == "panda" else span / GRIPPER_CLOSE_S
        self.q_adr = np.array([m.joint(i).qposadr[0] for i in range(self.nj)])
        assert np.array_equal(self.q_adr, np.arange(self.nj)), "the robot's joints must come first in the model"
        self.finger_bodies = tuple(m.body(n).id for n in self.finger_body_names)
        self.tcp_id = m.site(self.tcp_site).id
        # how far the jaw pads reach along the tool axis from the tcp (metres, behind and beyond it)
        self.pad_depth = (-0.012, 0.012) if ARM_KIND == "panda" else self._pad_extent()

    def _pad_extent(self):
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[: self.nj] = self.home
        mujoco.mj_kinematics(m, d)
        R, p = d.site_xmat[self.tcp_id].reshape(3, 3), d.site_xpos[self.tcp_id]
        zs = []
        for g in self.pad_geoms:
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX, "the jaw pads must be boxes"
            half = m.geom_size[g]
            Rg = d.geom_xmat[g].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        c = d.geom_xpos[g] + Rg @ (half * [sx, sy, sz])
                        zs.append(float((c - p) @ R[:, 2]))
        return (min(zs), max(zs))

    def _subtree_names(self, name):
        m = self.model
        top = m.body(name).id
        out = []
        for b in range(m.nbody):
            p = b
            while p > 0 and p != top:
                p = m.body_parentid[p]
            if p == top and b != top:
                out.append(m.body(b).name)
        return out

    def _jaw_gap(self, q):
        """Metres between the two jaw pads' facing sides with both jaws at joint position q (at the home pose)."""
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[: self.nj] = self.home
        d.qpos[self.nj] = d.qpos[self.nj + 1] = q
        mujoco.mj_kinematics(m, d)
        a, b = self.pad_geoms
        return float(mujoco.mj_geomDistance(m, d, a, b, 0.2, np.zeros(6)))

    # ------------------------------------------------------------------------------------------------ gripper
    def gripper_ctrl(self, opening):
        """The gripper actuator's control for an opening command in 0..1 (1 open, 0 shut)."""
        a = float(np.clip(opening, 0.0, 1.0))
        return self._ctrl_shut + a * (self._ctrl_open - self._ctrl_shut)

    def gripper_command(self, ctrl):
        """The opening command (0..1) a gripper control corresponds to (the inverse of gripper_ctrl)."""
        return float((ctrl - self._ctrl_shut) / (self._ctrl_open - self._ctrl_shut))

    def jaw_q(self, opening):
        """The jaw joints' position at an opening (0..1), for both jaws (they are coupled)."""
        return self._q_shut + float(opening) * (self._q_open - self._q_shut)

    def opening(self, qpos):
        """The jaws' measured opening, a fraction of their travel (1 open, 0 shut), from the jaw joints."""
        q = 0.5 * (qpos[self.nj] + qpos[self.nj + 1])
        return float((q - self._q_shut) / (self._q_open - self._q_shut))

    def jaw_width(self, opening):
        """Metres between the jaws at an opening (0..1)."""
        return self.width_shut + float(opening) * (self.width_open - self.width_shut)
