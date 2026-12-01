"""Scripted top-down grasp expert used to generate demonstrations.

Plans in end-effector space (approach above -> descend -> close -> lift) and converts each
set-point to joint targets with the arm's damped-least-squares IK (arm.py), so the recorded actions live in the
same joint-target space the policy is trained on (7-D for the AR4, 8-D for the Panda). Lengths and speeds are the
Panda-era expert's, scaled with the scene (env.SCALE); what belongs to the gripper (its fingertips, its opening for a
grip, the points of the hand checked for clearance) comes from the arm.
"""

import mujoco
import numpy as np

from .arm import JOINT_MOVE, arm_for, joint_step
from .env import BUTTONS, HOME_Q, OBJECT_SCALE, OBJECTS, PRESS_TRAVEL, REACH_AZIMUTH, SCALE, SHIFT, STEM_H, PickupEnv

V = SCALE  # the expert's speeds (m/s) scale with the scene: the AR4's is 0.7 of the Panda's


def _wrap(a, period):
    return (a + period / 2) % period - period / 2


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _turn_toward(R, R_target, max_angle):
    """R rotated toward R_target by at most max_angle (radians), about the axis that joins them."""
    q, qt, dq = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    mujoco.mju_mat2Quat(qt, R_target.reshape(-1))
    inv = np.zeros(4)
    mujoco.mju_negQuat(inv, q)
    mujoco.mju_mulQuat(dq, qt, inv)
    if dq[0] < 0:
        dq = -dq
    angle = 2 * np.arccos(np.clip(dq[0], -1, 1))
    if angle <= max_angle:
        return R_target.copy(), angle
    axis = dq[1:] / np.linalg.norm(dq[1:])
    step, out = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(step, axis, max_angle)
    mujoco.mju_mulQuat(out, step, q)
    R_out = np.zeros(9)
    mujoco.mju_quat2Mat(R_out, out)
    return R_out.reshape(3, 3), angle


def _angle(R1, R2):
    return float(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))


def _segment_distance(points, a, b):
    """Distance of each of `points` (n x 3) to the segment a-b."""
    ab = b - a
    t = np.clip((points - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


TRACK_LIMIT = 0.04 * SCALE  # metres: a move of the object up to this is followed by shifting the plan, a larger one re-plans
SIDE_BLOCKED = 0.04 * SCALE  # metres: side="preferred" turns to the other side when its path passes this close to a stem
# Pruning
PRUNE_SECTOR = np.radians(25)  # a shoot pointing within this of REACH_AZIMUTH is cut without turning the plant
TURN_STOP = np.radians(4)  # let go of the button this far before the shoot points at REACH_AZIMUTH (the plate coasts)
PRESS_DEPTH = 0.0055 * SCALE  # metres the fingertips aim below the cap (they get about 4 of the 6 mm; the motor starts at 3)
FINGERTIP = 0.0098  # Panda: metres the fingertips reach beyond the tcp along the gripper's axis (the AR4: its pads')
TIP_HALF = 0.0105  # Panda: half the closed fingertips' width across the jaws (the AR4: its pads')
SIDE_CLEAR = 0.02 * SCALE  # metres: an approach path this far from other shoots and the flower counts as clear
PRUNE_OPEN = 0.6 if OBJECT_SCALE == 1.0 else 1.0  # gripper command on the way to a grip: the Panda's jaws 48 mm apart,
# the AR4's fully open (28 mm)
# The AR4 lifts what it holds at 6 cm/s (times the episode's speed factor, 0.8 to 1.2): faster, a small object creeps
# down its 6 mm pads and falls out in simulation (MuJoCo's implicit-in-velocity integration, which its stiff servos
# need, with these light, stiffly squeezed contacts: a 20 mm cube slid 1.2 mm per control step lifted at 16 cm/s and
# not at all at 8 cm/s)
LIFT_SPEED_AR4 = 0.06
PICK_TILT = np.radians(50)  # a broad pick (ScriptedExpert diverse): the hand tilted up to this from straight down
PICK_TILT_FORCED = np.radians(80)  # in a situation that forces a broad pick (scenarios_pick.py)
PICK_BACK = 0.10  # metres back along the hand's axis a broad pick must reach (its approach)
PICK_CLEAR = 0.004  # metres the hand keeps from the table and the other objects at a broad pick
STUCK_STEPS = 150  # the AR4: control steps a waypoint may take to reach before the expert plans again
# DAgger labels (ScriptedExpert.label): how far the set-point may lead the hand along a waypoint's line (metres), and
# the joint difference (radians) past which the inverse kinematics restarts from the joints as they are
LEAD_MAX = 0.03
REJOIN_RAD = 0.15
# DAgger labels: a hand within FOLLOW_CORRIDOR (metres) of the next waypoint's line, past its start, has left the
# waypoint behind; a target lifted in the shut gripper within FOLLOW_HELD of the hand is held (ScriptedExpert._follow)
FOLLOW_CORRIDOR = 0.03
FOLLOW_HELD = 0.05
TURN_TRIES = np.radians([30.0, -30.0, 60.0, -60.0])  # the AR4: plate turns tried for a way in to a shoot
PRESS_TILT_AR4 = np.radians(10)  # the AR4's lean when it presses (see ScriptedExpert.__init__)
PRESS_TILT = np.radians(15)  # the gripper leans this far from vertical, fingertips away from the robot, to press
LANE_BACK = 0.20 * SCALE  # metres toward the robot from the stand's axis: the line the hand travels along between moves
# Taking over (take_over): a gripper this close to the main stem's axis, below the top of the flower plus this margin,
# is among the shoots; it backs out along its own axis, at most this far, before anything else
AMONG_SHOOTS, ABOVE_FLOWER, BACK_OUT = 0.17 * SCALE, 0.06 * SCALE, 0.15 * SCALE  # metres
# Scenarios (scenarios.py) the expert reacts to. A sticky button: pressed down this many control steps with the plate
# turning slower than this (rad/s) means the press did nothing; let go and press again.
STALL_STEPS, STALL_SPEED = 10, 0.05
# Points on the open fingers, the hand and the last link (tcp frame): the clearance of an approach path.
HAND_POINTS = np.array(
    [[x, y, z] for x in (-0.01, 0.01) for y in (-0.045, 0.045) for z in (-0.045, 0.01)]
    + [[x, y, z] for x in (-0.032, 0.032) for y in (-0.105, 0.0, 0.105) for z in (-0.13, -0.035)]
    + [[x, y, z] for x in (-0.044, 0.044) for y in (-0.055, 0.09) for z in (-0.16, -0.10)]  # the last link
)


class _WaypointKey:
    """A waypoint of a plan: the plan's list itself (held, so that a new plan can never be taken for it, as a reused
    id() could: that made the expert's choices depend on memory addresses, and a collection would not replay) and the
    waypoint's index."""

    __slots__ = ("plan", "wp")

    def __init__(self, plan, wp):
        self.plan, self.wp = plan, wp

    def __eq__(self, other):
        return isinstance(other, _WaypointKey) and other.plan is self.plan and other.wp == self.wp

    __hash__ = None


class ScriptedExpert:
    """`reactive=False`: one plan per episode, made at reset. `reactive=True`: the expert also watches
    the named object. When it has moved a little (up to TRACK_LIMIT, as a drifting target does between
    two checks) the plan is shifted with it and the expert carries on where it was; when it has jumped
    further, or a grasp closed on nothing, the expert plans again, which gives demonstrations of
    recovery (see disturb.py).

    `side` (stems only) picks the side a stem is approached from: 'clearance', the side whose path in passes
    farthest from the other stems; 'preferred', from the outer edge of the table toward its middle, unless that
    path passes within SIDE_BLOCKED of another stem. The second makes the choice follow from where the stem
    stands, not from fine distances to the other stems."""

    turn_rate = 0.08  # radians per control step the set-point's orientation turns at most

    def __new__(cls, env: PickupEnv, *args, **kwargs):
        """On an aim-range task (aim.py), the drills' expert, aim_expert.AimExpert; on an avoidance drill (avoid.py),
        aim_expert_avoid.AvoidExpert."""
        if cls is ScriptedExpert and getattr(env, "avoid", None):
            from .aim_expert_avoid import AvoidExpert  # imported here: it imports this module

            cls = AvoidExpert
        elif cls is ScriptedExpert and getattr(env, "aim", None):
            from .aim_expert import AimExpert

            cls = AimExpert
        return super().__new__(cls)

    def __init__(
        self,
        env: PickupEnv,
        seed: int = 0,
        reactive: bool = False,
        side: str = "clearance",
        settle: bool = False,
        diverse: bool = False,
    ):
        """`settle` (pruning): before the jaws close on a shoot, wait at the cut until the hand has settled there (the
        arm's rule: arm.PandaArm.settle_step, the set-point corrected for the arm's sag meanwhile). Off by default: the
        existing demonstrations close as soon as the hand arrives."""
        assert side in ("clearance", "preferred"), side
        # `diverse` (the AR4): every approach the arm can make, not one preferred pose. A grip of a shoot takes the
        # planner's candidates (in from either side level, from above or below, leaning along the shoot, the wrist
        # either way round) in a random order and makes the first with a way in; a pick samples the hand's tilt (up to
        # PICK_TILT from straight down, about the jaws' closing axis), its yaw among the object's symmetric grasps and
        # the wrist's branch, and takes the first it can reach clear of the table and the other objects
        self.diverse = diverse
        self.settle = settle
        self.offset = np.zeros(3)  # the set-point's correction while settling (zero unless `settle`)
        self.env = env
        self.reactive = reactive
        self.side = side
        self.rng = np.random.default_rng(seed)
        self.ik_data = mujoco.MjData(env.model)
        self.arm = arm_for(env)
        nj = env.nj
        # Reference top-down orientation and finger-axis yaw at the home configuration.
        self.ik_data.qpos[:nj] = HOME_Q
        mujoco.mj_kinematics(env.model, self.ik_data)
        self.R_home = self.arm.R_home.copy()  # at the home pose turned to face the work area (arm.Arm.q_front)
        self.yaw_home = float(np.arctan2(self.R_home[1, 1], self.R_home[0, 1]))
        # Pruning: pointing down with the fingers closing along the table's y, the hand's long side across the table
        self.R_down = self.arm.R_down.copy()
        # the closed fingertips: how far they reach beyond the tcp, and half their width across the jaws (pressing)
        if env.robot.kind == "panda":
            self.fingertip, self.tip_half = FINGERTIP, TIP_HALF
        else:
            self.fingertip, self.tip_half = env.robot.pad_depth[1], self.arm.pad_half_width()
        self.hand_points = HAND_POINTS if env.robot.kind == "panda" else self.arm.hand_points()
        # Pressing a button: leaning the fingertips away from the robot keeps the wrist back, out of the way of the
        # leaves of a shoot that the plate is turning toward the robot.
        c, s = np.cos(PRESS_TILT), np.sin(PRESS_TILT)
        self.R_press = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T @ self.R_down  # about y, by -PRESS_TILT
        # Lifting what the jaws hold: the Panda at 0.30 m/s; the AR4 at LIFT_SPEED_AR4 (see there)
        self.lift_speed = 0.30 if env.robot.kind == "panda" else LIFT_SPEED_AR4 / V
        self.tip_half_y = 0.0  # half the closed fingertips' thickness along the closing axis (the Panda's: not used)
        if env.robot.kind != "panda":
            # The AR4's wrist camera hangs on a bracket out to one side of the gripper (along the tool's -x), its lowest
            # point level with the fingertips, and its forearm comes down steeply onto a button in front of the plant.
            # So it presses with the bracket level across the table (the tool's x along the table's y) and the
            # fingertips leaning PRESS_TILT_AR4 away from the robot (the wrist back, clear of a shoot that faces the
            # robot), the lean about the bracket's axis so that the bracket stays level; of the two sides for the
            # bracket, the one nearer pointing down as R_down does.
            t = PRESS_TILT_AR4
            z = np.array([np.sin(t), 0.0, -np.cos(t)])
            cands = []
            for side in (1.0, -1.0):
                x = np.array([0.0, side, 0.0])
                cands.append(np.stack([x, np.cross(z, x), z], axis=1))
            self.R_press = min(cands, key=lambda R: _angle(R, self.R_down))
            pads = self.arm._corners_in_tool_frame(env.robot.pad_geoms, 0.0)
            self.tip_half_y = float(np.abs(pads[:, 1]).max())
        self.home_pos = self.ik_data.site_xpos[env.tcp_id].copy()  # the gripper's centre at the home pose

    # --------------------------------------------------------------------- IK
    def solve_ik(self, q_init, pos, yaw_offset, iters=30, damping=0.05, R_des=None):
        """Joint targets that put the gripper's centre at `pos`, pointing down with the yaw offset given, or in
        the orientation `R_des` when that is given (a grasp from the side)."""
        if R_des is None:
            R_des = _rotz(yaw_offset) @ self.R_home
        return self.arm.ik(q_init, pos, R_des, iters=iters, damping=damping)  # (the arm's: arm.Arm.ik)

    # ------------------------------------------------------------------- plan
    def reset(self, yaw=0.0, R=None):
        """Plan for the current scene. `yaw`: the gripper's yaw offset from the home orientation at the
        start (0 at the home pose; random_start returns it for other starting poses). `R`: the gripper's
        orientation, when it does not point down (see take_over)."""
        env = self.env
        self.des_pos = env.tcp_pos()
        self.offset = np.zeros(3)
        self.des_yaw = yaw
        self.des_R = R  # also set when a grasp from the side turns the gripper away from pointing down
        self.q_cmd = env.data.ctrl[: env.nj].copy()
        self._q_sent = None  # (act: the joints last sent, for the speed cap across a new plan)
        self.replans = 0
        self.tracks = 0
        self.preamble = False  # take_over: still on the moves that only take_over makes (see there)
        self.label_read = False  # reasoning tasks, hidden kind: the card in the pot has been read
        self.turn_tries, self.turn_base = 0, 0.0  # the AR4: turns of the plate tried for a way in (TURN_TRIES)
        self._plan()

    def take_over(self):
        """Plan from the arm as it is now, part way through an episode that another controller (a learned policy)
        has been driving: the set-point starts at the gripper's actual position and orientation, and the plan
        covers what is left of the task (pruning: the shoots not yet cut). Top-down grasps keep only the yaw of
        the actual orientation, as their plans assume the gripper points down.

        Pruning from some poses first needs moves that the expert makes nowhere else (backing out of the plant, a move
        back onto the lane); `preamble` is True until they are done and the ordinary plan begins. Demonstrations start
        after them (collect.hand_over): the same state must not be labelled one way here and another way in the
        expert's own demonstrations."""
        env = self.env
        R = env.data.site_xmat[env.tcp_id].reshape(3, 3).copy()
        yaw = float(_wrap(env.tcp_yaw() - self.yaw_home, 2 * np.pi))
        self.reset(yaw=yaw, R=R if env.plant_task else None)  # every pruning waypoint carries its orientation
        self.q_cmd = env.data.qpos[: env.nj].copy()  # the joints as they are, not the last command another controller sent
        if env.plant_task and self._among_shoots():
            # A plan may start by turning the hand where it is, which among the shoots swings the fingers into them or
            # the flower. First open the jaws (they may hold a shoot) and back out the way the hand points (never
            # downward) until it is clear of the plant, or for at most 3 s; the next plan starts from there.
            out = -R[:, 2].copy()
            out[2] = max(out[2], 0.0)
            out = out / np.linalg.norm(out) if np.linalg.norm(out) > 0.3 else np.array([0.0, 0.0, 1.0])
            self.waypoints = [
                (self.des_pos.copy(), PRUNE_OPEN, 0.0, 3, R),
                (self.des_pos + out * BACK_OUT, PRUNE_OPEN, 0.15 * V, 60, R, lambda: not self._among_shoots()),
            ]
            self.wp, self.dwell, self.preamble = 0, 0, True
        elif env.plant_task:
            # Far out or high up (outside the box random starts are drawn from), a hand pointing down may be out of
            # reach, and a plan that starts by turning it there never arrives: first move into the box, back on the
            # lane in front of the plant (clear of the flower), and turn.
            lane_x = env.data.xpos[env.stand_body][0] - LANE_BACK
            lo, hi = np.array([START_X[0], START_Y[0], START_Z[0]]), np.array([lane_x, START_Y[1], START_Z[1]])
            inside = np.clip(self.des_pos, lo, hi)
            if not np.all((self.des_pos >= lo) & (self.des_pos <= [START_X[1], START_Y[1], START_Z[1]])):
                self.waypoints = [
                    (inside, PRUNE_OPEN, 0.3 * V, 100, self.R_down, lambda: np.linalg.norm(env.tcp_pos() - inside) < 0.02)
                ]
                self.wp, self.dwell, self.preamble = 0, 0, True

    def finish_cut(self, name):
        """Take over at a cut another controller (a learned fast level) is about to make on shoot `name`, the open jaws
        near its cut zone (collect.Drift): from the arm as it is (take_over's set-point), the last part of the expert's
        own cut, with no backing out: in to a point of the cut zone at the approach speed, the jaws turned upright
        (prune_orientation) for the side the hand is on, close until the shoot is cut, open, back out to the lane;
        then the ordinary plan. Demonstrations recorded from here show the cut corrected from where a policy's hand
        arrives (architecture v3, step 7)."""
        env = self.env
        R = env.data.site_xmat[env.tcp_id].reshape(3, 3).copy()
        yaw = float(_wrap(env.tcp_yaw() - self.yaw_home, 2 * np.pi))
        self.reset(yaw=yaw, R=R)
        self.q_cmd = env.data.qpos[: env.nj].copy()
        speed = self.rng.uniform(0.8, 1.2) * V
        a, d = env.shoot_axis(name)
        cut = a + d * self.rng.uniform(0.031, 0.039) * SCALE
        u = d[:2] / np.linalg.norm(d[:2])
        across = np.array([-u[1], u[0], 0.0])
        toward = across if R[:, 2] @ across >= 0 else -across  # the side the hand came in from
        R_cut = self.prune_orientation(toward)
        pre = cut - toward * self.rng.uniform(0.13, 0.15) * SCALE
        lane_x = env.data.xpos[env.stand_body][0] - LANE_BACK
        lane = np.array([min(lane_x, pre[0]), pre[1], pre[2]])

        def is_cut(name=name):
            return name in env.cut

        self.waypoints = [
            (cut, PRUNE_OPEN, 0.10 * speed, 2, R_cut),
            *self._settled_at(cut, R_cut, PRUNE_OPEN),
            (cut, 0.0, 0.0, 25, R_cut, is_cut),
            (cut, 0.0, 0.0, 2, R_cut),
            (cut, PRUNE_OPEN, 0.0, 3, R_cut),
            (pre, PRUNE_OPEN, 0.20 * speed, 0, R_cut),
            (lane, PRUNE_OPEN, 0.30 * speed, 0, R_cut),
        ]
        self.wp, self.dwell, self.preamble = 0, 0, False
        self.prune_target = name

    def replan(self):
        """Plan again from the arm as it is now (after the scene changed under the plan, e.g. the plate was turned by
        hand: scenario 'bump'), keeping what has been learned (the card read)."""
        read, sent = self.label_read, getattr(self, "_q_sent", None)
        self.take_over()
        self.label_read, self._q_sent = read, sent

    def label(self, lead_max=None, rejoin=REJOIN_RAD):
        """DAgger (collect.py --dagger): the expert's command for the state another controller (a learned policy) has
        put the arm in, then the expert's own bookkeeping moved on as act() moves it. The expert keeps its plan; on a
        straight waypoint its set-point is brought level with the gripper along the waypoint's line before it steps
        on: at most `lead_max` ahead of the gripper's projection on the line (default LEAD_MAX: what the expert's own
        set-point leads its hand by while it drives) and never behind it. A policy that lags therefore gets the next
        step from where it is, not a set-point that ran on without it, and one that is off the line gets joint
        targets on it (the command is absolute). When the joints differ from the expert's last command by more than
        `rejoin` radians on any joint (another wrist configuration, a large detour), the inverse kinematics starts
        from the joints as they are. The gripper command is the waypoint's. The plan first moves on with a hand that
        has left a waypoint behind (_follow)."""
        env = self.env
        self._follow()
        lead_max = LEAD_MAX if lead_max is None else lead_max
        key = _WaypointKey(self.waypoints, self.wp)
        if key != getattr(self, "_label_key", None):  # a new waypoint: its line starts where the set-point is
            self._label_key, self._seg_start = key, self.des_pos.copy()
        target, _grip, speed, *_ = self.waypoints[self.wp]
        if speed != JOINT_MOVE and speed > 0:
            line = np.asarray(target, dtype=float) - self._seg_start
            length = float(np.linalg.norm(line))
            if length > 1e-6:
                u = line / length
                at_hand = float(np.clip((env.tcp_pos() - self._seg_start) @ u, 0.0, length))
                at_set = float((self.des_pos - self._seg_start) @ u)
                if at_set > at_hand + lead_max or at_set < at_hand:
                    self.des_pos = self._seg_start + u * min(at_hand + lead_max, max(at_set, at_hand))
        q = env.data.qpos[: env.nj]
        if np.max(np.abs(q - self.q_cmd)) > rejoin:
            self.q_cmd = q.copy()
        return self.act()

    def _follow(self):
        """DAgger labels: move the plan on with a hand another controller has taken past a waypoint. act() leaves a
        waypoint only once the hand has come within 12 mm of it, which the expert's own hand always does; a policy
        that cuts the corner from the approach straight down to the grasp never does, and the labels then went on
        calling it back up to the approach with the gripper open through its whole grasp and lift (the first DAgger
        sets: the policies trained on them picked 1 to 50 times in 100). Two rules. On a straight move followed by
        another straight move with the same gripper command (the approach, then the way down), a hand past the
        waypoint along the next move's line and within FOLLOW_CORRIDOR of that line is on the next move. A target
        lifted off the table in the shut gripper, within FOLLOW_HELD of the hand, is held: the plan is at its lift."""
        env = self.env
        if env.plant_task or not self.waypoints:
            return
        hand = env.tcp_pos()
        last = len(self.waypoints) - 1
        held = (
            not env.on_table(env.target)
            and env.gripper_command() < 0.5
            and np.linalg.norm(env.object_pos(env.target) - hand) < FOLLOW_HELD
        )
        if held:
            if self.wp < last and self.waypoints[last][1] < 0.5 and self.waypoints[last][2] not in (0, JOINT_MOVE):
                self.wp, self.dwell, self.des_pos = last, 0, hand.copy()
            return
        while self.wp < last:
            target, grip, speed, *_ = self.waypoints[self.wp]
            nxt, ngrip, nspeed, *_ = self.waypoints[self.wp + 1]
            if JOINT_MOVE in (speed, nspeed) or speed <= 0 or nspeed <= 0 or grip != ngrip:
                return
            target = np.asarray(target, dtype=float)
            line = np.asarray(nxt, dtype=float) - target
            length = float(np.linalg.norm(line))
            if length < 1e-6:
                return
            u = line / length
            along = float((hand - target) @ u)
            if along <= 0 or np.linalg.norm(hand - target - u * along) > FOLLOW_CORRIDOR:
                return
            self.wp, self.dwell, self.des_pos = self.wp + 1, 0, target.copy()

    def _among_shoots(self):
        """Is the gripper among the shoots: near the main stem's axis, below the top of the flower (plus a margin)?"""
        base, up = self.env.stem_axis()
        rel = self.env.tcp_pos() - base
        return bool(np.linalg.norm(rel - up * (rel @ up)) < AMONG_SHOOTS and rel @ up < self.env.stem_h + ABOVE_FLOWER)

    def _plan(self, again=False):
        """Waypoints for the named object where it is now, starting from the current set-point."""
        env = self.env
        if env.plant_task:
            return self._plan_prune()
        obj = OBJECTS[env.target]
        if obj.get("grasp") == "side":
            return self._plan_side(again)
        p = env.object_pos(env.target)
        if obj["grasp_sym"] is None:
            yaw_off = self.rng.uniform(-0.3, 0.3)
        else:
            finger_yaw = env.object_yaw(env.target) + obj["grasp_axis"]
            yaw_off = _wrap(finger_yaw - self.yaw_home, obj["grasp_sym"])
        xy_noise = self.rng.normal(0, 0.003, 2)
        grasp = np.array([p[0] + xy_noise[0], p[1] + xy_noise[1], max(p[2], 0.018 * OBJECT_SCALE)])
        speed = self.rng.uniform(0.8, 1.2) * V
        approach = grasp + [0, 0, self.rng.uniform(0.10, 0.14) * SCALE]
        broad = self.diverse or "broad_pick" in env.flags  # (scenarios_pick.py: a situation that forces it)
        if broad and (R_pick := self._pick_orientation(grasp, yaw_off, obj["grasp_sym"])) is not None:
            back = self.rng.uniform(0.10, 0.14) * SCALE
            approach = grasp - R_pick[:, 2] * back
            J = JOINT_MOVE if self.arm.JOINT_SPEED else 0.40 * speed
            self.waypoints = [
                (approach, 1.0, J, 0, R_pick),
                (grasp, 1.0, 0.18 * speed, 2, R_pick),
                (grasp, 0.0, 0.0, 8, R_pick),
                (grasp + [0, 0, self.rng.uniform(0.18, 0.24) * SCALE], 0.0, self.lift_speed * speed, 1000, R_pick),
            ]
            if again and self.des_pos[2] < approach[2] - 0.02:
                self.waypoints.insert(0, (np.array([self.des_pos[0], self.des_pos[1], approach[2]]), 1.0, 0.40 * speed, 0, self.des_R))
            self.wp, self.dwell, self.yaw_off, self.planned_xy = 0, 0, yaw_off, p[:2].copy()
            return
        # (position, gripper, max speed m/s, dwell steps after arrival)
        self.waypoints = [
            (approach, 1.0, 0.40 * speed, 0),
            (grasp, 1.0, 0.18 * speed, 2),
            (grasp, 0.0, 0.0, 8),
            (grasp + [0, 0, self.rng.uniform(0.18, 0.24) * SCALE], 0.0, self.lift_speed * speed, 1000),
        ]
        if again and self.des_pos[2] < approach[2] - 0.02:
            # Planning again with the gripper low: go straight up first, so the fingers clear the objects.
            self.waypoints.insert(0, (np.array([self.des_pos[0], self.des_pos[1], approach[2]]), 1.0, 0.40 * speed, 0))
        self.wp = 0
        self.dwell = 0
        self.yaw_off = yaw_off
        self.planned_xy = p[:2].copy()

    def _pick_orientation(self, grasp, yaw_off, sym, tries=16):
        """A broad pick (diverse): of up to `tries` draws of the hand's tilt (uniform in 0 to PICK_TILT, either way,
        about the jaws' closing axis, so the jaws still close level across the object), its yaw (the planned yaw plus a
        whole number of the object's symmetry, or any yaw for a round object) and the jaws either way round, the first
        the arm reaches at the grasp and PICK_BACK back along its axis, clear of the table and the other objects
        (PICK_CLEAR). None if no draw is."""
        env, arm = self.env, self.arm
        m = env.model
        obstacles = {m.geom("table").id: PICK_CLEAR}
        for n in env.active:
            if n != env.target:
                b = m.body(n).id
                obstacles.update({g: PICK_CLEAR for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]})
        for s in env.scenarios:  # a situation's props (a pedestal, a plate above the target)
            if s.applied:
                obstacles.update({g: PICK_CLEAR for g in getattr(s, "obstacles", lambda env: [])(env)})
        tries = tries if "broad_pick" not in env.flags else 3 * tries
        for _ in range(tries):
            if sym is None:
                yaw = yaw_off + self.rng.uniform(-np.pi, np.pi)
            else:
                yaw = yaw_off + sym * int(self.rng.integers(0, max(1, int(round(2 * np.pi / sym)))))
            tmax = PICK_TILT if "broad_pick" not in env.flags else PICK_TILT_FORCED
            tilt = self.rng.uniform(-tmax, tmax)
            c, s_ = np.cos(tilt), np.sin(tilt)
            R = _rotz(yaw) @ self.R_home @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
            if self.rng.random() < 0.5:
                R = R @ np.diag([-1.0, -1.0, 1.0])
            # as the expert will move: in joint space from its joints to the approach (the joints the solver finds from
            # there, arm.joint_goal), then in along the hand's axis to the grasp, each pose solved from the last
            q_back = arm.joint_goal(self.q_cmd, grasp - R[:, 2] * PICK_BACK, R)
            if q_back is None:
                continue
            arm.data.qpos[:] = env.data.qpos
            qs, clear = q_back, arm.clearance(q_back, 1.0, obstacles) >= 0
            for f in (0.75, 0.5, 0.25, 0.0):
                if not clear:
                    break
                qs = arm.ik(qs, grasp - R[:, 2] * PICK_BACK * f, R, iters=60)
                clear = arm._reaches(qs, grasp - R[:, 2] * PICK_BACK * f, R) and arm.clearance(qs, 1.0, obstacles) >= 0
            if clear:
                return R
        return None

    def side_orientation(self, toward):
        """Gripper pointing horizontally along `toward` (unit, in the table plane), fingers closing sideways.
        Of the two such orientations, the one nearer the gripper pointing down (less wrist roll)."""
        z = np.array([toward[0], toward[1], 0.0])
        best = None
        for sign in (1, -1):
            y = sign * np.array([-toward[1], toward[0], 0.0])
            R = np.stack([np.cross(y, z), y, z], axis=1)
            angle = np.arccos(np.clip((np.trace(R @ self.R_home.T) - 1) / 2, -1, 1))
            if best is None or angle < best[0]:
                best = (angle, R)
        return best[1]

    def _plan_side(self, again=False):
        """Take a stem from the side: rise and turn the gripper horizontal well back from the stem, come level
        with the band, move in until the stem is between the fingers, close and hold."""
        env = self.env
        obj = OBJECTS[env.target]
        p = env.object_pos(env.target)
        # Across the table, at right angles to the line from the robot's base (at the origin): pointing straight
        # out from the base is out of reach for a horizontal gripper, across is in reach everywhere on the table.
        # Of the two sides, the one whose path in passes farthest from the other stems.
        radial = p[:2] / np.linalg.norm(p[:2])
        back = self.rng.uniform(0.12, 0.15) * SCALE
        others = [env.object_pos(n)[:2] for n in env.active if n != env.target]

        def clearance(u):
            a, b = p[:2] - u * back, p[:2]
            t = [np.clip((o - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) for o in others]
            gaps = [np.linalg.norm(o - (a + k * (b - a))) for o, k in zip(others, t, strict=True)]
            return min(gaps, default=1.0)

        # 'preferred': the hand comes in from the outer edge of the table (the side away from the robot's
        # middle line, y = 0) and moves toward the middle.
        clockwise, anticlockwise = np.array([radial[1], -radial[0]]), np.array([-radial[1], radial[0]])
        preferred, other = (clockwise, anticlockwise) if p[1] >= 0 else (anticlockwise, clockwise)
        if self.side == "preferred" and clearance(preferred) >= SIDE_BLOCKED:
            toward = preferred
        else:
            toward = max((other, preferred), key=clearance)
        R = self.side_orientation(toward)
        lo, hi = obj["band"]
        z = self.rng.uniform(lo + 0.01, hi - 0.01)
        xy_noise = self.rng.normal(0, 0.002, 2)
        grasp = np.array([p[0] + xy_noise[0], p[1] + xy_noise[1], z])
        speed = self.rng.uniform(0.8, 1.2) * V
        pre = grasp - np.array([toward[0], toward[1], 0.0]) * back
        self.waypoints = [
            (pre + [0, 0, 0.12 * SCALE], 1.0, 0.40 * speed, 0, R),
            (pre, 1.0, 0.25 * speed, 0, R),
            (grasp, 1.0, 0.12 * speed, 2, R),
            (grasp, 0.0, 0.0, 1000, R),
        ]
        if again:  # back out along the gripper's own axis before anything else
            axis = self.des_R[:, 2] if self.des_R is not None else np.array([toward[0], toward[1], 0.0])
            out = self.des_pos - np.array([axis[0], axis[1], 0.0]) * 0.10 * SCALE
            self.waypoints.insert(0, (out, 1.0, 0.25 * speed, 0, R))
        self.wp = 0
        self.dwell = 0
        self.yaw_off = self.des_yaw
        self.planned_xy = p[:2].copy()

    # ---------------------------------------------------------------- pruning
    def prune_orientation(self, toward):
        """Gripper pointing horizontally along `toward`, the jaws closing vertically, so the rising shoot crosses
        them. (Closing at right angles to the shoot instead tilts the jaws by the shoot's rise, and the open lower
        finger then swings in against the main stem.) Of the two, the one nearer pointing down (R_down)."""
        z = toward / np.linalg.norm(toward)
        candidates = []
        for s in (1, -1):
            y = np.array([0.0, 0.0, s])
            candidates.append(np.stack([np.cross(y, z), y, z], axis=1))
        return min(candidates, key=lambda R: _angle(R, self.R_down))

    def _turn_needed(self, name):
        return float(_wrap(REACH_AZIMUTH - self.env.shoot_azimuth(name), 2 * np.pi))

    def _clearance(self, name, cut, toward, R, back):
        """Least distance from the hand and open fingers, along the path in from `back` metres, to the other uncut
        shoots, their leaves and the flower."""
        env = self.env
        segments = []
        for other in env.active:
            if other != name and other not in env.cut:
                a, d = env.shoot_axis(other)
                segments.append((a, a + d * env.shoots[other]["length"]))
                for _, col in env.leaf_geoms[other]:  # each leaf in use, as the line along its blade
                    if env.model.geom_contype[col]:
                        centre, along = env.data.geom_xpos[col], env.data.geom_xmat[col].reshape(3, 3)[:, 0]
                        segments.append((centre - along * 0.022, centre + along * 0.022))
        base, up = env.stem_axis()
        segments.append((base + up * (STEM_H - 0.01), base + up * (STEM_H + 0.03)))  # the flower head
        points = np.concatenate([cut - toward * lam + self.hand_points @ R.T for lam in np.linspace(0, back, 8)])
        return min(_segment_distance(points, a, b).min() for a, b in segments)

    def _plan_prune(self):
        """The next step of pruning, from where the gripper is: if the shoot nearest to the reachable direction
        points away, press the button that turns it toward the robot the shorter way and hold it until the shoot is
        a few degrees from REACH_AZIMUTH; otherwise come in level from the side whose path is clearest, the jaws
        closing across the shoot inside its cut zone, close until it is cut, open and back out. The last waypoint
        of each plan calls for the next."""
        env = self.env
        speed = self.rng.uniform(0.8, 1.2) * V
        R_now = self.des_R if self.des_R is not None else _rotz(self.des_yaw) @ self.R_home
        remaining = [n for n in env.active if n not in env.cut]
        if "ordered" in env.flags:  # scenario 'order': the first shoot of the order not yet cut
            remaining = [n for n in env.targets if n not in env.cut][:1]
        elif env.named:  # named shoots: only the named one is cut, the others are left on the plant
            remaining = [n for n in remaining if n == env.target]
        elif env.reason or "targets" in env.flags:  # reasoning tasks, scenarios that pick shoots: the shoots meant
            remaining = [n for n in remaining if n in env.targets]
        self.wp, self.dwell, self.preamble = 0, 0, False
        lane_x = env.data.xpos[env.stand_body][0] - LANE_BACK
        if not remaining and "home" in env.flags:  # scenario 'nothing_to_do': back to the home pose
            self.waypoints = [(self.home_pos.copy(), 1.0, 0.30 * speed, 10**6, self.R_home)]
            stem = env.stem_axis()[0]
            if np.linalg.norm(self.des_pos[:2] - stem[:2]) < 0.15 * SCALE:  # over the plant: back toward the robot first
                lane = np.array([min(lane_x, self.des_pos[0]), self.des_pos[1], max(self.des_pos[2], 0.25 * SCALE)])
                self.waypoints.insert(0, (lane, 1.0, 0.30 * speed, 0, R_now))
            return
        if not remaining:
            self.waypoints = [(self.des_pos.copy(), 1.0, 0.0, 10**6, R_now)]
            return
        if "reach3d" in env.flags:  # scenarios_reach.py: no turning; the arm's planner finds the way in to each cut
            return self._plan_reach(remaining, R_now, lane_x, speed)
        card = env.reason and env.label_colour is not None
        if card and not self.label_read and env.label_visible():
            self.label_read = True  # hidden kind: the card faces the front camera, read it
        look = card and not self.label_read
        name = min(remaining, key=lambda n: abs(self._turn_needed(n)))
        self.prune_target = None if look else name
        turn = self._turn_needed(name)
        if look:
            # Hidden kind, card not read yet: turn the plant until the card faces the front camera. Which shoot to cut
            # is not known before that.
            sign = np.sign(env.label_turn_needed())

            def label_faced(sign=sign):
                return env.label_turn_needed() * sign < TURN_STOP

            plan = self._press_plan(sign, label_faced, lane_x, speed)
        elif self.arm.name != "panda" and (grip := self._any_grip(remaining, R_now, lane_x, speed)) is not None:
            # the AR4: a shoot it has a way in to as the plant stands now, even pointing to the side, is gripped
            # without turning the plant (its planner checks the arm's real shapes)
            self.waypoints = grip
            return
        elif abs(turn) > PRUNE_SECTOR + self._turned_for(name):
            sign = np.sign(turn)

            def faced(name=name, sign=sign):
                return self._turn_needed(name) * sign < TURN_STOP

            plan = self._press_plan(sign, faced, lane_x, speed)
        elif self.arm.name != "panda":
            # the AR4: the arm's planner (arm.plan_cut) finds the orientation and the way in, checked against the
            # arm's real shapes (a wrist camera on a bracket reaches far out to the side of the gripper); with no way
            # in from where the hand is, from the arm's canonical start (as with the plate locked)
            return self._plan_reach([name], R_now, lane_x, speed, turnable=True)
        else:
            a, d = env.shoot_axis(name)
            cut = a + d * self.rng.uniform(0.031, 0.039) * SCALE
            u = d[:2] / np.linalg.norm(d[:2])
            back = self.rng.uniform(0.13, 0.15) * SCALE
            options = []
            for side in (1, -1):
                toward = side * np.array([-u[1], u[0], 0.0])
                R = self.prune_orientation(toward)
                options.append((self._clearance(name, cut, toward, R, back), side, toward, R))
            # Pointing even slightly out from the robot's base, the hand cannot keep its jaws upright (the arm runs
            # out of reach and rolls the wrist, swinging the lower finger into the main stem): of two clear paths,
            # the one pointing less outward.
            clear = [o for o in options if o[0] >= SIDE_CLEAR]
            if clear:
                _, _, toward, R = min(clear, key=lambda o: o[2][0])
            else:
                _, _, toward, R = max(options, key=lambda o: o[0])
            pre = cut - toward * back
            lane = np.array([min(lane_x, pre[0]), pre[1], pre[2]])

            def is_cut(name=name):
                return name in env.cut

            ajar = PRUNE_OPEN
            plan = [
                (lane, ajar, 0.35 * speed, 0, R),
                (pre, ajar, 0.25 * speed, 0, R),
                (cut, ajar, 0.10 * speed, 2, R),
                *self._settled_at(cut, R, ajar),
                (cut, 0.0, 0.0, 25, R, is_cut),  # close and hold until the shoot is cut
                (cut, 0.0, 0.0, 2, R),
                (cut, ajar, 0.0, 3, R),  # open: the cut part falls (on the plate, the pot or the table)
                (pre, ajar, 0.20 * speed, 0, R),
                (lane, ajar, 0.30 * speed, 0, R),
            ]
        stem = env.stem_axis()[0]
        if np.linalg.norm(self.des_pos[:2] - stem[:2]) < 0.15 * SCALE and self.des_pos[2] > 0.2 * SCALE:  # above the plant (at home)
            plan.insert(
                0, (np.array([lane_x, self.des_pos[1], self.des_pos[2]]), plan[0][1], 0.35 * speed, 0, plan[0][4])
            )
        if _angle(R_now, plan[0][4]) > 0.6:  # turn the hand where it is first (it swings up, away from the plant)
            plan.insert(0, (self.des_pos.copy(), plan[0][1], 0.1 * V, 0, self.R_down))
        self.waypoints = plan

    def _plan_reach(self, remaining, R_now, lane_x, speed, turnable=False):
        """Pruning with the plate locked (scenarios_reach.py): of the shoots left, the first, from the one pointing
        nearest the robot round to the one pointing farthest away, that the arm has a way in to from where the hand is
        (scenarios_reach.plan_cut: the gripper's orientation, the jaws' opening, the line in); then the cut as in
        _plan_prune (to the lane, back along the approach, in at the approach speed, close until cut, open, out the same
        way), with the plan's orientation and opening."""
        from .scenarios_reach import plan_cut  # imported here: it imports this module (for LANE_BACK)

        env = self.env
        s0 = self.rng.uniform(0.031, 0.039) * SCALE
        start = (self.des_pos.copy(), R_now, self.q_cmd.copy())
        # the shoots nearest to pointing at the robot first; the first with a way in is cut
        order = sorted(remaining, key=lambda n: abs(self._turn_needed(n)))
        plans = {}
        for n in order:
            p = plan_cut(env, n, start, cut_s=(s0, 0.042 * SCALE), rng=self.rng if self.diverse else None)
            if p is not None:
                plans[n] = p
                break
        if not plans:
            # nothing reachable from where the hand is: from the start the scenario's draw planned from, every shoot
            # was (arm.canonical_start); go there and plan again, unless already there (then hold: time runs out)
            pos, R_start, _ = arm_for(env).canonical_start(lane_x)
            self.prune_target = None
            at_start = np.linalg.norm(self.des_pos - pos) <= 0.01 and _angle(R_now, R_start) <= 0.05
            hopeless = turnable and not at_start and all(plan_cut(env, n, None, cut_s=(s0, 0.042 * SCALE)) is None for n in order)
            if not at_start and not hopeless:
                J = JOINT_MOVE if self.arm.JOINT_SPEED else None
                staging = [(np.array([lane_x, self.des_pos[1], self.des_pos[2]]), PRUNE_OPEN, 0.30 * speed, 0, R_now)]
                self.waypoints = (staging if self.des_pos[0] > lane_x + 0.01 else []) + [
                    (pos, PRUNE_OPEN, J or 0.30 * speed, 0, R_start)
                ]
            elif turnable and self.turn_tries < len(TURN_TRIES):
                # the plate can turn (the AR4 on prune and its kin): no way in to this shoot facing the robot, so turn
                # the plant a little either way (TURN_TRIES, from where the shoot first faced) and plan again
                if self.turn_tries == 0:
                    self.turn_base = self.env.plate_angle()
                goal = self.turn_base + TURN_TRIES[self.turn_tries]
                self.turn_tries += 1
                sign = float(np.sign(goal - self.env.plate_angle()))

                def turned(goal=goal, sign=sign):
                    return (goal - self.env.plate_angle()) * sign < TURN_STOP

                self.waypoints = self._press_plan(sign, turned, lane_x, speed)
            else:
                self.waypoints = [(self.des_pos.copy(), PRUNE_OPEN, 0.0, 10**6, R_now)]
            return
        ((name, p),) = plans.items()
        self.waypoints = self._grip_waypoints(name, p, R_now, lane_x, speed)

    def _any_grip(self, remaining, R_now, lane_x, speed):
        """The grip of the first of `remaining` (the nearest to facing the robot first) the arm's planner has a way in to
        from where the hand is, as waypoints; None if none has."""
        for n in sorted(remaining, key=lambda n: abs(self._turn_needed(n))):
            plan = self._planned_grip(n, R_now, lane_x, speed)
            if plan is not None:
                return plan
        return None

    def _planned_grip(self, name, R_now, lane_x, speed):
        """The grip of shoot `name` as the arm's planner finds a way in to it from where the hand is (the plate free to
        turn: the shoot faces the robot), as waypoints; None if it finds none."""
        from .scenarios_reach import plan_cut

        s0 = self.rng.uniform(0.031, 0.039) * SCALE
        start = (self.des_pos.copy(), R_now, self.q_cmd.copy())
        p = plan_cut(self.env, name, start, cut_s=(s0, 0.042 * SCALE), rng=self.rng if self.diverse else None)
        return None if p is None else self._grip_waypoints(name, p, R_now, lane_x, speed)

    def _grip_waypoints(self, name, p, R_now, lane_x, speed):
        """Waypoints of a planned grip (arm.CutPlan): to the lane, back along the approach, in at the approach speed,
        settle, close until gripped, open, out the same way."""
        env = self.env
        self.prune_target, self.reach_plan = name, p
        back = self.rng.uniform(0.13, 0.15) / 0.14  # a ratio
        pre = p.cut + (p.pre - p.cut) * back
        lane = np.array([min(lane_x, pre[0]), pre[1], pre[2]]) if p.lane[0] < p.pre[0] - 1e-9 else pre.copy()
        R, ajar = p.R, p.opening

        def is_cut(name=name):
            return name in env.cut

        J = JOINT_MOVE if self.arm.JOINT_SPEED else None  # (as the planner checked it: arm.Arm.plan_cut)
        plan = [
            (lane, ajar, J or 0.35 * speed, 0, R),
            (pre, ajar, J or 0.25 * speed, 0, R),
            (p.cut, ajar, 0.10 * speed, 2, R),
            *self._settled_at(p.cut, R, ajar),
            (p.cut, 0.0, 0.0, 25, R, is_cut),  # close and hold until the shoot is cut
            (p.cut, 0.0, 0.0, 2, R),
            (p.cut, ajar, 0.0, 3, R),  # open: the cut part falls
            (pre, ajar, 0.20 * speed, 0, R),
            (lane, ajar, J or 0.30 * speed, 0, R),
        ]
        if self.des_pos[0] > lane_x + 0.01:  # first back to the lane's plane in front of the plant, not turning: the
            # hand turns to the cut's orientation only there, clear of the plant
            plan.insert(0, (np.array([lane_x, self.des_pos[1], self.des_pos[2]]), ajar, J or 0.30 * speed, 0, R_now))
        self._planned = plan
        return plan

    def _press_plan(self, sign, faced, lane_x, speed):
        """Press the button that turns the plate in direction `sign` (+1 counter-clockwise) and hold it until `faced()`,
        then lift and move back toward the robot."""
        env = self.env
        button = next(b for b, (_, s) in BUTTONS.items() if s == sign)
        top = env.button_top(button)
        R = self.R_press
        # the lowest point of the closed fingertips (a corner, with the hand leaning) goes PRESS_DEPTH below the
        # cap's top; the centre of the fingertips over the cap's centre, coming straight down
        tip = R[:, 2] * self.fingertip
        lowest = min(
            (tip + R[:, 0] * x + R[:, 1] * y)[2]
            for x in (-self.tip_half, self.tip_half)
            for y in (-self.tip_half_y, self.tip_half_y)
        )
        press = top - tip + [0, 0, -PRESS_DEPTH - lowest + tip[2]]
        press[:2] = top[:2] - tip[:2]
        above = press + [0, 0, 0.09 * SCALE]
        until = faced
        if "sticky" in env.flags:  # scenario 'sticky': a press that does not turn the plate is let go and repeated
            stall = [0]

            def until(faced=faced, button=button, stall=stall):
                if faced():
                    return True
                stuck = env.button_travel(button) > PRESS_TRAVEL and abs(env.plate_speed()) < STALL_SPEED
                stall[0] = stall[0] + 1 if stuck else 0
                if stall[0] < STALL_STEPS:
                    return False
                stall[0] = 0
                again = [
                    (above, 0.0, 0.20 * speed, 0, self.R_press),
                    (press, 0.0, 0.08 * speed, 300, self.R_press, until),
                ]
                self.waypoints[self.wp + 1 : self.wp + 1] = again  # lift, then press again
                return True

        return [
            (above, 0.0, 0.40 * speed, 0, self.R_press),
            (press, 0.0, 0.08 * speed, 300, self.R_press, until),
            (above, 0.0, 0.30 * speed, 0, self.R_press),
            # back toward the robot before anything else: the shoot now faces the arm, leaves and all
            (np.array([lane_x - 0.03 * SCALE, above[1], 0.20 * SCALE]), 0.0, 0.30 * speed, 0, self.R_down),
        ]

    def _needs_new_plan(self):
        env = self.env
        if not env.on_table(env.target):
            return False
        moved = np.linalg.norm(env.object_pos(env.target)[:2] - self.planned_xy) > 0.015 * SCALE
        lifting = self.wp == len(self.waypoints) - 1
        return moved or (lifting and env.state()[-1] < 0.05)  # the fingers met: nothing is in them

    def _track(self):
        """Shift the remaining waypoints with an object that has moved a little; True if that was done."""
        env = self.env
        delta = env.object_pos(env.target)[:2] - self.planned_xy
        closing = self.waypoints[self.wp][1] < 0.5
        if closing or np.linalg.norm(delta) > TRACK_LIMIT:
            return False
        self.waypoints = [(p + np.array([delta[0], delta[1], 0.0]), *rest) for p, *rest in self.waypoints]
        self.planned_xy = self.planned_xy + delta
        return True

    def act(self):
        """The next command. For an arm with a joint speed cap (the AR4) the joints sent never jump: a plan made again
        from an arm held back starts its set-point where the arm is, and the command is brought there at the cap."""
        action = self._act()
        if self.arm.JOINT_SPEED:
            last = getattr(self, "_q_sent", None)
            if last is not None:
                step = self.arm.JOINT_SPEED / 20.0
                action[: self.env.nj] = last + np.clip(action[: self.env.nj] - last, -step, step)
            self._q_sent = action[: self.env.nj].astype(np.float64).copy()
        return action

    def _act(self):
        env = self.env
        if env.plant_task and "bumped" in env.events:  # scenario 'bump': the plate was turned under the plan
            self.replan()
        if self.reactive and not env.plant_task and self._needs_new_plan():
            if self._track():
                self.tracks += 1
            else:
                self.replans += 1
                self._plan(again=True)
        # (position, gripper, max speed m/s, dwell steps after arrival[, orientation[, condition]]): with a condition,
        # the waypoint is left once it holds after arrival, or when the dwell runs out
        if self.arm.FLIP:
            self._resolve_flip()
            # the AR4 on the plant: a waypoint not reached in STUCK_STEPS (the arm held back by something its plan did
            # not foresee) is given up, and the next step planned from where the arm is
            key = _WaypointKey(self.waypoints, self.wp)
            self._wp_age = self._wp_age + 1 if key == getattr(self, "_age_key", None) else 0
            self._age_key = key
            if self._wp_age > STUCK_STEPS and self.dwell == 0:
                if env.plant_task:
                    self.replan()
                else:  # a pick: plan it again from where the hand is (another approach is drawn)
                    self._plan(again=True)
                self._age_key = None
        target, grip, speed, dwell, *rest = self.waypoints[self.wp]
        R_target = rest[0] if rest else None
        until = rest[1] if len(rest) > 1 else None
        dt = 1.0 / 20.0
        if speed == JOINT_MOVE:
            return self._act_joint(target, grip, dwell, R_target, until, dt)
        delta = target - self.des_pos
        dist = np.linalg.norm(delta)
        step = speed * dt
        self.des_pos = target.copy() if dist <= step or speed == 0 else self.des_pos + delta / dist * step
        if R_target is None:
            dyaw = self.yaw_off - self.des_yaw
            self.des_yaw += np.clip(dyaw, -0.12, 0.12)
            turned = abs(self.yaw_off - self.des_yaw) < 1e-6
        else:  # turn toward the waypoint's orientation, at most turn_rate (0.08 rad) per control step
            if self.des_R is None:
                self.des_R = _rotz(self.des_yaw) @ self.R_home
            self.des_R, left = _turn_toward(self.des_R, R_target, self.turn_rate)
            turned = left <= self.turn_rate

        arrived = (
            np.linalg.norm(target - self.des_pos) < 1e-6 and np.linalg.norm(env.tcp_pos() - target) < 0.012 and turned
        )
        if arrived or speed == 0 or until is not None:  # a condition is watched (and its time limit runs) at once
            self.dwell += 1
            finished = self.dwell > dwell or (until is not None and until())
            if finished and self.wp < len(self.waypoints) - 1:
                self.wp += 1
                self.dwell = 0
            elif finished and env.plant_task:
                self._plan_prune()
        q_last = self.q_cmd
        if self.offset.any():  # settling: the correction is held while the hand stands, let go once it moves on
            if speed > 0:
                self.offset = self.offset * 0.7 if np.linalg.norm(self.offset) > 1e-4 else np.zeros(3)
            self.q_cmd = self.solve_ik(self.q_cmd, self.des_pos + self.offset, self.des_yaw, R_des=self.des_R)
        else:
            self.q_cmd = self.solve_ik(self.q_cmd, self.des_pos, self.des_yaw, R_des=self.des_R)
        if self.arm.JOINT_SPEED:  # the real arm's controller caps joint speed: so does the expert
            step = self.arm.JOINT_SPEED * dt
            self.q_cmd = q_last + np.clip(self.q_cmd - q_last, -step, step)
        return np.concatenate([self.q_cmd, [grip]]).astype(np.float32)

    def _turned_for(self, name):
        """How far (radians) the plate has been turned on purpose for a way in to shoot `name` (TURN_TRIES): the shoot
        may point that much more away from the robot; a new shoot starts the tries afresh."""
        if getattr(self, "_turn_shoot", None) != name:
            self._turn_shoot, self.turn_tries = name, 0
        return float(np.max(np.abs(TURN_TRIES[: self.turn_tries]))) if self.turn_tries else 0.0

    def _act_joint(self, target, grip, dwell, R_target, until, dt):
        """A waypoint reached in joint space (speed JOINT_MOVE): the joints move together in a straight line toward the
        pose's joints (arm.Arm.joint_goal, found when the waypoint begins), the one with the furthest to go at the arm's
        JOINT_SPEED; the set-point follows the joints. A pose with no joints that reach it is skipped."""
        env = self.env
        key = _WaypointKey(self.waypoints, self.wp)
        if key != getattr(self, "_joint_key", None):
            self._joint_key = key
            self._joint_goal = self.arm.joint_goal(self.q_cmd, target, R_target)
        if self._joint_goal is None:
            arrived = True
        else:
            self.q_cmd, at = joint_step(self.q_cmd, self._joint_goal, self.arm.JOINT_SPEED * dt)
            self.des_pos, self.des_R = self.arm.pose(self.q_cmd)
            arrived = at and np.linalg.norm(env.tcp_pos() - target) < 0.012
        if arrived or until is not None:
            self.dwell += 1
            finished = self.dwell > dwell or (until is not None and until()) or self._joint_goal is None
            if finished and self.wp < len(self.waypoints) - 1:
                self.wp += 1
                self.dwell = 0
            elif finished and env.plant_task:
                self._plan_prune()
        return np.concatenate([self.q_cmd, [grip]]).astype(np.float32)

    def _resolve_flip(self):
        """An arm whose wrist cannot turn a full turn (the AR4: FLIP): on starting a waypoint with an orientation, take
        it with the jaws either way round (they are alike), whichever the arm reaches there from its joints now, with
        the least joint travel; the waypoint's later ones with the same orientation follow it."""
        key = _WaypointKey(self.waypoints, self.wp)
        if key == getattr(self, "_flip_key", None) or getattr(self, "_planned", None) is self.waypoints:
            return  # (a planned grip's orientations are the planner's, checked for collisions as they are)
        self._flip_key = key
        target, grip, speed, dwell, *rest = self.waypoints[self.wp]
        if not rest or rest[0] is None:
            return
        R = rest[0]
        flip = np.diag([-1.0, -1.0, 1.0])
        best = None
        for Rc in (R, R @ flip):
            q = self.arm.ik(self.q_cmd, target, Rc, iters=150)
            p, Rq = self.arm.pose(q)
            ok = np.linalg.norm(p - target) < 0.003 and _angle(Rq, Rc) < 0.03 and self.arm.within_limits(q, 0.02)
            ok = ok and self.arm.clearance(q, grip, {}) > 0  # (the arm clear of itself)
            cost = (not ok, float(np.abs(q - self.q_cmd).sum()))
            if best is None or cost < best[0]:
                best = (cost, Rc)
        Rc = best[1]
        if Rc is R:
            return
        for i in range(self.wp, len(self.waypoints)):  # this waypoint and the following ones in the same orientation
            w = self.waypoints[i]
            if len(w) > 4 and w[4] is not None and _angle(w[4], R) < 1e-6:
                self.waypoints[i] = (*w[:4], Rc, *w[5:])
            elif len(w) > 4 and w[4] is not None:
                break

    def _settled_at(self, cut, R, grip):
        """The settle waypoint (`settle`): at the cut, the jaws open, until the hand has settled or SETTLE_STEPS."""
        from .arm import SETTLE_STEPS

        arm = arm_for(self.env)

        def settled():
            self.offset, done = arm.settle_step(self.offset, cut, R)
            return done

        return [(cut, grip, 0.0, SETTLE_STEPS, R, settled)] if self.settle else []


# Where an episode may start when it does not start at the home pose: gripper position (metres) and yaw.
START_X, START_Y, START_Z = tuple((a * SCALE, b * SCALE) for a, b in ((0.35, 0.65), (-0.25, 0.25), (0.22, 0.45)))
START_X = (START_X[0] + SHIFT, START_X[1] + SHIFT)
START_YAW = (-0.6, 0.6)


def random_start(env: PickupEnv, expert: ScriptedExpert, seed: int):
    """Move the arm to a random pose above the table, gripper pointing down, before the episode begins.

    From the home pose every reach is a straight line that starts at the same point, so a few steps in,
    the arm's own position says where it is heading and the cameras are no longer needed to know the
    goal. With a start that varies, the position of the arm alone says little. Returns (observation,
    yaw offset) and expects env.reset(seed) to have been called; pass the yaw to ScriptedExpert.reset.
    """
    rng = np.random.default_rng([seed, 13])  # its own stream: the layout of `seed` is unchanged
    pos = np.array([rng.uniform(*START_X), rng.uniform(*START_Y), rng.uniform(*START_Z)])
    yaw = float(rng.uniform(*START_YAW))
    q = expert.solve_ik(expert.arm.facing(pos), pos, yaw, iters=200)
    if expert.arm.name != "panda" and not _start_ok(env, expert, q, pos, yaw):
        # the AR4: a draw it cannot reach pointing down (inside its joints' limits), or, on the plant tasks, one
        # among the plant (clear_of_plant), is drawn again from the same stream; the first that is fit is the start
        for _ in range(CLEAR_TRIES):
            pos = np.array([rng.uniform(*START_X), rng.uniform(*START_Y), rng.uniform(*START_Z)])
            yaw = float(rng.uniform(*START_YAW))
            q = expert.solve_ik(expert.arm.facing(pos), pos, yaw, iters=200)
            if _start_ok(env, expert, q, pos, yaw):
                break
    return env.set_arm(q), yaw


def _start_ok(env, expert, q, pos, yaw):
    arm = expert.arm
    if not arm._reaches(q, pos, _rotz(yaw) @ expert.R_home):
        return False
    if not env.plant_task:
        return True
    from .scenarios_reach import plant_obstacles  # imported here: it imports this module

    arm.data.qpos[:] = env.data.qpos
    return clear_of_plant(env, arm.pose(q)[0]) and arm.clearance(q, 1.0, plant_obstacles(env)) > 0.01


# Architecture v3 (tutorial/architecture-v3.md, fact 4): a start drawn as random_start draws it, but clear of the plant.
# The expert, started at random, touches the flower in about a quarter of the episodes, from poses among the shoots and
# from poses behind the plant (seen from the robot), whose way to the lane in front of it passes the flower. A start is
# clear when the gripper is at least FRONT in front of the main stem's axis (toward the robot) and at least CLEARANCE
# from it (seen from above); a draw that is not is drawn again from the same stream. With CLEARANCE the expert solves
# 98 to 100 of 100 validation layouts of each situation and 291 to 298 of 300 more (calibrate_v3.py --starts; the lab
# notebook has the table); at 0.12 m, 97 to 98 of 100.
FRONT = 0.05 * SCALE  # metres
CLEARANCE = 0.15 * SCALE  # metres
CLEAR_TRIES = 100


def clear_of_plant(env: PickupEnv, pos, clearance: float = CLEARANCE) -> bool:
    """Is a gripper at `pos` (world, metres) clear of the plant: at least FRONT in front of the main stem's axis (toward
    the robot, REACH_AZIMUTH) and at least `clearance` from it, seen from above?"""
    base, up = env.stem_axis()
    rel = np.asarray(pos, dtype=float) - base
    flat = rel - up * (rel @ up)
    toward = np.array([np.cos(REACH_AZIMUTH), np.sin(REACH_AZIMUTH), 0.0])
    return bool(flat @ toward >= FRONT and np.linalg.norm(flat) >= clearance)


def clear_start(env: PickupEnv, expert: ScriptedExpert, seed: int, clearance: float = CLEARANCE):
    """random_start's draw kept clear of the plant (clear_of_plant): the first of the poses drawn from random_start's
    own stream whose gripper is clear, its first draw when that one is; the home pose if none of CLEAR_TRIES is.
    Returns (observation, yaw offset) like random_start; expects env.reset(seed) to have been called."""
    rng = np.random.default_rng([seed, 13])  # random_start's stream: a clear first draw is random_start's pose
    for _ in range(CLEAR_TRIES):
        pos = np.array([rng.uniform(*START_X), rng.uniform(*START_Y), rng.uniform(*START_Z)])
        yaw = float(rng.uniform(*START_YAW))
        q = expert.solve_ik(expert.arm.facing(pos), pos, yaw, iters=200)
        expert.ik_data.qpos[: env.nj] = q
        mujoco.mj_kinematics(env.model, expert.ik_data)
        if clear_of_plant(env, expert.ik_data.site_xpos[env.tcp_id], clearance):
            return env.set_arm(q), yaw
    return env.set_arm(env.data.qpos[: env.nj].copy()), 0.0


def ready_start(env: PickupEnv, expert: ScriptedExpert, max_steps: int = 300):
    """Deployment's start (rig.READY): from the home pose the episode began at, a scripted move in joint space (every
    joint together, at most rig.READY_JOINT_SPEED) to the ready pose in front, the home posture turned on joint 1 toward
    the work area (arm.Arm.q_front), the jaws open; the policy is handed the arm there. The move's steps do not count
    against the episode. Returns (observation, yaw offset 0)."""
    from .arm import joint_step
    from .env import CONTROL_HZ
    from .rig import READY_JOINT_SPEED

    goal = expert.arm.q_front.copy()
    q = env.data.qpos[: env.nj].copy()
    obs = None
    for _ in range(max_steps):
        q, arrived = joint_step(q, goal, READY_JOINT_SPEED / CONTROL_HZ)
        obs, _, _ = env.step(np.append(q, 1.0))
        if arrived and np.max(np.abs(env.data.qpos[: env.nj] - goal)) < 0.01:
            break
    env.steps = 0
    env.closes = []
    return (obs if obs is not None else env.get_obs()), 0.0
