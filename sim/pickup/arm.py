"""The arm: what the plant scenarios need to know about the robot that works on the plant, kept in one place.

Two arms (robot.py chooses one per process): AR4Arm, the Annin AR4 with its two-jaw servo gripper (six joints, so the
inverse kinematics has no redundancy and each candidate orientation is checked for reach as it is: no posture bias,
both ways round of the jaws tried against the wrist's joint limits), and PandaArm, the Franka Panda (seven joints).
Both share the planning (Arm). In the names here a "cut" is a grip: the jaws closing on a shoot at its grip point
(env.py); the Panda era's cut and the AR4's grip are approached the same way.

Everything here is specific to the arm and its gripper (originally a Franka Panda with its parallel jaws): the gripper's frame (the tool centre point `tcp`, pointing along its z axis, the jaws closing along its y
axis), how wide the jaws open, the inverse kinematics and its joint limits, which collision shapes belong to the arm,
and how a cut is approached (the wrist's orientation for a stem segment and the line in). The scenarios (scenarios.py,
scenarios_reach.py) say what the plant looks like, what is in the way and what counts as success; they and the expert
ask the arm only `plan_cut` (a reachable, collision-free way to cut this shoot, or None).
Moving to another arm means writing another class with the same methods (`arm_for` picks it), not touching the
scenarios.

A cut, as this gripper makes it: the jaws close across the segment, so the segment lies in the fingers' plane (the
tcp's x-z plane) and crosses the closing axis y at right angles. Given the segment's direction d, the gripper may point
along any direction a at right angles to d, a = cos(phi) b1 + sin(phi) b2, where b1 is level and at right angles to d
and b2 is at right angles to both, pointing up (phi = 0 or pi: in from the side, level; phi < 0: the hand above the
segment, pointing down onto it; phi > 0: the hand below it, pointing up). It may also lean along d by psi (the hand
moved back toward the segment's base, psi > 0, or out toward its tip, psi < 0), the segment then crossing the fingers'
plane at that angle. The orientation the existing expert uses for prune (level, the jaws closing straight up and down,
expert.ScriptedExpert.prune_orientation) is one more candidate, tried first, so that where it is clear the new plans
look like the old ones.

A plan is checked as the expert will follow it (expert.ScriptedExpert._plan_reach), from where its set-point is: back
to the lane's plane in front of the plant, along it to the point level with the approach while turning to the cut's
orientation, to a point back along the approach, in to the cut, every control step as the expert's waypoint follower
moves its set-point (the speeds it uses, 0.08 rad of turn a step) and solved with the expert's own inverse kinematics
(damped least squares from the last pose, 30 iterations, a bias toward the home posture, the joints clipped to their
limits). Each pose must be reached to REACH_TOL and REACH_TOL_ROT with every joint LIMIT_MARGIN inside its limits, and
the arm's collision shapes (links 4 to 7, the hand and the open fingers) must keep each obstacle's margin (the caller
gives one per obstacle; MuJoCo's geom distance). The opening of the jaws is part of the plan: narrower jaws pass closer
to a stem or a leaf.

What is specific to this arm, and would be rewritten for another: the tcp frame and which axis the jaws close along
(cut_orientation, legacy_orientation), the jaws' travel (FINGER_TRAVEL, JAW_OPENINGS), the inverse kinematics and its
posture bias (ik), the joint limits (within_limits), which bodies are checked for collisions (CHECK_LINKS), the
candidate approaches (PHIS, PSIS: what this wrist can turn to), and how the hand settles before the jaws close (the
arm's sag and lag under its position servos: settle_step).
"""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .env import HOME_Q, SCALE

V = SCALE  # the expert's speeds (m/s) scale with the scene

REACH_TOL, REACH_TOL_ROT = 0.004, 0.05  # metres, radians: a pose solved to within these is reachable
SELF_MARGIN = 0.005  # metres the arm keeps from itself (AR4Arm: its wrist and camera mount from its base and first links)
MARGIN = 0.008  # metres the arm keeps from an obstacle on the way in (at the cut too), unless the caller says more
JAW_OPENINGS = (0.6, 0.45, 0.35)  # Panda: gripper commands tried, widest first (0.6: 48 mm, as the existing expert cuts)
CROSS_MAX = 50  # degrees: the segment at most this far from square across the closing jaws (a cut needs within 45)
BRANCH_TOL = 0.3  # radians: a plan ends with every joint this near the canonical start's (canonical_start)
LIMIT_MARGIN = 0.1  # radians: a plan keeps every joint this far inside its limits (near them the arm cannot follow)
# Settling before the jaws close (the expert's `settle` option): held still under its position servos the arm sags and
# lags its set-point by millimetres, mostly downward, and the jaws used to shut while the hand was still on its way.
# The rule: at the cut, before closing, the set-point is corrected by SETTLE_GAIN of the hand's remaining error every
# control step (the sag taken out) until the hand's error along the closing jaws is under SETTLE_HEIGHT and its speed
# under SETTLE_SPEED, or SETTLE_STEPS have passed; the correction is held while the jaws close and let go on the way
# out.
SETTLE_HEIGHT, SETTLE_SPEED, SETTLE_STEPS, SETTLE_GAIN, SETTLE_MAX = 0.001, 0.005, 40, 0.3, 0.015
PHIS = np.radians([0, 180, -30, 210, -55, 235, 30, 150, -80, 260, 55, 125, 80, 100])  # the approach around d
PSIS = np.radians([0, -20, 20, -40])  # the lean along d


JOINT_MOVE = -1.0  # a move's speed that says: in joint space (Arm.check, the expert's waypoints)


def joint_step(q, q_goal, step):
    """One control step of a joint-space move: every joint toward q_goal, together (a straight line in joint space),
    the one with the furthest to go moving `step`. Returns (q, arrived)."""
    delta = q_goal - q
    far = float(np.max(np.abs(delta)))
    if far <= step:
        return q_goal.copy(), True
    return q + delta * (step / far), False


def _angle(R1, R2):
    return float(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1) / 2, -1, 1)))


def _turn_toward(R, R_target, max_angle):
    """R turned toward R_target by at most max_angle about the axis that joins them (expert._turn_toward)."""
    q, qt, dq, inv = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    mujoco.mju_mat2Quat(qt, R_target.reshape(-1))
    mujoco.mju_negQuat(inv, q)
    mujoco.mju_mulQuat(dq, qt, inv)
    if dq[0] < 0:
        dq = -dq
    angle = 2 * np.arccos(np.clip(dq[0], -1, 1))
    if angle <= max_angle:
        return R_target.copy()
    axis = dq[1:] / np.linalg.norm(dq[1:])
    step, out = np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(step, axis, max_angle)
    mujoco.mju_mulQuat(out, step, q)
    R_out = np.zeros(9)
    mujoco.mju_quat2Mat(R_out, out)
    return R_out.reshape(3, 3)


def segment_frame(d):
    """(b1, b2) for a segment along unit d: b1 level and at right angles to d, b2 at right angles to both, pointing up.
    (For a segment pointing straight up or down b1 is taken along the world's y.)"""
    b1 = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(b1) < 1e-6:
        b1 = np.array([0.0, 1.0, 0.0])
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(b1, d)
    return b1, b2 / np.linalg.norm(b2)


@dataclass
class CutPlan:
    """A way to cut a segment: the gripper's orientation R, the cut point, the point back along the approach (pre),
    the point on the lane in front of the plant (lane), the gripper command for the open jaws, and how it was found."""

    R: np.ndarray
    cut: np.ndarray
    pre: np.ndarray
    lane: np.ndarray
    opening: float
    phi: float  # radians (None for the existing expert's orientation)
    psi: float
    clearance: float  # least distance of the arm to the obstacles on the way, metres
    kind: str = "level"  # "legacy" (the existing expert's), "level" (|phi| or |phi - pi| < 45 deg), "above", "below"
    extra: dict = field(default_factory=dict)


def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Arm:
    """What every arm shares: the inverse kinematics, the checks and the planning. Subclasses set the jaws' openings
    to try (JAW_OPENINGS), the posture bias (POSTURE_GAIN), whether the jaws may be turned half a turn about the tool
    axis to keep the wrist inside its limits (FLIP), and the orientation pointing down (R_down)."""

    name = ""
    JAW_OPENINGS = JAW_OPENINGS
    POSTURE_GAIN = 0.05  # null-space pull toward the home posture (an arm with joints to spare)
    FLIP = False
    JOINT_SPEED = None  # rad/s the expert keeps every joint under (None: no limit)
    JOINT_COST = None  # per joint, the inverse kinematics' cost of moving it (None: all alike)

    def __init__(self, env):
        self.env = env
        m = env.model
        self.robot = env.robot
        self.nj = nj = env.nj
        self.data = mujoco.MjData(m)
        self.tcp = env.tcp_id
        self.lo, self.hi = env.ctrl_lo.copy(), env.ctrl_hi.copy()
        bodies = {m.body(n).id for n in self.robot.check_links}
        self.geoms = [
            g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]
        self.data.qpos[:nj] = HOME_Q
        mujoco.mj_kinematics(m, self.data)
        p = self.data.site_xpos[self.tcp]
        self._home_azimuth = float(np.arctan2(p[1], p[0]))
        # the home posture turned on joint 1 to face the work area (+x): the reference pose of every top-down move
        self.q_front = self.facing(np.array([1.0, 0.0, 0.0]))
        self.data.qpos[:nj] = self.q_front
        mujoco.mj_kinematics(m, self.data)
        self.R_home = self.data.site_xmat[self.tcp].reshape(3, 3).copy()
        self.R_down = self.down_orientation()
        self._fromto = np.zeros(6)
        self._eye6, self._eyen = np.eye(6), np.eye(nj)
        self._wi = None if self.JOINT_COST is None else 1.0 / np.asarray(self.JOINT_COST, dtype=float)
        self.self_pairs = self._self_pairs()
        self._starts = {}
        self._data0 = mujoco.MjData(m)  # the scratch data as built: every episode starts its planning from it
        mujoco.mj_copyData(self._data0, m, self.data)

    def reset(self):
        """Forget the last episode: the scratch data back to its state as built, the cached starts dropped. Without it
        the inverse kinematics of an episode depended (in the last bits of a float) on the episodes the process ran
        before it, through the scratch data's other joints, and a replay in another process parted from its recording
        a few dozen frames in."""
        mujoco.mj_copyData(self.data, self.env.model, self._data0)
        self._starts = {}

    def facing(self, pos):
        """A seed for the inverse kinematics toward `pos`: the home posture with joint 1 turned so that the gripper
        faces pos's direction seen from above (for the Panda, whose home already faces the work area, the home
        posture). A 6-joint arm's solver follows the branch it starts on; from the AR4's home, which points to the
        side, it can fold the arm back over its shoulder."""
        q = HOME_Q.copy()
        if self.FLIP:
            turn = float(np.arctan2(pos[1], pos[0])) - self._home_azimuth
            q[0] = np.clip(HOME_Q[0] + (turn + np.pi) % (2 * np.pi) - np.pi, self.lo[0], self.hi[0])
        return q

    def down_orientation(self):
        """Pointing straight down with the jaws closing along the table's y (the hand's long side across the table)."""
        return _rotz(np.pi / 2) @ self.R_home

    # ------------------------------------------------------------------------------------------------ kinematics
    def ik(self, q_init, pos, R_des, iters=30, damping=0.05):
        """The expert's inverse kinematics (expert.ScriptedExpert.solve_ik with an orientation): damped least squares
        from q_init, a null-space bias toward the home posture, the joints clipped to their limits."""
        return self._dls(q_init, pos, R_des, iters, damping)

    def _dls(self, q_init, pos, R_des, iters=30, damping=0.05):
        """Damped least squares from q_init. Stops early once converged, or once ten iterations have taken less than
        2% off the error (a pose out of reach from this start: the multi-start of AR4Arm.ik tries elsewhere)."""
        m, d, sid = self.env.model, self.data, self.tcp
        q = np.array(q_init, dtype=float)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        J, e = np.empty((6, self.nj)), np.empty(6)
        lam = damping**2 * self._eye6
        last = np.inf
        for it in range(iters):
            d.qpos[: self.nj] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[sid].reshape(3, 3)
            e[:3] = pos - d.site_xpos[sid]
            # 0.5 * the sum of the columns' cross products (the expert's orientation error), written out: faster
            a, b = R, R_des
            e[3] = 0.5 * (a[1] @ b[2] - a[2] @ b[1])
            e[4] = 0.5 * (a[2] @ b[0] - a[0] @ b[2])
            e[5] = 0.5 * (a[0] @ b[1] - a[1] @ b[0])
            ep, er = np.sqrt(e[:3] @ e[:3]), np.sqrt(e[3:] @ e[3:])
            if ep < 2e-4 and er < 2e-3:
                break
            if it % 10 == 0:
                err = ep + 0.1 * er
                if err > 0.98 * last:
                    break
                last = err
            mujoco.mj_jacSite(m, d, jacp, jacr, sid)
            J[:3], J[3:] = jacp[:, : self.nj], jacr[:, : self.nj]
            JW = J if self.JOINT_COST is None else J * self._wi  # weighted: a costly joint moves only where needed
            if self.POSTURE_GAIN:
                J_pinv = JW.T @ np.linalg.solve(JW @ J.T + lam, self._eye6)
                dq = J_pinv @ e + (self._eyen - J_pinv @ J) @ (self.POSTURE_GAIN * (HOME_Q - q))
            else:
                dq = JW.T @ np.linalg.solve(JW @ J.T + lam, e)
            q = np.minimum(np.maximum(q + dq, self.lo), self.hi)
        return q

    def pose(self, q):
        d = self.data
        d.qpos[: self.nj] = q
        mujoco.mj_kinematics(self.env.model, d)
        return d.site_xpos[self.tcp].copy(), d.site_xmat[self.tcp].reshape(3, 3).copy()

    def within_limits(self, q, margin=LIMIT_MARGIN):
        return bool(np.all(q >= self.lo + margin) and np.all(q <= self.hi - margin))

    def tcp_velocity(self):
        """The gripper centre's linear velocity in the environment now (world frame, m/s)."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.env.model, self.env.data, mujoco.mjtObj.mjOBJ_SITE, self.tcp, v, 0)
        return v[3:]

    def settle_step(self, offset, target, R):
        """One control step of settling at `target` with the jaws closing along R's y axis: (the set-point's corrected
        offset, whether the hand has settled: its error along the closing axis under SETTLE_HEIGHT and its speed under
        SETTLE_SPEED). The offset grows by SETTLE_GAIN of the remaining error, at most SETTLE_MAX in all."""
        err = target - self.env.tcp_pos()
        settled = abs(err @ R[:, 1]) < SETTLE_HEIGHT and np.linalg.norm(self.tcp_velocity()) < SETTLE_SPEED
        if not settled:
            offset = offset + SETTLE_GAIN * err
            n = np.linalg.norm(offset)
            if n > SETTLE_MAX:
                offset = offset * (SETTLE_MAX / n)
        return offset, settled

    # ------------------------------------------------------------------------------------------------ the gripper
    def jaw_width(self, command):
        """Metres between the jaws at a gripper command (0 shut, 1 fully open)."""
        return self.robot.jaw_width(command)

    def cut_orientation(self, d, phi, psi, R_ref):
        """The gripper's orientation for a cut of a segment along d, approached at phi around it and leaning psi along
        it (see the module's docstring); of the two orientations (the jaws either way round), the nearer R_ref."""
        b1, b2 = segment_frame(d)
        a = np.cos(phi) * b1 + np.sin(phi) * b2
        z = np.cos(psi) * a + np.sin(psi) * d
        z /= np.linalg.norm(z)
        x = d - (d @ z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        cands = [np.stack([x, y, z], axis=1), np.stack([-x, -y, z], axis=1)]
        return min(cands, key=lambda R: _angle(R, R_ref))

    def legacy_orientation(self, toward):
        """The existing expert's cut orientation: level, pointing along `toward`, the jaws closing straight up and
        down; of the two, the nearer pointing down (expert.ScriptedExpert.prune_orientation)."""
        z = toward / np.linalg.norm(toward)
        cands = [np.stack([np.cross(y, z), y, z], axis=1) for y in (np.array([0.0, 0, 1]), np.array([0.0, 0, -1]))]
        return min(cands, key=lambda R: _angle(R, self.R_down))

    # ------------------------------------------------------------------------------------------------ checking
    def clearance(self, q, opening, obstacles, distmax=0.05):
        """Least clearance (metres, at most distmax) of the arm's collision shapes at joints q with the jaws open at
        `opening` to `obstacles`, {geom: margin}: the distance to each geom (MuJoCo's geom distance, negative inside)
        less its margin, so that 0 is the margin reached (the environment's current state for everything else)."""
        m, d = self.env.model, self.data
        d.qpos[: self.nj] = q
        d.qpos[self.nj] = d.qpos[self.nj + 1] = self.robot.jaw_q(opening)
        mujoco.mj_kinematics(m, d)
        best = distmax
        for o, margin in obstacles.items():
            for g in self.geoms:
                best = min(best, mujoco.mj_geomDistance(m, d, g, o, distmax + margin, self._fromto) - margin)
        for g, o in self.self_pairs:  # the arm against itself (the AR4: its wrist camera's mount against its base)
            best = min(best, mujoco.mj_geomDistance(m, d, g, o, distmax + SELF_MARGIN, self._fromto) - SELF_MARGIN)
        return best

    def _self_pairs(self):
        """Pairs of the arm's own collision shapes that can meet: (the wrist and what it carries, from joint 5 out, and
        the forearm) against (the base, the first three links), except pairs MuJoCo does not collide (a contact
        exclusion, or a body and its parent). Empty for the Panda (its checks are the obstacles')."""
        if not self.FLIP:
            return []
        m = self.env.model
        names = lambda bs: {m.body(b).id for b in bs}  # noqa: E731
        hand = names(self.robot.check_links[4:])  # what link 6 carries: the gripper, the jaws, a camera's mount
        near = names(("base_link", "link_1", "link_2", "link_3"))
        wrist = names(("link_4", "link_5", "link_6"))
        excluded = set(int(x) for x in m.exclude_signature)
        out = []
        geoms = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        for g in geoms:
            for o in geoms:
                b1, b2 = int(m.geom_bodyid[g]), int(m.geom_bodyid[o])
                if not ((b1 in hand and b2 in near | wrist) or (b1 in wrist and b2 in near)) or b1 == b2:
                    continue
                if (min(b1, b2) << 16) + max(b1, b2) in excluded or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                    continue
                out.append((g, o))
        return out

    def check(self, moves, pos, R, q0, opening, obstacles, stop_below=None, dt=0.05, turn_rate=0.08):
        """Follow `moves` [(target, R, speed m/s), ...] as the expert's waypoint follower does, from the set-point
        (pos, R) with the joints at q0: every control step (dt) the set-point moves up to speed * dt toward the target
        while its orientation turns up to turn_rate toward R, and the joints are solved from the last ones (30
        iterations, as the expert). Returns (least clearance on the way, the last joints), or None if a pose on the way
        is not reached or the clearance falls below `stop_below` (the check then stops early)."""
        q, worst = np.array(q0, dtype=float), np.inf
        self.data.qpos[:] = self.env.data.qpos  # the env's state (shoots, plate) once: only the arm moves
        pos, R = np.array(pos, dtype=float), R.copy()
        for target, Rm, speed in moves:
            if speed == JOINT_MOVE:  # in joint space: straight to the pose's joints (Arm.joint_goal), at JOINT_SPEED
                q_goal = self.joint_goal(q, target, Rm)
                if q_goal is None:
                    self.last_fail = "unreached on the way"
                    return None
                while True:
                    q, done = joint_step(q, q_goal, self.JOINT_SPEED * dt)
                    worst = min(worst, self.clearance(q, opening, obstacles))
                    if stop_below is not None and worst < stop_below:
                        self.last_fail = "blocked on the way"
                        return None
                    if done:
                        break
                pos, R = self.pose(q)
                continue
            for _ in range(2000):
                delta = target - pos
                dist = np.linalg.norm(delta)
                pos = target.copy() if dist <= speed * dt else pos + delta / dist * speed * dt
                R = _turn_toward(R, Rm, turn_rate)
                q_ik = self.ik(q, pos, R, iters=30)
                px, Rq = self.pose(q_ik)
                if np.linalg.norm(px - pos) > REACH_TOL or _angle(Rq, R) > REACH_TOL_ROT or not self.within_limits(q_ik):
                    self.last_fail = "unreached on the way"
                    return None
                # the joints as the expert commands them: no faster than JOINT_SPEED (its next solve starts there)
                q = q_ik if self.JOINT_SPEED is None else q + np.clip(q_ik - q, -self.JOINT_SPEED * dt, self.JOINT_SPEED * dt)
                worst = min(worst, self.clearance(q, opening, obstacles))
                if stop_below is not None and worst < stop_below:
                    self.last_fail = "blocked on the way"
                    return None
                if dist <= speed * dt and _angle(R, Rm) < 1e-6:
                    break
        if self.JOINT_SPEED is not None:  # the joints catch up with the last set-point
            for _ in range(60):
                q_ik = self.ik(q, pos, R, iters=30)
                if np.max(np.abs(q_ik - q)) < 1e-4:
                    break
                q = q + np.clip(q_ik - q, -self.JOINT_SPEED * dt, self.JOINT_SPEED * dt)
                worst = min(worst, self.clearance(q, opening, obstacles))
        return worst, q

    # ------------------------------------------------------------------------------------------------ planning
    def plan_cut(
        self,
        a,
        d,
        cut_s,
        obstacles,
        lane_x,
        start,
        back=0.14 * SCALE,
        legacy_toward=None,
        kinds=None,
        pose_ok=None,
        slack=0.0,
        rng=None,
    ):
        """(`rng`: the candidates in a random order drawn from it, so that the plan is any of the ways in, not the
        first in the fixed order: the expert's broad approaches, ScriptedExpert(diverse=True).)

        A reachable, collision-free way to cut the segment from `a` along unit `d` at one of the distances `cut_s`
        (metres along it), keeping MARGIN from `obstacles`, or None. `start` = (position, orientation, joints) of the
        set-point the expert starts from. The way in, as the expert takes it (expert.ScriptedExpert._plan_reach): back
        to the lane's plane (x = lane_x, in front of the plant) at the start's height without turning, along the lane
        to the point level with the approach turning to the cut's orientation, to the point `back` metres back along
        the approach, in to the cut. Candidates, in order: the existing expert's orientation from either side
        (`legacy_toward`: the level directions it would take, best first), then every phi and psi of PHIS and PSIS; for
        each the widest opening of JAW_OPENINGS that keeps MARGIN at the cut, and the cut points in turn. `kinds`
        limits the candidates to those kinds ("legacy", "level", "above", "below"); `pose_ok(cut, R, opening)` may
        refuse a cut pose for reasons of the task's (the caller's). Returns the first candidate whose whole way keeps
        MARGIN, and `slack` more (a scenario's draw asks for some, so that the plan made later from the hand's own
        state, with the plant settled, finds a way too)."""
        pos0, R0, q0 = start
        cands = []
        for toward in legacy_toward or ():
            cands.append(("legacy", None, 0.0, self.legacy_orientation(toward)))
        for psi in PSIS:
            for phi in PHIS:
                cands.append((_kind(phi), phi, psi, self.cut_orientation(d, phi, psi, R0)))
        if kinds is not None:
            cands = [c for c in cands if c[0] in kinds]
        if self.FLIP:  # the jaws are alike: each orientation also half a turn about the tool axis (the wrist's limits)
            cands = [c for k, p, s_, R in cands for c in ((k, p, s_, R), (k, p, s_, R @ np.diag([-1.0, -1.0, 1.0])))]
        if rng is not None:
            cands = [cands[i] for i in rng.permutation(len(cands))]
        tried = 0
        for kind, phi, psi, R in cands:
            if abs(d @ R[:, 1]) > np.cos(np.radians(CROSS_MAX)):
                continue  # the jaws would close (nearly) along the segment
            z = R[:, 2]
            for s in cut_s:
                tried += 1
                cut = a + d * s
                q_cut = self.ik(q0, cut, R, iters=80)  # can the cut be reached at all, and is it clear?
                px, Rq = self.pose(q_cut)
                if (
                    np.linalg.norm(px - cut) > REACH_TOL
                    or _angle(Rq, R) > REACH_TOL_ROT
                    or not self.within_limits(q_cut)
                ):
                    break  # (the other cut points of this orientation are as far)
                self.data.qpos[:] = self.env.data.qpos
                openings = [o for o in self.JAW_OPENINGS if pose_ok is None or pose_ok(cut, R, o)]
                opening = next((o for o in openings if self.clearance(q_cut, o, obstacles) >= slack), None)
                if opening is None:
                    continue
                pre = cut - z * back
                lane = np.array([min(lane_x, pre[0]), pre[1], pre[2]])
                moves = []
                # an arm with a joint speed limit (the AR4) turns and travels to the lane and back along the approach
                # in joint space: a straight line through its joints, which never asks the wrist for an orientation
                # its joint 6 cannot turn through on the way; the approach itself is a straight line
                J = JOINT_MOVE if self.JOINT_SPEED else None
                if pos0[0] > lane_x + 0.01:
                    moves.append((np.array([lane_x, pos0[1], pos0[2]]), R0, J or 0.30 * V))
                moves += [(lane, R, J or 0.35 * V), (pre, R, J or 0.25 * V), (cut, R, 0.10 * V)]
                # and back out, then to the canonical start: the arm must end in the posture it starts from there
                # (the inverse kinematics follows a branch from pose to pose; one plan that swings the elbow over
                # would leave every later plan, and the draw's promise, on another branch)
                home_pos, home_R, home_q = self.canonical_start(lane_x)
                moves += [(pre, R, 0.20 * V), (lane, R, J or 0.30 * V), (home_pos, home_R, J or 0.30 * V)]
                out = self.check(moves, pos0, R0, q0, opening, obstacles, stop_below=slack)
                if out is not None and np.max(np.abs(out[1] - home_q)) > BRANCH_TOL:
                    self.last_fail = "ends on another branch"
                if out is None or np.max(np.abs(out[1] - home_q)) > BRANCH_TOL:
                    continue
                return CutPlan(
                    R=R,
                    cut=cut,
                    pre=pre,
                    lane=lane,
                    opening=opening,
                    phi=phi,
                    psi=psi,
                    clearance=out[0],
                    kind=kind,
                    extra=dict(s=float(s), tried=tried),
                )
        return None

    def canonical_start(self, lane_x):
        """A start for plans made without an arm to start from (a scenario's draw): on the lane's plane in front of the
        plant, 30 cm above the table, pointing down (the expert's R_down), the joints solved from the home posture."""
        key = round(float(lane_x), 6)
        if key not in self._starts:
            pos = np.array([lane_x, 0.0, 0.30 * SCALE])
            self._starts[key] = (pos, self.R_down.copy(), self.ik(self.facing(pos), pos, self.R_down, iters=300))
        pos, R, q = self._starts[key]
        return pos.copy(), R.copy(), q.copy()


def _kind(phi):
    """'level' within 45 degrees of level, 'above' (the hand above the segment) or 'below'."""
    s = np.sin(phi)
    if abs(s) < np.sin(np.radians(45)):
        return "level"
    return "above" if s < 0 else "below"


class PandaArm(Arm):
    """The Franka Panda of mujoco_menagerie and its parallel gripper (seven joints: a posture bias in the null space)."""

    name = "panda"


class AR4Arm(Arm):
    """The Annin AR4 and its two-jaw servo gripper (robot.py binds the model: joints, jaws, tool site, home).

    Six joints: a pose fixes the joints up to the branch the inverse kinematics follows from where it starts, so there
    is no posture bias, and whether a candidate orientation is reachable is what the solver reaches, to REACH_TOL and
    REACH_TOL_ROT with every joint LIMIT_MARGIN inside its limits (the wrist's roll, joint 6, turns through less than
    a full turn on the real arm). The jaws are alike, so each orientation is also tried half a turn about the tool axis.
    Its jaws open 28 mm: both openings tried keep a 6 mm shoot well inside them. The real arm's controller caps joint
    speed; the expert keeps each joint under JOINT_SPEED."""

    name = "ar4"
    JAW_OPENINGS = (1.0, 0.8)
    POSTURE_GAIN = 0.0
    FLIP = True
    JOINT_SPEED = 1.2  # rad/s (69 degrees a second)
    # The forearm's roll (joint 4) and the wrist's (joint 6) turn the tool about nearly the same axis while the wrist
    # (joint 5) is nearly straight; moved alike, the forearm's drifts toward its limit and the wrist flips. Joint 4
    # costs five times the others, so the roll is the wrist's unless only the forearm can make it.
    JOINT_COST = (1.0, 1.0, 1.0, 5.0, 1.0, 1.0)

    def ik(self, q_init, pos, R_des, iters=30, damping=0.05):
        """Damped least squares from q_init (Arm.ik); where that does not reach the pose with every joint inside its
        limits (a six-joint arm's solver can run the forearm's or the wrist's roll into its limit on the way), the
        solver again from other starts: the wrist flipped (joint 4 half a turn, joint 5 negated, joint 6 half a turn:
        the same hand), the home posture facing the target, and that one's wrist flipped; of the solutions that reach
        it, the one nearest q_init (joint 4 weighted as in JOINT_COST). None reaching it: the first attempt's."""
        q = self._dls(q_init, pos, R_des, iters, damping)
        if self._reaches(q, pos, R_des):
            return q
        q_init = np.asarray(q_init, dtype=float)
        best = None
        for seed in [*self._flips(q_init), self.facing(pos), *self._flips(self.facing(pos))]:
            qs = self._dls(seed, pos, R_des, max(iters, 100), damping)
            if self._reaches(qs, pos, R_des):
                cost = float(np.abs(qs - q_init) @ np.asarray(self.JOINT_COST))
                if best is None or cost < best[0]:
                    best = (cost, qs)
        if best is not None:
            return best[1]
        for seed in self._wrist_seeds(pos):  # then a spread of wrist postures: the first that reaches
            qs = self._dls(seed, pos, R_des, max(iters, 100), damping)
            if self._reaches(qs, pos, R_des):
                return qs
        return q

    def _wrist_seeds(self, pos):
        """The home posture facing `pos` with the wrist's joints (4, 5, 6) spread over their ranges."""
        base = self.facing(pos)
        out = []
        for j4 in (0.0, 1.5, -1.5):
            for j5 in (0.8, -0.8):
                for f6 in (0.25, 0.75):
                    q = base.copy()
                    q[3], q[4], q[5] = j4, j5, self.lo[5] + f6 * (self.hi[5] - self.lo[5])
                    out.append(np.clip(q, self.lo, self.hi))
        return out

    def joint_goal(self, q, pos, R_des):
        """The joints of a joint-space move's end (pos, R_des): the solution nearest q that reaches it (ik), or None."""
        q_goal = self.ik(q, pos, R_des, iters=100)
        return q_goal if self._reaches(q_goal, pos, R_des) else None

    def _reaches(self, q, pos, R_des, margin=LIMIT_MARGIN):
        p, R = self.pose(q)
        ok = np.linalg.norm(p - pos) < 1e-3 and _angle(R, R_des) < 0.01 and self.within_limits(q, margin)
        return bool(ok and (not self.self_pairs or self.self_clearance(q) > 0))

    def self_clearance(self, q):
        """The arm's least distance to itself at joints q, less SELF_MARGIN (the jaws open)."""
        return self.clearance(q, 1.0, {})

    def _flips(self, q):
        """The same hand with the wrist the other way: joint 4 +- pi, joint 5 negated, joint 6 +- pi, those inside the
        limits."""
        out = []
        for s4 in (np.pi, -np.pi):
            for s6 in (np.pi, -np.pi):
                f = np.array(q, dtype=float)
                f[3], f[4], f[5] = f[3] + s4, -f[4], f[5] + s6
                if np.all(f >= self.lo) and np.all(f <= self.hi):
                    out.append(f)
        return out

    def down_orientation(self):
        """Pointing straight down with the jaws closing along the table's x, so that the wrist camera's bracket (out
        along the tool's -x) lies across the table, toward neither the robot nor the plant: folded near its base the arm
        would put the bracket into its own first link. Of the two such orientations, the one nearer the home
        orientation."""
        z = np.array([0.0, 0.0, -1.0])
        cands = [np.stack([np.cross(y, z), y, z], axis=1) for y in (np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]))]
        return min(cands, key=lambda R: _angle(R, self.R_home))

    def _corners_in_tool_frame(self, geoms, opening=1.0):
        """The corners of each geom's bounding box, in the tool frame (tcp origin; x, y closing axis, z out), with the
        arm at home and the jaws at `opening`."""
        m, d = self.env.model, mujoco.MjData(self.env.model)
        d.qpos[: self.nj] = HOME_Q
        d.qpos[self.nj] = d.qpos[self.nj + 1] = self.robot.jaw_q(opening)
        mujoco.mj_kinematics(m, d)
        R, p = d.site_xmat[self.tcp].reshape(3, 3), d.site_xpos[self.tcp]
        out = []
        for g in geoms:
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            Rg = d.geom_xmat[g].reshape(3, 3)
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        w = d.geom_xpos[g] + Rg @ (c + h * [sx, sy, sz])
                        out.append(R.T @ (w - p))
        return np.array(out)

    def pad_half_width(self):
        """Half the pads' width across the jaws (along the tool's x): the corners of the shut fingertips pressing."""
        if not hasattr(self, "_pad_half_width"):
            self._pad_half_width = float(np.abs(self._corners_in_tool_frame(self.robot.pad_geoms, 0.0)[:, 0]).max())
        return self._pad_half_width

    def hand_points(self):
        """Points on the gripper and the last link (tool frame): the corners of the bounding boxes of every colliding
        geom of the last link and what it carries (the gripper's base, the jaws open, the camera mount), for the
        expert's check of a clear path in (expert.ScriptedExpert._clearance)."""
        m = self.env.model
        last = m.body("link_6").id
        bodies = {b for b in range(m.nbody) if b == last or m.body_parentid[b] == last or m.body_parentid[m.body_parentid[b]] == last}
        geoms = [g for g in self.geoms if m.geom_bodyid[g] in bodies]
        return self._corners_in_tool_frame(geoms, 1.0)


ARMS = {"panda": PandaArm, "ar4": AR4Arm}


def arm_for(env) -> Arm:
    """The arm of an environment (built once per environment and kept on it)."""
    arm = getattr(env, "_arm", None)
    if arm is None:
        arm = env._arm = ARMS[env.robot.kind](env)
    return arm
