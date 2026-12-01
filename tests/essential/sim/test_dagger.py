"""DAgger labels (sim/pickup/collect.py --dagger, ScriptedExpert.label) and DART offsets with one sigma per joint.

The labelling tests need MuJoCo, a GL context for the cameras and the arm's model; skipped where any is missing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:  # sim/ is not an installed package
    sys.path.insert(0, str(REPOSITORY))

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("pyarrow")

from sim.pickup.collect import ActionNoise  # noqa: E402

SEEDS = (11, 12, 13)


def test_one_sigma_per_joint():
    sigma = np.array([0.01, 0.02, 0.03, 0.01, 0.02, 0.03, 0.01])[: ActionNoise.ARM]
    noise = ActionNoise(4, sigma)
    action = np.zeros(ActionNoise.ARM + 1, dtype=np.float32)
    runs = np.array([noise.apply(action) for _ in range(20000)])
    assert np.all(runs[:, -1] == 0)  # the gripper is left alone
    assert np.all(np.abs(runs[2000:, :-1].std(axis=0) - sigma) < 0.2 * sigma)
    # one sigma for every joint draws what it drew before (datasets made with it can be rebuilt)
    a, b = ActionNoise(5, 0.02), ActionNoise(5, np.float64(0.02))
    assert np.array_equal(np.array([a.apply(action) for _ in range(30)]), np.array([b.apply(action) for _ in range(30)]))


def _env():
    from sim.pickup.env import PickupEnv

    try:
        return PickupEnv("pick_target")
    except Exception as error:  # no GL context or no arm model on this machine
        pytest.skip(f"cannot build the environment: {error}")


def _run(env, expert, seed, choose):
    """An episode from a random start where `choose(label, step)` gives the command executed."""
    from sim.pickup.expert import random_start

    env.reset(seed=seed)
    _, yaw = random_start(env, expert, seed)
    expert.reset(yaw=yaw)
    done, info, step = False, {}, 0
    while not done:
        label = expert.label()
        _, done, info = env.step(choose(label, step))
        step += 1
    return info


def test_the_expert_driven_by_its_own_labels_solves_the_task():
    from sim.pickup.expert import ScriptedExpert

    env = _env()
    expert = ScriptedExpert(env, seed=0, reactive=True)
    solved = sum(_run(env, expert, s, lambda label, step: label)["success"] for s in SEEDS)
    assert solved == len(SEEDS)


def test_a_policy_that_lags_gets_its_next_step_from_where_it_is():
    """The executed arm freezes for 40 steps: the expert's set-point must not run on more than LEAD_MAX ahead of the
    hand along its line, and once the arm moves again the task is still solved from there."""
    from sim.pickup.expert import LEAD_MAX, ScriptedExpert

    env = _env()
    expert = ScriptedExpert(env, seed=0, reactive=True)
    held, leads = {}, []

    def choose(label, step):
        if 5 <= step < 45:
            held.setdefault("q", env.last_action.copy())
            leads.append(float(np.linalg.norm(expert.des_pos - env.tcp_pos())))
            return held["q"]
        return label

    info = _run(env, expert, SEEDS[0], choose)
    assert max(leads) < LEAD_MAX + 0.03  # (the set-point steps on once more after it is brought back)
    assert info["success"]


def test_a_hand_pushed_off_the_line_is_labelled_back_toward_it():
    from sim.pickup.expert import ScriptedExpert

    env = _env()
    expert = ScriptedExpert(env, seed=0, reactive=True)
    noise = ActionNoise(3, 0.05)
    offsets = []

    def choose(label, step):
        if step < 30:
            return noise.apply(label, env)
        offsets.append(float(np.linalg.norm(expert.des_pos - env.tcp_pos())))
        return label

    info = _run(env, expert, SEEDS[1], choose)
    assert info["success"]
    assert offsets[40] < offsets[0] or offsets[0] < 0.01  # pulled back toward the set-point's line


def test_a_policy_that_cuts_the_corner_is_labelled_through_its_grasp_and_lift():
    """Another controller (a second expert whose approach is 4 cm lower, so its hand never comes within 12 mm of the
    labelling expert's approach point) picks the object: the labels must move on with it, down to the grasp and up
    with the object shut in the gripper, and not keep calling it back up to the approach with the gripper open."""
    from sim.pickup.expert import ScriptedExpert, random_start

    env = _env()
    labeller = ScriptedExpert(env, seed=0, reactive=True)
    policy = ScriptedExpert(env, seed=0, reactive=True)
    env.reset(seed=SEEDS[2])
    _, yaw = random_start(env, labeller, SEEDS[2])
    labeller.reset(yaw=yaw)
    policy.reset(yaw=yaw)
    approach, *rest = policy.waypoints[0]
    policy.waypoints[0] = (np.asarray(approach) - [0.0, 0.0, 0.04], *rest)
    done, info, grips = False, {}, []
    while not done:
        label = labeller.label()
        held = not env.on_table(env.target) and env.gripper_command() < 0.5
        if held:
            grips.append(float(label[-1]))
        _, done, info = env.step(policy.act())
    assert info["success"]
    assert len(grips) > 20 and np.mean(np.array(grips) < 0.5) > 0.9  # shut while it is held
