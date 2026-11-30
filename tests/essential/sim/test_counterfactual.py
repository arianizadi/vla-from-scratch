"""Counterparts for equivariant counterfactual training (PickupEnv.swap_positions, counterfactual.py) and the
novel-phrasing split (pick_target_novel). The environment tests need MuJoCo, a GL context and the arm's model."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:  # sim/ is not an installed package
    sys.path.insert(0, str(REPOSITORY))

pytest.importorskip("mujoco")
pa = pytest.importorskip("pyarrow")

SEEDS = (3, 4, 5)


def _env(task="pick_target"):
    from sim.pickup.env import PickupEnv

    try:
        return PickupEnv(task)
    except Exception as error:  # no GL context or no arm model on this machine
        pytest.skip(f"cannot build the environment: {error}")


def test_pair_table_holds_the_shorter_episode_at_its_last_frame():
    from sim.pickup.counterfactual import pair_table

    def episode(n, base):
        return pa.table(
            {
                "front": pa.array([{"bytes": bytes([base + i]), "path": None} for i in range(n)]),
                "wrist": pa.array([{"bytes": bytes([base + i]), "path": None} for i in range(n)]),
                "state": pa.array([[float(base + i)] for i in range(n)], type=pa.list_(pa.float32())),
                "action": pa.array([[float(base + i)] for i in range(n)], type=pa.list_(pa.float32())),
            }
        )

    t = pair_table(episode(3, 0), episode(5, 100))
    assert t.num_rows == 5
    assert [r[0] for r in t["action"].to_pylist()] == [0, 1, 2, 2, 2]  # the shorter one holds its last frame
    assert [r[0] for r in t["action_cf"].to_pylist()] == [100, 101, 102, 103, 104]
    assert set(t.column_names) == {"front", "wrist", "state", "action", "front_cf", "wrist_cf", "state_cf", "action_cf"}


def test_swap_moves_the_named_object_to_another_ones_place_and_keeps_the_rest():
    plain, swapped = _env(), _env()
    swapped.swap_positions = True
    for seed in SEEDS:
        plain.reset(seed=seed)
        before = {n: plain.object_pos(n) for n in plain.active}
        swapped.reset(seed=seed)
        other = swapped.swapped_with
        assert other in plain.active and other != plain.target
        assert swapped.instruction == plain.instruction and swapped.target == plain.target
        assert np.allclose(swapped.object_pos(plain.target)[:2], before[other][:2], atol=0.01)
        assert np.allclose(swapped.object_pos(other)[:2], before[plain.target][:2], atol=0.01)
        rest = [n for n in plain.active if n not in (other, plain.target)]
        assert all(np.allclose(swapped.object_pos(n), before[n], atol=1e-3) for n in rest)


def test_the_expert_solves_the_swapped_layouts():
    from sim.pickup.expert import ScriptedExpert, random_start

    env = _env()
    env.swap_positions = True
    expert = ScriptedExpert(env, seed=0)
    solved = 0
    for seed in SEEDS:
        env.reset(seed=seed)
        _, yaw = random_start(env, expert, seed)
        expert.reset(yaw=yaw)
        done, info = False, {}
        while not done:
            _, done, info = env.step(expert.act())
        solved += info["success"]
    assert solved == len(SEEDS)


def test_novel_phrasings_name_the_same_target_in_the_same_layout():
    from sim.pickup.env import NOVEL_PICK, OBJECTS

    plain, novel = _env(), _env("pick_target_novel")
    phrasings = set()
    for seed in range(20):
        plain.reset(seed=seed)
        novel.reset(seed=seed)
        assert novel.target == plain.target and novel.active == plain.active
        assert all(np.allclose(novel.object_pos(n), plain.object_pos(n)) for n in plain.active)
        assert OBJECTS[novel.target]["label"] in novel.instruction and novel.instruction != plain.instruction
        phrasings.add(next(t for t in NOVEL_PICK if t.format(label=OBJECTS[novel.target]["label"]) == novel.instruction))
    assert len(phrasings) >= 5
