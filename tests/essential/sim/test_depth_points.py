"""Depth-lifted patches (sim/pickup/depth.py) against geometry known without the depth image: the table's top, flat and
at its height, and the objects where the camera's projection puts them. Needs MuJoCo, a GL context and the arm's
model."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:  # sim/ is not an installed package
    sys.path.insert(0, str(REPOSITORY))

mujoco = pytest.importorskip("mujoco")


def _env():
    from sim.pickup.env import PickupEnv

    try:
        env = PickupEnv("pick_target")
    except Exception as error:  # no GL context or no arm model on this machine
        pytest.skip(f"cannot build the environment: {error}")
    env.points_enabled = True
    return env


def _table_top(env):
    g = env.model.geom("table").id
    assert env.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    return float(env.data.geom_xpos[g][2] + env.model.geom_size[g][2]), env.data.geom_xpos[g][:2], env.model.geom_size[
        g
    ][:2]


def test_the_table_seen_by_the_front_camera_is_flat_at_its_height():
    env = _env()
    obs = env.reset(seed=7)
    top, centre, half = _table_top(env)
    points = obs["points_front"].reshape(-1, 4)
    assert points.shape == (256, 4) and points[:, 3].mean() > 0.5  # (the rest: the room behind, beyond FAR)
    assert np.all(points[points[:, 3] == 0, :3] == 0)
    xyz = points[points[:, 3] > 0, :3]
    on_table = xyz[(np.abs(xyz[:, :2] - centre).max(axis=1) < 0.9 * half.min()) & (np.abs(xyz[:, 2] - top) < 0.01)]
    far = [np.linalg.norm(on_table[:, :2] - env.object_pos(n)[:2], axis=1) for n in env.active]
    on_table = on_table[np.min(far, axis=0) > 0.04]  # away from the objects
    assert len(on_table) > 20
    # within the depth buffer's precision at about a metre (0.9 to 1.7 mm here, growing with distance)
    assert abs(float(np.median(on_table[:, 2])) - top) < 0.0025
    assert float(np.abs(on_table[:, 2] - top).max()) < 0.003


@pytest.mark.parametrize("camera", ["front", "wrist"])
def test_an_object_is_where_the_projection_puts_it(camera):
    from sim.pickup.depth import GRID, PatchPoints

    from sim.pickup.expert import ScriptedExpert, random_start

    env = _env()
    expert = ScriptedExpert(env, seed=0)
    seen = 0
    for seed in range(8, 20):
        env.reset(seed=seed)
        random_start(env, expert, seed)  # the gripper above the table, the wrist camera looking down at it
        lifter = PatchPoints(env.model, env.image_size)
        depth = lifter.depth(env.data, camera)
        step = env.image_size // GRID
        patches = lifter.lift(env.data, camera, depth)
        for name in env.active:
            top = env.object_pos(name)
            top[2] = 2 * top[2]  # (the body's origin is its centre: the top face, which the camera sees)
            u, v, d = lifter.project(env.data, camera, top)
            if not (0 <= u < env.image_size and 0 <= v < env.image_size and d > 0):
                continue
            q = lifter.lift_pixels(env.data, camera, depth, int(v), int(u))[0]
            assert q[3] == 1
            # the point is on the camera's ray through the object's top (within the pixel's width there), at most a
            # little behind it (the ray grazes the object's edge) and in front of it when something is in between
            cam = env.model.camera(camera).id
            origin = env.data.cam_xpos[cam]
            ray = (top - origin) / np.linalg.norm(top - origin)
            off_ray = np.linalg.norm((q[:3] - origin) - ray * ((q[:3] - origin) @ ray))
            assert off_ray < 0.004, (name, q, top, off_ray)
            assert (q[:3] - origin) @ ray < np.linalg.norm(top - origin) + 0.02, (name, q, top)
            # and the patch grid's point is that pixel's patch centre's, the same lift
            r, c = lifter.pixels[int(v) // step], lifter.pixels[int(u) // step]
            same = lifter.lift_pixels(env.data, camera, depth, r, c)[0]
            assert np.allclose(patches[(int(v) // step) * GRID + int(u) // step], same)
            seen += 1
    assert seen >= 4
