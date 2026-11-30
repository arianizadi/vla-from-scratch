"""The arm's kinematic chain, from the robot's base frame to its tool frame, as a JSON file for the policy with 4D
positions (vla_foundry/models/rope4d.py SerialChainFK; model.geometry_path): the action and proprioception tokens are
placed where the gripper is under their joint angles.

The chain is read from the compiled environment model (the arm in use, robot.py, with the base turn and the tool site
the environment adds): every body from the world down to the tool site's body, each with its fixed transform from its
parent and, where it has one of the arm's hinge joints, that joint's index, axis and anchor. The model's own file is
not copied: the JSON holds only the chain's numbers, and is written next to the run that uses it (never into the
repository when the arm's model is private).

  python -m sim.pickup.kinematics --out <run dir>/geometry.json [--check 200]
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def chain(model: mujoco.MjModel, robot) -> dict:
    """The chain of `robot` (robot.Robot) in `model`: links from the world to the tool site's body, then the site."""
    site = robot.tcp_id
    bodies, b = [], int(model.site_bodyid[site])
    while b != 0:
        bodies.append(b)
        b = int(model.body_parentid[b])
    bodies.reverse()
    arm_joints = {int(model.joint(i).id): i for i in range(robot.nj)}  # the arm's joints come first (robot.py)
    links = []
    for b in bodies:
        link = dict(name=model.body(b).name, pos=model.body_pos[b].tolist(), quat=model.body_quat[b].tolist(),
                    joint=None)  # fmt: skip
        for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b]):
            if j not in arm_joints:
                raise ValueError(f"{model.body(b).name}: joint {model.joint(j).name} is not one of the arm's")
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"{model.joint(j).name}: only hinge joints are supported")
            if link["joint"] is not None:
                raise ValueError(f"{model.body(b).name}: more than one joint on a body")
            link.update(joint=arm_joints[j], axis=model.jnt_axis[j].tolist(), anchor=model.jnt_pos[j].tolist())
        links.append(link)
    return dict(
        links=links,
        tool=dict(name=model.site(site).name, pos=model.site_pos[site].tolist(), quat=model.site_quat[site].tolist()),
        joints=robot.nj,
    )


def check(model: mujoco.MjModel, robot, geometry: dict, samples: int, seed: int = 0) -> float:
    """The largest distance (metres) between the chain's tool position (torch) and MuJoCo's, over random joint
    angles inside the arm's limits."""
    import torch

    from vla_foundry.models.rope4d import SerialChainFK

    fk = SerialChainFK(geometry)
    rng = np.random.default_rng(seed)
    lo, hi = model.jnt_range[: robot.nj, 0], model.jnt_range[: robot.nj, 1]
    q = rng.uniform(lo, hi, size=(samples, robot.nj))
    d = mujoco.MjData(model)
    expected = []
    for row in q:
        d.qpos[: robot.nj] = row
        mujoco.mj_kinematics(model, d)
        expected.append(d.site_xpos[robot.tcp_id].copy())
    got = fk(torch.tensor(q, dtype=torch.float32)).numpy()
    return float(np.abs(got - np.array(expected)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="pick_target")
    ap.add_argument("--check", type=int, default=200, help="random joint configurations to check the chain against")
    args = ap.parse_args()
    from .env import PickupEnv

    env = PickupEnv(args.task)
    geometry = chain(env.model, env.robot)
    if args.check:
        error = check(env.model, env.robot, geometry, args.check)
        print(f"[kinematics] largest tool-position difference against MuJoCo over {args.check} poses: {error * 1e3:.4f} mm")
        if error > 1e-4:
            raise SystemExit("[kinematics] the chain does not reproduce MuJoCo's kinematics")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(geometry, indent=1))
    print(f"[kinematics] {len(geometry['links'])} links, {geometry['joints']} joints -> {args.out}")


if __name__ == "__main__":
    main()
