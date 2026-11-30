"""Generated rooms around the simulator's bench: a real-looking workspace made once per room, in 3D, and the
simulator's arm, gripper and objects drawn into it from the exact front and wrist camera poses.

Stages (each writes under <out>/<room>/):

  seed       the bench without the arm and the objects, drawn by the front camera (photo_inputs.py's sizes), then
             repainted by photo_repaint.py with the table's outline held (--lock_table): an empty real bench seen
             from the robot's own front camera. This module only draws the empty bench (empty_bench).
  paths      camera paths for a camera-controlled video model (Wan2.2-Fun-5B-Control-Camera, VideoX-Fun's
             RealEstate10K text format): from the seed view, an orbit to the left, one to the right, and a push-in
             down toward the table (where the wrist camera looks from).
  (video)    VideoX-Fun's predict_v2v_control_camera_5b.py with the seed as the start image and each path.
  (recon)    MapAnything on frames of the three videos (metric depth and camera poses, the seed's view as the world),
             then a Gaussian splat (gsplat) fitted to them.
  register   the splat's frame to the simulator's: the seed's camera is the front camera (rig.PICK_CAMERA_*), and the
             scale is the median ratio of the simulator's depth to the splat's on the table's pixels.
  composite  per frame: the splat drawn from the front and wrist cameras' poses (RGB and depth), the simulator's arm,
             gripper and objects over it where they are nearer than the splat (depth test), and their shadows on the
             table carried over as the ratio of the simulator's table with and without them.

  python -m sim.pickup.photo_rooms empty --src <dataset> --out <dir> --rooms 8
  python -m sim.pickup.photo_rooms paths --out <dir> --frames 49
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def hide(model, bodies):
    """Make every geom of `bodies` (ids) invisible."""
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in bodies:
            model.geom_rgba[g, 3] = 0.0


def empty_bench(task, seed, sizes=(1024,)):
    """The front camera's view of the bench with the arm and the objects hidden: rgb, depth (m) and segmentation per
    size (photo_inputs' classes: only background and table here)."""
    from .env import PickupEnv
    from .photo_inputs import Drawer, _classes

    env = PickupEnv(task, park_reset=True, leaf_fix=True)
    env.reset(seed=seed)
    m = env.model
    root = m.body("base_link").id
    arm = set()
    for b in range(m.nbody):
        p = b
        while p not in (0, root):
            p = m.body_parentid[p]
        if p == root:
            arm.add(b)
    objects = {m.body(n).id for n in env.active}
    geom_class = _classes(m, env)
    hide(m, arm | objects)
    mujoco.mj_forward(m, env.data)
    drawer = Drawer(m, sizes)
    return {s: drawer(env.data, "front", s, geom_class) for s in sizes}, env


def camera_pose(model, data, cam):
    """World-from-camera (4x4) in OpenCV axes (x right, y down, z forward) of a MuJoCo camera (looks along -z, y up)."""
    c = model.camera(cam).id
    R = data.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, data.cam_xpos[c]
    return T


def _rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def paths(cam_T, aim, fovy_deg, frames=49, yaw_deg=35.0, push=0.55, drop_deg=25.0):
    """Three camera paths (lists of world-from-camera 4x4) from the seed view `cam_T`: an orbit about the vertical
    axis through `aim` to the left and to the right by `yaw_deg`, and a push-in toward `aim` covering `push` of the
    distance while pitching `drop_deg` further down (the wrist camera's distances)."""
    up = np.array([0.0, 0.0, 1.0])
    out = {}
    t = np.linspace(0, 1, frames)
    ease = 0.5 - 0.5 * np.cos(np.pi * t)
    for name, sign in (("orbit_left", 1.0), ("orbit_right", -1.0)):
        seq = []
        for e in ease:
            R = _rot(up, sign * np.radians(yaw_deg) * e)
            T = np.eye(4)
            T[:3, :3] = R @ cam_T[:3, :3]
            T[:3, 3] = aim + R @ (cam_T[:3, 3] - aim)
            seq.append(T)
        out[name] = seq
    seq = []
    right = cam_T[:3, 0]
    for e in ease:
        pos = cam_T[:3, 3] + push * e * (aim - cam_T[:3, 3])
        R = _rot(right, -np.radians(drop_deg) * e)  # pitch down about the camera's own x axis
        T = np.eye(4)
        T[:3, :3] = R @ cam_T[:3, :3]
        T[:3, 3] = pos
        seq.append(T)
    out["push_in"] = seq
    return out


def write_re10k(path, poses, fovy_deg, ref=None):
    """VideoX-Fun's camera file (CameraCtrl / RealEstate10K): a header line, then per frame `t fx fy cx cy 0 0` and
    the 3x4 camera-from-world matrix, intrinsics divided by the image size. Poses relative to the first."""
    f = 0.5 / np.tan(np.radians(fovy_deg) / 2)
    ref = poses[0] if ref is None else ref
    lines = ["# generated by sim.pickup.photo_rooms (square image, OpenCV axes, relative to the first frame)"]
    for i, T in enumerate(poses):
        rel = np.linalg.inv(np.linalg.inv(ref) @ T)  # camera-from-world, the first frame's camera as the world
        nums = " ".join(f"{v:.8f}" for v in rel[:3].reshape(-1))
        lines.append(f"{i} {f:.8f} {f:.8f} 0.5 0.5 0 0 {nums}")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("empty", "paths"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="pick_target")
    ap.add_argument("--rooms", type=int, default=8)
    ap.add_argument("--frames", type=int, default=49)
    args = ap.parse_args()
    out = Path(args.out)
    from PIL import Image

    from . import rig

    if args.stage == "empty":
        for r in range(args.rooms):
            views, env = empty_bench(args.task, seed=5_000_000 + r)
            d = out / f"room{r:02d}"
            d.mkdir(parents=True, exist_ok=True)
            for s, (rgb, depth, lab) in views.items():
                Image.fromarray(rgb).save(d / f"rgb_front_{s}.png")
                np.save(d / f"depth_front_{s}.npy", depth)
                Image.fromarray(lab).save(d / f"seg_front_{s}.png")
            T = camera_pose(env.model, env.data, "front")
            (d / "meta.json").write_text(
                json.dumps(
                    dict(
                        room=r,
                        episode=r,
                        empty=True,
                        objects=[],
                        front_T=T.tolist(),
                        fovy=float(rig.PICK_CAMERA_FOVY),
                    )
                )
            )
            print(f"[rooms] {d}")
    else:
        for d in sorted(out.glob("room*")):
            meta = json.loads((d / "meta.json").read_text())
            T = np.array(meta["front_T"])
            for name, seq in paths(T, np.array(rig.PICK_CAMERA_AIM), meta["fovy"], args.frames).items():
                write_re10k(d / f"path_{name}.txt", seq, meta["fovy"])
                np.save(d / f"path_{name}.npy", np.array(seq))
            print(f"[rooms] paths for {d.name}")


if __name__ == "__main__":
    main()
