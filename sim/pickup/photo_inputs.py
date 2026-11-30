"""Inputs for the photoreal repaint study: recorded frames drawn again with their depth and a segmentation.

Each chosen frame of a pick dataset is replayed from the recorded commands (rerender.py --from_actions: states checked
bit for bit at every frame) and drawn in the plain look by both cameras at several sizes, with

  rgb_<cam>_<size>.png    the simulator's image (the size a generator reads, and the policy's 224 and 448)
  depth_<cam>_<size>.npy  metres along the camera's axis, float16
  bare_<cam>_448.png      the scene without the arm and the objects (for shadows carried into a composite)
  seg_<cam>_<size>.png    one class per pixel (CLASSES): background, table, arm, gripper (its base and jaws),
                          target, other objects, hand (the last link: the gripper's housing, the camera bracket)

and meta.json (episode, seed, frame, instruction, target, its colour; where the jaws' centre and the target's centre
fall in each image, in pixels at 224). Two sets: `frames` (spread over episodes and their phases) and `clips`
(consecutive frames, for flicker between neighbours).

  python -m sim.pickup.photo_inputs --src data/lerobot/ar4_pick_target_2k_rs_tail10 --out <dir> \\
      --episodes 50 --per_episode 4 --clips 4 --clip_len 24 --workers 16
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

CLASSES = ("background", "table", "arm", "gripper", "target", "other", "hand")
GRIPPER_BODIES = ("gripper_base", "left_jaw_body", "right_jaw_body")  # the AR4's gripper (robot.AR4_JAWS' bodies)
HAND_BODY = "link_6"  # the last link: the gripper's housing and servo, the wrist camera's bracket
BARE_SIZE = 448  # the scene without the arm and the objects is drawn at this size only
PHASES = (0.15, 0.45, 0.7, 0.9)  # where in an episode the `frames` set draws its frames (approach to lift)


def _classes(model, env):
    """Class of every geom (CLASSES' index) for this episode's layout."""
    m = model
    gripper = {m.body(n).id for n in GRIPPER_BODIES}
    hand = m.body(HAND_BODY).id
    root = m.body("base_link").id
    arm = set()
    for b in range(m.nbody):
        p = b
        while p not in (0, root):
            p = m.body_parentid[p]
        if p == root:
            arm.add(b)
    target = m.body(env.target).id
    others = {m.body(n).id for n in env.active if n != env.target}
    table = {m.geom("table_visual").id, m.geom("table").id}
    cls = np.zeros(m.ngeom, np.uint8)
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        cls[g] = (
            1 if g in table else 3 if b in gripper else 6 if b == hand else 2 if b in arm else 4 if b == target else 5 if b in others else 0
        )
    return cls


class Drawer:
    """Renders RGB, depth and segmentation of a look's present state at given sizes."""

    def __init__(self, model, sizes):
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, max(sizes))
        model.vis.global_.offheight = max(model.vis.global_.offheight, max(sizes))
        self.r = {s: mujoco.Renderer(model, s, s) for s in sizes}

    def __call__(self, data, cam, size, geom_class):
        r = self.r[size]
        r.update_scene(data, camera=cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(data, camera=cam)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=cam)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        ids, types = seg[..., 0], seg[..., 1]
        lab = np.zeros(ids.shape, np.uint8)
        geom = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
        lab[geom] = geom_class[ids[geom]]
        return rgb, depth.astype(np.float16), lab


def camera_T(model, data, cam):
    """World-from-camera (4x4) in OpenCV axes (x right, y down, z forward); MuJoCo's camera looks along -z, y up."""
    c = model.camera(cam).id
    T = np.eye(4)
    T[:3, :3] = data.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = data.cam_xpos[c]
    return T


def project(model, data, cam, point, size):
    """Pixel (x, y) of a world point in camera `cam` at `size` (MuJoCo's camera looks along -z, +y up)."""
    c = model.camera(cam).id
    pos, R = data.cam_xpos[c], data.cam_xmat[c].reshape(3, 3)
    v = R.T @ (np.asarray(point) - pos)
    f = 0.5 * size / np.tan(np.radians(model.cam_fovy[c]) / 2)
    return [float(size / 2 + f * v[0] / -v[2]), float(size / 2 - f * v[1] / -v[2])]


def _job(args):
    src, out, info, jobs, sizes = args
    from PIL import Image

    from .collect import ActionNoise
    from .env import OBJECTS
    from .rerender import PLAIN, Replayer, recorded_columns

    rep = Replayer(info, 224)
    sigma, quiet = float(info.get("action_noise") or 0.0), float(info.get("action_noise_quiet_cm") or 0.0) / 100
    tail = int(info.get("tail_steps", 0))
    look = rep.look_env(PLAIN)
    drawer = Drawer(look.model, sizes)
    written = []
    for ep_index, seed, picks in jobs:
        table = recorded_columns(Path(src) / "data" / "chunk-000" / f"episode_{ep_index:06d}.parquet")
        states = np.array(table["state"].to_pylist(), dtype=np.float32)
        actions = np.array(table["action"].to_pylist(), dtype=np.float32)
        noise = ActionNoise(seed, sigma, quiet) if sigma > 0 else None
        try:
            frames = rep.trajectory(seed, states, actions, noise=noise, tail=tail)
        except RuntimeError as e:  # an episode that does not reproduce with this code: left out, counted
            print(f"[photo_inputs] skipped episode {ep_index}: {e}", flush=True)
            continue
        look.reset(seed=seed)
        geom_class = _classes(look.model, look)
        for name, t in picks:
            d = Path(out) / name
            d.mkdir(parents=True, exist_ok=True)
            rep.draw(look, frames[t])
            m, dd = look.model, look.data
            tcp = dd.site_xpos[look.tcp_id].copy()
            tgt = dd.xpos[m.body(look.target).id].copy()
            for cam in ("front", "wrist"):
                for s in sizes:
                    rgb, depth, lab = drawer(dd, cam, s, geom_class)
                    Image.fromarray(rgb).save(d / f"rgb_{cam}_{s}.png")
                    np.save(d / f"depth_{cam}_{s}.npy", depth)
                    Image.fromarray(lab).save(d / f"seg_{cam}_{s}.png")
            # the scene without the arm and the objects (their shadows go with them): the composite's shadow ratio
            alpha = m.geom_rgba[:, 3].copy()
            m.geom_rgba[np.isin(geom_class, (2, 3, 4, 5, 6)), 3] = 0.0
            for cam in ("front", "wrist"):
                rgb, _, _ = drawer(dd, cam, BARE_SIZE, geom_class)
                Image.fromarray(rgb).save(d / f"bare_{cam}_{BARE_SIZE}.png")
            m.geom_rgba[:, 3] = alpha
            meta = dict(
                name=name,
                episode=ep_index,
                seed=seed,
                frame=t,
                length=len(frames),
                instruction=look.instruction,
                target=look.target,
                target_label=OBJECTS[look.target]["label"],
                objects=list(look.active),
                state=states[t].tolist(),
                tcp_px={c: project(m, dd, c, tcp, 224) for c in ("front", "wrist")},
                cam_T={c: camera_T(m, dd, c).tolist() for c in ("front", "wrist")},
                fovy={c: float(m.cam_fovy[m.camera(c).id]) for c in ("front", "wrist")},
                target_px={c: project(m, dd, c, tgt, 224) for c in ("front", "wrist")},
            )
            (d / "meta.json").write_text(json.dumps(meta, indent=1))
            written.append(meta)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=54, help="episodes for the `frames` set (spread over the dataset)")
    ap.add_argument("--per_episode", type=int, default=4)
    ap.add_argument("--clips", type=int, default=4, help="episodes for the `clips` set (consecutive frames)")
    ap.add_argument("--clip_len", type=int, default=24)
    ap.add_argument(
        "--pairs",
        type=int,
        default=0,
        help="instead: one (t - 20, t) pair from each of the first N episodes (the 1 s policy's two frames), for an "
        "open-loop test on repainted frames",
    )
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 448, 1024])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    info = json.loads((src / "meta" / "info.json").read_text())
    entries = [json.loads(line) for line in (src / "meta" / "episodes.jsonl").read_text().splitlines()]
    step = len(entries) // args.episodes
    jobs = []
    for i in range(args.episodes):
        e = entries[i * step]
        n = e["length"]
        picks = [(f"frames/ep{e['episode_index']:04d}_t{int(p * n):03d}", int(p * n)) for p in PHASES[: args.per_episode]]
        jobs.append((e["episode_index"], e["seed"], picks))
    for j in range(args.clips):  # clips from other episodes: the frames up to the jaws closing and a little after
        e = entries[j * step + step // 2]
        n = e["length"]
        start = max(0, int(0.6 * n) - args.clip_len // 2)
        picks = [(f"clips/ep{e['episode_index']:04d}/t{t:03d}", t) for t in range(start, min(n, start + args.clip_len))]
        jobs.append((e["episode_index"], e["seed"], picks))
    if args.pairs:  # the 1 s policy's input: the frame at t and the one 20 steps before, at a time drawn per episode
        jobs = []
        rng = np.random.default_rng(0)
        for e in entries[: args.pairs]:
            t = int(rng.integers(20, e["length"] - 15))
            name = f"pairs/ep{e['episode_index']:04d}_t{t:03d}"
            jobs.append((e["episode_index"], e["seed"], [(f"{name}/now", t), (f"{name}/prev", t - 20)]))
    work = [(str(src), str(out), info, jobs[i :: args.workers], args.sizes) for i in range(min(args.workers, len(jobs)))]
    metas = []
    with mp.get_context("spawn").Pool(len(work)) as pool:
        for res in pool.imap_unordered(_job, work):
            metas += res
            print(f"[photo_inputs] {len(metas)} frames", flush=True)
    metas.sort(key=lambda m: m["name"])
    (out / "index.json").write_text(json.dumps(dict(source=src.name, sizes=args.sizes, classes=CLASSES, frames=metas)))
    print(f"[photo_inputs] wrote {len(metas)} frames to {out}")


if __name__ == "__main__":
    main()
