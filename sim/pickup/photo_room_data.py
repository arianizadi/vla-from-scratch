"""A demonstration dataset drawn again inside generated rooms: rerender.py's paired copies, the look a generated room.

Every episode of a pick dataset is replayed from its recorded commands (and its DART noise; its states checked at
every frame, as rerender.py --from_actions does) and each of its copies is drawn in one generated room
(photo_rooms.py, photo_splat.py): both cameras at the policy's size, the simulator's arm, gripper and objects over the
room's splat and its bench texture, their shadows carried (photo_splat.composite_arrays). States and actions are the
recorded ones, bit for bit; the output has rerender.py's layout (data/chunk-000/episode_*.parquet, meta/info.json,
episodes.jsonl, tasks.jsonl) and is preprocessed as its output is. Copy k of source episode i is drawn in room
ROOMS[(i + k) mod len(ROOMS)].

Needs the 3D environment (torch, gsplat, mujoco) and the code the dataset was drawn with (a collection replays only
with it): run it from that code's checkout with this file and photo_splat.py, photo_inputs.py beside it.

  python -m sim.pickup.photo_room_data --src <dataset> --out <dir> --rooms <rooms> --room_names room00 room01 \\
      --copies 3 --workers 6
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

INDEX_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
FG = (2, 3, 4, 5, 6)


def _job(args):
    src, out, info, entries, copies, rooms_dir, room_names, size, with_points = args
    import torch

    from .collect import CAMERAS, ActionNoise, _jpeg
    from .photo_inputs import Drawer, _classes, camera_T
    from .depth import PatchPoints
    from .photo_splat import bench_pixels, composite_arrays, merged_depth, render
    from .rerender import PLAIN, Replayer, recorded_columns

    rep = Replayer(info, size)
    look = rep.look_env(PLAIN)
    m = look.model
    drawer = Drawer(m, (size,))
    lifter = PatchPoints(m, size) if with_points else None
    splats = {r: torch.load(Path(rooms_dir) / r / "splat_sim.pt") for r in room_names}
    sigma, quiet = float(info.get("action_noise") or 0.0), float(info.get("action_noise_quiet_cm") or 0.0) / 100
    tail = int(info.get("tail_steps", 0))
    results = []
    for entry in entries:
        index, seed = entry["episode_index"], entry["seed"]
        path = Path(src) / "data" / "chunk-000" / f"episode_{index:06d}.parquet"
        table = recorded_columns(path)
        states = np.array(table["state"].to_pylist(), dtype=np.float32)
        actions = np.array(table["action"].to_pylist(), dtype=np.float32)
        noise = ActionNoise(seed, sigma, quiet) if sigma > 0 else None
        try:
            frames = rep.trajectory(seed, states, actions, noise=noise, tail=tail)
        except RuntimeError as e:
            results.append(dict(skipped=seed, reason=str(e)))
            continue
        look.reset(seed=seed)
        geom_class = _classes(m, look)
        hide = np.isin(geom_class, FG)
        images = {k: {c: [] for c in CAMERAS} for k in range(copies)}
        points = {k: {c: [] for c in CAMERAS} for k in range(copies)}
        for frame in frames:
            rep.draw(look, frame)
            d = look.data
            drawn = {}
            for c in CAMERAS:
                rgb, depth, seg = drawer(d, c, size, geom_class)
                drawn[c] = [rgb, depth.astype(np.float32), seg, camera_T(m, d, c), float(m.cam_fovy[m.camera(c).id])]
            alpha = m.geom_rgba[:, 3].copy()
            m.geom_rgba[hide, 3] = 0.0
            for c in CAMERAS:
                drawn[c].append(drawer(d, c, size, geom_class)[0])
            m.geom_rgba[:, 3] = alpha
            for k in range(copies):
                room = room_names[(index + k) % len(room_names)]
                sim = splats[room]
                for c in CAMERAS:
                    rgb, depth, seg, T, fovy, bare = drawn[c]
                    bg, bg_depth = render(sim, T, fovy, size)
                    bench = bench_pixels(sim, seg, depth, T, fovy) if "bench_tex" in sim else None
                    images[k][c].append(_jpeg(composite_arrays(rgb, bare, seg, depth, bg, bg_depth, bench)))
                    if lifter is not None:  # the patches' points from the depth of what the composite drew
                        points[k][c].append(lifter.lift(d, c, merged_depth(seg, depth, bg_depth)).reshape(-1))
        for k in range(copies):
            room = room_names[(index + k) % len(room_names)]
            p = Path(out) / "tmp" / f"src{index:06d}_copy{k}.parquet"
            pq.write_table(
                pa.table(
                    {
                        **{c: pa.array([{"bytes": b, "path": None} for b in images[k][c]]) for c in CAMERAS},
                        **(
                            {
                                f"points_{c}": pa.array([p.tolist() for p in points[k][c]], type=pa.list_(pa.float32()))
                                for c in CAMERAS
                            }
                            if lifter is not None
                            else {}
                        ),
                        **{n: table[n] for n in table.column_names},
                    }
                ),
                p,
            )
            results.append(dict(seed=seed, instruction=entry["tasks"][0], path=str(p), rerender_of=index,
                                look=f"room:{room}"))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rooms", required=True, help="photo_rooms.py's folder (each room with splat_sim.pt)")
    ap.add_argument("--room_names", nargs="+", required=True)
    ap.add_argument("--copies", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--points", action="store_true", help="also each frame's depth-lifted patch points (depth.py)")
    args = ap.parse_args()
    from .collect import CAMERAS
    from .env import CONTROL_HZ
    from .rerender import recorded_columns

    src, out = Path(args.src), Path(args.out)
    info = json.loads((src / "meta" / "info.json").read_text())
    assert info.get("park_reset") and not info.get("hold_steps"), "replayed from actions: needs --park_reset data"
    entries = [json.loads(line) for line in (src / "meta" / "episodes.jsonl").read_text().splitlines()]
    entries = entries[: args.episodes] if args.episodes else entries
    for d in ("tmp", "meta", "data/chunk-000"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = args.workers * 4
    jobs = [
        (str(src), str(out), info, entries[i::n], args.copies, args.rooms, args.room_names, args.image_size, args.points)
        for i in range(min(n, len(entries)))
    ]
    new = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_job, jobs)):
            new.extend(res)
            print(f"[room_data] {i + 1}/{len(jobs)} jobs, {len(new)} copies, {time.time() - t0:.0f}s", flush=True)
    skipped = [r for r in new if "skipped" in r]
    new = sorted((r for r in new if "skipped" not in r), key=lambda r: (r["rerender_of"], r["path"]))
    if skipped:
        (out / "meta" / "skipped.json").write_text(json.dumps(skipped, indent=1))
    tasks, episodes, index = {}, [], 0
    for ep_idx, r in enumerate(new):
        task_idx = tasks.setdefault(r["instruction"], len(tasks))
        # the copy's images (and points) first, then the recorded columns, each once (recorded_columns keeps the points)
        columns = [*CAMERAS, *([f"points_{c}" for c in CAMERAS] if args.points else [])]
        columns += [n for n in recorded_columns(r["path"]).column_names if n not in columns]
        table = pq.read_table(r["path"], columns=columns)
        k = table.num_rows
        table = table.append_column("timestamp", pa.array(np.arange(k, dtype=np.float32) / CONTROL_HZ))
        table = table.append_column("frame_index", pa.array(np.arange(k, dtype=np.int64)))
        table = table.append_column("episode_index", pa.array(np.full(k, ep_idx, dtype=np.int64)))
        table = table.append_column("index", pa.array(np.arange(index, index + k, dtype=np.int64)))
        table = table.append_column("task_index", pa.array(np.full(k, task_idx, dtype=np.int64)))
        pq.write_table(table, out / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
        episodes.append(dict(episode_index=ep_idx, tasks=[r["instruction"]], length=k, seed=r["seed"], look=r["look"],
                             source_episode=r["rerender_of"]))
        index += k
    for f in (out / "tmp").glob("*.parquet"):
        f.unlink()
    (out / "tmp").rmdir()
    with open(out / "meta" / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(out / "meta" / "tasks.jsonl", "w") as f:
        f.writelines(json.dumps(dict(task_index=i, task=t)) + "\n" for t, i in tasks.items())
    counts = {}
    for e in episodes:
        counts[e["look"]] = counts.get(e["look"], 0) + 1
    if args.points:
        from .depth import GRID

        info["features"] = dict(
            info.get("features", {}),
            **{f"points_{c}": dict(dtype="float32", shape=[GRID * GRID * 4]) for c in CAMERAS},
        )
    meta = dict(
        info,
        total_episodes=len(episodes),
        total_frames=index,
        total_tasks=len(tasks),
        rerender=dict(source=src.name, copies=args.copies, looks=[f"room:{r}" for r in args.room_names],
                      source_included=False, image_size=args.image_size, episodes_by_look=counts,
                      generated_rooms=True, skipped=len(skipped)),
    )
    (out / "meta" / "info.json").write_text(json.dumps(meta, indent=2))
    print(f"[room_data] wrote {len(episodes)} episodes / {index} frames to {out} ({time.time() - t0:.0f}s): {counts}")


if __name__ == "__main__":
    main()
