"""Depth-lifted patches (depth.py) added to a paired dataset that rerender.py wrote, every look of every episode, the
images left exactly as they are: the same demonstrations, in the same looks, now with each patch's 3D point, for the
policy with 4D positions (vla_foundry/models/rope4d.py). A run on the new dataset and one on the old see the same
pixels, so the old runs are the baseline.

The collection is run again as rerender.py runs it (the same rounds of seeds and workers, its DART noise drawn again,
every state and action checked against the recorded episode bit for bit; this needs the code the collection was made
with), and each frame is drawn in the look of each copy (the plain scene for the source episode) with the copy's own
scenario seed, so that a moved camera is where it was when the copy's images were drawn; the points come from that
scene's depth and camera. Columns added per frame: points_front and points_wrist, depth.GRID^2 x (x, y, z, valid).

  python -m sim.pickup.add_points --paired data/lerobot/<collection>_paired --collect_workers 48 \\
      --out data/lerobot/<collection>_paired_pts --workers 32
"""

import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .depth import GRID, PatchPoints
from .rerender import PLAIN, Replayer, collection_rounds

CAMERAS = ("front", "wrist")
SKIPPED: list[dict] = []  # (per worker) seeds whose recorded episode the replay did not reproduce


def _from_actions(replayer, info, paired, seeds, by_seed):
    """--from_actions: each seed's source episode replayed from its recorded commands and its DART noise drawn again
    (Replayer.trajectory; a collection made with --park_reset), the expert not run again."""
    from .collect import ActionNoise

    sigma, quiet = float(info.get("action_noise") or 0.0), float(info.get("action_noise_quiet_cm") or 0.0) / 100
    tail = int(info.get("tail_steps", 0))
    executed = info.get("_executed") or {}  # a DAgger set: seed -> its source episode, which holds what was executed
    for seed in seeds:
        source = by_seed[seed][0]  # every copy of a seed holds the same states and commands
        table = pq.read_table(Path(paired) / "data" / "chunk-000" / f"episode_{source['episode_index']:06d}.parquet",
                              columns=["state", "action"])  # fmt: skip
        states = np.array(table["state"].to_pylist(), dtype=np.float32)
        actions = np.array(table["action"].to_pylist(), dtype=np.float32)
        try:
            if executed:  # the policy drove: replayed from its commands (the labels are the expert's, not executed)
                commands = pq.read_table(executed[seed], columns=["executed"])["executed"].to_pylist()
                frames = replayer.trajectory(seed, states, np.array(commands, dtype=np.float32))
            else:
                noise = ActionNoise(seed, sigma, quiet) if sigma > 0 else None
                frames = replayer.trajectory(seed, states, actions, noise=noise, tail=tail)
        except RuntimeError as e:  # does not replay: its episodes are left out (and counted), as rerender.py does
            SKIPPED.append(dict(seed=seed, reason=str(e)))
            continue
        yield seed, states, actions, frames


def _job(args):
    paired, out, info, worker, seeds, by_seed, from_actions, noise_range = args
    replayer = Replayer(info)
    lifters = {}
    if from_actions:
        run = _from_actions(replayer, info, paired, seeds, by_seed)
    else:
        noise = (float(info.get("action_noise") or 0.0), float(info.get("action_noise_quiet_cm") or 0.0) / 100)
        tail, hold = int(info.get("tail_steps", 0)), int(info.get("hold_steps") or 0)
        run = replayer.collect_chunk(worker, seeds, tail, hold, noise)
    done = []
    for seed, states, actions, frames in run:
        if seed not in by_seed:
            continue  # a success past the dataset's last episode
        for e in by_seed[seed]:
            path = Path(paired) / "data" / "chunk-000" / f"episode_{e['episode_index']:06d}.parquet"
            table = pq.read_table(path)
            rec_s = np.array(table["state"].to_pylist(), dtype=np.float32)
            rec_a = np.array(table["action"].to_pylist(), dtype=np.float32)
            if not (np.array_equal(states, rec_s) and np.array_equal(actions.astype(np.float32), rec_a)):
                raise RuntimeError(
                    f"seed {seed}: the re-run collection does not reproduce episode {e['episode_index']}"
                )
            spec = PLAIN if e.get("look", "source") == "source" else e["look"]
            look = replayer.look_env(spec)
            look.reset(seed=seed, scenario_seed=e.get("scenario_seed"))
            if spec not in lifters:
                lifters[spec] = PatchPoints(look.model, look.image_size)
            if noise_range is not None:  # --depth_noise: a stereo camera's errors at a level drawn per episode
                from .depth_noise import DepthNoise

                lo, hi = noise_range
                level = float(np.random.default_rng([seed, e["episode_index"], 7]).uniform(lo, hi))
                lifters[spec].noise = DepthNoise(level, seed=seed * 1000 + e["episode_index"])
            points = {c: [] for c in CAMERAS}
            for frame in frames:
                replayer.draw(look, frame)
                for c in CAMERAS:
                    points[c].append(lifters[spec](look.data, c).reshape(-1))
            for c in CAMERAS:
                table = table.append_column(
                    f"points_{c}", pa.array([p.tolist() for p in points[c]], type=pa.list_(pa.float32()))
                )
            pq.write_table(table, Path(out) / "data" / "chunk-000" / path.name)
            done.append(e["episode_index"])
    skipped = [dict(s, episodes=[e["episode_index"] for e in by_seed.get(s["seed"], [])]) for s in SKIPPED]
    return done, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", required=True, help="a dataset rerender.py wrote (--include_source)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--collect_workers", type=int, default=None, help="the --workers the collection was made with")
    ap.add_argument(
        "--from_actions",
        action="store_true",
        help="replay each episode from its recorded commands (rerender.py --from_actions; a --park_reset collection) "
        "instead of running the collection's expert again",
    )
    ap.add_argument("--collect_seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument(
        "--depth_noise",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="a stereo camera's depth errors (depth_noise.py) on the points, at a level drawn uniformly in LO..HI per "
        "episode (training augmentation; 1: the OAK-D S2 as specified)",
    )
    ap.add_argument("--check", type=int, default=0, help="only the first N chunks of seeds, written but not finished")
    args = ap.parse_args()
    paired, out = Path(args.paired), Path(args.out)
    info = json.loads((paired / "meta" / "info.json").read_text())
    assert info.get("rerender", {}).get("image_size", 224) == 224
    episodes = [json.loads(line) for line in (paired / "meta" / "episodes.jsonl").read_text().splitlines()]
    by_seed = {}
    for e in episodes:
        by_seed.setdefault(e["seed"], []).append(e)
    sources = [e for e in episodes if e.get("look", "source") == "source"]
    if (info.get("takeover") or {}).get("dagger"):  # replayed from the source collection's executed commands
        args.from_actions = True
        src = paired.parent / info["rerender"]["source"]
        info["_executed"] = {
            e["seed"]: str(src / "data" / "chunk-000" / f"episode_{e['episode_index']:06d}.parquet")
            for e in map(json.loads, (src / "meta" / "episodes.jsonl").read_text().splitlines())
        }
    if args.from_actions:
        assert info.get("park_reset") and not info.get("hold_steps"), "--from_actions needs a --park_reset collection"
        seeds = sorted(by_seed)  # every seed of the set (a pick-camera set has no source episodes)
        chunks = [(None, seeds[i :: args.workers * 4]) for i in range(min(len(seeds), args.workers * 4))]
    else:
        assert sources, "re-running the collection needs the source episodes (--include_source), or --from_actions"
        if args.collect_workers is None:
            ap.error("--collect_workers is required (or --from_actions)")
        first = args.collect_seed if args.collect_seed is not None else int(info.get("seed") or 0)
        chunks = collection_rounds(sources, info, args.collect_workers, first)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    t0, written, skipped = time.time(), [], []
    noise = tuple(args.depth_noise) if args.depth_noise else None
    jobs = [(str(paired), str(out), info, w, seeds, by_seed, args.from_actions, noise) for w, seeds in chunks]
    if args.check:
        jobs = jobs[: args.check]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (res, skip) in enumerate(pool.imap_unordered(_job, jobs)):
            written += res
            skipped += skip
            print(
                f"[add_points] {i + 1}/{len(jobs)} chunks, {len(written)} episodes, {time.time() - t0:.0f}s", flush=True
            )
    if args.check:
        print(f"[add_points] check: {len(written)} episodes reproduced and written, {time.time() - t0:.0f}s")
        return
    left_out = {i for sk in skipped for i in sk["episodes"]}
    if sorted(written) != sorted(e["episode_index"] for e in episodes if e["episode_index"] not in left_out):
        raise RuntimeError(f"{len(written)} of {len(episodes)} episodes written: wrong --collect_workers or seed?")
    if left_out:  # the episodes of seeds that did not replay are left out and the rest numbered again, in order
        print(f"[add_points] {len(skipped)} seeds did not replay; their {len(left_out)} episodes are left out")
        (out / "meta" / "skipped.json").write_text(json.dumps(skipped, indent=1))
        kept, index = [], 0
        for new, e in enumerate(e for e in episodes if e["episode_index"] not in left_out):
            src = out / "data" / "chunk-000" / f"episode_{e['episode_index']:06d}.parquet"
            table = pq.read_table(src)
            n = table.num_rows
            for col, values in (("episode_index", np.full(n, new)), ("index", np.arange(index, index + n))):
                table = table.set_column(table.column_names.index(col), col, pa.array(values, type=pa.int64()))
            src.unlink()
            pq.write_table(table, out / "data" / "chunk-000" / f"episode_{new:06d}.parquet.tmp")
            kept.append(dict(e, episode_index=new, **({"paired_episode": e["episode_index"]})))
            index += n
        for f in (out / "data" / "chunk-000").glob("*.parquet.tmp"):
            f.rename(f.with_suffix(""))
        (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in kept))
        info = dict(info, total_episodes=len(kept), total_frames=index)
    else:
        shutil.copy(paired / "meta" / "episodes.jsonl", out / "meta" / "episodes.jsonl")
    shutil.copy(paired / "meta" / "tasks.jsonl", out / "meta" / "tasks.jsonl")
    features = dict(info.get("features", {}))
    features.update({f"points_{c}": dict(dtype="float32", shape=[GRID * GRID * 4]) for c in CAMERAS})
    info.pop("_executed", None)
    points = dict(source=paired.name, grid=GRID, cameras=list(CAMERAS), skipped=len(skipped), depth_noise=noise)
    meta = dict(info, features=features, points=dict(points, layout="x, y, z (robot base frame, metres), valid"))
    (out / "meta" / "info.json").write_text(json.dumps(meta, indent=2))
    print(f"[add_points] wrote {len(written)} episodes with points to {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
