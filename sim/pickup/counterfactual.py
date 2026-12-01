"""Counterfactual pairs for equivariant counterfactual training (after "When Instructions Retrieve Trajectories:
Diagnosing and Mitigating Generalization Failures in VLA Models", arXiv 2609.39971).

Every demonstration gets a counterpart made by the scripted expert in which the same instruction needs a different
action in a scene that looks different: the named object and one of the others trade places (collect.py
--swap_positions, from the same seeds and the same random starts). This script joins a collection and its
counterparts, look by look (both re-rendered with rerender.py, the counterparts with --look_order_from so that each
seed's copies are drawn in the same looks with the same scenario seeds), into one dataset whose every frame carries
its counterpart's frame at the same time step: the cameras <camera>_cf, the state state_cf and the action action_cf.
A pair is as long as the longer of the two; the shorter one holds its last frame (its tail: the jaws shut on the
object, the last command held). Seeds the expert solved in one collection but not the other are left out.

Training reads both halves of every sample into one batch (data.pair_suffix "_cf"; the diffusion policy's batch handler
puts a pair's two samples side by side, at the same flow time from the same noise, and the flow loss is taken on both:
the paper's loss, two imitation terms in the same update and nothing else).

  python -m sim.pickup.counterfactual --orig data/lerobot/<collection>_paired --cf data/lerobot/<counterparts>_paired \\
      --out data/lerobot/<name> --workers 32
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .collect import CAMERAS
from .env import CONTROL_HZ

SUFFIX = "_cf"
COLUMNS = (*CAMERAS, "state", "action")


def _episodes(path):
    return [json.loads(line) for line in (Path(path) / "meta" / "episodes.jsonl").read_text().splitlines()]


POINTS = ("points_front", "points_wrist")  # add_points.py: carried when both sets have them (a 4D-position policy)


def _table(root, index):
    path = Path(root) / "data" / "chunk-000" / f"episode_{index:06d}.parquet"
    names = pq.read_schema(path).names
    return pq.read_table(path, columns=[*COLUMNS, *(c for c in POINTS if c in names)])


def _held(table, n):
    """The table's rows, its last row repeated until it is n long."""
    rows = np.minimum(np.arange(n), table.num_rows - 1)
    return table.take(pa.array(rows))


def pair_table(own, other):
    """One episode and its counterpart -> the paired episode's columns (both held to the longer length), with their
    depth-lifted patches where both have them."""
    n = max(own.num_rows, other.num_rows)
    own, other = _held(own, n), _held(other, n)
    columns = [*COLUMNS, *(c for c in POINTS if c in own.column_names and c in other.column_names)]
    return pa.table({**{c: own[c] for c in columns}, **{c + SUFFIX: other[c] for c in columns}})


def _job(args):
    orig, cf, out, jobs = args
    done = []
    for ep_idx, i, j in jobs:
        table = pair_table(_table(orig, i), _table(cf, j))
        n = table.num_rows
        path = Path(out) / "tmp" / f"pair_{ep_idx:06d}.parquet"
        pq.write_table(table, path)
        done.append((ep_idx, n, str(path)))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="a (re-rendered) collection")
    ap.add_argument("--cf", required=True, help="its counterparts (collect.py --swap_positions, the same seeds and looks)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    orig, cf, out = Path(args.orig), Path(args.cf), Path(args.out)
    info_o = json.loads((orig / "meta" / "info.json").read_text())
    info_c = json.loads((cf / "meta" / "info.json").read_text())
    assert info_c.get("swap_positions") and not info_o.get("swap_positions"), "--cf is the --swap_positions collection"
    assert info_o["sim_task"] == info_c["sim_task"]
    key = lambda e: (e["seed"], e.get("look", "source"))  # noqa: E731
    counterpart = {key(e): e for e in _episodes(cf)}
    pairs, missing = [], 0
    for e in _episodes(orig):
        c = counterpart.get(key(e))
        if c is None:
            missing += 1
            continue
        assert c["tasks"] == e["tasks"], f"seed {e['seed']}: {c['tasks']} against {e['tasks']}"
        pairs.append((e, c))
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(k, e["episode_index"], c["episode_index"]) for k, (e, c) in enumerate(pairs)]
    chunks = [(str(orig), str(cf), str(out), jobs[w :: args.workers]) for w in range(args.workers)]
    written = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for res in pool.imap_unordered(_job, chunks):
            written.update({k: (n, p) for k, n, p in res})
    tasks, episodes, index = {}, [], 0
    for k, (e, c) in enumerate(pairs):
        n, path = written[k]
        table = pq.read_table(path)
        task_idx = tasks.setdefault(e["tasks"][0], len(tasks))
        table = table.append_column("timestamp", pa.array(np.arange(n, dtype=np.float32) / CONTROL_HZ))
        table = table.append_column("frame_index", pa.array(np.arange(n, dtype=np.int64)))
        table = table.append_column("episode_index", pa.array(np.full(n, k, dtype=np.int64)))
        table = table.append_column("index", pa.array(np.arange(index, index + n, dtype=np.int64)))
        table = table.append_column("task_index", pa.array(np.full(n, task_idx, dtype=np.int64)))
        pq.write_table(table, out / "data" / "chunk-000" / f"episode_{k:06d}.parquet")
        Path(path).unlink()
        episodes.append(
            dict(
                episode_index=k,
                tasks=e["tasks"],
                length=n,
                seed=e["seed"],
                look=e.get("look", "source"),
                orig_episode=e["episode_index"],
                orig_length=e["length"],
                cf_episode=c["episode_index"],
                cf_length=c["length"],
            )
        )
        index += n
    (out / "tmp").rmdir()
    with open(out / "meta" / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(out / "meta" / "tasks.jsonl", "w") as f:
        f.writelines(json.dumps(dict(task_index=i, task=t)) + "\n" for t, i in tasks.items())
    features = dict(info_o["features"])
    features.update({k + SUFFIX: v for k, v in info_o["features"].items() if k in COLUMNS or k in POINTS})
    meta = dict(
        info_o,
        features=features,
        total_episodes=len(episodes),
        total_frames=index,
        total_tasks=len(tasks),
        counterfactual=dict(orig=orig.name, cf=cf.name, suffix=SUFFIX, pairs=len(episodes), without_counterpart=missing),
    )
    (out / "meta" / "info.json").write_text(json.dumps(meta, indent=2))
    print(f"[counterfactual] {len(episodes)} pairs ({missing} episodes without a counterpart), {index} frames, "
          f"{time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
