"""A LeRobot dataset made of chosen episodes of others (rerender.py's or rerender_pt.py's sets of the same
collection): the arms of an experiment at equal frame counts, each episode copied with its index columns written
again, nothing else changed.

  python -m sim.pickup.pathtrace.compose --out data/lerobot/<name> \\
      --take data/lerobot/<raster set>:copies=0,1,2:sources=0-499 \\
      --take data/lerobot/<path-traced set>:copies=0:sources=0-499:parity=odd

A take names a dataset and which of its episodes: `sources` (a range of source episodes), `copies` (the copy numbers
of each source episode, in the order the set lists them: in a rerender.py pick-camera set copy 0 is the plain one) and
`parity` (even or odd source episodes only).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

INDEX = ("timestamp", "frame_index", "episode_index", "index", "task_index")


def parse_take(spec):
    path, *opts = spec.split(":")
    take = dict(path=Path(path), copies=None, sources=None, parity=None)
    for o in opts:
        k, v = o.split("=")
        if k == "copies":
            take["copies"] = [int(x) for x in v.split(",")]
        elif k == "sources":
            a, b = v.split("-")
            take["sources"] = (int(a), int(b))
        elif k == "parity":
            take["parity"] = v
        else:
            raise ValueError(o)
    return take


def selected(take):
    entries = [json.loads(x) for x in (take["path"] / "meta" / "episodes.jsonl").read_text().splitlines()]
    copy_no, out = {}, []
    for e in entries:
        s = e.get("source_episode", e["episode_index"])
        k = copy_no.get(s, 0)
        copy_no[s] = k + 1
        if take["sources"] and not take["sources"][0] <= s <= take["sources"][1]:
            continue
        if take["copies"] is not None and k not in take["copies"]:
            continue
        if take["parity"] and (s % 2 == 0) != (take["parity"] == "even"):
            continue
        out.append((s, k, e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--take", action="append", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    takes = [parse_take(t) for t in args.take]
    rows = []
    for t in takes:
        rows += [(s, k, e, t) for s, k, e in selected(t)]
    rows.sort(key=lambda r: (r[0], str(r[3]["path"]), r[1]))  # by source episode: a source's copies together
    tasks, episodes, index, looks = {}, [], 0, {}
    for ep_idx, (s, k, e, t) in enumerate(rows):
        table = pq.read_table(t["path"] / "data" / "chunk-000" / f"episode_{e['episode_index']:06d}.parquet")
        table = table.drop([c for c in INDEX if c in table.column_names])
        task_idx = tasks.setdefault(e["tasks"][0], len(tasks))
        n = table.num_rows
        table = table.append_column("timestamp", pa.array(np.arange(n, dtype=np.float32) / 20.0))
        table = table.append_column("frame_index", pa.array(np.arange(n, dtype=np.int64)))
        table = table.append_column("episode_index", pa.array(np.full(n, ep_idx, dtype=np.int64)))
        table = table.append_column("index", pa.array(np.arange(index, index + n, dtype=np.int64)))
        table = table.append_column("task_index", pa.array(np.full(n, task_idx, dtype=np.int64)))
        pq.write_table(table, out / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
        episodes.append({**e, "episode_index": ep_idx, "length": n, "from": t["path"].name,
                         "from_episode": e["episode_index"]})
        looks[e.get("look", "source")] = looks.get(e.get("look", "source"), 0) + 1
        index += n
    with open(out / "meta" / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(out / "meta" / "tasks.jsonl", "w") as f:
        f.writelines(json.dumps(dict(task_index=i, task=t)) + "\n" for t, i in tasks.items())
    info = json.loads((takes[0]["path"] / "meta" / "info.json").read_text())
    info.update(total_episodes=len(episodes), total_frames=index, total_tasks=len(tasks),
                composed=dict(takes=args.take, episodes_by_look=looks))
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    print(f"[compose] {len(episodes)} episodes, {index} frames -> {out}: {looks}")


if __name__ == "__main__":
    main()
