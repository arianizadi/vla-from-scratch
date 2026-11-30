"""Which DAgger frames become training samples: all of them, the ones where the policy was unsure, or as many at random.

A DAgger collection made with --dagger_samples records per frame how far the policy's sampled chunks disagreed
(`spread`). Following the disagreement gate of WISER-RL (arXiv 2611.34043), only states where the policy is unsure
need the expert's label: `gated` keeps the `labels` frames with the largest spread, `random` as many frames drawn at
random from the same rollouts (ungated DAgger at the same number of expert labels), `all` every frame. The choice is
made on the source episodes (each seed's frames) and applies to every look of a re-rendered set alike. The dataset is
written again with a boolean column `anchor`; preprocessing with anchor_mask_key anchor makes samples only there (a
window still reads the frames around it).

  python -m sim.pickup.dagger_gate --src data/lerobot/<dagger>_paired --labels 60000 --mode gated --out <dir>
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def choose(spreads: dict, labels: int, mode: str, seed: int = 0) -> dict:
    """spreads: seed -> per-frame spread of its source episode -> seed -> boolean mask of the frames kept."""
    keys = sorted(spreads)
    flat = np.concatenate([np.asarray(spreads[k], dtype=np.float64) for k in keys])
    keep = np.ones(len(flat), dtype=bool)
    if mode != "all":
        labels = min(labels, len(flat))
        if mode == "gated":
            order = np.argsort(-flat, kind="stable")
        elif mode == "random":
            order = np.random.default_rng(seed).permutation(len(flat))
        else:
            raise ValueError(mode)
        keep = np.zeros(len(flat), dtype=bool)
        keep[order[:labels]] = True
    out, i = {}, 0
    for k in keys:
        n = len(spreads[k])
        out[k] = keep[i : i + n]
        i += n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", type=int, required=True, help="expert labels (frames of the source episodes) kept")
    ap.add_argument("--mode", choices=["gated", "random", "all"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    eps = [json.loads(line) for line in (src / "meta" / "episodes.jsonl").read_text().splitlines()]
    path = lambda e: src / "data" / "chunk-000" / f"episode_{e['episode_index']:06d}.parquet"  # noqa: E731
    first = {}
    for e in eps:  # one episode per seed holds its spreads (every look has the same)
        first.setdefault(e["seed"], e)
    spreads = {s: pq.read_table(path(e), columns=["spread"])["spread"].to_numpy() for s, e in first.items()}
    keep = choose(spreads, args.labels, args.mode, args.seed)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    kept = 0
    for e in eps:
        t = pq.read_table(path(e))
        mask = keep[e["seed"]]
        assert len(mask) == t.num_rows, (e, len(mask), t.num_rows)
        pq.write_table(t.append_column("anchor", pa.array(mask)), out / "data" / "chunk-000" / path(e).name)
        kept += int(mask.sum())
    for name in ("episodes.jsonl", "tasks.jsonl"):
        shutil.copy(src / "meta" / name, out / "meta" / name)
    info = json.loads((src / "meta" / "info.json").read_text())
    flat = np.concatenate(list(spreads.values()))
    chosen = np.concatenate([np.asarray(spreads[s])[keep[s]] for s in sorted(spreads)])
    info["dagger_gate"] = dict(
        mode=args.mode, labels=int(sum(m.sum() for m in keep.values())), frames=int(len(flat)),
        spread_median=float(np.median(flat)), kept_spread_median=float(np.median(chosen)), anchors_in_all_looks=kept,
    )  # fmt: skip
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    print(f"[dagger_gate] {args.mode}: {info['dagger_gate']}")


if __name__ == "__main__":
    main()
