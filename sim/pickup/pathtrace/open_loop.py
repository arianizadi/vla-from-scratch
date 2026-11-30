"""Open-loop action error of a policy on the windows of several preprocessed sets (the same source episodes drawn
in different looks: rasterised plain, path-traced held-out): mean |predicted - expert| over the chunk and for the
first action, per joint and overall, radians (the gripper in its 0..1 units).

  python -m sim.pickup.pathtrace.open_loop --checkpoint_dir experiments/pickup/<run> --samples 1024 \\
      --shards plain=data/preprocessed/<set>/shards pt_test=data/preprocessed/<set>/shards --out <json>
"""

import argparse
import glob
import json

import numpy as np

from ..open_loop_check import iter_samples, window_rows


def evaluate(policy, shards, samples, flow_steps, seed=0):
    import io

    paths = sorted(glob.glob(f"{shards}/shard_*.tar"))
    rng = np.random.default_rng(seed)
    paths = [paths[i] for i in sorted(rng.choice(len(paths), size=min(len(paths), 64), replace=False))]
    chunk, first = [], []
    for sample in iter_samples(paths, samples * 2):
        lowdim = dict(np.load(io.BytesIO(sample["lowdim.npz"])))
        rows = window_rows(lowdim["past_mask"], lowdim["future_mask"], policy.past, policy.future)
        if rows is None or rows[3] is None:
            continue
        a, now, end, previous = rows
        images = {name: sample[f"{name}.jpg"] for name in policy.image_names}
        instruction = json.loads(sample["language_instructions.json"])["original"]
        instruction = instruction[0] if isinstance(instruction, list) else instruction
        action, state = lowdim[policy.action_field], lowdim[policy.state_field]
        pred = policy.infer(images, state[a: now + 1], action[previous], instruction, flow_steps)
        gt = action[now:end]
        chunk.append(np.abs(pred - gt).mean(axis=0))
        first.append(np.abs(pred[0] - gt[0]))
        if len(chunk) >= samples:
            break
    chunk, first = np.array(chunk), np.array(first)
    return dict(samples=len(chunk), chunk=chunk.mean(0).tolist(), first=first.mean(0).tolist(),
                chunk_arm=float(chunk[:, :-1].mean()), first_arm=float(first[:, :-1].mean()),
                chunk_grip=float(chunk[:, -1].mean()),
                chunk_arm_sem=float(chunk[:, :-1].mean(1).std() / np.sqrt(len(chunk))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--shards", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--flow_steps", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    from ..policy_server import Policy

    torch.manual_seed(0)
    policy = Policy(args.checkpoint_dir, args.checkpoint, "cuda")
    out = dict(checkpoint=str(policy.checkpoint_path), sets={})
    for spec in args.shards:
        name, path = spec.split("=", 1)
        out["sets"][name] = evaluate(policy, path, args.samples, args.flow_steps)
        print(name, json.dumps({k: v for k, v in out["sets"][name].items() if not isinstance(v, list)}), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
