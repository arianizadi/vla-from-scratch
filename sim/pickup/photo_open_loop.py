"""Open-loop action error of a policy on repainted frames: the held-out photoreal test of the photoreal study.

For each (t - 20, t) pair of photo_inputs.py --pairs (episodes the policy never saw), the policy is given both
cameras' two frames as one image set draws them (the simulator's own, or a repaint set's), the recorded state at t,
the command executed before t and the instruction, and its action chunk is compared with the recorded one: mean
|predicted - recorded| over the chunk and for the first action, the arm's joints (radians) and the gripper (0..1).
Every set is fed the same pairs with the same sampler noise, so the sets differ only in their pixels.

  python -m sim.pickup.photo_open_loop --checkpoint_dir experiments/pickup/<run> --inputs <pairs inputs> \\
      --src <their dataset> --sets sim=- klein_B=<repaints> --out <json>
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def jpeg(path, size=224):
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--weights", default="ema")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--sets", nargs="+", required=True, help="name=repaint dir, or name=- for the simulator's frames")
    ap.add_argument("--flow_steps", type=int, default=10)
    ap.add_argument(
        "--accepted_only",
        action="store_true",
        help="only the pairs whose four images (two frames, two cameras) every repaint set's check.json accepted",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    from .policy_server import Policy

    policy = Policy(args.checkpoint_dir, args.checkpoint, "cuda", weights=args.weights)
    pairs = sorted(p for p in Path(args.inputs).glob("pairs/*") if (p / "now" / "meta.json").exists())
    sets = dict(s.split("=", 1) for s in args.sets)
    if args.accepted_only:  # the same pairs for every set: those whose repaints all kept the geometry
        for rep in (r for r in sets.values() if r != "-" and (Path(r) / "check.json").exists()):
            rows = json.loads((Path(rep) / "check.json").read_text())["rows"]
            bad = {str(Path(r["frame"]).parent) for r in rows if not r["accepted"]}
            pairs = [p for p in pairs if str(p.relative_to(args.inputs)) not in bad]
    out = dict(checkpoint=str(policy.checkpoint_path), pairs=len(pairs), sets={})
    for name, rep in sets.items():
        chunk, first, used = [], [], 0
        for k, pair in enumerate(pairs):
            meta = json.loads((pair / "now" / "meta.json").read_text())
            images = {}
            for cam in ("front", "wrist"):
                for off, sub in ((-20, "prev"), (0, "now")):
                    p = pair / sub / f"rgb_{cam}_224.png" if rep == "-" else Path(rep) / pair.relative_to(args.inputs) / sub / f"{cam}_224.png"
                    if p.exists():
                        images[f"{cam}_t{off}"] = jpeg(p)
            if len(images) < 4:
                continue
            table = pq.read_table(Path(args.src) / "data" / "chunk-000" / f"episode_{meta['episode']:06d}.parquet")
            states = np.array(table["state"].to_pylist(), np.float32)
            actions = np.array(table["action"].to_pylist(), np.float32)
            t = meta["frame"]
            end = t + 1 + policy.future
            if end > len(actions):
                continue
            torch.manual_seed(k)
            pred = np.asarray(
                policy.infer(images, states[t : t + 1], actions[t - 1], meta["instruction"], args.flow_steps, noise_seed=k)
            )
            gt = actions[t:end]
            chunk.append(np.abs(pred - gt).mean(0))
            first.append(np.abs(pred[0] - gt[0]))
            used += 1
        c, f = np.array(chunk), np.array(first)
        out["sets"][name] = dict(
            samples=used,
            chunk_arm=float(c[:, :-1].mean()),
            chunk_arm_sem=float(c[:, :-1].mean(1).std() / np.sqrt(len(c))),
            first_arm=float(f[:, :-1].mean()),
            chunk_grip=float(c[:, -1].mean()),
            chunk=c.mean(0).tolist(),
        )
        print(name, {k: round(v, 4) for k, v in out["sets"][name].items() if not isinstance(v, list)}, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
