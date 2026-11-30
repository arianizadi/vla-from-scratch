"""Noise calibrated to the policy, and the expert's own lead, for DAgger data (collect.py --dagger).

  sigma  from a DAgger collection (the policy drove, the expert labelled every frame): per arm joint, the spread of the
         policy's executed command about the expert's label, sqrt(mean((executed - label)^2)), over every frame the
         policy drove, and the same in the first and the last half of each episode. Following "Policy-Calibrated
         DAgger: Offline Calibrated Noise Injection for Imitation Learning" (arXiv 2609.30462), the noise injected for
         corrective data is scaled to the policy's own error rather than chosen by a sweep; here the per-joint sigma is
         what collect.py --dagger_noise (or --action_noise for a DART collection) takes. Written as JSON.

  lead   how far the scripted expert's set-point leads its own hand along a straight waypoint while the expert drives
         (the bound ScriptedExpert.label keeps a policy's labels within: expert.LEAD_MAX), over N expert episodes.

  python -m sim.pickup.calibrate_noise sigma --src data/lerobot/<dagger collection> --out sigma.json
  python -m sim.pickup.calibrate_noise lead --task pick_target --episodes 50
"""

import argparse
import json
from pathlib import Path

import numpy as np


def sigma(src: Path) -> dict:
    import pyarrow.parquet as pq

    info = json.loads((src / "meta" / "info.json").read_text())
    if not (info.get("takeover") or {}).get("dagger"):
        raise SystemExit(f"{src} is not a DAgger collection (collect.py --dagger)")
    if (info["takeover"].get("beta") or 0) > 0 or np.any(np.asarray(info["takeover"].get("noise") or 0) > 0):
        print("[calibrate] the collection mixed in expert chunks or noise: the spread is not the policy's alone")
    nj = len(info["features"]["action"]["names"]) - 1
    diffs, early, late = [], [], []
    for path in sorted((src / "data" / "chunk-000").glob("episode_*.parquet")):
        t = pq.read_table(path, columns=["action", "executed"])
        d = np.array(t["executed"].to_pylist())[:, :nj] - np.array(t["action"].to_pylist())[:, :nj]
        diffs.append(d)
        early.append(d[: len(d) // 2])
        late.append(d[len(d) // 2 :])

    def rms(parts):
        x = np.concatenate(parts)
        return [round(float(v), 5) for v in np.sqrt((x**2).mean(axis=0))]

    all_d = np.concatenate(diffs)
    return dict(
        source=src.name,
        policy=info["takeover"].get("policy"),
        frames=int(len(all_d)),
        episodes=len(diffs),
        policy_solved=info["takeover"].get("policy_solved"),
        sigma=rms(diffs),
        sigma_first_half=rms(early),
        sigma_second_half=rms(late),
        mean=[round(float(v), 5) for v in all_d.mean(axis=0)],
        sigma_pooled=round(float(np.sqrt((all_d**2).mean())), 5),
    )


def lead(task: str, episodes: int, seed: int) -> dict:
    from .env import PickupEnv
    from .expert import JOINT_MOVE, ScriptedExpert, random_start

    env = PickupEnv(task)
    expert = ScriptedExpert(env, seed=0)
    leads = []
    for s in range(seed, seed + episodes):
        env.reset(seed=s)
        _, yaw = random_start(env, expert, s)
        expert.reset(yaw=yaw)
        done = False
        while not done:
            action = expert.act()
            target, _, speed, *_ = expert.waypoints[expert.wp]
            if speed != JOINT_MOVE and speed > 0 and np.linalg.norm(target - expert.des_pos) > 1e-6:
                u = (target - expert.des_pos) / np.linalg.norm(target - expert.des_pos)
                leads.append(float((expert.des_pos - env.tcp_pos()) @ u))
            _, done, _ = env.step(action)
    x = np.array(leads)
    return dict(
        task=task,
        episodes=episodes,
        steps=len(x),
        lead_m=dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), p99=float(np.percentile(x, 99)),
                    max=float(x.max()), min=float(x.min())),
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("sigma")
    a.add_argument("--src", required=True)
    a.add_argument("--out", default=None)
    b = sub.add_parser("lead")
    b.add_argument("--task", default="pick_target")
    b.add_argument("--episodes", type=int, default=50)
    b.add_argument("--seed", type=int, default=900_000)
    args = ap.parse_args()
    out = sigma(Path(args.src)) if args.what == "sigma" else lead(args.task, args.episodes, args.seed)
    text = json.dumps(out, indent=2)
    print(text)
    if getattr(args, "out", None):
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
