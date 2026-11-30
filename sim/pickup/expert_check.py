"""The scripted expert, measured: success rate, why episodes fail, and every grip's error, for a task and its situations.

    python -m sim.pickup.expert_check --task prune --scenario locked --episodes 200 --workers 32 --out expert_locked.json

Every episode starts as the demonstrations do (--random_start, the default: a random pose above the table) on layouts
from --seed_start. An episode record says whether it was solved, why it ended (success, damage and what was damaged,
a wrong target, a grip off the height band, out of time), each grip's error (env.grip_error: the jaws' centre from the
intended grip point, mm) and the fastest joint speed the expert commanded (rad/s; the real AR4's controller caps it).
The summary: successes with a Wilson 95% interval, the failures by cause, the grips' error (median, 90th percentile)
in all and by axis. --debug N prints the expert's waypoints and the hand for episode N, every tenth control step, and
saves its frames (--sheet).
"""

import argparse
import json
import math
import multiprocessing as mp
import time
from collections import Counter

import numpy as np
import os

DEBUG_EVERY = int(os.environ.get("DEBUG_EVERY", "10"))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(c - h, 3), round(c + h, 3))


def robot_contacts(env):
    """The robot's contacts with anything else now: (robot geom or body, other geom or body) names."""
    m, d = env.model, env.data
    root = m.body(env.robot.root).id
    out = set()
    for c in d.contact[: d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        r1, r2 = m.body_rootid[b1] == root, m.body_rootid[b2] == root
        if r1 != r2:
            g_r, g_o = (c.geom1, c.geom2) if r1 else (c.geom2, c.geom1)
            out.add((m.geom(g_r).name or m.body(m.geom_bodyid[g_r]).name, m.geom(g_o).name or m.body(m.geom_bodyid[g_o]).name))
    return sorted(out)


def run(job):
    task, scenario, seeds, random_start, settle, debug, sheet, *rest = job
    diverse = bool(rest and rest[0])
    from .env import PickupEnv
    from .expert import ScriptedExpert
    from .expert import random_start as draw_start

    env = PickupEnv(task, scenario=scenario or None, leaf_fix=True, park_reset=True)
    out = []
    for seed in seeds:
        obs = env.reset(seed)
        expert = ScriptedExpert(env, seed=seed, settle=settle, diverse=diverse)
        yaw = 0.0
        if random_start:
            obs, yaw = draw_start(env, expert, seed)
        expert.reset(yaw=yaw)
        done, info, q_prev, speed, frames = False, {}, obs["state"][: env.nj].copy(), 0.0, []
        grips, last = {}, None
        while not done:
            action = expert.act()
            speed = max(speed, float(np.max(np.abs(action[: env.nj] - q_prev))) * 20)
            q_prev = action[: env.nj].copy()
            if debug is not None and seed == debug and (env.steps % DEBUG_EVERY == 0 or (expert.wp, len(expert.waypoints)) != last):
                last = (expert.wp, len(expert.waypoints))
                wp = expert.waypoints[expert.wp]
                print(
                    f"step {env.steps:4d} wp {expert.wp}/{len(expert.waypoints)} target {np.round(wp[0], 3)} grip "
                    f"{wp[1]:.2f} tcp {np.round(env.tcp_pos(), 3)} des {np.round(expert.des_pos, 3)} "
                    f"q {np.round(obs['state'], 2)} gripped {sorted(env.cut) if env.plant_task else ''} "
                    f"touching {robot_contacts(env)}",
                    flush=True,
                )
                if sheet:
                    frames.append(np.concatenate([obs["front"], obs["wrist"]], axis=0))
            obs, done, info = env.step(action)
            for n, e in getattr(env, "grip_errors", {}).items():
                grips.setdefault(n, e)
        if frames:
            from PIL import Image

            Image.fromarray(np.concatenate(frames[:: max(1, len(frames) // 12)][:12], axis=1)).save(sheet, quality=85)
        if info.get("success"):
            why = "success"
        elif info.get("damaged"):
            why = f"damaged: {info['damaged']}"
        elif info.get("grip_off_band"):
            why = "grip off the height band"
        elif info.get("wrong_object"):
            why = "wrong target"
        else:
            why = "out of time"
        out.append(
            dict(
                closes=list(env.closes),
                seed=seed,
                success=bool(info.get("success")),
                why=why,
                steps=env.steps,
                grips=[dict(target=n, **e) for n, e in grips.items()],
                targets=len(env.active) if env.plant_task else 1,
                max_joint_speed=round(speed, 3),
                scenario=env.scenario_info,
            )
        )
    env.close()
    return out


def approach_summary(episodes):
    """Per approach bin (env.approach: top, tilted, side, below; the wrist's branch; the jaws' roll in 45-degree bins):
    on the plant, the closes of the jaws in the bin and the grips made in it, with the grips' error; on a pick, the
    episodes whose last close was in the bin and how many of them were solved."""
    out = {}
    for key in ("bin", "flip", "roll_bin"):
        table = {}
        for e in episodes:
            if e["targets"] > 1 or e["grips"]:  # the plant: grips and closes
                for c in e["closes"]:
                    t = table.setdefault(str(c[key]), dict(closes=0, grips=0, errors=[]))
                    t["closes"] += 1
                for g in e["grips"]:
                    t = table.setdefault(str(g[key]), dict(closes=0, grips=0, errors=[]))
                    t["grips"] += 1
                    t["errors"].append(abs(g["z_mm"]) + 0 * g["lat_mm"])
            elif e["closes"]:
                c = e["closes"][-1]
                t = table.setdefault(str(c[key]), dict(episodes=0, solved=0))
                t["episodes"] += 1
                t["solved"] += int(e["success"])
        for t in table.values():
            if "errors" in t:
                err = t.pop("errors")
                t["height_err_mm_median"] = round(float(np.median(err)), 2) if err else None
        out[key] = dict(sorted(table.items()))
    return out


def summary(episodes):
    n, k = len(episodes), sum(e["success"] for e in episodes)
    grips = [g for e in episodes for g in e["grips"]]
    out = dict(
        episodes=n,
        successes=k,
        rate=round(k / max(n, 1), 3),
        wilson95=wilson(k, n),
        why=dict(Counter(e["why"] for e in episodes).most_common()),
        max_joint_speed=max((e["max_joint_speed"] for e in episodes), default=0.0),
        mean_steps=round(float(np.mean([e["steps"] for e in episodes])), 1) if episodes else 0,
    )
    if grips:

        def st(key):
            a = np.abs([g[key] for g in grips])
            return dict(median=round(float(np.median(a)), 2), p90=round(float(np.percentile(a, 90)), 2))

        out["grips"] = len(grips)
        out["grip_error_mm"] = {k: st(k) for k in ("error_mm", "along_mm", "z_mm", "lat_mm", "depth_mm", "jaws_mm")}
    if any(e.get("closes") for e in episodes):
        out["approach"] = approach_summary(episodes)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="prune")
    ap.add_argument("--scenario", default="")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--home_start", action="store_true", help="start at the home pose, not a random start")
    ap.add_argument("--diverse", action="store_true", help="every approach the arm can make (ScriptedExpert diverse)")
    ap.add_argument("--no_settle", action="store_true", help="close the jaws as the hand arrives (no settling)")
    ap.add_argument("--debug", type=int, default=None, help="print the expert's progress on this seed")
    ap.add_argument("--sheet", default=None, help="with --debug: save that episode's frames here")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    chunks = [seeds[i :: args.workers] for i in range(args.workers) if seeds[i :: args.workers]]
    jobs = [
        (args.task, args.scenario, c, not args.home_start, not args.no_settle, args.debug, args.sheet, args.diverse)
        for c in chunks
    ]
    t0 = time.time()
    if len(jobs) == 1:
        results = [run(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            results = pool.map(run, jobs)
    episodes = sorted((e for r in results for e in r), key=lambda e: e["seed"])
    s = dict(task=args.task, scenario=args.scenario, diverse=args.diverse, seconds=round(time.time() - t0, 1), **summary(episodes))
    print(json.dumps(s, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(summary=s, episodes=episodes), f, indent=1, default=float)


if __name__ == "__main__":
    main()
