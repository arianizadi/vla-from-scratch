"""Paired re-rendering: the demonstrations of a dataset written by collect.py, shown again in other looks.

Every episode is played again in the simulator, which reproduces its states and actions bit for bit (checked at every
frame), and each frame is rendered a second time in a copy of the scene that a visual scenario changes (scenarios.py:
lighting, camera, bench, distractors).

Playing an episode again needs the simulator in the state collect.py had it in: an environment that has run other
episodes is not quite a fresh one (a shoot that a plant does not use keeps the shape and the leaves of the last
episode that used it, parked on the floor, and the floor contacts and the solver differ a little), and from there the
physics drifts apart within a few hundred steps. So the collection is re-run as collect.py ran it: the same rounds of
seeds, split among the same number of workers (--collect_workers), each worker a fresh environment and expert running
its seeds in order, the failed ones included; the episodes the dataset kept are checked against it frame by frame.

A collection made with DART noise (collect.py --action_noise, --action_noise_quiet_cm) is re-run with the same noise,
drawn again from each episode's seed, and one that does not start at seed 0 from its first seed (--collect_seed, or the
seed its metadata records). The new episodes keep the recorded states and actions unchanged, and the notes or sub-goals
of a reasoning task or a situation with them; only the camera images differ. A trajectory then
appears under several looks with exactly the same actions, which teaches what does not matter without changing what to
do (with live collection under a scenario, the expert's trajectories drift apart from the plain ones and the data cannot
say whether the look or the motion changed).

One look per copy of an episode, drawn once and kept for the whole episode (both cameras, every frame): copy k of
source episode i gets look LOOKS[(i + k) mod len(LOOKS)]. A look's distractors are solid objects in the arm's world;
since a replayed trajectory cannot react to them, a placement that any part of the arm or the plant touches during the
episode is drawn again (up to RETRIES times, else the copy takes the next look).

  python -m sim.pickup.rerender --src data/lerobot/prune_2k_rs_tail10_leaffix --out data/lerobot/<name> \\
      --copies 2 --include_source --collect_workers 32 --workers 32

The look "plain" (no scenario) with --image_size draws the demonstrations again at another resolution, for an encoder
that reads finer detail (--copies 1 --looks plain --image_size 448).
"""

import argparse
import os
import json
import multiprocessing as mp
import time
from pathlib import Path

import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .collect import CAMERAS, ActionNoise, _code_commit, _included, _jpeg
from .env import CONTROL_HZ, PickupEnv
from .expert import ScriptedExpert, random_start

# The training halves of the visual scenarios, one setting per episode: flickering light (which changes from one
# frame to the next) is left out.
LOOKS = ("lighting:dusk|noon/train", "camera/train", "bench/train", "distractors/train")
RETRIES = 8
PLAIN = "plain"  # a look of its own: no scenario (with --image_size, the plain scene at another resolution)
UNSYNCED = {"table_visual"}  # geoms a look itself sets (the bench hides the table's own top)


class Replayer:
    """Replays the episodes of one source dataset (its task, leaf drawing and start) and renders them in looks."""

    def __init__(self, info, image_size=224):
        from . import robot as ROBOT

        arm = info.get("arm", "panda")
        if arm != ROBOT.ARM_KIND or info.get("arm_model_sha256", ROBOT.model_digest()) != ROBOT.model_digest():
            raise SystemExit(
                f"[rerender] the collection was made with the {arm} arm and another model file than this process loads "
                "(PICKUP_ARM, PICKUP_ARM_XML): it would not replay"
            )
        if info.get("code_commit"):
            print(f"[rerender] the collection was made with code {info['code_commit']}: replaying needs that code")
        self.task, self.leaf_fix = info["sim_task"], bool(info.get("leaf_fix"))
        self.image_size = image_size
        self.park_reset = bool(info.get("park_reset"))
        self.random_start = bool(info.get("random_start"))
        self.settle = bool(info.get("expert_settle"))  # collect.py --expert_settle
        self.swap = bool(info.get("swap_positions"))  # collect.py --swap_positions
        self.diverse = bool(info.get("diverse_approach"))  # collect.py --diverse_approach
        self.env = PickupEnv(self.task, leaf_fix=self.leaf_fix, park_reset=self.park_reset)
        self.env.swap_positions = self.swap
        self.expert = ScriptedExpert(self.env, seed=0)  # for random_start's inverse kinematics only
        self.looks: dict[str, PickupEnv] = {}

    def trajectory(self, seed, states, actions, noise=None, tail=0):
        """Replay; returns the simulator's state at every frame (what a look needs to draw it). Raises if a recorded
        state is not reproduced exactly. `noise` (collect.ActionNoise drawn again from the seed): the commands executed
        are the recorded ones with it, but for the last `tail` frames (the tail holds the last command executed)."""
        env = self.env
        env.reset(seed=seed)
        if self.random_start:
            random_start(env, self.expert, seed)
        frames = []
        for t, action in enumerate(actions):
            if not np.array_equal(env.state(), states[t]):
                raise RuntimeError(f"seed {seed}: the replay left the recorded states at frame {t}")
            frames.append(self.frame())
            env.step(noise.apply(action, env) if noise is not None and t < len(actions) - tail else action)
        return frames

    def frame(self):
        """What a look needs to draw the simulator's present state."""
        env, m = self.env, self.env.model
        return dict(
            qpos=env.data.qpos.copy(),
            mocap_pos=env.data.mocap_pos.copy(),
            mocap_quat=env.data.mocap_quat.copy(),
            body_pos=m.body_pos.copy(),
            body_quat=m.body_quat.copy(),
            geom=[a.copy() for a in (m.geom_pos, m.geom_quat, m.geom_size, m.geom_rgba, m.geom_group)],
            geom_dataid=m.geom_dataid.copy(),
        )

    def collect_chunk(self, worker_id, seeds, tail_steps, hold_steps=0, noise=(0.0, 0.0)):
        """Run the expert on `seeds` in order as one collect.py worker did (a fresh environment and expert per chunk);
        yields (seed, states, actions, frames) for every successful episode. `hold_steps` and `noise` (collect.py
        --hold_steps; --action_noise and --action_noise_quiet_cm in metres): the commands executed are the expert's
        own with collect.py's DART noise drawn again from the seed, the actions recorded the expert's."""
        env = self.env = PickupEnv(self.task, leaf_fix=self.leaf_fix, park_reset=self.park_reset)
        env.swap_positions = self.swap
        expert = ScriptedExpert(env, seed=worker_id, settle=self.settle, diverse=self.diverse)
        self.expert = expert
        budget = env.max_steps
        for seed in seeds:
            env.max_steps = budget
            obs, yaw = env.reset(seed=seed), 0.0
            if self.random_start:
                obs, yaw = random_start(env, expert, seed)
            expert.reset(yaw=yaw)
            jitter = ActionNoise(seed, *noise)
            states, actions, frames, done, info = [], [], [], False, {}
            while not done:
                action = env.last_action.copy() if len(actions) < hold_steps else expert.act()
                states.append(obs["state"])
                actions.append(action)
                frames.append(self.frame())
                obs, done, info = env.step(jitter.apply(action, env) if len(actions) > hold_steps else action)
            if not info["success"]:
                continue
            for _ in range(tail_steps):
                action = env.last_action.copy()
                states.append(obs["state"])
                actions.append(action)
                frames.append(self.frame())
                obs, _, _ = env.step(action)
            yield seed, np.array(states), np.array(actions), frames

    def look_env(self, spec):
        if spec not in self.looks:
            scenario = None if spec == PLAIN else spec
            look = PickupEnv(
                self.task,
                scenario=scenario,
                leaf_fix=self.leaf_fix,
                park_reset=self.park_reset,
                image_size=self.image_size,
            )
            src, dst = self.env.model, look.model  # (every PickupEnv of the task has the same model: same ids)
            # the same bodies, joints and geoms by name (a look's model has more of them, so indices differ)
            bodies = [(b, dst.body(src.body(b).name).id) for b in range(src.nbody)]
            look._sync_qpos = [
                (src.jnt_qposadr[src.body_jntadr[b]], dst.jnt_qposadr[dst.body_jntadr[d]], self._qpos_size(src, b))
                for b, d in bodies
                if src.body_jntnum[b]
            ]
            look._sync_bodies = np.array(bodies)
            named = [g for g in range(src.ngeom) if src.geom(g).name and src.geom(g).name not in UNSYNCED]
            look._sync_geoms = np.array([(g, dst.geom(src.geom(g).name).id) for g in named])
            look._sync_mocap = np.array(
                [(src.body_mocapid[b], dst.body_mocapid[d]) for b, d in bodies if src.body_mocapid[b] >= 0]
            )
            look._own = self._own_bodies(look)
            self.looks[spec] = look
        return self.looks[spec]

    @staticmethod
    def _qpos_size(m, b):
        first, n = m.body_jntadr[b], m.body_jntnum[b]
        end = m.jnt_qposadr[first + n] if first + n < m.njnt else m.nq
        return int(end - m.jnt_qposadr[first])

    @staticmethod
    def _own_bodies(look):
        """Bodies a look adds that can touch something (its distractors)."""
        m = look.model
        return {b for b in range(m.nbody) if m.body(b).name.startswith("sit_")}

    def draw(self, look, frame):
        """Put the look's scene in the state of a replayed frame."""
        m, d = look.model, look.data
        for a, b, n in look._sync_qpos:
            d.qpos[b : b + n] = frame["qpos"][a : a + n]
        src, dst = look._sync_bodies[:, 0], look._sync_bodies[:, 1]
        m.body_pos[dst], m.body_quat[dst] = frame["body_pos"][src], frame["body_quat"][src]
        gs, gd = look._sync_geoms[:, 0], look._sync_geoms[:, 1]
        for field, values in zip(
            (m.geom_pos, m.geom_quat, m.geom_size, m.geom_rgba, m.geom_group), frame["geom"], strict=True
        ):
            field[gd] = values[gs]
        m.geom_dataid[gd] = frame["geom_dataid"][gs]
        if len(look._sync_mocap):
            ms, md = look._sync_mocap[:, 0], look._sync_mocap[:, 1]
            d.mocap_pos[md], d.mocap_quat[md] = frame["mocap_pos"][ms], frame["mocap_quat"][ms]
        mujoco.mj_forward(m, d)

    def touched(self, look):
        """Does anything but the table or the floor touch one of the look's own objects? (The distractors a look does
        not use are parked on the floor; counting that contact turned every placement down.)"""
        if not look._own:
            return False
        m, d = look.model, look.data
        ground = (m.geom("table").id, m.geom("floor").id)
        for i in range(d.ncon):
            g1, g2 = d.contact.geom1[i], d.contact.geom2[i]
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if (
                (b1 in look._own) != (b2 in look._own)
                and g1 not in ground
                and g2 not in ground
                and d.contact.dist[i] < 0
            ):
                return True
        return False

    def render(self, seed, scenario_seed, spec, frames, draw=True):
        """The frames in one look, or None if the look's objects are in the way of the trajectory."""
        look = self.look_env(spec)
        look.reset(seed=seed, scenario_seed=scenario_seed)
        variation = dict(look.scenario_info)
        if look._own:
            for frame in frames:
                self.draw(look, frame)
                if self.touched(look):
                    return None, variation
        if not draw:  # (--resume: the copy is already written)
            return {}, variation
        images = {c: [] for c in CAMERAS}
        for frame in frames:
            self.draw(look, frame)
            obs = look.get_obs()
            for c in CAMERAS:
                images[c].append(_jpeg(obs[c]))
        return images, variation


def collection_rounds(entries, info, workers, first=0):
    """The chunks of seeds collect.py's workers ran, round by round: [(worker id, [seeds])], from the collection's first
    seed (collect.py --seed). Every success of a round but the last was kept (the dataset holds the first `episodes`
    successes by seed)."""
    kept = sorted(e["seed"] for e in entries)
    target, attempted = len(kept), int(info["expert_attempted"])
    assert info.get("targets_per_layout", 1) == 1 and not info.get("takeover") and not info.get("disturb_prob")
    chunks, start, done_kept = [], first, 0
    while start < first + attempted:
        need = target - done_kept
        seeds = list(range(start, start + max(need + need // 10, workers)))
        start = seeds[-1] + 1
        chunks += [(i, seeds[i::workers]) for i in range(workers)]
        done_kept = sum(s < start for s in kept)
    if start != first + attempted:
        raise ValueError(
            f"{workers} workers give {start - first} attempts, the dataset says {attempted}: wrong --collect_workers "
            "or --collect_seed?"
        )
    return chunks


_REPLAYER = None
INDEX_COLUMNS = ("timestamp", "frame_index", "episode_index", "index", "task_index")  # written again for the new set


def recorded_columns(path):
    """An episode's recorded columns but the images and the indices: state, action, and the notes of a reasoning task
    or the sub-goals of a situation (collect.py), which every copy keeps unchanged."""
    names = pq.read_schema(path).names
    skip = {*CAMERAS, *INDEX_COLUMNS, "executed"}  # (a DAgger collection's executed commands stay with the source)
    return pq.read_table(path, columns=[n for n in names if n not in skip])


# --resume (RERENDER_RESUME=1, inherited by the workers): a copy a stopped run already wrote to tmp/ is kept; its look
# and scenario are drawn again (and checked clear of the trajectory) without rendering
RESUME = os.environ.get("RERENDER_RESUME") == "1"


def _complete(path):
    try:
        return path.exists() and pq.read_metadata(path).num_rows > 0
    except Exception:  # cut short when the run was stopped: drawn again
        return False


LOOK_ORDER: dict[int, int] = {}  # --look_order_from: seed -> the episode index whose looks a seed's copies take


def _render_copies(index, entry, seed, frames, table, out, copies, looks):
    results = []
    turn = LOOK_ORDER.get(seed, index)  # the place in the rotation of looks (the episode's own index by default)
    for k in range(copies):
        images = None
        path = Path(out) / "tmp" / f"src{index:06d}_copy{k}.parquet"
        done = RESUME and _complete(path)
        for shift in range(len(looks)):
            spec = looks[(turn + k + shift) % len(looks)]
            for attempt in range(RETRIES):
                scenario_seed = 10_000_000 + 1_000 * seed + 100 * k + attempt
                images, variation = _REPLAYER.render(seed, scenario_seed, spec, frames, draw=not done)
                if images is not None:
                    break
            if images is not None:
                break
        if images is None:
            raise RuntimeError(f"seed {seed}: no look could be drawn clear of the trajectory")
        if not done:
            pq.write_table(
                pa.table(
                    {
                        **{c: pa.array([{"bytes": b, "path": None} for b in images[c]]) for c in CAMERAS},
                        # the recorded columns themselves, bit-identical: state, action, and a reasoning task's notes
                        # or a situation's sub-goals
                        **{name: table[name] for name in table.column_names},
                    }
                ),
                path,
            )
        results.append(
            dict(
                seed=seed,
                instruction=entry["tasks"][0],
                path=str(path),
                rerender_of=index,
                look=spec,
                scenario_seed=scenario_seed,
                scenario=variation,
                attempts=attempt + 1,
            )
        )
    return results


def _chunk_job(args):
    src, out, info, worker_id, seeds, by_seed, copies, looks, image_size = args
    global _REPLAYER
    _REPLAYER = Replayer(info, image_size)
    LOOK_ORDER.update(info.get("_look_order") or {})
    results = []
    noise = (float(info.get("action_noise") or 0.0), float(info.get("action_noise_quiet_cm") or 0.0) / 100)
    run = _REPLAYER.collect_chunk(
        worker_id, seeds, int(info.get("tail_steps", 0)), int(info.get("hold_steps") or 0), noise
    )
    for seed, states, actions, frames in run:
        if seed not in by_seed:
            continue  # a success past the dataset's last episode (the last round makes more than it needs)
        entry = by_seed[seed]
        index = entry["episode_index"]
        table = recorded_columns(Path(src) / "data" / "chunk-000" / f"episode_{index:06d}.parquet")
        recorded_s = np.array(table["state"].to_pylist(), dtype=np.float32)
        recorded_a = np.array(table["action"].to_pylist(), dtype=np.float32)
        if not (np.array_equal(states, recorded_s) and np.array_equal(actions.astype(np.float32), recorded_a)):
            raise RuntimeError(f"seed {seed}: the re-run collection does not reproduce the recorded episode")
        results += _render_copies(index, entry, seed, frames, table, out, copies, looks)
    return results


def _dagger_job(args):
    """A DAgger collection (collect.py --dagger): no expert to run again, the policy drove. Each episode is replayed
    from its layout and start with the commands it executed (column `executed`), its states checked at every frame
    (Replayer.trajectory), and drawn in its looks."""
    src, out, info, entries, copies, looks, image_size = args
    global _REPLAYER
    _REPLAYER = Replayer(info, image_size)
    LOOK_ORDER.update(info.get("_look_order") or {})
    results = []
    for entry in entries:
        index = entry["episode_index"]
        path = Path(src) / "data" / "chunk-000" / f"episode_{index:06d}.parquet"
        table = recorded_columns(path)
        states = np.array(table["state"].to_pylist(), dtype=np.float32)
        executed = np.array(pq.read_table(path, columns=["executed"])["executed"].to_pylist(), dtype=np.float32)
        frames = _REPLAYER.trajectory(entry["seed"], states, executed)
        results += _render_copies(index, entry, entry["seed"], frames, table, out, copies, looks)
    return results


def _actions_job(args):
    """--from_actions: each episode replayed from its layout and start with the commands the expert recorded (and the
    DART noise collect.py added, drawn again from the seed), its states checked at every frame, in any order (the
    collection was made with --park_reset, so an episode does not depend on the ones before). The expert is not run
    again: a collection replays even where the expert's own choices would not repeat."""
    from .collect import ActionNoise

    src, out, info, entries, copies, looks, image_size = args
    global _REPLAYER
    _REPLAYER = Replayer(info, image_size)
    LOOK_ORDER.update(info.get("_look_order") or {})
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
            frames = _REPLAYER.trajectory(seed, states, actions, noise=noise, tail=tail)
        except RuntimeError as e:  # an episode that does not reproduce: left out of the copies, counted
            results.append(dict(skipped=seed, reason=str(e)))
            continue
        results += _render_copies(index, entry, seed, frames, table, out, copies, looks)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="a dataset written by collect.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copies", type=int, default=2, help="re-rendered copies of every source episode")
    ap.add_argument("--looks", nargs="+", default=list(LOOKS), help="scenario specs, one per copy (in rotation)")
    ap.add_argument("--include_source", action="store_true", help="the source episodes come first, unchanged")
    ap.add_argument("--episodes", type=int, default=None, help="only the first N source episodes (for checks)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--from_actions",
        action="store_true",
        help="replay every episode from its recorded commands (and its DART noise) instead of running the expert again "
        "(needs a collection made with --park_reset)",
    )
    ap.add_argument(
        "--collect_workers",
        type=int,
        default=None,
        help="the --workers the source dataset was collected with (the episodes are re-run in the same chunks); "
        "required but for a DAgger collection, which is replayed from its executed commands",
    )
    ap.add_argument(
        "--collect_seed",
        type=int,
        default=None,
        help="the --seed the source dataset was collected from (default: the one its metadata records, else 0)",
    )
    ap.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="render the looks at this many pixels (square); with --looks plain, the plain scene at a new size",
    )
    ap.add_argument(
        "--look_order_from",
        default=None,
        help="another collection of the same seeds (counterfactual.py: the source of a collection made with "
        "--swap_positions): each seed's copies take the looks, and the scenario seeds, that seed's copies took "
        "there, so that a demonstration and its counterpart are drawn in the same look",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="keep the copies a stopped run already wrote to OUT/tmp (drawing again only what is missing)",
    )
    args = ap.parse_args()
    if args.resume:
        os.environ["RERENDER_RESUME"] = "1"  # read by the workers (spawned) when they import this module
    if args.include_source and args.image_size != 224:
        ap.error("--include_source keeps the source's 224-pixel images: it cannot be mixed with another --image_size")

    src, out = Path(args.src), Path(args.out)
    info = json.loads((src / "meta" / "info.json").read_text())
    assert not info.get("scenario"), "re-render a dataset collected without scenarios"
    if args.look_order_from:
        other = Path(args.look_order_from) / "meta" / "episodes.jsonl"
        info["_look_order"] = {
            e["seed"]: e["episode_index"] for e in map(json.loads, other.read_text().splitlines())
        }
    all_entries = [json.loads(line) for line in (src / "meta" / "episodes.jsonl").read_text().splitlines()]
    entries = all_entries[: args.episodes] if args.episodes else all_entries
    (out / "tmp").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    by_seed = {e["seed"]: e for e in entries}
    first = args.collect_seed if args.collect_seed is not None else int(info.get("seed") or 0)
    dagger = bool((info.get("takeover") or {}).get("dagger"))
    if args.from_actions and not dagger:
        assert info.get("park_reset") and not info.get("hold_steps") and not info.get("disturb_prob")
        job = _actions_job
        jobs = [
            (str(src), str(out), info, entries[i :: args.workers * 4], args.copies, args.looks, args.image_size)
            for i in range(min(len(entries), args.workers * 4))
        ]
    elif dagger:  # replayed from the commands executed, in any order (_dagger_job)
        job = _dagger_job
        jobs = [
            (str(src), str(out), info, entries[i :: args.workers * 4], args.copies, args.looks, args.image_size)
            for i in range(min(len(entries), args.workers * 4))
        ]
    else:
        job = _chunk_job
        if args.collect_workers is None:
            ap.error("--collect_workers is required (the collection is re-run in the chunks it ran in)")
        chunks = collection_rounds(all_entries, info, args.collect_workers, first)
        jobs = [
            (str(src), str(out), info, w, seeds, by_seed, args.copies, args.looks, args.image_size)
            for w, seeds in chunks
        ]
        if args.episodes:  # a check on part of the dataset: only the chunks that hold the episodes asked for
            jobs = [j for j in jobs if any(s in by_seed for s in j[4])]
    new = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(job, jobs)):
            new.extend(res)
            print(f"[rerender] {i + 1}/{len(jobs)} chunks, {len(new)} copies, {time.time() - t0:.0f}s", flush=True)
    skipped = [r for r in new if "skipped" in r]
    new = [r for r in new if "skipped" not in r]
    if skipped:
        print(f"[rerender] {len(skipped)} episodes did not reproduce and have no copies: {[r['skipped'] for r in skipped]}")
        (out / "meta" / "skipped.json").write_text(json.dumps(skipped, indent=1))
    if len(new) != args.copies * (len(entries) - len(skipped)):  # e.g. the rounds started from the wrong seed: nothing matched
        raise RuntimeError(
            f"{len(new)} copies drawn for {len(entries)} episodes x {args.copies}: wrong --collect_seed?"
        )
    new.sort(key=lambda r: (r["rerender_of"], r["path"]))
    included = _included(src, info["sim_task"]) if args.include_source else []
    if args.episodes and included:
        included = included[: args.episodes]
    kept = included + new

    tasks, episodes, index = {}, [], 0
    for ep_idx, r in enumerate(kept):
        task_idx = tasks.setdefault(r["instruction"], len(tasks))
        table = pq.read_table(r["path"], columns=[*CAMERAS, *recorded_columns(r["path"]).column_names])
        n = table.num_rows
        table = table.append_column("timestamp", pa.array(np.arange(n, dtype=np.float32) / CONTROL_HZ))
        table = table.append_column("frame_index", pa.array(np.arange(n, dtype=np.int64)))
        table = table.append_column("episode_index", pa.array(np.full(n, ep_idx, dtype=np.int64)))
        table = table.append_column("index", pa.array(np.arange(index, index + n, dtype=np.int64)))
        table = table.append_column("task_index", pa.array(np.full(n, task_idx, dtype=np.int64)))
        pq.write_table(table, out / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet")
        episodes.append(
            dict(
                episode_index=ep_idx,
                tasks=[r["instruction"]],
                length=n,
                seed=r["seed"],
                **(
                    dict(look="source", source_episode=r["episode_index"])
                    if "rerender_of" not in r
                    else {k: r[k] for k in ("look", "scenario_seed", "scenario", "attempts")}
                    | {"source_episode": r["rerender_of"]}
                ),
            )
        )
        index += n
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
    features = {
        k: dict(v, shape=[args.image_size, args.image_size, *v["shape"][2:]]) if k in CAMERAS else v
        for k, v in info.get("features", {}).items()
    }
    info.pop("_look_order", None)
    if (_code_commit() or "").endswith("+"):
        print("[rerender] warning: drawn with uncommitted code; commit it so the set can be drawn again from git")
    meta = dict(
        info,
        **(dict(features=features) if features else {}),
        total_episodes=len(episodes),
        total_frames=index,
        total_tasks=len(tasks),
        rerender=dict(
            source=src.name,
            copies=args.copies,
            looks=args.looks,
            source_included=bool(args.include_source),
            image_size=args.image_size,
            **({"look_order_from": Path(args.look_order_from).name} if args.look_order_from else {}),
            episodes_by_look=counts,
            redrawn=sum(r["attempts"] > 1 for r in new),
            # the code that drew the copies ('+': with uncommitted changes, which then cannot be drawn again from git)
            code_commit=_code_commit(),
            skipped=len(skipped),
        ),
    )
    (out / "meta" / "info.json").write_text(json.dumps(meta, indent=2))
    print(f"[rerender] wrote {len(episodes)} episodes / {index} frames to {out} ({time.time() - t0:.0f}s): {counts}")


if __name__ == "__main__":
    main()
