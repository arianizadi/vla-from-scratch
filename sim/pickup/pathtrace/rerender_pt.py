"""Path-traced copies of a collection's demonstrations, in the LeRobot layout rerender.py writes (preprocess.sh takes
either unchanged).

Each source episode is replayed from its recorded commands (episodes.py: states checked bit for bit at every frame) and
its scene exported (export.py); each copy draws a look from its look seed (looks.py: an HDRI room, area lights, PBR
materials, optics; `--split test` draws only the held-out HDRIs and materials), is path-traced by Blender Cycles
(blender_scene.py, one process per slot, several slots per GPU) and goes through a camera (post.py: exposure, white
balance, lens distortion, vignetting, sensor noise, tone curve, JPEG). States, actions and every recorded column are
the source's, bit for bit; only the images are new.

  python -m sim.pickup.pathtrace.rerender_pt --src data/lerobot/<collection> --out data/lerobot/<name> \\
      --work <scratch dir> --copies 1 --episodes 500 --blender <blender> --gpus 2 3 --slots 3 --samples 32

The work directory keeps the exported episodes and each copy's finished images until the dataset is written (a run
that stops resumes where it was); --keep_work leaves it, otherwise it is deleted at the end.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

CAMERAS = ("front", "wrist")
LOOK_SEED_BASE = 20_000_000


def _export_job(args):
    src, indices, work = args
    from .softgl import use_software_gl

    use_software_gl()
    from .episodes import Source

    source = Source(src)
    done = []
    for index in indices:
        path = Path(work) / "episodes" / f"ep{index:06d}.npz"
        if path.exists():
            done.append((index, True, ""))
            continue
        try:
            _, arrays, _ = source.export(index)
        except RuntimeError as e:
            done.append((index, False, str(e)))
            continue
        np.savez(str(path) + ".tmp.npz", **arrays)
        os.replace(str(path) + ".tmp.npz", path)
        done.append((index, True, ""))
    return done


def _post_job(args):
    """One rendered copy: the camera pipeline on each camera's linear frames, JPEG, and the copy's parquet with the
    source's recorded columns."""
    linear_path, look, src, index, out_path, seed = args
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ..rerender import recorded_columns
    from .post import episode_images, jpeg

    lin = np.load(linear_path)
    table = recorded_columns(Path(src) / "data" / "chunk-000" / f"episode_{index:06d}.parquet")
    cols = {}
    for c in CAMERAS:
        p = look["post"][c]
        frames = episode_images(lin[c].astype(np.float32), p, seed=[seed, CAMERAS.index(c)])
        cols[c] = pa.array([{"bytes": jpeg(f, p["jpeg"]), "path": None} for f in frames])
    if len(cols["front"]) != table.num_rows:
        raise RuntimeError(f"episode {index}: {len(cols['front'])} frames rendered, {table.num_rows} recorded")
    pq.write_table(pa.table({**cols, **{n: table[n] for n in table.column_names}}), out_path)
    return float(lin["seconds"]), len(cols["front"])


def write_dataset(out, src, info, kept, meta_extra, image_size):
    """The LeRobot layout rerender.py writes: episodes renumbered, the index columns written again."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ..env import CONTROL_HZ
    from ..rerender import recorded_columns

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
        episodes.append(dict(episode_index=ep_idx, tasks=[r["instruction"]], length=n, seed=r["seed"],
                             look=r["look"], look_seed=r["look_seed"], scenario=r["scenario"],
                             source_episode=r["source_episode"]))
        index += n
    with open(out / "meta" / "episodes.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in episodes)
    with open(out / "meta" / "tasks.jsonl", "w") as f:
        f.writelines(json.dumps(dict(task_index=i, task=t)) + "\n" for t, i in tasks.items())
    features = {k: dict(v, shape=[image_size, image_size, *v["shape"][2:]]) if k in CAMERAS else v
                for k, v in info.get("features", {}).items()}
    meta = dict(info, **(dict(features=features) if features else {}), total_episodes=len(episodes),
                total_frames=index, total_tasks=len(tasks), rerender=meta_extra)
    (out / "meta" / "info.json").write_text(json.dumps(meta, indent=2))
    return len(episodes), index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="a collection written by collect.py with --park_reset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="scratch directory for the exported episodes and renders")
    ap.add_argument("--assets", required=True, help="fetch_assets.py's root (manifest.json)")
    ap.add_argument("--blender", required=True)
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--split", default="train", choices=["train", "test"], help="HDRIs and materials drawn from")
    ap.add_argument("--episodes", type=int, default=None, help="the first N source episodes")
    ap.add_argument("--first", type=int, default=0, help="start at this source episode")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--device", default="OPTIX", choices=["OPTIX", "CUDA", "CPU"])
    ap.add_argument("--gpus", nargs="+", default=["0"], help="nvidia-smi indices (PCI bus order)")
    ap.add_argument("--slots", type=int, default=2, help="Blender processes per GPU")
    ap.add_argument("--threads", type=int, default=4, help="Blender CPU threads per process")
    ap.add_argument("--workers", type=int, default=16, help="export and post processes")
    ap.add_argument("--look_seed_base", type=int, default=LOOK_SEED_BASE)
    ap.add_argument("--keep_work", action="store_true")
    ap.add_argument("--render_only", action="store_true", help="stop after rendering (benchmarks)")
    args = ap.parse_args()

    from .looks import draw_look
    from .softgl import blender_env, no_thp

    src, out, work = Path(args.src), Path(args.out), Path(args.work)
    info = json.loads((src / "meta" / "info.json").read_text())
    entries = [json.loads(x) for x in (src / "meta" / "episodes.jsonl").read_text().splitlines()]
    entries = entries[args.first:]
    if args.episodes:
        entries = entries[: args.episodes]
    for d in ("episodes", "linear", "copies", "jobs", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. export: replay every episode, states checked; the scene's poses per frame
    indices = [e["episode_index"] for e in entries]
    chunks = [(str(src), indices[i:: args.workers * 4], str(work)) for i in range(min(len(indices), args.workers * 4))]
    ok, skipped = set(), {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for res in pool.imap_unordered(_export_job, chunks):
            for index, good, why in res:
                (ok.add(index) if good else skipped.__setitem__(index, why))
    if not (work / "meshes.npz").exists():
        from .softgl import use_software_gl

        use_software_gl()
        from .episodes import Source

        np.savez(work / "meshes.npz", **Source(src).meshes())
    print(f"[pathtrace] exported {len(ok)} episodes ({len(skipped)} did not reproduce) in {time.time() - t0:.0f}s",
          flush=True)

    # 2. looks and jobs
    manifest = json.loads((Path(args.assets) / "manifest.json").read_text())
    copies = []
    for e in entries:
        if e["episode_index"] not in ok:
            continue
        ep_path = work / "episodes" / f"ep{e['episode_index']:06d}.npz"
        static = None
        for k in range(args.copies):
            name = f"src{e['episode_index']:06d}_copy{k}"
            look_seed = args.look_seed_base + 1000 * e["seed"] + 100 * k + (50 if args.split == "test" else 0)
            if static is None:
                z = np.load(ep_path)
                static = dict(roles=z["roles"].tolist(), rgba=z["rgba"].tolist())
            look = draw_look(look_seed, args.split, static, manifest)
            copies.append(dict(name=name, entry=e, k=k, look=look, look_seed=look_seed, episode=str(ep_path),
                               linear=str(work / "linear" / f"{name}.npz"),
                               copy=str(work / "copies" / f"{name}.parquet")))
    todo = [c for c in copies if not Path(c["copy"]).exists()]
    slots = [(g, s) for g in args.gpus for s in range(args.slots)]
    procs = []
    for i, (gpu, s) in enumerate(slots):
        mine = todo[i:: len(slots)]
        if not mine:
            continue
        jobs = dict(meshes=str(work / "meshes.npz"), assets=str(Path(args.assets)), samples=args.samples,
                    size=args.size, jobs=[dict(episode=c["episode"], out=c["linear"], look=c["look"]) for c in mine])
        jp = work / "jobs" / f"gpu{gpu}_slot{s}.json"
        jp.write_text(json.dumps(jobs))
        env = blender_env(args.device, gpu)
        log = open(work / "logs" / f"gpu{gpu}_slot{s}.log", "w")
        procs.append(subprocess.Popen(no_thp(
            [args.blender, "-b", "-t", str(args.threads), "--factory-startup", "--python",
             str(Path(__file__).with_name("blender_scene.py")), "--", "--jobs", str(jp), "--device", args.device]),
            env=env, stdout=log, stderr=subprocess.STDOUT))
    print(f"[pathtrace] {len(todo)} copies to render on {len(procs)} Blender processes "
          f"(GPUs {' '.join(args.gpus)}, {args.slots} each, {args.samples} spp)", flush=True)

    # 3. post-process each copy as its linear frames appear
    pending = {c["name"]: c for c in todo}
    seconds, frames_done, t_render = [], 0, time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        running = {}
        while pending or running:
            for name, c in list(pending.items()):
                if Path(c["linear"]).exists():
                    a = (c["linear"], c["look"], str(src), c["entry"]["episode_index"], c["copy"], c["look_seed"])
                    running[name] = pool.apply_async(_post_job, (a,))
                    del pending[name]
            for name, r in list(running.items()):
                if r.ready():
                    s, n = r.get()
                    seconds.append(s)
                    frames_done += n
                    Path(next(c["linear"] for c in todo if c["name"] == name)).unlink()
                    del running[name]
                    if len(seconds) % 20 == 0:
                        el = time.time() - t_render
                        print(f"[pathtrace] {len(seconds)}/{len(todo)} copies, {frames_done} frames, "
                              f"{el / max(frames_done, 1):.3f} s per frame (both cameras, all slots), "
                              f"{np.mean(seconds) / max(frames_done / len(seconds), 1):.3f} s per frame per slot",
                              flush=True)
            if pending and all(p.poll() is not None for p in procs):
                missing = list(pending)[:5]
                raise RuntimeError(f"Blender exited with {len(pending)} copies unrendered (e.g. {missing}): see "
                                   f"{work / 'logs'}")
            time.sleep(1.0)
    for p in procs:
        p.wait()
    el = time.time() - t_render
    stats = dict(copies=len(todo), frames=frames_done, wall_s=el,
                 wall_s_per_frame=el / max(frames_done, 1), slots=len(procs), gpus=args.gpus, samples=args.samples,
                 size=args.size, device=args.device)
    (work / "render_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"[pathtrace] rendered {len(todo)} copies, {frames_done} frames in {el:.0f}s: {json.dumps(stats)}", flush=True)
    if args.render_only:
        return

    # 4. the dataset
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    kept = [dict(path=c["copy"], instruction=c["entry"]["tasks"][0], seed=c["entry"]["seed"],
                 look=f"pathtraced/{args.split}", look_seed=c["look_seed"],
                 scenario=dict(hdri=c["look"]["hdri"]["name"], bench=c["look"]["materials"]["bench"].get(
                     "name", c["look"]["materials"]["bench"]["kind"]), floor=c["look"]["materials"]["floor"]["name"],
                     lights=len(c["look"]["lights"])),
                 source_episode=c["entry"]["episode_index"]) for c in copies]
    kept.sort(key=lambda r: (r["source_episode"], r["path"]))
    meta = dict(source=src.name, copies=args.copies, looks=[f"pathtraced/{args.split}"], source_included=False,
                image_size=args.size, renderer=dict(engine="Blender Cycles", samples=args.samples,
                                                    denoiser="OptiX" if args.device == "OPTIX" else "OIDN"),
                episodes_by_look={f"pathtraced/{args.split}": len(kept)}, skipped=sorted(skipped))
    n_ep, n_fr = write_dataset(out, src, info, kept, meta, args.size)
    print(f"[pathtrace] wrote {n_ep} episodes / {n_fr} frames to {out} ({time.time() - t0:.0f}s)", flush=True)
    if not args.keep_work:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
