"""A gallery of path-traced frames beside the simulator's own: for a few episodes and frames, MuJoCo's rasterised image
and the same state path-traced in several looks (training HDRIs and materials, then held-out ones), both cameras.

  python -m sim.pickup.pathtrace.gallery --src <collection> --episodes 0 5 --frames 0 40 80 --looks 3 \\
      --out <dir> --assets <assets> --blender <blender> --device OPTIX --samples 32

Writes <out>/gallery_<camera>.png (rows: episode and frame; columns: MuJoCo, then each look), every tile as a PNG
under <out>/tiles/, and looks.json (what each look drew).
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .softgl import blender_env as _blender_env
from .softgl import no_thp, use_software_gl

CAMERAS = ("front", "wrist")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--episodes", type=int, nargs="+", default=[0])
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 40, 80], help="frame indices (clipped to the end)")
    ap.add_argument("--all_frames", action="store_true", help="render every frame (for a film)")
    ap.add_argument("--looks", type=int, default=3, help="looks per split")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--blender", required=True)
    ap.add_argument("--device", default="OPTIX")
    ap.add_argument("--gpu", default=None, help="nvidia-smi index of the GPU Blender renders on")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--look_seed", type=int, default=777)
    args = ap.parse_args()
    use_software_gl()
    import mujoco

    from .episodes import Source
    from .looks import draw_look
    from .post import episode_images

    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    (out / "tiles").mkdir(exist_ok=True)
    src = Source(args.src)
    np.savez(out / "meshes.npz", **src.meshes())
    manifest = json.loads((Path(args.assets) / "manifest.json").read_text())
    rgb = mujoco.Renderer(src.env.model, args.size, args.size)
    jobs, plan = [], []
    for index in args.episodes:
        T = src.table(index).num_rows
        frames = list(range(T)) if args.all_frames else sorted({min(f, T - 1) for f in args.frames})
        shots = {}

        def on_frame(t, shots=shots, frames=frames):
            if t in frames:
                for c in CAMERAS:
                    rgb.update_scene(src.env.data, camera=c)
                    shots[(t, c)] = rgb.render().copy()

        entry, arrays, _ = src.export(index, on_frame=on_frame)
        path = out / "episodes" / f"ep{index:06d}.npz"
        np.savez(path, **arrays)
        static = dict(roles=arrays["roles"].tolist(), rgba=arrays["rgba"].tolist())
        for split in args.splits:
            for k in range(args.looks):
                look = draw_look(args.look_seed + 1000 * index + 10 * k + (5 if split == "test" else 0), split,
                                 static, manifest)
                name = f"ep{index:06d}_{split}{k}"
                jobs.append(dict(episode=str(path), out=str(out / "episodes" / f"{name}_lin.npz"), frames=frames,
                                 look=look))
                plan.append(dict(index=index, split=split, k=k, name=name, look=look, frames=frames))
        for (t, c), img in shots.items():
            Image.fromarray(img).save(out / "tiles" / f"ep{index:06d}_mujoco_{c}_t{t:03d}.png")
    (out / "jobs.json").write_text(json.dumps(dict(meshes=str(out / "meshes.npz"), assets=args.assets,
                                                   samples=args.samples, size=args.size, jobs=jobs)))
    subprocess.run(no_thp([args.blender, "-b", "-t", str(args.threads), "--factory-startup", "--python",
                    str(Path(__file__).with_name("blender_scene.py")), "--", "--jobs", str(out / "jobs.json"),
                    "--device", args.device]), check=True,
                   env=_blender_env(args.device, args.gpu))
    times = []
    for p, job in zip(plan, jobs, strict=True):
        lin = np.load(job["out"])
        times.append(float(lin["seconds"]) / (2 * len(p["frames"])))
        for c in CAMERAS:
            imgs = episode_images(lin[c].astype(np.float32), p["look"]["post"][c], seed=[p["look"]["seed"], 0])
            for t, img in zip(p["frames"], imgs, strict=True):
                Image.fromarray(img).save(out / "tiles" / f"{p['name']}_{c}_t{t:03d}.png")
        os.remove(job["out"])
    (out / "looks.json").write_text(json.dumps(dict(plan=plan, seconds_per_image=times), indent=1))
    if args.all_frames:
        return
    # the grid: one row per (episode, frame), MuJoCo then the looks
    cols = ["mujoco"] + [f"{s}{k}" for s in args.splits for k in range(args.looks)]
    for c in CAMERAS:
        rows = [(i, t) for i in args.episodes for t in next(p["frames"] for p in plan if p["index"] == i)]
        S, pad, head = args.size, 4, 18
        grid = Image.new("RGB", (len(cols) * (S + pad) + pad, len(rows) * (S + pad) + pad + head), (255, 255, 255))
        d = ImageDraw.Draw(grid)
        for j, col in enumerate(cols):
            label = "MuJoCo (raster)" if col == "mujoco" else (("held-out " if col.startswith("test") else "train ")
                                                               + f"look {col[-1]}")
            d.text((pad + j * (S + pad) + 4, 3), label, fill=(0, 0, 0))
        for r, (i, t) in enumerate(rows):
            for j, col in enumerate(cols):
                tile = Image.open(out / "tiles" / f"ep{i:06d}_{col}_{c}_t{t:03d}.png")
                grid.paste(tile, (pad + j * (S + pad), head + pad + r * (S + pad)))
        grid.save(out / f"gallery_{c}.png")
    print(f"[gallery] {len(jobs)} looks, {np.mean(times):.3f} s per image ({args.device}, {args.samples} spp)")


if __name__ == "__main__":
    main()
