"""Alignment check: does the Blender scene put every pixel where MuJoCo does?

Episodes of a collection are replayed (states checked at every frame); at the chosen frames MuJoCo renders its
segmentation (geom ids) from both cameras, and Blender renders the same frames with every geom an emitter of its own
index, sampled at the pixel's centre (blender_scene.py --mode ids). The two id images are compared for the gripper
(its base, jaws and pads) and the episode's target object:

  iou            intersection over union of the two masks
  centroid_px    distance between the masks' centroids, pixels
  boundary_p95   95th percentile of the distance from each boundary pixel of one mask to the other's boundary, both
                 ways, pixels
  shift          the integer shift (within +-3 px) that best overlaps the masks; (0, 0) when aligned

and over the whole image, the share of pixels where both renderers see the same geom. Writes report.json and overlay
images (MuJoCo's image with Cycles' gripper and target outlines).

  python -m sim.pickup.pathtrace.align --src <collection> --episodes 0 7 19 --every 10 --out <dir> \\
      --blender <blender executable> --device CPU
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .softgl import blender_env as _blender_env
from .softgl import no_thp, use_software_gl

MJ_OBJ_GEOM = 5


def masks_metrics(a, b):
    from scipy import ndimage

    out = dict(pixels_mujoco=int(a.sum()), pixels_cycles=int(b.sum()))
    if a.sum() == 0 or b.sum() == 0:
        out["empty"] = True
        return out
    out["iou"] = float((a & b).sum() / (a | b).sum())
    ca, cb = np.array(ndimage.center_of_mass(a)), np.array(ndimage.center_of_mass(b))
    out["centroid_px"] = float(np.linalg.norm(ca - cb))
    edge_a = a & ~ndimage.binary_erosion(a)
    edge_b = b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~edge_b)[edge_a]
    db = ndimage.distance_transform_edt(~edge_a)[edge_b]
    d = np.concatenate([da, db])
    out["boundary_mean"] = float(d.mean())
    out["boundary_p95"] = float(np.percentile(d, 95))
    best, shift = -1, (0, 0)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            s = np.roll(np.roll(b, dy, 0), dx, 1)
            iou = (a & s).sum() / (a | s).sum()
            if iou > best:
                best, shift = iou, (dy, dx)
    out["shift"] = list(shift)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--episodes", type=int, nargs="+", default=[0])
    ap.add_argument("--every", type=int, default=10, help="check every Nth frame (and the last)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blender", required=True)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--threads", type=int, default=16, help="Blender CPU threads")
    args = ap.parse_args()
    use_software_gl()
    import mujoco

    from .episodes import Source
    from .export import visible_geoms

    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    src = Source(args.src)
    np.savez(out / "meshes.npz", **src.meshes())
    m = src.env.model
    seg = mujoco.Renderer(m, args.size, args.size)
    seg.enable_segmentation_rendering()
    rgb = mujoco.Renderer(m, args.size, args.size)
    jobs, mujoco_views = [], {}
    for index in args.episodes:
        T = src.table(index).num_rows
        frames = sorted(set(range(0, T, args.every)) | {T - 1})
        cams = ["front", "wrist"]
        geoms = visible_geoms(m)
        lookup = np.zeros(m.ngeom + 1, dtype=np.int32)
        lookup[geoms] = np.arange(len(geoms)) + 1
        shots = {}

        def on_frame(t, shots=shots, frames=frames):
            if t not in frames:
                return
            for c in cams:
                seg.update_scene(src.env.data, camera=c)
                s = seg.render()
                ids = np.where(s[..., 1] == MJ_OBJ_GEOM, lookup[np.clip(s[..., 0], 0, m.ngeom)], 0)
                rgb.update_scene(src.env.data, camera=c)
                shots[(t, c)] = (ids, rgb.render().copy())

        entry, arrays, _ = src.export(index, on_frame=on_frame)  # MuJoCo's own images at the frames checked
        path = out / "episodes" / f"ep{index:06d}.npz"
        np.savez(path, **arrays)
        target = src.env.target
        jobs.append(dict(episode=str(path), out=str(out / "episodes" / f"ep{index:06d}_ids.npz"), frames=frames))
        mujoco_views[index] = (entry, arrays, shots, target)
    (out / "jobs.json").write_text(json.dumps(dict(meshes=str(out / "meshes.npz"), jobs=jobs, size=args.size)))
    t0 = time.time()
    blender_script = Path(__file__).with_name("blender_scene.py")
    subprocess.run(
        no_thp([args.blender, "-b", "-t", str(args.threads), "--factory-startup", "--python", str(blender_script), "--",
         "--jobs", str(out / "jobs.json"), "--device", args.device, "--mode", "ids"]),
        check=True, env=_blender_env(args.device),
    )
    print(f"[align] Blender ids in {time.time() - t0:.0f}s", flush=True)

    from PIL import Image
    from scipy import ndimage

    report, rows = [], []
    for job, index in zip(jobs, args.episodes, strict=True):
        entry, arrays, shots, target = mujoco_views[index]
        res = np.load(job["out"])
        roles = [str(r) for r in arrays["roles"]]
        names = [str(n) for n in arrays["geom_names"]]
        gripper = np.array([i + 1 for i, (r, n) in enumerate(zip(roles, names)) if ":jaw" in r or r == "pad"
                            or n.startswith("gripper_base")])
        tgt = np.array([i + 1 for i, r in enumerate(roles) if r.startswith(f"object:{target}:")])
        for k, t in enumerate(job["frames"]):
            for c in [str(x) for x in arrays["cameras"]]:
                mj_ids, mj_rgb = shots[(t, c)]
                cy_ids = np.rint(res[c][k][..., 0]).astype(np.int32)
                row = dict(episode=index, frame=t, camera=c, target=target,
                           agree=float((mj_ids == cy_ids).mean()))
                for name, ids in (("gripper", gripper), ("target", tgt)):
                    row[name] = masks_metrics(np.isin(mj_ids, ids), np.isin(cy_ids, ids))
                rows.append(row)
                over = mj_rgb.copy()
                for ids, colour in ((gripper, (255, 0, 255)), (tgt, (0, 255, 255))):
                    mk = np.isin(cy_ids, ids)
                    over[mk & ~ndimage.binary_erosion(mk)] = colour
                Image.fromarray(np.concatenate([mj_rgb, over], 1)).save(
                    out / f"overlay_ep{index:06d}_{c}_t{t:03d}.png")
    report = dict(rows=rows)

    def stat(key, field):
        vals = [r[key][field] for r in rows if field in r[key]]
        return dict(n=len(vals), mean=float(np.mean(vals)), max=float(np.max(vals))) if vals else None

    summary = {}
    for key in ("gripper", "target"):
        summary[key] = {f: stat(key, f) for f in ("iou", "centroid_px", "boundary_mean", "boundary_p95")}
        summary[key]["shift_nonzero"] = sum(1 for r in rows if r[key].get("shift", [0, 0]) != [0, 0])
        summary[key]["empty"] = sum(1 for r in rows if r[key].get("empty"))
    summary["agree"] = dict(mean=float(np.mean([r["agree"] for r in rows])), min=float(np.min([r["agree"] for r in rows])))
    report["summary"] = summary
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
