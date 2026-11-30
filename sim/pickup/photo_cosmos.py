"""Repaint consecutive frames as video with Cosmos3-Nano-Sim-Transfer (cosmos-framework, its own environment).

photo_inputs.py's clips (consecutive frames of an episode) become control videos at the model's 640 x 640 canvas
(1 + 4n frames): the render (for the model's own edge or blur control), the depth (near bright, 8-bit grey,
normalised per clip, as the model's samples are) and the segmentation in flat colours; one request per clip, camera
and control. `requests` writes them; the model runs with cosmos_framework.scripts.inference (photo_cosmos.sh);
`collect` puts its videos' frames where photo_check.py reads repaints (<out>/clips/<ep>/<t>/<cam>_<size>.png).

  python -m sim.pickup.photo_cosmos requests --inputs <inputs> --out <dir> --controls depth edge
  python -m sim.pickup.photo_cosmos collect --inputs <inputs> --out <dir> --control depth
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .photo_repaint import SEG_RGB, scene_prompt

CANVAS = 640


def _frames(clip):
    return sorted(clip.glob("t*"))


def caption(meta, cam, bank):
    room, surface, light, clutter, _ = scene_prompt(meta["episode"], bank)
    behind = room + (f", with {clutter} far in the background" if clutter else "")
    if cam == "wrist":
        view = (
            "The video is filmed by a small camera on a robot's wrist looking down past two black gripper jaws at a "
            f"work surface, {surface}, with small coloured objects on it; beyond the bench is {behind}"
        )
    else:
        view = (
            "The video shows a small desktop six-axis robot arm of machined metal and plastic reaching for small "
            f"coloured objects on {surface}, in {behind}"
        )
    return f"{view}. {light[0].upper() + light[1:]}. A real photograph-quality video, natural camera noise, real shadows."


def write_video(path, frames, fps):
    import imageio.v2 as imageio

    with imageio.get_writer(path, fps=fps, codec="libx264", quality=9, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def requests(inputs, out, controls, bank, length, fps):
    out.mkdir(parents=True, exist_ok=True)
    (out / "controls").mkdir(exist_ok=True)
    (out / "requests").mkdir(exist_ok=True)
    made = []
    for clip in sorted((inputs / "clips").glob("ep*")):
        frames = _frames(clip)[:length]
        meta = json.loads((frames[0] / "meta.json").read_text())
        for cam in ("front", "wrist"):
            rgb = [np.asarray(Image.open(f / f"rgb_{cam}_1024.png").convert("RGB").resize((CANVAS, CANVAS), Image.LANCZOS)) for f in frames]
            inv = [1.0 / np.maximum(np.load(f / f"depth_{cam}_1024.npy").astype(np.float32), 1e-3) for f in frames]
            lo, hi = np.percentile(np.stack(inv), [1, 99.5])
            depth = [
                np.repeat(
                    np.asarray(
                        Image.fromarray((255 * np.clip((d - lo) / (hi - lo), 0, 1)).astype(np.uint8)).resize(
                            (CANVAS, CANVAS), Image.BILINEAR
                        )
                    )[..., None],
                    3,
                    -1,
                )
                for d in inv
            ]
            seg = [
                SEG_RGB[np.array(Image.open(f / f"seg_{cam}_1024.png").resize((CANVAS, CANVAS), Image.NEAREST))]
                for f in frames
            ]
            stem = f"{clip.name}_{cam}"
            paths = {}
            for kind, vid in (("rgb", rgb), ("depth", depth), ("seg", seg)):
                paths[kind] = out / "controls" / f"{stem}_{kind}.mp4"
                write_video(paths[kind], vid, fps)
            for control in controls:
                req = dict(
                    name=f"{stem}_{control}",
                    model_mode="video2video",
                    prompt=caption(meta, cam, bank),
                    fps=float(fps),
                    num_frames=length,
                    num_video_frames_per_chunk=length,
                    max_frames=length,
                    aspect_ratio="1,1",
                    resolution="480",
                    seed=1000 + meta["episode"],
                )
                if control in ("edge", "blur"):
                    req["vision_path"] = str(paths["rgb"])
                    req[control] = {"preset_edge_threshold" if control == "edge" else "preset_blur_strength": "medium"}
                elif control == "depth":
                    req["depth"] = {"control_path": str(paths["depth"])}
                else:
                    req["seg"] = {"control_path": str(paths["seg"])}
                p = out / "requests" / f"{stem}_{control}.json"
                p.write_text(json.dumps(req, indent=1))
                made.append(p)
    print(f"[cosmos] {len(made)} requests in {out / 'requests'}")


def collect(inputs, out, control):
    import imageio.v2 as imageio

    n = 0
    for clip in sorted((inputs / "clips").glob("ep*")):
        frames = _frames(clip)
        for cam in ("front", "wrist"):
            vids = sorted((out / "generated" / control).glob(f"**/{clip.name}_{cam}_{control}*/**/*.mp4")) or sorted(
                (out / "generated" / control).glob(f"{clip.name}_{cam}_{control}*.mp4")
            )
            vids = [v for v in vids if "control" not in v.name and "input" not in v.name]
            if not vids:
                print(f"[cosmos] no video for {clip.name} {cam}")
                continue
            for i, img in enumerate(imageio.get_reader(vids[0])):
                if i >= len(frames):
                    break
                od = out / "repaints" / control / "clips" / clip.name / frames[i].name
                od.mkdir(parents=True, exist_ok=True)
                im = Image.fromarray(img).convert("RGB")
                for s in (1024, 448, 224):
                    im.resize((s, s), Image.LANCZOS).save(od / f"{cam}_{s}.png")
                (od / f"{cam}.json").write_text(json.dumps(dict(video=str(vids[0]), index=i)))
                n += 1
    print(f"[cosmos] {n} frames collected for {control}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("requests", "collect"))
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--controls", nargs="+", default=["depth", "edge"])
    ap.add_argument("--control", default="depth")
    ap.add_argument("--bank", default="A")
    ap.add_argument("--length", type=int, default=21, help="frames per clip (1 + 4n)")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    if args.stage == "requests":
        requests(Path(args.inputs), Path(args.out), args.controls, args.bank, args.length, args.fps)
    else:
        collect(Path(args.inputs), Path(args.out), args.control)


if __name__ == "__main__":
    main()
