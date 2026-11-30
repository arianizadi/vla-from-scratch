"""Camera-controlled videos of a generated room (Wan2.2-Fun-5B-Control-Camera, through VideoX-Fun's example script).

For each room of photo_rooms.py and each of its camera paths (path_<name>.txt), runs VideoX-Fun's
examples/wan2.2_fun/predict_v2v_control_camera_5b.py with its settings replaced: the room's repainted seed as the start
image, the path, the room's caption, the size and length. Run from VideoX-Fun's folder with its environment:

  python <repo>/sim/pickup/photo_orbit.py --rooms <dir> --seeds <repaint dir> --weights <Wan2.2-Fun-5B-Control-Camera>
"""

import argparse
import json
import re
import runpy
import time
from pathlib import Path

SCRIPT = Path("examples/wan2.2_fun/predict_v2v_control_camera_5b.py")
NEGATIVE = (
    "people, hands, text, watermark, blurry, distorted, cartoon, illustration, 3D render, CGI, flickering, "
    "objects appearing or disappearing, warped geometry, moving furniture"
)


def configured(settings):
    """The example script's source with its top-level settings replaced."""
    src = SCRIPT.read_text()
    for k, v in settings.items():
        src, n = re.subn(rf"^{k}(\s*)=.*$", f"{k}\\1= {v!r}", src, count=1, flags=re.M)
        if n != 1:
            raise KeyError(f"{SCRIPT} has no setting {k}")
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", required=True)
    ap.add_argument("--seeds", required=True, help="photo_repaint.py's output for the rooms (<room>/front_1024.png)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--size", type=int, default=704)
    ap.add_argument("--frames", type=int, default=49)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--memory", default="model_cpu_offload_and_qfloat8")
    ap.add_argument("--paths", nargs="+", default=["orbit_left", "orbit_right", "push_in"])
    ap.add_argument("--only", nargs="*", default=None, help="room names")
    args = ap.parse_args()
    for room in sorted(Path(args.rooms).glob("room*")):
        if args.only and room.name not in args.only:
            continue
        seed = Path(args.seeds) / room.name / "front_1024.png"
        prompt = json.loads((Path(args.seeds) / room.name / "front.json").read_text())["prompt"]
        prompt = prompt.replace("Make this image look like a real photograph of", "A real handheld video of")
        prompt += " The camera moves slowly around the bench; everything in the room stays still."
        for name in args.paths:
            out = room / f"video_{name}"
            if out.exists() and any(out.glob("*.mp4")):
                continue
            src = configured(
                dict(
                    GPU_memory_mode=args.memory,
                    config_path="config/wan2.2/wan_civitai_5b.yaml",
                    model_name=str(Path(args.weights)) + "/",
                    sample_size=[args.size, args.size],
                    video_length=args.frames,
                    fps=16,
                    control_camera_txt=str(room / f"path_{name}.txt"),
                    start_image=str(seed),
                    prompt=prompt,
                    negative_prompt=NEGATIVE,
                    num_inference_steps=args.steps,
                    seed=100 + int(room.name[4:]),
                    save_path=str(out),
                    enable_teacache=False,
                )
            )
            tmp = SCRIPT.with_name(f"_photo_orbit_{room.name}_{name}.py")
            tmp.write_text(src)
            t = time.time()
            runpy.run_path(str(tmp), run_name="__main__")
            tmp.unlink()
            (out / "timing.json").write_text(json.dumps(dict(seconds=round(time.time() - t, 1))))
            print(f"[orbit] {room.name} {name}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
