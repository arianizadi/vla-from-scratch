"""A 720p film of the path-traced simulation: a title card, one recorded episode split-screen (MuJoCo's rasteriser
on the left, Cycles on the right, the same states), several episodes in held-out rooms and materials (front camera
full frame, wrist camera inset), a slow orbit around the arm mid-grip, and a closing card.

  python -m sim.pickup.pathtrace.film --src <collection> --split 1901 --episodes 1903 1907 1911 1915 \\
      --out <dir> --assets <assets> --blender <blender> --gpu 7 --closing "line" ... --title "..."

The film's episodes are recorded demonstrations of the scripted expert (replayed, states checked), labelled as such.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .softgl import blender_env, no_thp, use_software_gl

W, H, FPS = 1280, 720, 30
WR = 320  # the wrist inset


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def card(lines, sizes):
    im = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(im)
    fonts = [font(s) for s in sizes]
    total = sum(s * 1.5 for s in sizes)
    y = (H - total) / 2
    for line, f, s in zip(lines, fonts, sizes, strict=True):
        w = d.textlength(line, font=f)
        d.text(((W - w) / 2, y), line, fill=(235, 235, 235), font=f)
        y += s * 1.5
    return im


def label(im, text, xy, size=22):
    d = ImageDraw.Draw(im)
    f = font(size)
    x, y = xy
    w = d.textlength(text, font=f)
    d.rectangle([x - 10, y - 6, x + w + 10, y + size + 10], fill=(0, 0, 0))
    d.text((x, y), text, fill=(245, 245, 245), font=f)


def read_exr(path):
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return img[..., 2::-1].astype(np.float32)  # BGR(A) -> RGB


def developed(dir_, look_post, rng, n=None):
    """A camera's EXR frames through the camera pipeline (post.py), lagging auto-exposure."""
    from .post import AutoExposure, camera

    files = sorted(Path(dir_).glob("f_*.exr"))[:n]
    ae = AutoExposure()
    p = dict(look_post, iso_gain=min(look_post["iso_gain"], 2.0))  # a film: the sensor's noise kept mild
    for f in files:
        lin = read_exr(f)
        yield camera(lin, p, ae(lin), rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", type=int, required=True, help="the episode shown split-screen")
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--blender", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--title", default="AR4 — same simulation, path-traced")
    ap.add_argument("--subtitle", default="")
    ap.add_argument("--closing", nargs="+", default=[])
    ap.add_argument("--stage", default="all", choices=["all", "render", "compose"])
    args = ap.parse_args()
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.assets) / "manifest.json").read_text())
    plan_path = out / "plan.json"

    if args.stage in ("all", "render"):
        use_software_gl()
        import mujoco

        from .episodes import Source
        from .looks import draw_look

        src = Source(args.src)
        m = src.env.model
        m.vis.global_.offwidth, m.vis.global_.offheight = W, H
        rgb = mujoco.Renderer(m, H, W // 2)
        np.savez(out / "meshes.npz", **src.meshes())
        jobs, plan = [], []
        for i, index in enumerate([args.split, *args.episodes]):
            split = i == 0
            shots = []

            def on_frame(t, shots=shots, split=split):
                if split:
                    rgb.update_scene(src.env.data, camera="front")
                    shots.append(rgb.render().copy())

            entry, arrays, table = src.export(index, on_frame=on_frame)
            path = out / "episodes" / f"ep{index:06d}.npz"
            np.savez(path, **arrays)
            if split:
                (out / "mujoco").mkdir(exist_ok=True)
                for t, img in enumerate(shots):
                    Image.fromarray(img).save(out / "mujoco" / f"f_{t + 1:04d}.png")
            static = dict(roles=arrays["roles"].tolist(), rgba=arrays["rgba"].tolist())
            look = draw_look(40_000_000 + index, "test", static, manifest)
            look["shutter"] = min(look["shutter"], 0.3)
            d = out / f"render_{index:06d}"
            sizes = {"front": [W // 2, H]} if split else {"front": [W, H], "wrist": [WR, WR]}
            film_spec = dict(dir=str(d), sizes=sizes, samples=args.samples)
            grip = None
            if i == 1:  # the orbit, on the first full episode: mid-grip (the jaws shut, the object not yet lifted)
                g = np.array(table["action"].to_pylist())[:, -1]
                shut = np.flatnonzero(g < 0.5)
                grip = int(shut[0] + 4) if len(shut) else len(g) // 2
                tgt = arrays["target"][grip].tolist()
                film_spec["orbit"] = dict(frame=grip, n=240, size=[W, H], target=[tgt[0], tgt[1], tgt[2] + 0.06],
                                          radius=0.55, height=0.32, start=-0.9, sweep=2.0, fovy=38)
            jobs.append(dict(episode=str(path), out=str(d) + ".done", look=look, film=film_spec))
            plan.append(dict(index=index, split=split, instruction=entry["tasks"][0], hdri=look["hdri"]["name"],
                             bench=look["materials"]["bench"].get("name", look["materials"]["bench"]["kind"]),
                             floor=look["materials"]["floor"]["name"], post=look["post"], dir=str(d), grip=grip,
                             frames=int(arrays["pos"].shape[0])))
        (out / "jobs.json").write_text(json.dumps(dict(meshes=str(out / "meshes.npz"), assets=args.assets,
                                                       samples=args.samples, size=224, jobs=jobs)))
        plan_path.write_text(json.dumps(plan, indent=1))
        subprocess.run(no_thp([args.blender, "-b", "-t", "8", "--factory-startup", "--python",
                               str(Path(__file__).with_name("blender_scene.py")), "--", "--jobs",
                               str(out / "jobs.json"), "--device", "OPTIX"]),
                       env=blender_env("OPTIX", args.gpu), check=True)
    if args.stage == "render":
        return

    # compose and encode (PyAV, H.264, 30 fps)
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import av

    plan = json.loads(plan_path.read_text())
    container = av.open(str(out / "film.mp4"), "w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    stream.options = {"crf": "18", "preset": "slow"}
    count = [0]

    def emit(im, n=1):
        frame = av.VideoFrame.from_image(im.convert("RGB"))
        for _ in range(n):
            for packet in stream.encode(frame):
                container.mux(packet)
            count[0] += 1

    def fade_card(lines, sizes, seconds):
        im = card(lines, sizes)
        n = int(seconds * FPS)
        for k in range(n):
            a = min(1.0, k / 12, (n - k) / 12)
            emit(Image.blend(Image.new("RGB", (W, H)), im, a))

    fade_card([args.title, args.subtitle] if args.subtitle else [args.title], [46, 26] if args.subtitle else [46], 3.5)
    rng = np.random.default_rng(0)
    for p in plan:
        lines = f"held-out room “{p['hdri']}”, bench {p['bench']}, floor {p['floor']}"
        if p["split"]:
            fade_card(["The same recorded episode, two renderers", "left: MuJoCo (rasterised, as trained on today)",
                       "right: Blender Cycles (path traced) — identical states, only the rendering changes"],
                      [34, 24, 24], 3.0)
            pt = list(developed(Path(p["dir"]) / "front", p["post"]["front"], rng))
            for t, img in enumerate(pt):
                left = Image.open(out / "mujoco" / f"f_{t + 1:04d}.png").resize((W // 2, H))
                im = Image.new("RGB", (W, H))
                im.paste(left, (0, 0))
                im.paste(Image.fromarray(img), (W // 2, 0))
                ImageDraw.Draw(im).line([(W // 2, 0), (W // 2, H)], fill=(255, 255, 255), width=3)
                label(im, "MuJoCo (rasterised)", (20, 20))
                label(im, "Cycles (path traced, %d spp)" % args.samples, (W // 2 + 20, 20))
                label(im, f"“{p['instruction']}” — scripted expert's recorded demonstration, half speed",
                      (30, H - 60), 26)
                emit(im, 3)  # 20 Hz control steps at half speed: three 30 fps frames each
            continue
        front = list(developed(Path(p["dir"]) / "front", p["post"]["front"], rng))
        wrist = list(developed(Path(p["dir"]) / "wrist", p["post"]["wrist"], rng))
        for t, img in enumerate(front):
            im = Image.fromarray(img)
            w = Image.fromarray(wrist[min(t, len(wrist) - 1)])
            ImageDraw.Draw(im).rectangle([W - WR - 24, H - WR - 24, W - 16, H - 16], fill=(255, 255, 255))
            im.paste(w, (W - WR - 20, H - WR - 20))
            label(im, "wrist camera", (W - WR - 20, H - WR - 58), 18)
            label(im, f"“{p['instruction']}”", (20, 20))
            label(im, lines, (20, 60), 18)
            label(im, "scripted expert's recorded demonstration (not a policy), 0.75× speed", (20, H - 44), 18)
            emit(im, 2)  # 20 Hz at 0.75x: two 30 fps frames per control step (about 0.67 x 2 = 1.33)
        if p["grip"] is not None:
            orbit = list(developed(Path(p["dir"]) / "orbit", p["post"]["front"], rng))
            for img in orbit:
                im = Image.fromarray(img)
                label(im, "the path-traced scene, frozen mid-grip: MuJoCo's geometry, real materials and light", (20, 20))
                emit(im)
    fade_card(args.closing, [30] + [22] * (len(args.closing) - 1), 6.0)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"[film] {count[0]} frames, {count[0] / FPS:.1f} s -> {out / 'film.mp4'}")


if __name__ == "__main__":
    main()
