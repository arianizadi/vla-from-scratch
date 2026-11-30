"""Repaint simulator frames as photographs with an image generator, conditioned on the simulator's own render.

Reads the frames photo_inputs.py wrote (rgb, depth, segmentation per camera) and writes, per frame and camera, the
repaint at the generator's size and at the policy's 448 and 224:

  <out>/<frame>/<cam>_<size>.png  and  <out>/<frame>/<cam>.json (prompt, seed, settings, seconds)

Generators (HF_HUB_OFFLINE=1, from the local Hugging Face cache):
  qwen    Qwen-Image-Edit-2511 (QwenImageEditPlusPipeline), the transformer stored in float8 and computed in bfloat16
  klein   FLUX.2-klein-9B (Flux2KleinPipeline, step-distilled: 4 steps), the frame as a reference image

What the generator is given (--control): `rgb` the render; `blur` the render blurred (colours and layout, no edges);
`depth` the depth map alone; `depth_seg` the depth map and the segmentation in flat colours; `rgb_depth` the render
and its depth. --strength s < 1 starts the denoising from the frame's own latents noised to sigma s (SDEdit) instead of
from pure noise: lower keeps more of the render.

Prompts: a bank of rooms, benches, surfaces, lights and clutter (BANKS); one room per episode (the same prompt and
seed for every frame and both cameras of an episode), drawn from bank A or B.

  python -m sim.pickup.photo_repaint --inputs <dir> --out <dir> --model qwen --control rgb --bank A --steps 30
"""

import argparse
import functools
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

ROOMS = {
    "A": [
        "a small home workshop with a pegboard of hand tools on the wall behind",
        "a university robotics lab with grey shelving and cable trays in the background",
        "a greenhouse potting area with seedling trays and terracotta pots in the background",
        "a garage workbench area with a red tool chest and a folded ladder in the background",
        "a makerspace with a 3D printer and plastic storage bins in the background",
        "a basement hobby room with exposed brick wall in the background",
    ],
    "B": [
        "a bright kitchen counter with tiled backsplash and a coffee machine in the background",
        "an electronics repair bench with an oscilloscope and spools of wire in the background",
        "a school science classroom with a whiteboard in the background",
        "a woodworking shop with sawdust, clamps and lumber racks in the background",
        "a plant nursery shed with watering cans and soil bags in the background",
        "an office corner with a monitor, books and a window with blinds in the background",
    ],
}
SURFACES = {
    "A": [
        "an oiled oak butcher-block workbench top",
        "a green self-healing cutting mat with grid lines on a wooden bench",
        "a scratched brushed-steel bench top",
        "a worn plywood bench top with pencil marks",
        "a light birch bench top",
        "a black rubber anti-static mat",
    ],
    "B": [
        "a white laminate table top",
        "a weathered pine potting bench",
        "a grey concrete-look work surface",
        "a dark walnut desk",
        "an MDF board with paint stains",
        "a stainless-steel lab bench",
    ],
}
LIGHTS = {
    "A": [
        "soft daylight from a window on the left",
        "cool overhead fluorescent tube lighting",
        "warm late-afternoon sun with long shadows",
        "a bright LED shop light from above",
    ],
    "B": [
        "overcast diffuse daylight",
        "a warm desk lamp from the right",
        "mixed daylight and ceiling spotlights",
        "evening light with warm tungsten bulbs",
    ],
}
CLUTTER = {
    "A": ["a few screwdrivers and a tape measure", "a coil of cable and a multimeter", "a coffee mug and a notebook", ""],
    "B": ["a pair of pliers and some zip ties", "a seed packet and a trowel", "a ruler and a roll of tape", ""],
}
COLOURS = {
    "cube": "red cube",
    "can": "green cylinder",
    "hex": "blue hexagonal nut",
    "tblock": "yellow T-shaped block",
    "cube_orange": "orange cube",
    "cube_pink": "pink cube",
    "cube_dark": "dark cube",
}


def scene_prompt(episode: int, bank: str):
    """The room of an episode: (description, choice indices), fixed by the episode and the bank."""
    rng = np.random.default_rng([episode, ord(bank)])
    picks = [int(rng.integers(len(x[bank]))) for x in (ROOMS, SURFACES, LIGHTS, CLUTTER)]
    room, surface, light, clutter = (x[bank][i] for x, i in zip((ROOMS, SURFACES, LIGHTS, CLUTTER), picks))
    return room, surface, light, clutter, picks


def build_prompt(meta, cam, control, bank, style="edit"):
    if style == "edit" and control in ("rgb", "blur", "rgb_depth"):
        return edit_prompt(meta, cam, control, bank)
    room, surface, light, clutter, _ = scene_prompt(meta["episode"], bank)
    objects = ", ".join("a small " + COLOURS.get(o, o) for o in meta["objects"])
    where = (
        "seen from a camera in front of the robot"
        if cam == "front"
        else "seen from a small camera mounted on the robot's wrist, looking down past the gripper jaws"
    )
    clutter_s = f" Off to the side, out of the way: {clutter}." if clutter else ""
    keep = (
        "Keep the exact composition, camera angle and the exact position, size and pose of the robot arm, its "
        "two-jaw gripper and every object; change only materials, textures and lighting."
    )
    if control in ("rgb", "blur", "rgb_depth"):
        lead = "Turn this simulator render into a realistic photograph."
        if control == "rgb_depth":
            lead += " The second image is its depth map (near is bright)."
    elif control == "depth":
        lead = "Generate a realistic photograph whose scene geometry matches this depth map exactly (near is bright)."
    else:
        lead = (
            "Generate a realistic photograph whose geometry matches the depth map in the first image (near is "
            "bright); the second image labels the parts (label colours, not real colours): robot arm grey, gripper "
            "white, the objects red and blue, table brown."
        )
    return (
        f"{lead} {keep} The photo shows a small desktop six-axis robot arm made of machined aluminium and black "
        f"plastic, mounted on {surface} in {room}, {light}. On the bench in front of it: {objects}, each keeping "
        f"its colour and shape. {where}.{clutter_s} Natural camera noise, realistic shadows and reflections, "
        f"sharp focus, photographic."
    )


def edit_prompt(meta, cam, control, bank):
    """A short instruction that names what changes (materials, light, the background) and what must not (everything's
    place): a long description of the scene made Qwen-Image-Edit compose a new scene of its own. The wrist camera's
    own words: told of "the robot arm", FLUX.2-klein drew a whole arm into the wrist camera's background."""
    room, surface, light, clutter, _ = scene_prompt(meta["episode"], bank)
    extra = " The second image is the first one's depth map." if control == "rgb_depth" else ""
    behind = f"{room}" + (f", with {clutter} far in the background" if clutter else "")
    if meta.get("empty"):  # photo_rooms.py's seed: the bench alone, seen by the front camera
        # (no clutter named: told of tools "far in the background", Qwen laid red screwdrivers on the bench, beside
        # where a red cube is picked)
        return (
            f"Make this image look like a real photograph of a large empty workbench that fills the view: {surface}, "
            f"in {room}, {light}. The bench's edges stay exactly where they are in this image. The bench top is bare: "
            f"no tools, no objects, nothing on it. Photographic, natural camera noise, real shadows."
        )
    if cam == "wrist":
        return (
            f"Make this image look like a real photograph of the same scene.{extra} It is the view of a small camera "
            f"on a robot's wrist: the two black gripper jaws at the bottom, a work surface below, no robot arm in "
            f"view. Do not move, add, remove or resize the jaws or the small objects; keep their colours. Make the "
            f"flat brown table {surface}, the dark area beyond it {behind}, and the light {light}. Photographic, "
            f"natural camera noise, real shadows."
        )
    return (
        f"Make this image look like a real photograph of the same scene.{extra} Do not move, add, remove or resize "
        f"anything in the foreground: keep the camera, the robot arm's pose, its gripper and the small objects "
        f"exactly where they are, with their colours. There is exactly one robot arm: draw no other arm or arm part "
        f"and nothing new on the bench. Make the arm look like real machined metal and plastic, the flat brown table "
        f"{surface}, the dark background {behind}, and the light {light}. Photographic, natural camera noise, real "
        f"shadows."
    )


NEGATIVE = "render, CGI, 3D render, cartoon, illustration, flat shading, plastic toy look, blurry, distorted, extra arms"
SEG_RGB = np.array(
    [[40, 40, 40], [150, 100, 60], [128, 128, 128], [255, 255, 255], [255, 0, 0], [0, 160, 255], [200, 200, 200]],
    np.uint8,
)


def _drawn(frame_dir, kind, cam, size):
    """The input at `size`: as drawn if photo_inputs.py drew that size, else the 1024 drawing resized."""
    ext = "npy" if kind == "depth" else "png"
    p = frame_dir / f"{kind}_{cam}_{size}.{ext}"
    src = p if p.exists() else frame_dir / f"{kind}_{cam}_1024.{ext}"
    if kind == "depth":
        d = np.load(src).astype(np.float32)
        return d if src == p else np.array(Image.fromarray(d).resize((size, size), Image.BILINEAR))
    img = Image.open(src)
    if src != p:
        img = img.resize((size, size), Image.NEAREST if kind == "seg" else Image.LANCZOS)
    return img


def control_images(frame_dir, cam, size, control):
    rgb = _drawn(frame_dir, "rgb", cam, size).convert("RGB")
    if control == "rgb":
        return [rgb]
    if control == "blur":
        return [rgb.filter(ImageFilter.GaussianBlur(radius=size / 64))]
    inv = 1.0 / np.maximum(_drawn(frame_dir, "depth", cam, size), 1e-3)  # disparity
    lo, hi = np.percentile(inv, 1), np.percentile(inv, 99.5)
    d8 = (255 * np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1)).astype(np.uint8)
    dimg = Image.fromarray(np.stack([d8] * 3, -1))
    if control == "depth":
        return [dimg]
    if control == "rgb_depth":
        return [rgb, dimg]
    seg = np.array(_drawn(frame_dir, "seg", cam, size))
    return [dimg, Image.fromarray(SEG_RGB[seg])]


REF_TOKENS = {"qwen": (1024 // 16) ** 2}  # the first reference image's tokens (Qwen: always 1024 x 1024)


class SDEdit:
    """Start the denoising from the reference image's latents noised to sigma `strength` (both pipelines put the first
    reference image's packed latents in the same token layout as the output's).

    Region lock (`lock_levels`: one noise level per latent token, 0 for a free token): while the noise level is above a
    token's level, the token is reset after every step to the reference's own latents noised to the present level,
    with the same noise the denoising started from. The arm, the gripper and the objects are held to a low level, the
    table (with --lock_table) to a high one (its outline and horizon only, its surface free), the room is free. Below
    its level a token is denoised with the rest, so the locked parts take the photograph's materials and light while
    their outline is the simulator's."""

    def __init__(self, pipe, kind):
        self.pipe, self.kind, self.strength = pipe, kind, None
        self.lock_levels = None
        self.latents = self.image_latents = self.noise = None
        orig_prep = pipe.prepare_latents
        orig_set = pipe.scheduler.set_timesteps

        def prep(*a, **k):
            out = orig_prep(*a, **k)
            self.latents = out[0]
            self.noise = out[0].clone()
            if kind == "qwen":
                self.image_latents = out[1]
            return out

        pipe.prepare_latents = prep
        if kind == "klein":
            orig_img = pipe.prepare_image_latents

            def prep_img(*a, **k):
                out = orig_img(*a, **k)
                self.image_latents = out[0]
                return out

            pipe.prepare_image_latents = prep_img

        @functools.wraps(orig_set)  # the pipelines read its signature (does it take sigmas?)
        def set_timesteps(*a, **k):
            orig_set(*a, **k)
            if self.strength is None or self.strength >= 1:
                return
            s = pipe.scheduler
            keep = int((s.sigmas[:-1] <= self.strength + 1e-6).sum())
            keep = max(keep, 1)
            s.timesteps = s.timesteps[-keep:]
            s.sigmas = s.sigmas[-keep - 1 :]
            s.num_inference_steps = keep
            sigma0 = float(s.sigmas[0])
            lat = self.latents
            lat.mul_(sigma0).add_((1 - sigma0) * self.reference(lat))

        pipe.scheduler.set_timesteps = set_timesteps

    def reference(self, lat):
        """The first reference image's packed latents on the output's token grid. Qwen encodes every reference at
        1024 x 1024 (its VAE_IMAGE_SIZE) whatever the output's size: its tokens are then resampled (area) to the
        output's grid; taking the first tokens instead drew the image's top rows across the whole frame."""
        n_ref = REF_TOKENS.get(self.kind, lat.shape[1])
        img = self.image_latents[:, :n_ref].to(lat.dtype)
        if n_ref != lat.shape[1]:
            g, h = int(round(n_ref**0.5)), int(round(lat.shape[1] ** 0.5))
            grid = img.reshape(img.shape[0], g, g, -1).permute(0, 3, 1, 2)
            grid = torch.nn.functional.interpolate(grid.float(), size=(h, h), mode="area").to(lat.dtype)
            img = grid.permute(0, 2, 3, 1).reshape(img.shape[0], h * h, -1)
        return img

    def callback(self, pipe, i, t, kw):
        """After step i: lock the masked tokens (see the class)."""
        if self.lock_levels is None:
            return kw
        s = pipe.scheduler
        sigma = float(s.sigmas[min(i + 1, len(s.sigmas) - 1)])
        held = (self.lock_levels > 0) & (self.lock_levels < sigma)
        if not bool(held.any()):
            return kw
        lat = kw["latents"]
        img = self.reference(lat)
        assert held.numel() == lat.shape[1], "the lock levels must match the latent tokens"
        m = held.to(lat.device, lat.dtype)[None, :, None]
        kw["latents"] = m * ((1 - sigma) * img + sigma * self.noise) + (1 - m) * lat
        return kw


def token_mask(seg, tokens, classes=(2, 3, 4, 5, 6), share=0.0):
    """The packed latent tokens (row-major on a square grid) with more than `share` of their pixels in `classes`
    (default: any pixel of the arm, gripper, target, other objects or hand)."""
    n = int(round(tokens**0.5))
    keep = np.isin(seg, classes).astype(np.float32)
    k = seg.shape[0] // n
    blocks = keep[: n * k, : n * k].reshape(n, k, n, k)
    pooled = blocks.max(axis=(1, 3)) if share == 0 else (blocks.mean(axis=(1, 3)) > share).astype(np.float32)
    return torch.from_numpy(pooled.reshape(-1))


def lock_levels(seg, tokens, lock, lock_table=None, edge=0):
    """Per token: the noise level it is held to the render until (0: free). The table where at least half a token is
    table and nothing of the foreground, at `lock_table` (with `edge` > 0: only the table's tokens within `edge` tokens
    of its outline, so that the bench's edges are where the simulator's are and its surface is free); the foreground
    at `lock`."""
    levels = torch.zeros(tokens)
    if lock_table is not None:
        table = token_mask(seg, tokens, classes=(1,), share=0.5) > 0
        if edge:
            n = int(round(tokens**0.5))
            grid = table.reshape(n, n).numpy()
            near = np.zeros_like(grid)
            pad = np.pad(~grid, edge, constant_values=False)  # the image's border is not an outline
            for dy in range(-edge, edge + 1):
                for dx in range(-edge, edge + 1):
                    near |= pad[edge + dy : edge + dy + n, edge + dx : edge + dx + n]
            table = torch.from_numpy((grid & near).reshape(-1))
        levels[table] = lock_table
    levels[token_mask(seg, tokens) > 0] = lock
    return levels


def load(model, device, offload=False, fp8=True):
    """`fp8`: the transformer's and the text encoder's linear layers stored in float8 and computed in bfloat16 (Qwen's
    transformer always: 41 GB in bfloat16), so that a pipeline fits beside a training run without CPU offload (which
    cost 35 s per image on a loaded machine)."""
    from diffusers import Flux2KleinPipeline, QwenImageEditPlusPipeline
    from diffusers.hooks import apply_layerwise_casting

    if model == "qwen":
        pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16)
        pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    else:
        pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-9B", torch_dtype=torch.bfloat16)
        if fp8:
            pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    if fp8:
        apply_layerwise_casting(
            pipe.text_encoder, storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16,
            skip_modules_pattern=("embed", "norm", "lm_head", "visual"),
        )
    if offload:  # each part on the GPU only while it runs (the text encoder leaves before the transformer comes)
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def seed_of(episode, bank, salt=0):
    return int(hashlib.sha1(f"{episode}-{bank}-{salt}".encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=("qwen", "klein"), default="qwen")
    ap.add_argument("--control", choices=("rgb", "blur", "depth", "depth_seg", "rgb_depth"), default="rgb")
    ap.add_argument("--bank", choices=("A", "B"), default="A")
    ap.add_argument("--steps", type=int, default=None, help="default: 30 (qwen), 4 (klein)")
    ap.add_argument("--cfg", type=float, default=None, help="qwen true_cfg_scale (default 4), klein guidance (1)")
    ap.add_argument("--strength", type=float, default=None, help="SDEdit start sigma (< 1); default: from noise")
    ap.add_argument("--size", type=int, default=1024, help="the generator's size (the inputs' size it reads)")
    ap.add_argument("--set", default="frames", help="frames, clips, or a glob under the inputs")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames")
    ap.add_argument("--every", type=int, default=1, help="every Nth frame")
    ap.add_argument("--cams", nargs="+", default=["front", "wrist"])
    ap.add_argument(
        "--lock",
        type=float,
        default=None,
        help="region lock: the arm, gripper and objects held to the render until the noise falls to this level",
    )
    ap.add_argument(
        "--lock_table",
        type=float,
        default=None,
        help="with --lock: the table held to the render until this (higher) level: its outline, not its surface",
    )
    ap.add_argument(
        "--lock_edge",
        type=int,
        default=0,
        help="with --lock_table: hold only the table's tokens within this many tokens of its outline",
    )
    ap.add_argument("--prompt_style", choices=("edit", "describe"), default="edit")
    ap.add_argument("--offload", action="store_true", help="model CPU offload (less GPU memory, slower)")
    ap.add_argument("--bf16", action="store_true", help="keep the weights in bfloat16 (more GPU memory; see load)")
    ap.add_argument("--salt", type=int, default=0, help="changes every episode's seed")
    args = ap.parse_args()

    inputs, out = Path(args.inputs), Path(args.out)
    frames = sorted(p.parent for p in inputs.glob(f"{args.set}/**/meta.json"))[:: args.every][: args.limit]
    steps = args.steps or (30 if args.model == "qwen" else 4)
    device = "cuda"
    t0 = time.time()
    pipe = load(args.model, device, args.offload, not args.bf16)
    sd = SDEdit(pipe, args.model)
    sd.strength = args.strength
    print(f"[repaint] {args.model} loaded in {time.time() - t0:.0f}s; {len(frames)} frames x {len(args.cams)} cams")
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(vars(args) | dict(steps=steps), indent=1))
    times = []
    for fd in frames:
        meta = json.loads((fd / "meta.json").read_text())
        od = out / fd.relative_to(inputs)
        od.mkdir(parents=True, exist_ok=True)
        for cam in args.cams:
            if (od / f"{cam}_224.png").exists():
                continue
            prompt = build_prompt(meta, cam, args.control, args.bank, args.prompt_style)
            images = control_images(fd, cam, args.size, args.control)
            seed = seed_of(meta["episode"], args.bank, args.salt)
            g = torch.Generator(device).manual_seed(seed)
            if args.lock is not None:
                seg = np.array(_drawn(fd, "seg", cam, args.size))
                sd.lock_levels = lock_levels(seg, (args.size // 16) ** 2, args.lock, args.lock_table, args.lock_edge)
            torch.cuda.synchronize()
            t = time.time()
            if args.model == "qwen":
                img = pipe(
                    image=images,
                    prompt=prompt,
                    negative_prompt=NEGATIVE,
                    true_cfg_scale=args.cfg if args.cfg is not None else 4.0,
                    callback_on_step_end=sd.callback,
                    num_inference_steps=steps,
                    height=args.size,
                    width=args.size,
                    generator=g,
                ).images[0]
            else:
                img = pipe(
                    image=images,
                    prompt=prompt,
                    guidance_scale=args.cfg if args.cfg is not None else 1.0,
                    callback_on_step_end=sd.callback,
                    num_inference_steps=steps,
                    height=args.size,
                    width=args.size,
                    generator=g,
                ).images[0]
            torch.cuda.synchronize()
            dt = time.time() - t
            times.append(dt)
            img = img.convert("RGB").resize((args.size, args.size), Image.LANCZOS)
            img.save(od / f"{cam}_{args.size}.png")
            for s in sorted({1024, 448, 224} - {args.size}, reverse=True):  # 1024 for the check's SAM
                img.resize((s, s), Image.LANCZOS).save(od / f"{cam}_{s}.png")
            (od / f"{cam}.json").write_text(json.dumps(dict(prompt=prompt, seed=seed, seconds=round(dt, 2))))
        print(f"[repaint] {fd.relative_to(inputs)} ({np.mean(times) if times else 0:.1f} s/image)", flush=True)
    summary = dict(
        images=len(times),
        mean_s=float(np.mean(times)) if times else None,
        total_s=time.time() - t0,
        peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1),
    )
    if times:  # a resumed run with nothing left to draw keeps the timing of the run that drew the images
        (out / "timing.json").write_text(json.dumps(summary))
    print(f"[repaint] done: {summary}")


if __name__ == "__main__":
    main()
