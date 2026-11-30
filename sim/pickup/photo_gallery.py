"""Galleries of the repaint study: contact sheets (PNG) and captioned side-by-side videos (MP4).

  python -m sim.pickup.photo_gallery sheet --inputs <inputs> --repaints <dir> [<dir> ...] --out sheet.png --n 8
  python -m sim.pickup.photo_gallery video --inputs <inputs> --repaints <dir> [<dir> ...] --out film.mp4 \\
      --title "..." [--clips]

Each row: the simulator's frame (front, wrist) then each repaint set's (front, wrist), at 448, labelled with the set's
name, and (with check.json) the frame's verdict: gripper and target IoU, the gripper-to-target error at 224.
With --clips the video plays photo_inputs.py's consecutive frames instead (flicker).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def verdicts(rep: Path):
    p = rep / "check.json"
    if not p.exists():
        return {}
    return {(r["frame"], r["cam"]): r for r in json.loads(p.read_text())["rows"]}


def label(img, text, colour=(255, 255, 255)):
    d = ImageDraw.Draw(img)
    f = font(max(12, img.width // 28))
    d.rectangle([0, 0, img.width, f.size + 8], fill=(0, 0, 0))
    d.text((4, 3), text, fill=colour, font=f)
    return img


def tile(path, size, text, colour=(255, 255, 255)):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS) if path.exists() else Image.new(
        "RGB", (size, size), (60, 0, 0)
    )
    return label(img, text, colour)


def verdict_text(v):
    if not v:
        return "", (255, 255, 255)
    t = v["parts"].get("target", {})
    s = f"tool {v.get('edge_shift_px224_tool', float('nan')):.1f}px"
    if t:
        s += f" tgt {t.get('iou448', float('nan')):.2f}/{t.get('shift_px224', float('nan')):.1f}px"
    if v.get("lookalikes"):
        s += f" look {v['lookalikes']}"
    return s, ((120, 255, 120) if v["accepted"] else (255, 110, 110))


def row(inputs, reps, frame, size, cams=("front", "wrist")):
    tiles = [tile(inputs / frame / f"rgb_{c}_448.png", size, f"sim {c}") for c in cams]
    for rep, vs in reps:
        for c in cams:
            txt, col = verdict_text(vs.get((frame, c)))
            tiles.append(tile(rep / frame / f"{c}_448.png", size, f"{rep.name[:12]} {c[0]} {txt}", col))
    w = Image.new("RGB", (size * len(tiles), size))
    for i, t in enumerate(tiles):
        w.paste(t, (i * size, 0))
    return w


def frames_of(reps, inputs, set_="frames"):
    names = None
    for rep, _ in reps:
        have = {str(p.parent.relative_to(rep)) for p in rep.glob(f"{set_}/**/front_448.png")}
        names = have if names is None else names & have
    return sorted(names or [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sheet", "video"))
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--repaints", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--title", default="")
    ap.add_argument("--clips", action="store_true")
    ap.add_argument("--select", choices=("spread", "accepted", "rejected", "mixed"), default="spread")
    ap.add_argument("--fps", type=float, default=1.0)
    args = ap.parse_args()
    inputs = Path(args.inputs)
    reps = [(Path(r), verdicts(Path(r))) for r in args.repaints]
    names = frames_of(reps, inputs, "clips" if args.clips else "frames")
    if args.select != "spread" and reps[0][1] and not args.clips:
        ok = {f for (f, c), v in reps[0][1].items() if c == "front" and v["accepted"]}
        acc, rej = [f for f in names if f in ok], [f for f in names if f not in ok]
        if args.select == "accepted":
            names = acc
        elif args.select == "rejected":
            names = rej
        else:
            k = args.n // 2
            names = acc[:: max(1, len(acc) // k)][:k] + rej[:: max(1, len(rej) // (args.n - k))][: args.n - k]
    if not args.clips:
        names = names[:: max(1, len(names) // args.n)][: args.n]
    rows = [row(inputs, reps, f, args.size) for f in names]
    if not rows:
        raise SystemExit("no frames in common")
    if args.mode == "sheet":
        head = Image.new("RGB", (rows[0].width, 40), (0, 0, 0))
        ImageDraw.Draw(head).text((8, 8), args.title, fill=(255, 255, 255), font=font(22))
        sheet = Image.new("RGB", (rows[0].width, 40 + rows[0].height * len(rows)))
        sheet.paste(head, (0, 0))
        for i, r in enumerate(rows):
            sheet.paste(r, (0, 40 + i * r.height))
        sheet.save(args.out)
    else:
        import imageio.v2 as imageio

        w = rows[0].width + rows[0].width % 2
        h = rows[0].height + 60
        with imageio.get_writer(args.out, fps=args.fps if not args.clips else 8, codec="libx264", quality=8,
                                macro_block_size=1) as wr:
            for name, r in zip(names, rows, strict=True):
                f = Image.new("RGB", (w, h), (0, 0, 0))
                d = ImageDraw.Draw(f)
                d.text((8, 4), args.title, fill=(255, 255, 255), font=font(20))
                d.text((8, 32), name, fill=(200, 200, 200), font=font(16))
                f.paste(r, (0, 60))
                wr.append_data(np.asarray(f))
    print(f"[gallery] {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
