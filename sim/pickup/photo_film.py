"""One captioned film of a version of the generated rooms or repaints: a title card, fly-throughs, then side-by-side
rows (sim | generated, front and wrist), from videos photo_splat.py fly and photo_gallery.py video already wrote.

  python -m sim.pickup.photo_film --out film.mp4 --title "..." --notes "line" "line" \\
      --part "caption" fly.mp4 [--part "caption" rows.mp4 ...]
"""

import argparse

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from .photo_gallery import font

W, H = 1280, 720


def card(lines, size=30):
    img = Image.new("RGB", (W, H), (12, 12, 12))
    d = ImageDraw.Draw(img)
    y = 80
    for i, line in enumerate(lines):
        f = font(size if i == 0 else size * 2 // 3)
        d.text((60, y), line, fill=(255, 255, 255) if i == 0 else (200, 200, 200), font=f)
        y += f.size + 18
    return np.asarray(img)


def fit(frame, caption):
    img = Image.fromarray(frame).convert("RGB")
    scale = min(W / img.width, (H - 50) / img.height)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(img, ((W - img.width) // 2, 50 + (H - 50 - img.height) // 2))
    ImageDraw.Draw(canvas).text((16, 12), caption, fill=(255, 255, 255), font=font(22))
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--notes", nargs="*", default=[])
    ap.add_argument("--part", nargs=2, action="append", metavar=("CAPTION", "VIDEO"), default=[])
    ap.add_argument("--fps", type=int, default=16)
    args = ap.parse_args()
    with imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=8, macro_block_size=1) as w:
        title = card([args.title, *args.notes])
        for _ in range(args.fps * 5):
            w.append_data(title)
        for caption, path in args.part:
            import av  # (imageio's ffmpeg reader hung here on the loaded machine)

            with av.open(path) as c:
                stream = c.streams.video[0]
                repeat = max(1, int(round(args.fps / float(stream.average_rate or args.fps))))
                frames = [fr.to_ndarray(format="rgb24") for fr in c.decode(stream)]
            for frame in frames:
                f = fit(frame, caption)
                for _ in range(repeat):
                    w.append_data(f)
    print(f"[film] {args.out}")


if __name__ == "__main__":
    main()
