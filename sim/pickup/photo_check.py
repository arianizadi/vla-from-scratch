"""Does a repaint keep the simulator's geometry? Measures every repainted frame against the simulator's own masks.

For each frame and camera (photo_inputs.py's masks, photo_repaint.py's repaints):

  - re-segmentation: SAM 2.1 (hiera-large) prompted with each part's box from the simulator, widened by WIDEN of its
    size so that a part that moved a little is still inside it, and the point deepest inside the part (a part that
    moved off that point loses it), once on the repaint and once on
    the simulator's own render. The IoU between the two (iou448, iou224) is the measure: it asks whether SAM finds the
    same part in the same place, whatever SAM's own errors on these renders are (a box prompt around the jaws alone
    may make SAM take more than the part on the render too: iou448_sam_on_sim, against the simulator's mask, records how far
    SAM itself is from the truth, and iou448_truth the repaint's re-segmentation against the truth). Parts: the tool
    (the last link with the gripper: what SAM sees as one object), the gripper alone, the target, the arm.
  - offsets: the centroid of each part's re-segmentation on the repaint against on the render, and the error of the
    tool-to-target vector, in pixels at 224 (the policy's resolution).
  - DINOv2 (with registers, base, 448 px) patch features: cosine between the render's and the repaint's features on the
    target's and the tool's patches (same place), and the shift (in patches) at which the repaint's features best
    match the render's target patches.
  - realism: CLIP ViT-B/32 zero-shot probability of "a photograph" against "a 3D render" (a coarse realism score; the
    simulator's renders score it too).

A repaint is accepted when the target's IoU at 448 reaches --iou's second value (default 0.75) and it moves no more
than --max_px pixels at 224 (default 1.5: a 2-pixel shift fails), the tool's outline moves no more than --max_px (edge_shift: gradient
correlation, since SAM's extent on the arm differs between a render and a photograph of the same pose), and nothing
new on the bench has the target's colour (lookalikes: a second hex nut, red handles beside a red cube).

  python -m sim.pickup.photo_check --inputs <inputs> --repaints <dir> [<dir2> ...]   (writes <dir>/check.json)

Clips (photo_inputs.py `clips`): flicker, the mean absolute change of the repaint between consecutive frames on the
pixels where the simulator's render did not change (background and table), against the render's own (zero) and in
DINOv2 feature cosine.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PARTS = {"tool": (3, 6), "gripper": (3,), "target": (4,), "arm": (2,)}  # tool: the hand and the gripper
WIDEN = 0.15  # the prompt box widened by this fraction of its own size each side (at least 1% of the image)
SAM = os.environ.get("PICKUP_SAM2", "facebook/sam2.1-hiera-large")  # a hub id or a local copy


class Checker:
    def __init__(self, device="cuda"):
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor, Sam2Model, Sam2Processor

        self.device = device
        self.sam = Sam2Model.from_pretrained(SAM).to(device).eval()
        self.sam_proc = Sam2Processor.from_pretrained(SAM)
        self.dino = AutoModel.from_pretrained("facebook/dinov2-with-registers-base").to(device).eval()
        self.dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-with-registers-base")
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        texts = ["a photograph of a real robot arm on a workbench", "a 3D computer render of a robot arm"]
        with torch.no_grad():
            t = self.clip_proc(text=texts, return_tensors="pt", padding=True).to(device)
            self.text = F.normalize(self.clip.get_text_features(**t), dim=-1)

    @torch.no_grad()
    def segment(self, img: Image.Image, boxes, points, truths):
        """SAM masks (bool, image size) for a list of [x0, y0, x1, y1] boxes, each with one point inside the part: of
        SAM's three proposals per prompt (part, whole, sub-part), the one nearest the simulator's mask of the part
        (`truths`). With one proposal, SAM took the whole arm for the hand on photographs and the hand alone on renders
        (the same pixels), which measured SAM's choice of extent, not where the part was. A part that moved is still
        found where it moved to by every proposal, so the choice does not hide a shift."""
        inputs = self.sam_proc(
            images=img,
            input_boxes=[boxes],
            input_points=[[[p] for p in points]],
            input_labels=[[[1] for _ in points]],
            return_tensors="pt",
        ).to(self.device)
        out = self.sam(**inputs, multimask_output=True)
        masks = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        masks = masks.numpy().astype(bool)  # [parts, 3, H, W]
        return np.stack([m[int(np.argmax([iou(c, t) for c in m]))] for m, t in zip(masks, truths, strict=True)])

    @torch.no_grad()
    def dino_feats(self, img: Image.Image):
        x = self.dino_proc(images=img, return_tensors="pt", do_resize=False, do_center_crop=False)
        x = x["pixel_values"].to(self.device)
        x = F.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False)
        h = self.dino(pixel_values=x).last_hidden_state[0, 1 + 4 :]  # patches (no CLS, no registers)
        return F.normalize(h.reshape(32, 32, -1), dim=-1)

    @torch.no_grad()
    def photo_prob(self, img: Image.Image):
        x = self.clip_proc(images=img, return_tensors="pt").to(self.device)
        f = F.normalize(self.clip.get_image_features(**x), dim=-1)
        return float((100 * f @ self.text.T).softmax(-1)[0, 0])


def box_of(mask, widen):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    # the 0.5th to 99.5th percentiles: the segmentation render leaves a few stray pixels of a part far from it
    x0, x1 = np.percentile(xs, [0.5, 99.5])
    y0, y1 = np.percentile(ys, [0.5, 99.5])
    w = max(widen * max(x1 - x0, y1 - y0), 0.01 * mask.shape[0])
    return [
        float(max(0, x0 - w)),
        float(max(0, y0 - w)),
        float(min(mask.shape[1] - 1, x1 + w)),
        float(min(mask.shape[0] - 1, y1 + w)),
    ]


def inside(mask):
    """The point of a part farthest from its edge (its largest piece's), [x, y]."""
    import cv2

    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
    dist = cv2.distanceTransform((lab == big).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return [float(x), float(y)]


def down(mask, size):
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.BILINEAR)) >= 128


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def check_frame(ck, frame_dir, rep_dir, cam, gen_size=1024):
    seg = np.array(Image.open(frame_dir / f"seg_{cam}_{gen_size}.png"))
    sim_img = Image.open(frame_dir / f"rgb_{cam}_{gen_size}.png").convert("RGB")
    rep_img = Image.open(rep_dir / f"{cam}_{gen_size}.png").convert("RGB")
    truth = {p: np.isin(seg, c) for p, c in PARTS.items()}
    parts = [p for p in PARTS if truth[p].sum() >= 16]
    boxes = [box_of(truth[p], WIDEN) for p in parts]
    points = [inside(truth[p]) for p in parts]
    res = dict(parts={})
    if parts:
        on_rep = ck.segment(rep_img, boxes, points, [truth[p] for p in parts])
        on_sim = ck.segment(sim_img, boxes, points, [truth[p] for p in parts])
        scale = 224 / gen_size
        for p, mr, ms in zip(parts, on_rep, on_sim, strict=True):
            r = dict(px=int(truth[p].sum()))
            for s in (448, 224):
                t = down(truth[p], s)
                r[f"iou{s}"] = iou(down(mr, s), down(ms, s))  # the repaint's re-segmentation against the render's
                r[f"iou{s}_truth"] = iou(down(mr, s), t)  # ... against the simulator's mask
                r[f"iou{s}_sam_on_sim"] = iou(down(ms, s), t)  # SAM's own error on the render
            cs, cr = centroid(ms), centroid(mr)
            r["shift_px224"] = float(np.linalg.norm(cr - cs) * scale) if cr is not None and cs is not None else 99.0
            r["_c_sim"] = (cs * scale).tolist() if cs is not None else None
            r["_c_rep"] = (cr * scale).tolist() if cr is not None else None
            res["parts"][p] = r
        g, t = res["parts"].get("tool"), res["parts"].get("target")
        if g and t and g["_c_rep"] and t["_c_rep"] and g["_c_sim"] and t["_c_sim"]:
            v_sim = np.subtract(t["_c_sim"], g["_c_sim"])
            v_rep = np.subtract(t["_c_rep"], g["_c_rep"])
            res["grip_to_target_err_px224"] = float(np.linalg.norm(v_rep - v_sim))
        if t:
            res["lookalikes"] = lookalikes(np.asarray(rep_img), on_rep[parts.index("target")], seg)
            res["target_colour_de"] = colour_shift(np.asarray(sim_img), np.asarray(rep_img), truth["target"])
    # the outlines' shift by gradient correlation (at 448), for the tool (SAM's extent on the arm is ambiguous)
    sim448, rep448 = np.asarray(sim_img.resize((448, 448))), np.asarray(rep_img.resize((448, 448)))
    for p in ("tool", "target"):
        if truth[p].sum() >= 16:
            (dx, dy), c = edge_shift(sim448, rep448, down(truth[p], 448))
            res[f"edge_shift_px224_{p}"] = float(np.hypot(dx, dy) / 2)
            res[f"edge_corr_{p}"] = c
    # DINOv2 patch features on the target's and the gripper's patches
    fs, fr = ck.dino_feats(sim_img), ck.dino_feats(rep_img)
    for p in ("target", "tool"):
        m32 = torch.from_numpy(down(truth[p], 32)).to(fs.device)
        if m32.sum() == 0:
            continue
        res[f"dino_cos_{p}"] = float((fs[m32] * fr[m32]).sum(-1).mean())
        if p == "target":  # where the repaint's features best match the render's target patches (shift in patches)
            best, arg = -2.0, (0, 0)
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    m = torch.roll(m32, shifts=(dy, dx), dims=(0, 1))
                    c = float((fs[m32] * fr[m]).sum(-1).mean())
                    if c > best:
                        best, arg = c, (dx, dy)
            res["dino_target_shift_patches"] = list(arg)
    res["dino_cos_all"] = float((fs * fr).sum(-1).mean())
    res["photo_prob"] = ck.photo_prob(rep_img.resize((448, 448)))
    res["photo_prob_sim"] = ck.photo_prob(sim_img.resize((448, 448)))
    return res


def edge_shift(sim, rep, region, reach=8):
    """Where a part's outline went: the shift (dx, dy, in pixels of these images) that best lines up the repaint's
    gradient magnitude with the render's inside `region` (the part's mask widened), by normalised correlation, and that
    correlation. Gradients, not colours: the repaint changes every material, the outline is what must stay."""
    import cv2

    def grad(img):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))

    a, b = grad(sim), grad(rep)
    k = 2 * reach + 1
    region = cv2.dilate(region.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    ys, xs = np.nonzero(region)
    if len(xs) < 16:
        return [0, 0], 0.0
    y0, y1 = max(ys.min(), reach), min(ys.max() + 1, a.shape[0] - reach)
    x0, x1 = max(xs.min(), reach), min(xs.max() + 1, a.shape[1] - reach)
    if y1 <= y0 or x1 <= x0:
        return [0, 0], 0.0
    pa = a[y0:y1, x0:x1] * region[y0:y1, x0:x1]
    pa = (pa - pa.mean()) / (pa.std() + 1e-6)
    best, arg = -2.0, (0, 0)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            pb = b[y0 + dy : y1 + dy, x0 + dx : x1 + dx] * region[y0:y1, x0:x1]
            pb = (pb - pb.mean()) / (pb.std() + 1e-6)
            c = float((pa * pb).mean())
            if c > best:
                best, arg = c, (dx, dy)
    return list(arg), best


def colour_shift(sim, rep, mask):
    """How far the target's colour moved: CIELAB distance between its median colour in the render and in the repaint,
    over the simulator's mask shrunk by a few pixels (edges blend into the bench). The instruction names the colour
    ("the blue hex nut"); a depth-controlled video model drew it cyan."""
    import cv2

    k = max(3, int(0.006 * mask.shape[0]))
    core = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    if core.sum() < 8:
        core = mask
    if core.sum() < 4:
        return float("nan")

    def lab(img):
        x = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2LAB).astype(np.float32)
        x[..., 0] *= 100 / 255
        x[..., 1:] -= 128
        return np.median(x[core], axis=0)

    return float(np.linalg.norm(lab(sim) - lab(rep)))


def lookalikes(rep, target, seg, delta_e=12.0, sizes=(0.3, 4.0)):
    """New things on the bench that look like the target: blobs on or above the table (not the target, not the other
    objects, not the arm), between `sizes` times the target's area (a green mat under a green can is not a second
    can), whose colour is within `delta_e` (CIELAB) of the target's median colour in the repaint. A repaint that draws a second blue hex nut, or red screwdriver handles
    beside a red cube, makes "pick up the red cube" ambiguous."""
    import cv2

    if target.sum() < 8:
        return 0
    lab = cv2.cvtColor(rep, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    ref = np.median(lab[target], axis=0)
    if np.hypot(ref[1], ref[2]) < 15:  # a grey or dark target: colour cannot tell it apart
        return 0
    near = np.linalg.norm(lab - ref, axis=-1) < delta_e
    k = max(3, int(0.02 * seg.shape[0]))
    bench = cv2.dilate((seg == 1).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    known = cv2.dilate((target | np.isin(seg, (2, 3, 4, 5, 6))).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    cand = (near & bench & ~known).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    area = stats[1:, cv2.CC_STAT_AREA]
    return int(((area >= sizes[0] * target.sum()) & (area <= sizes[1] * target.sum())).sum())


def accepted(r, iou_g, iou_t, max_px):
    """The target by SAM (its IoU and shift against SAM on the render), the tool by its outline (edge_shift: on the
    arm SAM's choice of extent moved its masks by 6 to 12 pixels between renders and photographs of the same pose),
    and no lookalikes."""
    t = r["parts"].get("target")
    ok = True
    if "edge_shift_px224_tool" in r:
        ok &= r["edge_shift_px224_tool"] <= max_px
    if t:
        ok &= t["iou448"] >= iou_t and t["shift_px224"] <= max_px
    ok &= r.get("lookalikes", 0) == 0
    return bool(ok)


def flicker(ck, inputs, rep, cam, gen_size=1024):
    """Per clip: the repaint's mean absolute change between consecutive frames (0-255) on pixels the render kept."""
    out = {}
    for clip in sorted((inputs / "clips").glob("ep*")):
        frames = sorted(clip.glob("t*"))
        d_rep, d_sim, cos = [], [], []
        prev = None
        for fd in frames:
            rp = rep / fd.relative_to(inputs) / f"{cam}_448.png"
            if not rp.exists():
                prev = None
                continue
            sim = np.asarray(Image.open(fd / f"rgb_{cam}_448.png").convert("RGB"), np.float32)
            seg = np.array(Image.open(fd / f"seg_{cam}_448.png"))
            r = np.asarray(Image.open(rp).convert("RGB"), np.float32)
            f = ck.dino_feats(Image.fromarray(r.astype(np.uint8)))
            if prev is not None:
                ps, pr, pseg, pf = prev
                still = (np.abs(sim - ps).max(-1) < 2) & (seg <= 1) & (pseg <= 1)
                if still.sum() > 100:
                    d_rep.append(float(np.abs(r - pr).mean(-1)[still].mean()))
                    d_sim.append(float(np.abs(sim - ps).mean(-1)[still].mean()))
                    cos.append(float((f * pf).sum(-1).mean()))
            prev = (sim, r, seg, f)
        if d_rep:
            out[clip.name] = dict(
                pairs=len(d_rep), flicker=float(np.mean(d_rep)), sim=float(np.mean(d_sim)), dino_cos=float(np.mean(cos))
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--repaints", nargs="+", required=True)
    ap.add_argument("--iou", type=float, nargs=2, default=[0.85, 0.75], help="tool, target IoU at 448")
    ap.add_argument("--max_px", type=float, default=1.5, help="largest shift at 224 accepted (a 2 px shift fails)")
    ap.add_argument("--rescore", action="store_true", help="only the verdicts again, from each check.json's rows")
    ap.add_argument("--gen_size", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--set", default="frames", help="frames, or clips (a video generator's repaints)")
    args = ap.parse_args()
    inputs = Path(args.inputs)
    if args.rescore:
        for rep in map(Path, args.repaints):
            d = json.loads((rep / "check.json").read_text())
            for r in d["rows"]:
                r["accepted"] = accepted(r, *args.iou, args.max_px)
            d["summary"] = summarize(d["rows"]) | dict(flicker=d["summary"].get("flicker", {}))
            (rep / "check.json").write_text(json.dumps(d, indent=1))
            print(rep.name, {c: round(d["summary"][c]["accepted"], 2) for c in ("front", "wrist", "all")})
        return
    ck = Checker(args.device)
    for rep in map(Path, args.repaints):
        rows = []
        for meta_path in sorted(rep.glob(f"{args.set}/**/front.json")):
            rd = meta_path.parent
            fd = inputs / rd.relative_to(rep)
            for cam in ("front", "wrist"):
                if not (rd / f"{cam}_{args.gen_size}.png").exists():
                    continue
                r = check_frame(ck, fd, rd, cam, args.gen_size)
                r.update(frame=str(rd.relative_to(rep)), cam=cam)
                r["accepted"] = accepted(r, *args.iou, args.max_px)
                rows.append(r)
        fl = {cam: flicker(ck, inputs, rep, cam, args.gen_size) for cam in ("front", "wrist")}
        summary = summarize(rows)
        summary["flicker"] = fl
        (rep / "check.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))
        print(rep.name, json.dumps(summary, indent=1))


def summarize(rows):
    s = dict(images=len(rows))
    for cam in ("front", "wrist", "all"):
        rr = [r for r in rows if cam == "all" or r["cam"] == cam]
        if not rr:
            continue
        d = dict(n=len(rr), accepted=float(np.mean([r["accepted"] for r in rr])))
        for p in PARTS:
            pr = [r["parts"][p] for r in rr if p in r["parts"]]
            if pr:
                for k in ("iou448", "iou224", "iou448_truth", "iou448_sam_on_sim", "shift_px224"):
                    d[f"{p}_{k}_median"] = float(np.median([x[k] for x in pr]))
        d["lookalikes_any"] = float(np.mean([r.get("lookalikes", 0) > 0 for r in rr]))
        for k in ("edge_shift_px224_tool", "edge_shift_px224_target", "edge_corr_tool", "edge_corr_target",
                  "target_colour_de"):
            v = [r[k] for r in rr if k in r]
            if v:
                d[f"{k}_median"] = float(np.median(v))
                if "shift" in k:
                    d[f"{k}_p90"] = float(np.percentile(v, 90))
        for k in ("grip_to_target_err_px224", "dino_cos_target", "dino_cos_tool", "dino_cos_all", "photo_prob", "photo_prob_sim"):
            v = [r[k] for r in rr if k in r]
            if v:
                d[f"{k}_median"] = float(np.median(v))
        s[cam] = d
    return s


if __name__ == "__main__":
    main()
