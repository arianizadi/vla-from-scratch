"""Does a repaint keep the simulator's geometry? Measures every repainted frame against the simulator's own masks.

For each frame and camera (photo_inputs.py's masks, photo_repaint.py's repaints):

  - re-segmentation: SAM 2.1 (hiera-large) prompted on the repaint with each part's box from the simulator, widened by
    WIDEN of the image so that a part that moved is still inside it, and no point inside it; the same prompt on the
    simulator's own render gives SAM's own error (the ceiling). IoU against the simulator's mask, at 448 and 224, for the
    gripper (gripper base and jaws), the target object and the arm.
  - offsets: the centroid of each re-segmented part against the simulator mask's, and the gripper-to-target vector's
    error, in pixels at 224 (the policy's resolution).
  - DINOv2 (with registers, base, 448 px) patch features: cosine between the render's and the repaint's features on the
    target's and the gripper's patches (same place), and the shift (in patches) at which the repaint's features best
    match the render's target patches.
  - realism: CLIP ViT-B/32 zero-shot probability of "a photograph" against "a 3D render" (a coarse realism score; the
    simulator's renders score it too).

A repaint is accepted when the gripper's and the target's IoU at 448 reach --iou (default 0.8 / 0.7) and the gripper,
the target and the gripper-to-target vector each move less than --max_px pixels at 224.

  python -m sim.pickup.photo_check --inputs <inputs> --repaints <dir> [--repaints <dir2> ...] --out <dir>/check.json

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

PARTS = {"gripper": 3, "target": 4, "hand": 6, "arm": 2}
WIDEN = 0.03  # the prompt box widened by this fraction of the image each side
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
    def segment(self, img: Image.Image, boxes):
        """SAM masks (bool, image size) for a list of [x0, y0, x1, y1] boxes."""
        inputs = self.sam_proc(images=img, input_boxes=[boxes], return_tensors="pt").to(self.device)
        out = self.sam(**inputs, multimask_output=False)
        masks = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        return masks[:, 0].numpy().astype(bool)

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
    w = widen * mask.shape[0]
    return [
        float(max(0, xs.min() - w)),
        float(max(0, ys.min() - w)),
        float(min(mask.shape[1] - 1, xs.max() + w)),
        float(min(mask.shape[0] - 1, ys.max() + w)),
    ]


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
    truth = {p: seg == c for p, c in PARTS.items()}
    parts = [p for p in PARTS if truth[p].sum() >= 4]
    boxes = [box_of(truth[p], WIDEN) for p in parts]
    res = dict(parts={})
    if parts:
        on_rep = ck.segment(rep_img, boxes)
        on_sim = ck.segment(sim_img, boxes)
        scale = 224 / gen_size
        for p, mr, ms in zip(parts, on_rep, on_sim, strict=True):
            r = dict(px=int(truth[p].sum()))
            for s in (448, 224):
                t = down(truth[p], s)
                r[f"iou{s}"] = iou(down(mr, s), t)
                r[f"iou{s}_sam_on_sim"] = iou(down(ms, s), t)
            ct, cr = centroid(truth[p]), centroid(mr)
            r["shift_px224"] = float(np.linalg.norm(cr - ct) * scale) if cr is not None else float("inf")
            r["_c_true"], r["_c_rep"] = (ct * scale).tolist(), (cr * scale).tolist() if cr is not None else None
            res["parts"][p] = r
        g, t = res["parts"].get("gripper"), res["parts"].get("target")
        if g and t and g["_c_rep"] and t["_c_rep"]:
            v_true = np.subtract(t["_c_true"], g["_c_true"])
            v_rep = np.subtract(t["_c_rep"], g["_c_rep"])
            res["grip_to_target_err_px224"] = float(np.linalg.norm(v_rep - v_true))
    # DINOv2 patch features on the target's and the gripper's patches
    fs, fr = ck.dino_feats(sim_img), ck.dino_feats(rep_img)
    for p in ("target", "gripper"):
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


def accepted(r, iou_g, iou_t, max_px):
    g, t = r["parts"].get("gripper"), r["parts"].get("target")
    ok = True
    if g:
        ok &= g["iou448"] >= iou_g and g["shift_px224"] <= max_px
    if t:
        ok &= t["iou448"] >= iou_t and t["shift_px224"] <= max_px
    if "grip_to_target_err_px224" in r:
        ok &= r["grip_to_target_err_px224"] <= max_px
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
    ap.add_argument("--iou", type=float, nargs=2, default=[0.8, 0.7], help="gripper, target IoU at 448")
    ap.add_argument("--max_px", type=float, default=2.0, help="largest shift at 224 accepted")
    ap.add_argument("--gen_size", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    inputs = Path(args.inputs)
    ck = Checker(args.device)
    for rep in map(Path, args.repaints):
        rows = []
        for meta_path in sorted(rep.glob("frames/**/front.json")):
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
                for k in ("iou448", "iou224", "iou448_sam_on_sim", "shift_px224"):
                    d[f"{p}_{k}_median"] = float(np.median([x[k] for x in pr]))
        for k in ("grip_to_target_err_px224", "dino_cos_target", "dino_cos_gripper", "dino_cos_all", "photo_prob", "photo_prob_sim"):
            v = [r[k] for r in rr if k in r]
            if v:
                d[f"{k}_median"] = float(np.median(v))
        s[cam] = d
    return s


if __name__ == "__main__":
    main()
