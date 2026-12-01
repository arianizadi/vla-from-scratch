"""A generated room as a Gaussian splat in the simulator's frame, and the simulator's frames drawn into it.

Runs in the 3D environment (MapAnything, gsplat). For a room of photo_rooms.py with its seed and videos:

  recon      the seed and every `--stride`th frame of each camera-path video through MapAnything (metric depth, camera
             poses, intrinsics; the seed's camera is the world), then a splat fitted to those views: one Gaussian per
             confident point to start, then means, scales, rotations, opacities and colours by photometric L1.
  register   the splat moved into the simulator's frame: the seed's camera is the front camera (photo_rooms meta
             front_T), and the scale is the median ratio of the simulator's depth to the splat's on the bench's pixels
             of the seed view.
  composite  photo_inputs.py's frames (drawn with camera poses and the scene without the arm and the objects): the
             splat from each camera's pose (RGB and depth), the simulator's arm, gripper and objects over it where nearer
             (a depth test), their shadows carried onto the bench as the ratio of the simulator's bench with and
             without them.

  python sim/pickup/photo_splat.py recon --room <rooms>/room00 --seed <repaints>/room00/front_1024.png
  python sim/pickup/photo_splat.py register --room <rooms>/room00
  python sim/pickup/photo_splat.py composite --room <rooms>/room00 --inputs <inputs> --out <dir>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

FG = (2, 3, 4, 5, 6)  # photo_inputs.CLASSES: arm, gripper, target, other objects, hand


def video_frames(path, stride, offset=0):
    """Every `stride`th frame of a video from `offset` (the first frame, the seed's view, left out when offset is 0)."""
    import av

    with av.open(str(path)) as c:
        frames = [f.to_image() for f in c.decode(video=0)]
    return [f for i, f in enumerate(frames) if i % stride == offset and i > 0]


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def mat_to_quat(R):
    import scipy.spatial.transform as st

    x, y, z, w = st.Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


def recon(room, seed, stride=4, iters=3000, max_points=600_000, size=518):
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    dev = "cuda"
    paths = [seed]
    tmp = room / "_views"
    tmp.mkdir(exist_ok=True)
    k, held = 0, []
    for vid in sorted(room.glob("video_*/*.mp4")):
        for im in video_frames(vid, stride):
            p = tmp / f"v{k:03d}.png"
            im.save(p)
            paths.append(p)
            k += 1
    for vid in sorted(room.glob("video_*/*.mp4")):  # held out of the fit: the frames between the fitted ones
        for im in video_frames(vid, stride, stride // 2):
            p = tmp / f"h{k:03d}.png"
            im.save(p)
            held.append(len(paths))
            paths.append(p)
            k += 1
    t0 = time.time()
    model = MapAnything.from_pretrained(str(MAPANYTHING)).to(dev).eval()
    views = load_images([str(p) for p in paths])
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16", apply_mask=True,
                            mask_edges=True)
    t_ma = time.time() - t0
    imgs, poses, Ks, pts, cols, confs = [], [], [], [], [], []
    for v, p in zip(views, preds, strict=True):
        img = p.get("img_no_norm")
        img = img[0] if img is not None else (v["img"][0].permute(1, 2, 0) * 0.5 + 0.5)
        img = img.float().clamp(0, 1).to(dev)
        imgs.append(img)
        poses.append(p["camera_poses"][0].float().to(dev))
        Ks.append(p["intrinsics"][0].float().to(dev))
        m = p["mask"][0].bool().squeeze(-1).to(dev) if "mask" in p else torch.ones(img.shape[:2], dtype=bool, device=dev)
        pts.append(p["pts3d"][0].float().to(dev)[m])
        cols.append(img[m])
        confs.append(p["conf"][0].float().to(dev)[m] if "conf" in p else torch.ones(int(m.sum()), device=dev))
    del model
    torch.cuda.empty_cache()
    fitted = [i for i in range(len(paths)) if i not in held]
    ev_imgs, ev_poses, ev_Ks = [imgs[i] for i in held], [poses[i] for i in held], [Ks[i] for i in held]
    imgs, poses, Ks = [imgs[i] for i in fitted], [poses[i] for i in fitted], [Ks[i] for i in fitted]
    pts, cols, confs = [pts[i] for i in fitted], [cols[i] for i in fitted], [confs[i] for i in fitted]
    P, C, W = torch.cat(pts), torch.cat(cols), torch.cat(confs)
    if len(P) > max_points:
        keep = torch.multinomial(W / W.sum(), max_points, replacement=False)
        P, C = P[keep], C[keep]
    splat = fit(P, C, imgs, poses, Ks, iters)
    psnr = heldout_psnr(splat, ev_imgs, ev_poses, ev_Ks)
    H, Wd = imgs[0].shape[:2]
    torch.save(
        dict(
            splat={k: v.detach().cpu() for k, v in splat.items()},
            poses=torch.stack(poses).cpu(),
            Ks=torch.stack(Ks).cpu(),
            size=(H, Wd),
            seed_depth=preds[0]["depth_z"][0].float().squeeze(-1).cpu(),
        ),
        room / "splat.pt",
    )
    (room / "recon.json").write_text(
        json.dumps(
            dict(
                views=len(fitted),
                heldout_views=len(held),
                heldout_psnr=psnr,
                points=len(P),
                mapanything_s=round(t_ma, 1),
                total_s=round(time.time() - t0, 1),
            )
        )
    )
    print(f"[splat] {room.name}: {len(fitted)} views, held-out PSNR {psnr:.2f} dB on {len(held)}, {len(P)} points, "
          f"{time.time() - t0:.0f} s")


def heldout_psnr(params, imgs, poses, Ks):
    """PSNR (dB) of the fitted splat on frames left out of the fit, at MapAnything's poses for them."""
    from gsplat import rasterization

    if not imgs:
        return float("nan")
    H, W = imgs[0].shape[:2]
    out = []
    with torch.no_grad():
        for img, pose, K in zip(imgs, poses, Ks, strict=True):
            r, _, _ = rasterization(
                params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                torch.sigmoid(params["opacities"]), torch.sigmoid(params["colors"]),
                torch.linalg.inv(pose)[None], K[None], W, H, packed=False,
            )
            mse = float(((r[0].clamp(0, 1) - img) ** 2).mean())
            out.append(10 * np.log10(1 / max(mse, 1e-10)))
    return float(np.mean(out))


def fit(P, C, imgs, poses, Ks, iters):
    from gsplat import rasterization

    dev = P.device
    n = len(P)
    with torch.no_grad():  # initial scale: the distance to the nearest of a sample of other points
        sample = P[torch.randperm(n, device=dev)[: min(n, 20000)]]
        d = torch.cdist(P[: min(n, 200000)], sample).topk(4, largest=False).values[:, 1:].mean(-1)
        s0 = torch.full((n,), float(d.median()), device=dev)
    params = dict(
        means=P.clone().requires_grad_(),
        scales=torch.log(s0)[:, None].repeat(1, 3).requires_grad_(),
        quats=torch.tensor([1.0, 0, 0, 0], device=dev).repeat(n, 1).requires_grad_(),
        opacities=torch.logit(torch.full((n,), 0.5, device=dev)).requires_grad_(),
        colors=torch.logit(C.clamp(0.02, 0.98)).requires_grad_(),
    )
    lrs = dict(means=1.6e-4, scales=5e-3, quats=1e-3, opacities=5e-2, colors=2.5e-3 * 10)
    opt = torch.optim.Adam([dict(params=[v], lr=lrs[k]) for k, v in params.items()], eps=1e-15)
    viewmats = torch.linalg.inv(torch.stack(poses))
    Ks = torch.stack(Ks)
    H, W = imgs[0].shape[:2]
    target = torch.stack(imgs)
    for it in range(iters):
        i = torch.randint(len(imgs), (1,)).item()
        out, _, _ = rasterization(
            params["means"],
            F.normalize(params["quats"], dim=-1),
            torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]),
            torch.sigmoid(params["colors"]),
            viewmats[i : i + 1],
            Ks[i : i + 1],
            W,
            H,
            packed=False,
        )
        loss = (out[0] - target[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 500 == 0:
            print(f"[splat] fit {it}/{iters} L1 {loss.item():.4f}", flush=True)
    return params


TEX_MM = 0.5  # the bench texture's texel, mm
BENCH = (-0.05, 0.75, -0.6, 0.6)  # the bench top's extent in the simulator's frame (env: table box at x 0.35, y 0), m


def bench_texture(seed, front_T, fovy, sim_depth):
    """The bench top as a texture in the simulator's frame (z = 0, TEX_MM per texel over BENCH): each texel projected
    into the seed (the front camera's view) and sampled where the simulator's depth there is the bench top's.
    Returns (RGB 0-1, valid mask)."""
    import cv2

    x0, x1, y0, y1 = BENCH
    nx, ny = int((x1 - x0) * 1000 / TEX_MM), int((y1 - y0) * 1000 / TEX_MM)
    xs = (x0 + (np.arange(nx, dtype=np.float32) + 0.5) * TEX_MM / 1000)[None, :]
    ys = (y0 + (np.arange(ny, dtype=np.float32) + 0.5) * TEX_MM / 1000)[:, None]
    M = np.linalg.inv(np.asarray(front_T, np.float64)).astype(np.float32)  # camera-from-world; the texels at z = 0
    cx, cy, z = (M[i, 0] * xs + M[i, 1] * ys + M[i, 3] for i in range(3))  # [ny, nx] each, by broadcasting
    size = seed.shape[0]
    f = np.float32(0.5 * size / np.tan(np.radians(fovy) / 2))
    zs = np.maximum(z, np.float32(1e-6))
    u = f * cx / zs + np.float32(size / 2 - 0.5)
    v = f * cy / zs + np.float32(size / 2 - 0.5)
    tex = cv2.remap(seed.astype(np.float32) / 255, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    d = cv2.remap(sim_depth.astype(np.float32), u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (z > 0) & (u >= 0) & (u < size - 1) & (v >= 0) & (v < size - 1) & (np.abs(d - z) < 0.005)
    return tex, valid


def register(room, seed=None):
    """The splat in the simulator's frame (metres): rotate, scale and translate its Gaussians; and the bench texture
    from the seed (bench_texture), sharp where the splat is blurred (the wrist camera comes within centimetres)."""
    d = torch.load(room / "splat.pt")
    meta = json.loads((room / "meta.json").read_text())
    front = np.array(meta["front_T"])
    sim_depth = np.load(room / "depth_front_1024.npy").astype(np.float32)
    seg = np.array(Image.open(room / "seg_front_1024.png"))
    H, W = d["size"]
    ma = d["seed_depth"].numpy()
    sim_d = np.array(Image.fromarray(sim_depth).resize((W, H), Image.BILINEAR))
    bench = np.array(Image.fromarray((seg == 1).astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 0
    ok = bench & (ma > 0) & np.isfinite(ma)
    s = float(np.median(sim_d[ok] / ma[ok]))
    P0 = d["poses"][0].numpy()
    M = front @ np.diag([s, s, s, 1.0]) @ np.linalg.inv(P0)  # simulator-from-splat (a similarity)
    R = M[:3, :3] / s
    sp = d["splat"]
    means = (torch.from_numpy(M[:3, :3]).float() @ sp["means"].T).T + torch.from_numpy(M[:3, 3]).float()
    q = torch.from_numpy(mat_to_quat(R)).float()
    quats = quat_mul(q.expand_as(sp["quats"]), F.normalize(sp["quats"], dim=-1))
    sim = dict(means=means, quats=quats, scales=sp["scales"] + np.log(s), opacities=sp["opacities"], colors=sp["colors"])
    if seed is not None:
        tex, valid = bench_texture(np.asarray(Image.open(seed).convert("RGB")), front, meta["fovy"], sim_depth)
        sim["bench_tex"], sim["bench_valid"] = torch.from_numpy(tex).half(), torch.from_numpy(valid)
    torch.save(sim, room / "splat_sim.pt")
    (room / "register.json").write_text(json.dumps(dict(scale=s, bench_pixels=int(ok.sum()))))
    print(f"[splat] {room.name}: scale {s:.3f} from {int(ok.sum())} bench pixels")


def ready(sim, dev="cuda"):
    """The splat's activated parameters on the GPU and its bench texture as arrays, once (render and bench_pixels
    use them): converting them on every call moved 33 MB to the GPU and 23 million texels to float per image."""
    if "_gpu" not in sim:
        with torch.no_grad():
            sim["_gpu"] = (
                sim["means"].to(dev).float(),
                F.normalize(sim["quats"].to(dev).float(), dim=-1),
                torch.exp(sim["scales"].to(dev).float()),
                torch.sigmoid(sim["opacities"].to(dev).float()),
                torch.sigmoid(sim["colors"].to(dev).float()),
            )
        if "bench_tex" in sim:
            sim["_tex"] = (sim["bench_tex"].float().numpy(), sim["bench_valid"].numpy().astype(np.uint8))
    return sim


def render(sim, T, fovy, size, dev="cuda"):
    """The splat from world-from-camera T (OpenCV axes): RGB (0-1) and depth (m, inf where empty)."""
    from gsplat import rasterization

    means, quats, scales, opacities, colors = ready(sim, dev)["_gpu"]
    f = 0.5 * size / np.tan(np.radians(fovy) / 2)
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    view = torch.linalg.inv(torch.as_tensor(np.asarray(T), dtype=torch.float32, device=dev))[None]
    with torch.no_grad():
        out, alpha, _ = rasterization(
            means,
            quats,
            scales,
            opacities,
            colors,
            view,
            K,
            size,
            size,
            render_mode="RGB+ED",
            near_plane=0.01,
        )
    rgb = out[0, ..., :3].clamp(0, 1).cpu().numpy()
    depth = out[0, ..., 3].cpu().numpy()
    depth[alpha[0, ..., 0].cpu().numpy() < 0.5] = np.inf
    return rgb, depth


def bench_pixels(sim, seg, depth, T, fovy):
    """The bench texture where the simulator draws its bench top: each such pixel lifted to the simulator's frame by
    its depth and the camera's pose, sampled from the texture where it has one. Returns (RGB 0-1, mask)."""
    import cv2

    size = depth.shape[0]
    f = 0.5 * size / np.tan(np.radians(fovy) / 2)
    g = (np.arange(size, dtype=np.float32) + 0.5 - size / 2) / np.float32(f)
    cx, cy, cz = g[None, :] * depth, g[:, None] * depth, depth  # camera coordinates (OpenCV), [size, size] each
    T = np.asarray(T, np.float32)
    w = [T[i, 0] * cx + T[i, 1] * cy + T[i, 2] * cz + T[i, 3] for i in range(3)]  # world x, y, z
    x0, _, y0, _ = BENCH
    tu = ((w[0] - x0) * 1000 / TEX_MM - 0.5).astype(np.float32)
    tv = ((w[1] - y0) * 1000 / TEX_MM - 0.5).astype(np.float32)
    tex, valid = ready(sim)["_tex"]
    col = cv2.remap(tex, tu, tv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ok = cv2.remap(valid, tu, tv, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return col, ok & (seg == 1) & (np.abs(w[2]) < 0.004)


def merged_depth(seg, depth, bg_depth):
    """The depth of what a composite draws, for depth-lifted patches (depth.PatchPoints.lift): the simulator's on the
    arm, gripper and objects and on the bench top (the bench texture lies on the simulator's bench plane), the
    registered splat's elsewhere (inf, a hole, where the splat does not cover the pixel)."""
    sim = np.isin(seg, FG) | (seg == 1)
    return np.where(sim, depth, bg_depth).astype(np.float32)


def composite_arrays(rgb, bare, seg, depth, bg, bg_depth, bench=None):
    """The simulator's arm, gripper and objects (`seg` in FG) over the room: on the simulator's bench top the bench
    texture where it has one (`bench`: bench_pixels' output), elsewhere the splat's image `bg`, the bench darkened by
    the ratio of the simulator's bench with and without them (their shadows). The foreground is always drawn: a depth
    test against the splat hid the objects (a room's surface millimetres above the simulator's bench) and, at the wrist
    camera, the splat's large Gaussians a few centimetres from the lens hid them too.
    rgb, bare: uint8; bg: 0-1; depths in metres. Returns uint8."""
    rgb = np.asarray(rgb, np.float32) / 255
    bare = np.asarray(bare, np.float32) / 255
    fg = np.isin(seg, FG)
    if bench is not None:
        col, ok = bench
        bg = np.where(ok[..., None], col, bg)
    lum = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)  # noqa: E731
    shade = np.clip(lum(rgb) / np.maximum(lum(bare), 1e-3), 0.25, 1.0)[..., None]
    out = np.where(fg[..., None], rgb, bg * np.where((seg == 1)[..., None], shade, 1.0))
    return (255 * np.clip(out, 0, 1)).astype(np.uint8)


def composite_frame(sim, fd, cam, size=448):
    meta = json.loads((fd / "meta.json").read_text())
    bg, bg_depth = render(sim, meta["cam_T"][cam], meta["fovy"][cam], size)
    rgb = np.asarray(Image.open(fd / f"rgb_{cam}_{size}.png").convert("RGB"))
    bare = np.asarray(Image.open(fd / f"bare_{cam}_{size}.png").convert("RGB"))
    seg = np.array(Image.open(fd / f"seg_{cam}_{size}.png"))
    depth = np.load(fd / f"depth_{cam}_{size}.npy").astype(np.float32)
    bench = bench_pixels(sim, seg, depth, meta["cam_T"][cam], meta["fovy"][cam]) if "bench_tex" in sim else None
    room_px = ~np.isin(seg, FG)  # the pixels the room draws
    covered = (np.isfinite(bg_depth) | (bench[1] if bench is not None else False)) & room_px
    cover = dict(
        covered=float(covered.sum() / max(room_px.sum(), 1)),  # by the bench texture or the splat (alpha >= 0.5)
        bench=float((bench[1] & room_px).sum() / max(room_px.sum(), 1)) if bench is not None else 0.0,
    )
    return composite_arrays(rgb, bare, seg, depth, bg, bg_depth, bench), (255 * bg).astype(np.uint8), cover


def composite(room, inputs, out, sets=("frames",)):
    sim = torch.load(room / "splat_sim.pt")
    n, t0 = 0, time.time()
    covers = {"front": [], "wrist": []}
    for s in sets:
        for meta in sorted(Path(inputs).glob(f"{s}/**/meta.json")):
            fd = meta.parent
            od = Path(out) / fd.relative_to(inputs)
            od.mkdir(parents=True, exist_ok=True)
            for cam in ("front", "wrist"):
                img, bg, cover = composite_frame(sim, fd, cam)
                covers[cam].append(cover)
                im = Image.fromarray(img)
                im.save(od / f"{cam}_448.png")
                im.resize((224, 224), Image.LANCZOS).save(od / f"{cam}_224.png")
                im.resize((1024, 1024), Image.LANCZOS).save(od / f"{cam}_1024.png")
                Image.fromarray(bg).save(od / f"{cam}_bg_448.png")
                (od / f"{cam}.json").write_text(json.dumps(dict(room=room.name)))
                n += 1
    summary = {
        cam: {k: float(np.mean([c[k] for c in v])) for k in ("covered", "bench")} for cam, v in covers.items() if v
    }
    (Path(out) / "coverage.json").write_text(json.dumps(summary, indent=1))
    print(f"[splat] {n} composites from {room.name}, {(time.time() - t0) / max(n, 1) * 1000:.0f} ms each; "
          f"room pixels covered (bench texture or splat): {json.dumps(summary)}")


def fly(room, out, size=448, fps=16):
    """A fly-through of the registered splat along the room's camera paths (photo_rooms.py, in the simulator's frame),
    there and back: what the 3D room looks like away from the views it was made from."""
    import imageio.v2 as imageio

    sim = torch.load(room / "splat_sim.pt")
    fovy = json.loads((room / "meta.json").read_text())["fovy"]
    frames = []
    for name in ("orbit_left", "orbit_right", "push_in"):
        p = room / f"path_{name}.npy"
        if p.exists():
            seq = list(np.load(p))
            for T in seq + seq[::-1]:
                rgb, _ = render(sim, T, fovy, size)
                frames.append((255 * rgb).astype(np.uint8))
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)
    print(f"[splat] fly-through of {room.name}: {len(frames)} frames -> {out}")


MAPANYTHING = Path("/models/map-anything-apache")


def main():
    global MAPANYTHING
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("recon", "register", "composite", "fly"))
    ap.add_argument("--room", required=True)
    ap.add_argument("--seed")
    ap.add_argument("--inputs")
    ap.add_argument("--out")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--mapanything", default=str(MAPANYTHING), help="MapAnything's weights (a local folder)")
    args = ap.parse_args()
    MAPANYTHING = Path(args.mapanything)
    room = Path(args.room)
    if args.stage == "recon":
        recon(room, Path(args.seed), args.stride, args.iters)
    elif args.stage == "register":
        register(room, Path(args.seed) if args.seed else None)
    elif args.stage == "fly":
        fly(room, Path(args.out))
    else:
        composite(room, args.inputs, args.out)


if __name__ == "__main__":
    main()
