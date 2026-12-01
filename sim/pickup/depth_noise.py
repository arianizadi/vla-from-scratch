"""A stereo depth camera's errors, applied to the simulator's perfect depth before it is lifted to patch points.

The policy with 4D positions (depth.py, rope4d.py) reads where its patches are from depth. The simulator's depth is
exact; the real wrist and front cameras are passive stereo cameras (an OAK-D S2: two global-shutter mono cameras 7.5 cm
apart), whose depth is not. This model draws the errors such a camera makes, one depth image at a time, from settings
grounded in published characteristics (sources at the end); every setting scales with one `level` (0: exact depth;
1: the camera as specified, in good conditions; 2 and more: worse), and each can be set on its own.

  1. Axial noise that grows with distance squared. Stereo measures disparity d = f B / z (f the focal length in pixels,
     B the baseline); an error of sigma_d pixels in d is an error of z^2 sigma_d / (f B) in depth. The disparity is
     also quantised to the matcher's sub-pixel step (3 fractional bits by default: 1/8 pixel).
  2. Too close: below the minimum depth (f B / the largest disparity searched) there is no depth at all. For the
     OAK-D S2 that is about 70 cm at 800P, 35 cm at 400P or with extended disparity, and 20 cm with both (the mono
     cameras' focus limit). The wrist camera at a grip sees the object from well inside that.
  3. Edges: the left-right consistency check drops pixels where the depth jumps (one view sees what the other cannot);
     of those kept, some are "flying pixels", a mix of the near and the far depth.
  4. Holes on surfaces stereo cannot match: the dark, shiny gripper jaws and the arm's metal, and the plain,
     texture-less bench. Drawn as blobs (a coarse random field thresholded), a share of each surface's pixels.
  5. Temporal flicker: every frame some pixels drop out at random and the whole image's scale jitters slightly
     (a static scene's depth changes from frame to frame).
  6. A calibration error: per episode, a small rotation and shift of the camera's pose as used for lifting (the
     extrinsics a real robot calibrates), so every point is off by the same rigid motion.

Usage: DepthNoise(level, seed) per environment; reset(seed) at every episode (draws the calibration error);
apply(depth, seg_bodies, body_class) -> the noisy depth (0 where invalid); extrinsic() -> (dR, dp) for the lift.

Sources: Luxonis, "Configuring Stereo Depth" (depth = f_x B / disparity; f_x about 441 px at 400P and 883 px at
800P; MinZ = f_x B / max disparity: 70, 35 and 19.6 cm; sub-pixel 3 to 5 fractional bits; left-right check) and
"Depth Accuracy" (median device under 2% absolute error below 4 m; about +-1.5 cm at 70 cm) at docs.luxonis.com;
K. Khoshelham and S. O. Elberink, "Accuracy and Resolution of Kinect Depth Data for Indoor Mapping Applications",
Sensors 2012 (depth error of a disparity camera grows with distance squared); C. V. Nguyen, S. Izadi and D. Lovell,
"Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking", 3DIMPVT 2012 (axial noise quadratic in
distance, lateral noise and dropout at edges); A. Handa et al., "A Benchmark for RGB-D Visual Odometry, 3D
Reconstruction and SLAM", ICRA 2014 (ICL-NUIM: noise applied in disparity, lateral jitter, edge dropout).
"""

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class DepthNoiseConfig:
    """Settings at level 1 (the camera as specified). Distances in metres, angles in radians, shares in 0..1."""

    focal_px: float = 441.25  # the matcher's focal length (400P: what the camera streams for depth at speed)
    baseline: float = 0.075
    sigma_disparity: float = 0.5  # pixels: 1.5% at 70 cm, inside the specified 2%
    subpixel_bits: int = 3
    min_depth: float = 0.20  # extended disparity at 400P
    max_depth: float = 3.0
    edge_jump: float = 0.03  # a neighbour this much nearer or farther (times z) is an edge
    edge_drop: float = 0.6  # share of edge pixels the left-right check drops
    edge_flying: float = 0.5  # share of the edge pixels kept that fly (a mix of the two depths)
    # share of each surface's pixels lost to holes: the dark, shiny jaws, the arm's metal, the plain bench
    holes: dict = field(default_factory=lambda: {"gripper": 0.5, "arm": 0.25, "table": 0.15})
    hole_cell: int = 12  # pixels: the size of the coarse field the blobs are drawn from
    flicker: float = 0.02  # share of pixels dropped at random each frame
    scale_jitter: float = 0.002  # per frame, the whole image's depth scaled by 1 + N(0, this)
    calib_rot: float = np.radians(0.5)  # per episode, the camera's rotation error (each axis)
    calib_shift: float = 0.002  # per episode, the camera's position error (each axis)

    def at(self, level: float) -> "DepthNoiseConfig":
        """The settings at `level`: the errors scaled (shares capped at 0.95), the minimum depth scaled up from
        level 1 (35 cm at level 1.75: no extended disparity), nothing at level 0."""
        if level <= 0:
            off = dict(sigma_disparity=0.0, subpixel_bits=-1, min_depth=0.0, edge_drop=0.0, edge_flying=0.0, holes={})
            return replace(self, **off, flicker=0.0, scale_jitter=0.0, calib_rot=0.0, calib_shift=0.0)
        s = float(level)
        cap = lambda x: min(0.95, x * s)  # noqa: E731
        return replace(
            self,
            sigma_disparity=self.sigma_disparity * s,
            min_depth=self.min_depth * max(1.0, s) if s >= 1 else self.min_depth * s,
            edge_drop=cap(self.edge_drop),
            edge_flying=cap(self.edge_flying),
            holes={k: cap(v) for k, v in self.holes.items()},
            flicker=cap(self.flicker),
            scale_jitter=self.scale_jitter * s,
            calib_rot=self.calib_rot * s,
            calib_shift=self.calib_shift * s,
        )


def body_classes(model) -> dict:
    """Body id -> surface class ('gripper', 'arm', 'table') of a scene, by body and geom names; others unclassed."""
    import mujoco

    out = {}
    for b in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if any(k in name for k in ("jaw", "finger", "gripper", "pad")):
            out[b] = "gripper"
        elif name.startswith("link") or name == "base_link":
            out[b] = "arm"
    return out


def geom_classes(model) -> dict:
    """Geom id -> 'table' for the bench and table tops (by geom name); the rest from their bodies (body_classes)."""
    import mujoco

    bodies = body_classes(model)
    out = {}
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "table" in name or "bench" in name:
            out[g] = "table"
        elif model.geom_bodyid[g] in bodies:
            out[g] = bodies[model.geom_bodyid[g]]
    return out


class DepthNoise:
    def __init__(self, level: float = 1.0, seed: int = 0, config: DepthNoiseConfig | None = None):
        self.base = config or DepthNoiseConfig()
        self.level = float(level)
        self.cfg = self.base.at(self.level)
        self.reset(seed)

    def reset(self, seed: int, level: float | None = None):
        """A new episode: a new random stream and calibration error (and, if given, another level)."""
        if level is not None:
            self.level = float(level)
            self.cfg = self.base.at(self.level)
        self.rng = np.random.default_rng([int(seed), 6113])
        self.calib = {}  # camera -> (rotation matrix, shift), drawn when the camera is first lifted

    def extrinsic(self, camera: str):
        """(dR, dp): the episode's calibration error of `camera` (the lift uses R dR and p + dp)."""
        if camera not in self.calib:
            c = self.cfg
            w = self.rng.normal(0, c.calib_rot, 3) if c.calib_rot > 0 else np.zeros(3)
            self.calib[camera] = (
                _rotvec(w),
                self.rng.normal(0, c.calib_shift, 3) if c.calib_shift > 0 else np.zeros(3),
            )
        return self.calib[camera]

    def apply(self, depth: np.ndarray, classes: np.ndarray | None = None) -> np.ndarray:
        """depth [H, W] (metres, planar; 0 or >= max for nothing) and, optionally, each pixel's surface class index
        map [H, W] (str array or None) -> the noisy depth, 0 where invalid."""
        c, rng = self.cfg, self.rng
        z = depth.astype(np.float64).copy()
        valid = (z > 0) & np.isfinite(z) & (z < c.max_depth)
        if self.level <= 0:
            return np.where(valid, z, 0.0).astype(np.float32)
        H, W = z.shape
        # 3. edges, from the exact depth: a neighbour that jumps by edge_jump * z
        zz = np.where(valid, z, c.max_depth)
        jump = np.zeros_like(zz, dtype=bool)
        near = np.zeros_like(zz)
        far = np.zeros_like(zz)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            nb = np.roll(zz, (dy, dx), axis=(0, 1))
            j = np.abs(nb - zz) > c.edge_jump * np.minimum(nb, zz)
            jump |= j
            near = np.where(j, np.minimum(nb, zz), near)
            far = np.where(j, np.maximum(nb, zz), far)
        edge_draw = rng.random((H, W))
        dropped = jump & (edge_draw < c.edge_drop)
        flying = jump & ~dropped & (rng.random((H, W)) < c.edge_flying)
        z = np.where(flying, near + rng.random((H, W)) * (far - near), z)
        valid &= ~dropped
        # 1. axial noise in disparity, quantised to the sub-pixel step
        fB = c.focal_px * c.baseline
        d = fB / np.maximum(z, 1e-6)
        if c.sigma_disparity > 0:
            d = d + rng.normal(0, c.sigma_disparity, (H, W))
        if c.subpixel_bits >= 0:
            q = 2.0**c.subpixel_bits
            d = np.round(d * q) / q
        z = fB / np.maximum(d, 1e-6)
        valid &= d > 0
        # 5. flicker: the scale of this frame, pixels dropped at random
        z = z * (1 + rng.normal(0, c.scale_jitter)) if c.scale_jitter > 0 else z
        valid &= rng.random((H, W)) >= c.flicker
        # 4. holes on surfaces stereo cannot match: blobs of a coarse random field
        if classes is not None and c.holes:
            field_ = _blobs(rng, H, W, c.hole_cell)
            for name, share in c.holes.items():
                on = classes == name
                if share > 0 and on.any():
                    valid &= ~(on & (field_ < share))
        # 2. too close or too far
        valid &= (z >= c.min_depth) & (z < c.max_depth)
        return np.where(valid, z, 0.0).astype(np.float32)


def _blobs(rng, H, W, cell):
    """A smooth random field over [H, W] with values uniform in 0..1 (rank-transformed bilinear upsampling of a coarse
    grid of uniform draws): thresholding it at s marks blobs covering about s of the image."""
    gh, gw = H // cell + 2, W // cell + 2
    g = rng.random((gh, gw))
    ys = np.linspace(0, gh - 1.001, H)
    xs = np.linspace(0, gw - 1.001, W)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a = g[y0][:, x0] * (1 - fx) + g[y0][:, x0 + 1] * fx
    b = g[y0 + 1][:, x0] * (1 - fx) + g[y0 + 1][:, x0 + 1] * fx
    v = a * (1 - fy) + b * fy
    ranks = v.ravel().argsort().argsort().reshape(H, W)
    return (ranks + 0.5) / ranks.size


def _rotvec(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
