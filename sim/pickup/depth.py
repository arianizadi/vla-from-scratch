"""Depth-lifted image patches: each patch of a camera image as a 3D point in the robot's base frame.

For the policy with 4D rotary positions (vla_foundry/models/rope4d.py; after "An Empirical Study on What Matters for
Viewpoint-Generalizable Policies in Visual Imitation Learning", arXiv 2609.32762): the frozen encoder's patch tokens
keep their features and get a position in space, the point the patch's centre pixel sees, from the rendered depth and
the camera's pose and field of view (its intrinsics and extrinsics, both known in simulation; a real robot would use its
calibration). The world frame here is the robot's base frame (robot.py).

A camera image of S x S pixels has GRID x GRID patches (DINOv2's 14-pixel patches at 224 pixels: 16 x 16), in rows from
the top of the image, as the encoder's tokens come. A point is (x, y, z, valid): valid is 0 where the depth is not
there (nothing within FAR), and the point is then (0, 0, 0). Real depth has holes; the policy is trained with more of
them, drawn at random (rope4d.depth_holes).

MuJoCo's depth is planar (the distance along the camera's viewing axis); a camera looks along its -z axis with +y up,
and pixel rows grow downward.
"""

import mujoco
import numpy as np

GRID = 16
FAR = 3.0  # metres: depth beyond this (or none) is not valid


class PatchPoints:
    """points(data, camera) -> [GRID * GRID, 4] float32 (x, y, z, valid) for one camera of a model."""

    def __init__(self, model: mujoco.MjModel, size: int = 224, grid: int = GRID):
        if size % grid:
            raise ValueError(f"{size}-pixel images do not split into {grid} x {grid} patches")
        self.model, self.size, self.grid = model, size, grid
        self.renderer = mujoco.Renderer(model, size, size)
        self.renderer.enable_depth_rendering()
        step = size // grid
        self.pixels = np.arange(grid) * step + step // 2  # the patch's centre pixel, in each direction

    def focal(self, camera: str) -> float:
        """Pixels: the focal length of a camera of the model at this image size (from its vertical field of view)."""
        fovy = np.radians(self.model.cam_fovy[self.model.camera(camera).id])
        return 0.5 * self.size / np.tan(0.5 * fovy)

    def depth(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        self.renderer.update_scene(data, camera=camera)
        return self.renderer.render().copy()

    def lift_pixels(self, data: mujoco.MjData, camera: str, depth: np.ndarray, rows, cols) -> np.ndarray:
        """World points [n, 4] (x, y, z, valid) that pixels (rows from the top, columns from the left) of a depth
        image [S, S] (metres, planar) see."""
        rows, cols = np.asarray(rows).reshape(-1), np.asarray(cols).reshape(-1)
        cam = self.model.camera(camera).id
        d = depth[rows, cols]
        f, c = self.focal(camera), 0.5 * self.size
        u, v = cols + 0.5, rows + 0.5  # the pixels' centres in image coordinates
        local = np.stack([(u - c) / f * d, -(v - c) / f * d, -d], axis=-1)  # camera frame
        R, p = data.cam_xmat[cam].reshape(3, 3), data.cam_xpos[cam]
        world = local @ R.T + p
        valid = (d > 0) & (d < FAR) & np.isfinite(d)
        out = np.zeros((len(d), 4), dtype=np.float32)
        out[valid, :3] = world[valid]
        out[:, 3] = valid
        return out

    def lift(self, data: mujoco.MjData, camera: str, depth: np.ndarray) -> np.ndarray:
        """The patch points (each patch's centre pixel) from a depth image [S, S] (metres, planar)."""
        rows, cols = np.meshgrid(self.pixels, self.pixels, indexing="ij")
        return self.lift_pixels(data, camera, depth, rows, cols)

    def __call__(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return self.lift(data, camera, self.depth(data, camera))

    def project(self, data: mujoco.MjData, camera: str, point) -> tuple[float, float, float]:
        """The image coordinates (u, v) and depth of a world point: the inverse of lift (for tests and checks)."""
        cam = self.model.camera(camera).id
        R, p = data.cam_xmat[cam].reshape(3, 3), data.cam_xpos[cam]
        x, y, z = R.T @ (np.asarray(point, dtype=float) - p)
        f, c = self.focal(camera), 0.5 * self.size
        return c + f * x / -z, c - f * y / -z, -z

    def close(self):
        self.renderer.close()


def point_columns(cameras=("front", "wrist")) -> tuple[str, ...]:
    """The dataset columns of the patch points: points_<camera>, one per frame, GRID * GRID * 4 numbers."""
    return tuple(f"points_{c}" for c in cameras)
