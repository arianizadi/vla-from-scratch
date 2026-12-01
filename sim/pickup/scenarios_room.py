"""`room`: the episode's scene drawn into a generated room (photo_rooms.py, photo_splat.py), live.

Every camera image is the simulator's arm, gripper and objects over a Gaussian splat of a generated real-looking
workspace, drawn from that camera's pose, with a depth test and the shadows the simulator casts on its bench carried
onto the room's bench (photo_splat.composite_arrays). The physics is the simulator's; only the pixels change. Rooms
come from the folder named by PICKUP_ROOMS (each room a subfolder with splat_sim.pt); rooms named in
PICKUP_ROOMS_TEST (comma-separated; by default the ones numbered 4 and up) are the held-out half (`room/test`).
Needs torch and gsplat (the 3D environment), so it is registered only when PICKUP_ROOMS is set.

  PICKUP_ROOMS=<rooms> python -m sim.pickup.eval --task pick_target --scenario room/test ...
"""

import os
from pathlib import Path

import mujoco
import numpy as np

from .scenarios import SCENARIOS, Scenario

FG = (2, 3, 4, 5, 6)  # photo_inputs.CLASSES: arm, gripper, target, other objects, hand


def _rooms():
    root = Path(os.environ.get("PICKUP_ROOMS", ""))
    names = tuple(sorted(p.parent.name for p in root.glob("room*/splat_sim.pt"))) if root.name else ()
    test = os.environ.get("PICKUP_ROOMS_TEST")
    held = set(test.split(",")) if test else {n for n in names if int(n[4:]) >= 4}
    return root, names, tuple(n for n in names if n not in held), tuple(n for n in names if n in held)


ROOT, NAMES, TRAIN, TEST = _rooms()


class Room(Scenario):
    name, catalogue = "room", "R1"
    modes = NAMES
    splits = {"train": TRAIN, "test": TEST}
    needs_plant = False
    priority = 10  # after every other look (lighting, camera moves) has drawn the simulator's image

    def init(self, env):
        self.splats = {}
        self.renderer = None
        self.points_depth = {}  # camera -> the depth of what the last composite drew (photo_splat.merged_depth)

    def draw(self, env, rng, mode):
        import torch

        if mode not in self.splats:
            self.splats[mode] = torch.load(ROOT / mode / "splat_sim.pt")
        self.room = mode
        from .photo_inputs import _classes

        self.geom_class = _classes(env.model, env)
        return dict(room=mode)

    def image(self, env, camera, img):
        if not self.applied:
            return img
        from .photo_inputs import camera_T
        from .photo_splat import bench_pixels, composite_arrays, merged_depth, render

        m, d = env.model, env.data
        size = img.shape[0]
        if self.renderer is None or self.renderer.height != size:
            self.renderer = mujoco.Renderer(m, size, size)
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(d, camera=camera)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=camera)
        ids = r.render().copy()
        r.disable_segmentation_rendering()
        seg = np.zeros(ids.shape[:2], np.uint8)
        geom = (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (ids[..., 0] >= 0)
        seg[geom] = self.geom_class[ids[..., 0][geom]]
        alpha = m.geom_rgba[:, 3].copy()
        m.geom_rgba[np.isin(self.geom_class, FG), 3] = 0.0
        r.update_scene(d, camera=camera)
        bare = r.render().copy()
        m.geom_rgba[:, 3] = alpha
        sim, T, fovy = self.splats[self.room], camera_T(m, d, camera), float(m.cam_fovy[m.camera(camera).id])
        bg, bg_depth = render(sim, T, fovy, size)
        bench = bench_pixels(sim, seg, depth, T, fovy) if "bench_tex" in sim else None
        self.points_depth[camera] = merged_depth(seg, depth, bg_depth)  # env.get_obs lifts its patches from it
        return composite_arrays(img, bare, seg, depth, bg, bg_depth, bench)


def register():
    if NAMES:
        SCENARIOS[Room.name] = Room
