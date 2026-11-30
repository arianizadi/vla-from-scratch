"""Closed-loop evaluation with path tracing in the loop: eval.py unchanged, the environment's camera images drawn by
Blender Cycles (blender_scene.py --serve) instead of MuJoCo's rasteriser.

The environment's get_obs is replaced: it records the scene's poses (export.EpisodeRecorder) and hands back images
that are path-traced only when something reads them (the policy reads the current frame and the one 1 s back, every
8 steps: about a quarter of the frames). Each episode draws a look from its seed (looks.py, `--pt_split test`: the
held-out HDRIs and materials) and its own camera pipeline (post.py: a lagging auto-exposure over the frames rendered). Motion blur sees the motion from the previous control step.

  python -m sim.pickup.pathtrace.pt_eval --pt_assets <assets> --pt_blender <blender> --pt_gpu 3 \\
      --pt_samples 32 -- <eval.py arguments>

or through eval.sh (with PICKUP_PORT set: eval.sh asks the simulator's python for a free port otherwise):

  PICKUP_PORT=<port> PICKUP_SIM_PYTHON=".venv/bin/python -m sim.pickup.pathtrace.pt_eval --pt_assets <assets> \
      --pt_blender <blender> --pt_gpu 3 --" sim/pickup/scripts/eval.sh experiments/pickup/<run> pick_target 50 ...
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

CAMERAS = ("front", "wrist")
PT_LOOK_SEED = 30_000_000


class Renderer:
    def __init__(self, blender, gpu, device, samples, size, assets, split, threads=4):
        self.sock = os.path.join(tempfile.gettempdir(), f"pt_eval_{os.getpid()}.sock")
        from .softgl import blender_env, no_thp

        log = open(self.sock + ".log", "w")
        self.proc = subprocess.Popen(no_thp(
            [blender, "-b", "-t", str(threads), "--factory-startup", "--python",
             str(Path(__file__).with_name("blender_scene.py")), "--", "--serve", self.sock, "--device", device]),
            env=blender_env(device, gpu), stdout=log, stderr=subprocess.STDOUT)
        for _ in range(7200):  # Blender's first start on a GPU compiles its kernels (minutes on a loaded machine)
            if os.path.exists(self.sock):
                break
            if self.proc.poll() is not None:
                raise RuntimeError(f"Blender exited: {self.sock}.log")
            time.sleep(0.5)
        time.sleep(0.5)
        self.conn = Client(self.sock, family="AF_UNIX", authkey=b"pathtrace")
        self.samples, self.size, self.assets, self.split = samples, size, assets, split
        self.ready = False
        self.seconds = []

    def init(self, static, meshes_path):
        self.conn.send(("init", static, meshes_path, self.assets, self.samples, self.size))
        assert self.conn.recv() == "ok"
        self.ready = True

    def look(self, look):
        self.conn.send(("look", look))
        assert self.conn.recv() == "ok"

    def frame(self, two):
        self.conn.send(("frame", two))
        images, dt = self.conn.recv()
        self.seconds.append(dt)
        return images

    def close(self):
        try:
            self.conn.send(("close",))
        except OSError:
            pass
        self.proc.wait(timeout=60)


class LazyFrame:
    """Both cameras' path-traced images of one state, rendered the first time either is read."""

    def __init__(self, patch, two):
        self.patch, self.two, self.images = patch, two, None

    def get(self, camera):
        if self.images is None:
            self.images = self.patch.develop(self.two)
            self.two = None
        return self.images[camera]


class LazyImage:
    """An image numpy and PIL read as an array (uint8, H x W x 3), path-traced when first read."""

    def __init__(self, frame, camera, size):
        self.frame, self.camera = frame, camera
        self.shape, self.dtype = (size, size, 3), np.dtype(np.uint8)

    def __array__(self, dtype=None, copy=None):
        a = self.frame.get(self.camera)
        return a.astype(dtype) if dtype is not None else a

    @property
    def __array_interface__(self):
        return self.frame.get(self.camera).__array_interface__

    def copy(self):
        return np.array(self)


class Patch:
    def __init__(self, args):
        self.args = args
        self.renderer = Renderer(args.pt_blender, args.pt_gpu, args.pt_device, args.pt_samples, args.pt_size,
                                 args.pt_assets, args.pt_split)
        import json

        self.manifest = json.loads((Path(args.pt_assets) / "manifest.json").read_text())
        self.meshes_path = None
        self.prev = None
        self.recorder = None

    def install(self):
        from ..env import PickupEnv
        from .export import EpisodeRecorder

        patch = self
        original_reset = PickupEnv.reset

        def reset(env, seed, *a, **k):
            patch.prev = None  # no motion blur across episodes
            out = original_reset(env, seed, *a, **k)  # (its observation is read after the look is set below)
            patch.new_episode(env, seed)
            return out

        def get_obs(env):
            if patch.recorder is None or patch.recorder.env is not env:
                patch.recorder = EpisodeRecorder(env)
            rec = patch.recorder
            rec.frames = []
            rec.frame()
            cur = rec.arrays()
            moved = patch.prev is not None and getattr(env, "steps", 1) > 0  # a start pose is placed, not reached
            two = {k: np.concatenate([patch.prev[k], cur[k]]) if moved else np.concatenate(
                [cur[k], cur[k]]) for k in ("pos", "mat", "cam_pos", "cam_mat", "target", "parked")}
            patch.prev = {k: cur[k] for k in two}
            frame = LazyFrame(patch, two)
            obs = {c: LazyImage(frame, c, patch.args.pt_size) for c in env.camera_names}
            obs["state"] = env.state()
            return obs

        PickupEnv.reset = reset
        PickupEnv.get_obs = get_obs
        self.Recorder = EpisodeRecorder

    def new_episode(self, env, seed):
        from .looks import draw_look

        self.recorder = self.Recorder(env)
        if not self.renderer.ready:
            from .export import scene_meshes

            self.meshes_path = os.path.join(tempfile.gettempdir(), f"pt_eval_{os.getpid()}_meshes.npz")
            np.savez(self.meshes_path, **scene_meshes(env.model))
            static = self.recorder.static()
            self.renderer.init({k: v for k, v in static.items()}, self.meshes_path)
        static = self.recorder.static()
        self.look = draw_look(PT_LOOK_SEED + seed, self.args.pt_split, dict(
            roles=static["roles"].tolist(), rgba=static["rgba"].tolist()), self.manifest)
        self.renderer.look(self.look)
        self.scale = {}
        self.rng = np.random.default_rng([PT_LOOK_SEED, seed])

    def develop(self, two):
        from .post import AutoExposure, camera

        lin = self.renderer.frame(two)
        out = {}
        for c in CAMERAS:
            f = lin[c].astype(np.float32)
            if c not in self.scale:  # each camera's lagging auto-exposure, over the frames rendered
                self.scale[c] = AutoExposure()
            out[c] = camera(f, self.look["post"][c], self.scale[c](f), self.rng)
        return out


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt_assets", required=True)
    ap.add_argument("--pt_blender", required=True)
    ap.add_argument("--pt_gpu", required=True)
    ap.add_argument("--pt_device", default="OPTIX")
    ap.add_argument("--pt_samples", type=int, default=32)
    ap.add_argument("--pt_size", type=int, default=224)
    ap.add_argument("--pt_split", default="test", choices=["train", "test"])
    args = ap.parse_args(argv[:split])
    patch = Patch(args)
    patch.install()
    from .. import eval as evaluate

    jpeg = evaluate._jpeg  # PIL reads an image's buffer, which a lazy image has none of: hand it the array
    evaluate._jpeg = lambda img, quality=95: jpeg(np.asarray(img), quality)
    rest = argv[split + 1:]
    if rest[:2] == ["-m", "sim.pickup.eval"]:  # as eval.sh calls it: PICKUP_SIM_PYTHON="python -m ...pt_eval ... --"
        rest = rest[2:]
    sys.argv = ["eval.py", *rest]
    try:
        evaluate.main()
    finally:
        s = patch.renderer.seconds
        if s:
            print(f"[pt_eval] {len(s)} path-traced frames (both cameras), {np.mean(s):.3f} s each", flush=True)
        patch.renderer.close()


if __name__ == "__main__":
    main()
