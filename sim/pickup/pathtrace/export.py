"""MuJoCo side of the path-traced re-render: what Blender needs to draw a frame exactly as the simulator holds it.

The geometry is MuJoCo's own: every geom the simulator's renderer shows (groups 0 to 2, not transparent) is exported
with its type, size and, for a mesh, the compiled mesh's vertices and faces (the arm's links from the model file the
collection was made with, the objects, the bench). Each frame records every such geom's world pose (data.geom_xpos,
geom_xmat: the bodies' xpos/xquat with the geom's offset) and each camera's pose and vertical field of view, so the
Blender scene is the simulator's scene, frame by frame, and only its look is new.

  scene_meshes(model)            the meshes, once per model (they never change within a task)
  EpisodeRecorder(env).frame()   one frame's poses
  export_episode(...)            replay one recorded episode (rerender.Replayer, checked against its states at every
                                 frame) and return its frames as arrays

Nothing here imports Blender; blender_scene.py reads what this writes.
"""

import numpy as np

import mujoco

from ..collect import CAMERAS

PARK_RADIUS = 1.5  # metres from the work area: a geom farther than this is parked (out of every view) and not drawn
WORK_AREA = np.array([0.35, 0.0, 0.0])


def visible_geoms(m):
    """The geoms MuJoCo's renderer draws by default: groups 0, 1 and 2, alpha above zero."""
    out = []
    for g in range(m.ngeom):
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        if m.geom_group[g] <= 2 and rgba[3] > 0:
            out.append(g)
    return np.array(out, dtype=np.int32)


def _robot_bodies(m):
    root = m.body("link_1").parentid[0]
    out = set()
    for b in range(m.nbody):
        p = b
        while p > 0 and p != root:
            p = m.body_parentid[p]
        if p == root:
            out.add(b)
    return out


def geom_roles(m, geoms):
    """What each geom is, for the materials: floor, bench, arm:<material>, pad, object:<body>, leaf, other."""
    robot = _robot_bodies(m)
    roles = []
    for g in geoms:
        name, body = m.geom(g).name, m.body(m.geom_bodyid[g]).name
        b = m.geom_bodyid[g]
        if name == "floor":
            roles.append("floor")
        elif name == "table_visual":
            roles.append("bench")
        elif name.endswith("_pad"):
            roles.append("pad")
        elif b in robot:
            mat = m.material(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else "none"
            part = "jaw" if "jaw" in body else ("camera" if "camera" in name else "link")
            roles.append(f"arm:{mat}:{part}")
        elif body.startswith("leaf"):
            roles.append("leaf")
        elif m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
            mesh = m.mesh(m.geom_dataid[g]).name if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else "prim"
            roles.append(f"object:{body}:{mesh}")
        else:
            roles.append("other")
    return roles


def geom_colours(m, geoms):
    return np.array(
        [m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g] for g in geoms], dtype=np.float32
    )


def scene_meshes(m):
    """Every mesh of the model: {"vert<i>": (n, 3) float32, "face<i>": (k, 3) int32} in the mesh's (geom's) frame."""
    out = {"names": np.array([m.mesh(i).name for i in range(m.nmesh)])}
    for i in range(m.nmesh):
        va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
        fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        out[f"vert{i}"] = m.mesh_vert[va : va + vn].astype(np.float32)
        out[f"face{i}"] = m.mesh_face[fa : fa + fn].astype(np.int32)
    return out


class EpisodeRecorder:
    """Records the poses of an environment's visible geoms and its cameras, one frame at a time."""

    def __init__(self, env, cameras=CAMERAS):
        self.env = env
        m = env.model
        self.geoms = visible_geoms(m)
        self.cams = np.array([m.camera(c).id for c in cameras], dtype=np.int32)
        self.camera_names = list(cameras)
        self.frames = []

    def static(self):
        m = self.env.model
        return dict(
            geoms=self.geoms,
            geom_names=np.array([m.geom(g).name or f"geom{g}" for g in self.geoms]),
            roles=np.array(geom_roles(m, self.geoms)),
            gtype=m.geom_type[self.geoms].astype(np.int32),
            dataid=m.geom_dataid[self.geoms].astype(np.int32),
            size=m.geom_size[self.geoms].astype(np.float32),
            rgba=geom_colours(m, self.geoms),
            cam_fovy=m.cam_fovy[self.cams].astype(np.float32),
            # MuJoCo's clipping planes (a fraction of the model's extent), so both renderers clip alike
            znear=np.float32(m.vis.map.znear * m.stat.extent),
            zfar=np.float32(m.vis.map.zfar * m.stat.extent),
            cameras=np.array(self.camera_names),
        )

    def frame(self):
        m, d = self.env.model, self.env.data
        env = self.env
        target = env.object_pos(env.target) if getattr(env, "target", "") else WORK_AREA
        self.frames.append(
            dict(
                pos=d.geom_xpos[self.geoms].astype(np.float32),
                mat=d.geom_xmat[self.geoms].reshape(-1, 3, 3).astype(np.float32),
                cam_pos=d.cam_xpos[self.cams].astype(np.float32),
                cam_mat=d.cam_xmat[self.cams].reshape(-1, 3, 3).astype(np.float32),
                # what can change within an episode: sizes and colours (a scenario may), checked constant below
                size=m.geom_size[self.geoms].astype(np.float32),
                rgba=geom_colours(m, self.geoms),
                target=np.asarray(target, dtype=np.float32),
                tcp=np.asarray(env.tcp_pos(), dtype=np.float32),
            )
        )

    def arrays(self):
        out = self.static()
        for k in ("pos", "mat", "cam_pos", "cam_mat", "target", "tcp"):
            out[k] = np.stack([f[k] for f in self.frames])
        for k in ("size", "rgba"):
            stack = np.stack([f[k] for f in self.frames])
            if not np.all(stack == stack[:1]):
                raise RuntimeError(f"geom {k} changes within the episode: not supported by the exporter")
        parked = np.linalg.norm(out["pos"] - WORK_AREA, axis=-1) > PARK_RADIUS  # (T, G)
        parked[:, out["roles"] == "floor"] = False
        out["parked"] = parked
        return out


def export_episode(replayer, seed, states, actions, noise=None, tail=0, on_frame=None):
    """Replay one recorded episode with rerender.Replayer (states checked bit for bit at every frame) and return the
    arrays of its frames: frame t is the simulator's state when the policy saw image t (before action t)."""
    env = replayer.env
    rec = EpisodeRecorder(env)
    env.reset(seed=seed)
    if replayer.random_start:
        from ..expert import random_start

        random_start(env, replayer.expert, seed)
    for t, action in enumerate(actions):
        if not np.array_equal(env.state(), states[t]):
            raise RuntimeError(f"seed {seed}: the replay left the recorded states at frame {t}")
        rec.frame()
        if on_frame is not None:
            on_frame(t)
        env.step(noise.apply(action, env) if noise is not None and t < len(actions) - tail else action)
    return rec.arrays()
