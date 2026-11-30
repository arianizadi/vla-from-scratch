"""4D rotary positions (x, y, z, t) for the diffusion policy's action transformer, after "An Empirical Study on What
Matters for Viewpoint-Generalizable Policies in Visual Imitation Learning" (arXiv 2609.32762): every token gets a place
in the robot's base frame and a time, and attention compares tokens by their relative places and times instead of by
their order in the sequence.

  image tokens   the frozen encoder's patch tokens, each at the 3D point its patch's centre pixel sees (from depth and
                 the camera's calibration: sim/pickup/depth.py), at the time of its frame (-20 for the frame 1 s back)
  proprioception the gripper's place by forward kinematics of the joint state, at time 0
  action tokens  the gripper's place by forward kinematics of the noised action chunk's joint targets, at each step's
                 time (-1 for the past step, 0, 1, ...): early in the denoising the places are noise, later they
                 converge on the trajectory (the paper integrates translational actions; these are absolute joint
                 targets, so the integration is the forward kinematics)
  others         the flow time and the instruction: no place (all four coordinates 0, a rotation by nothing), their
                 order kept by the instruction's own learned position embedding

Each attention head's dimensions are split in four, one quarter per coordinate, and each quarter is rotated as 1D
rotary embeddings rotate (pairs of halves) by the coordinate times its frequencies. Places are in units of
`spatial_scale` per metre (400: 2.5 mm), times in control steps times `time_scale`; frequencies run from 1 to
1 / base over each quarter.

A patch without a valid depth (a hole) has no place (0, 0, 0) and a learned embedding added to its token, so that the
policy knows the place is missing. depth_holes() draws holes for training: elliptic regions and single patches,
about `fraction` of each image, as real depth sensors leave them.

SerialChainFK is the arm's forward kinematics in torch: a chain of fixed transforms and hinge joints from the base to
the tool frame, exported from the MuJoCo model (sim/pickup/kinematics.py) into a JSON file the model config names
(model.geometry_path). The model keeps the normalisation of the actions and the joint state as buffers
(set_geometry_normalization), to take the normalised, noised actions back to joint angles.
"""

import json
import math

import torch
from torch import nn


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """[..., 4] (w, x, y, z) unit quaternions -> [..., 3, 3]."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],  # fmt: skip
        dim=-1,
    ).unflatten(-1, (3, 3))


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [..., 3, 3] about a unit `axis` [3] by `angle` [...] (Rodrigues)."""
    x, y, z = axis.unbind(-1)
    zero = torch.zeros((), dtype=axis.dtype, device=axis.device)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).view(3, 3)
    s, c = torch.sin(angle)[..., None, None], torch.cos(angle)[..., None, None]
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return eye + s * K + (1 - c) * (K @ K)


class SerialChainFK(nn.Module):
    """Forward kinematics of a serial chain: joint angles [..., nj] -> the tool frame's position [..., 3] in the base
    frame. The chain (a dict, as kinematics.py writes it): `links`, each {"pos": [3], "quat": [4] (w, x, y, z),
    "joint": index or null, "axis": [3], "anchor": [3]} applied in order (the link's fixed transform, then a rotation
    of joint q[joint] about `axis` through `anchor`, in the link's frame), and `tool` {"pos", "quat"}."""

    def __init__(self, chain: dict):
        super().__init__()
        links = chain["links"]
        self.joints = [link.get("joint") for link in links]
        self.nj = 1 + max(j for j in self.joints if j is not None)
        # float32 constants kept off the module's buffers, so that casting the policy to bfloat16 (mixed-precision
        # training) leaves the kinematics exact; moved to the device on use
        f = torch.float32
        self._host = dict(
            pos=torch.tensor([link["pos"] for link in links], dtype=f),
            rot=_quat_to_mat(torch.tensor([link["quat"] for link in links], dtype=f)),
            axis=torch.tensor([link.get("axis") or [0, 0, 1] for link in links], dtype=f),
            anchor=torch.tensor([link.get("anchor") or [0, 0, 0] for link in links], dtype=f),
            tool_pos=torch.tensor(chain["tool"]["pos"], dtype=f),
        )
        self._on = {}

    @classmethod
    def from_file(cls, path: str) -> "SerialChainFK":
        with open(path) as fh:
            return cls(json.load(fh))

    def _constants(self, device):
        if device not in self._on:
            self._on[device] = {k: v.to(device) for k, v in self._host.items()}
        return self._on[device]

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        c = self._constants(q.device)
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = q.float()
            shape = q.shape[:-1]
            R = torch.eye(3, device=q.device).expand(*shape, 3, 3)
            p = torch.zeros(*shape, 3, device=q.device)
            for i, j in enumerate(self.joints):
                p = p + (R @ c["pos"][i].unsqueeze(-1)).squeeze(-1)
                R = R @ c["rot"][i]
                if j is not None:
                    Rj = _axis_angle(c["axis"][i], q[..., j])
                    a = c["anchor"][i]
                    p = p + (R @ (a - (Rj @ a.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
                    R = R @ Rj
            return p + (R @ c["tool_pos"].unsqueeze(-1)).squeeze(-1)


class Rope4D(nn.Module):
    """Rotary embeddings over four coordinates. forward(q, k, v, positions): q, k [B, L, H, D] with D divisible by 8,
    positions [B, L, 4] (x, y, z in metres, t in control steps); returns the rotated q, k (cast to v's type) and v."""

    def __init__(self, head_dim: int, spatial_scale: float = 400.0, time_scale: float = 1.0, base: float = 200.0):
        super().__init__()
        if head_dim % 8:
            raise ValueError(f"rope4d: the head's {head_dim} dimensions do not split into four rotary quarters")
        self.quarter = head_dim // 4
        n = self.quarter // 2
        # float32, off the module's buffers (a bfloat16 cast of the policy must not round them; see SerialChainFK)
        self._inv_freq = 1.0 / (base ** (torch.arange(n, dtype=torch.float32) / max(n - 1, 1)))
        self._scale = torch.tensor([spatial_scale, spatial_scale, spatial_scale, time_scale], dtype=torch.float32)

    def angles(self, positions: torch.Tensor):
        """cos, sin [B, L, 1, D] for positions [B, L, 4]."""
        dev = positions.device
        with torch.autocast(device_type=dev.type, enabled=False):
            a = (positions.float() * self._scale.to(dev))[..., None] * self._inv_freq.to(dev)  # [B, L, 4, n]
            a = torch.cat([a, a], dim=-1).flatten(-2)  # each quarter: its frequencies twice (rotate-half pairs)
            return a.cos()[:, :, None, :], a.sin()[:, :, None, :]

    def _rotate(self, x, cos, sin):
        x1, x2 = x.float().unflatten(-1, (4, 2, self.quarter // 2)).unbind(-2)  # each quarter's two halves
        rotated = torch.stack([-x2, x1], dim=-2).flatten(-3)
        return x.float() * cos + rotated * sin

    def forward(self, q, k, v, positions=None, offset: int = 0):
        if positions is None:
            return q.to(v.dtype), k.to(v.dtype), v
        cos, sin = self.angles(positions)
        return self._rotate(q, cos, sin).to(v.dtype), self._rotate(k, cos, sin).to(v.dtype), v


def depth_holes(valid: torch.Tensor, grid: int, fraction: float = 1 / 6, generator=None) -> torch.Tensor:
    """valid [B, N, grid * grid] (1 where a patch has a place) -> the same with holes: per image elliptic regions of
    patches and single patches, about `fraction` of the image on average (two ellipses with radii of 1.5 to 4 patches
    cover about 0.15 of a 16 x 16 grid, single patches the rest), as a depth sensor leaves them at edges, on shiny or
    dark surfaces and out of range."""
    if fraction <= 0:
        return valid
    B, N, P = valid.shape
    dev = valid.device
    k = 2  # ellipses per image, scaled to the fraction asked for
    scale = math.sqrt(fraction / (1 / 6))
    centres = torch.rand(B, N, k, 2, device=dev, generator=generator) * grid
    radii = (1.5 + 2.5 * torch.rand(B, N, k, 2, device=dev, generator=generator)) * scale
    rows, cols = torch.meshgrid(torch.arange(grid, device=dev), torch.arange(grid, device=dev), indexing="ij")
    cells = torch.stack([rows, cols], dim=-1).reshape(1, 1, 1, P, 2).float() + 0.5
    inside = (((cells - centres[..., None, :]) / radii[..., None, :]) ** 2).sum(-1) <= 1  # [B, N, k, P]
    holes = inside.any(dim=2) | (torch.rand(B, N, P, device=dev, generator=generator) < 0.03 * fraction / (1 / 6))
    return valid * (~holes).to(valid.dtype)
