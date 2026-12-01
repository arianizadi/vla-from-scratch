"""4D rotary positions (models/rope4d.py) and the diffusion policy's depth-lifted image tokens: the rotation's shapes
and relative property, the forward kinematics against a chain worked out by hand, the depth holes, the processor's
patch_points, and a policy that reads them."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from vla_foundry.data.processor.robotics_processor import RoboticsProcessor
from vla_foundry.models import create_model
from vla_foundry.models.rope4d import Rope4D, SerialChainFK, depth_holes
from vla_foundry.params.model_params import DiffusionPolicyParams, TransformerParams, ViTBackboneParams


def test_rope4d_shapes_types_and_no_place_is_no_rotation():
    rope = Rope4D(64)
    q, k, v = torch.randn(2, 7, 4, 64), torch.randn(2, 7, 4, 64), torch.randn(2, 7, 4, 64, dtype=torch.bfloat16)
    pos = torch.randn(2, 7, 4)
    q2, k2, v2 = rope(q, k, v, positions=pos)
    assert q2.shape == q.shape and k2.shape == k.shape and q2.dtype == torch.bfloat16 and v2 is v
    q0, k0, _ = rope(q, k, v.float(), positions=torch.zeros(2, 7, 4))
    assert torch.allclose(q0, q) and torch.allclose(k0, k)
    with pytest.raises(ValueError):
        Rope4D(60)


def test_rope4d_scores_depend_only_on_relative_places_and_times():
    torch.manual_seed(0)
    rope = Rope4D(64)
    q, k = torch.randn(1, 2, 1, 64), torch.randn(1, 2, 1, 64)
    pos = torch.tensor([[[0.10, -0.05, 0.02, -20.0], [0.31, 0.04, 0.11, 3.0]]])
    shift = torch.tensor([0.07, -0.12, 0.30, 5.0])

    def score(p):
        a, b, _ = rope(q, k, q, positions=p)
        return (a[0, 0, 0] * b[0, 1, 0]).sum()

    assert torch.allclose(score(pos), score(pos + shift), atol=1e-4)
    moved = pos.clone()
    moved[0, 1, 2] += 0.005  # 5 mm higher: a different score
    assert not torch.allclose(score(pos), score(moved), atol=1e-4)
    # each quarter answers to its own coordinate only
    q4, _, _ = rope(q, k, q, positions=torch.tensor([[[0.0, 0.0, 0.3, 0.0], [0.0, 0.0, 0.0, 0.0]]]))
    assert torch.allclose(q4[..., :32], q[..., :32]) and torch.allclose(q4[..., 48:], q[..., 48:])
    assert not torch.allclose(q4[..., 32:48], q[..., 32:48])


def _planar_chain():
    """Two hinges about z, links of 0.3 and 0.2 m along x, a tool 0.05 m further along x, on a base 0.1 m up."""
    up = [1.0, 0.0, 0.0, 0.0]
    return dict(
        links=[
            dict(pos=[0, 0, 0.1], quat=up, joint=0, axis=[0, 0, 1], anchor=[0, 0, 0]),
            dict(pos=[0.3, 0, 0], quat=up, joint=1, axis=[0, 0, 1], anchor=[0, 0, 0]),
        ],
        tool=dict(pos=[0.2 + 0.05, 0, 0], quat=up),
    )


def test_forward_kinematics_of_a_planar_chain():
    fk = SerialChainFK(_planar_chain())
    q = torch.tensor([[0.0, 0.0], [math.pi / 2, 0.0], [0.3, -0.7]])
    got = fk(q)
    a, b = q[:, 0], q[:, 0] + q[:, 1]
    want = torch.stack([0.3 * torch.cos(a) + 0.25 * torch.cos(b), 0.3 * torch.sin(a) + 0.25 * torch.sin(b),
                        torch.full_like(a, 0.1)], -1)  # fmt: skip
    assert torch.allclose(got, want, atol=1e-6)
    assert fk(q.to(torch.bfloat16)).dtype == torch.float32  # (computed in float32 whatever the policy's type)


def test_a_joint_anchor_off_the_body_origin():
    c = _planar_chain()
    c["links"][1].update(pos=[0.2, 0, 0], anchor=[0.1, 0, 0])  # the same hinge, written from 0.1 m before it
    c["tool"]["pos"] = [0.35, 0, 0]
    q = torch.tensor([[0.4, 1.1]])
    assert torch.allclose(SerialChainFK(c)(q), SerialChainFK(_planar_chain())(q), atol=1e-6)


def test_depth_holes_cover_about_a_sixth_and_only_take_places_away():
    g = torch.Generator().manual_seed(0)
    valid = torch.ones(64, 4, 256)
    valid[:, :, :10] = 0
    holed = depth_holes(valid, 16, 1 / 6, generator=g)
    assert holed.shape == valid.shape and torch.all(holed <= valid)
    covered = 1 - holed[:, :, 10:].mean()
    assert 0.12 < float(covered) < 0.22, covered
    assert torch.equal(depth_holes(valid, 16, 0.0), valid)


def test_the_processor_puts_patch_points_in_the_order_of_the_images():
    params = SimpleNamespace(point_fields=["points_front", "points_wrist"], camera_names=["front", "wrist"],
                             image_indices=[-20, 0], pair_suffix="", lowdim_past_timesteps=0)  # fmt: skip
    fake = SimpleNamespace(data_params=params, normalizer=None)
    B = 2
    front = torch.arange(B * 2 * 256 * 4, dtype=torch.float32).view(B, 2, 1024)
    wrist = -front
    batch = {"lowdim": {"points_front": front, "points_wrist": wrist, "action": torch.zeros(B, 3, 7),
                        "state": torch.zeros(B, 3, 7)}}  # fmt: skip
    out = RoboticsProcessor.add_action_and_proprioception_fields(fake, batch, ["action"], ["state"])
    p = out["patch_points"]
    assert p.shape == (B, 4, 256, 5)  # front_t-20, wrist_t-20, front_t0, wrist_t0
    assert torch.equal(p[:, 0, :, :4], front[:, 0].view(B, 256, 4)) and torch.equal(p[:, 1, :, :4], wrist[:, 0].view(B, 256, 4))
    assert torch.equal(p[:, 2, :, :4], front[:, 1].view(B, 256, 4))
    assert p[0, 0, 0, 4] == -20 and p[0, 3, 0, 4] == 0


def _policy(tmp_path, holes=0.0):
    torch.manual_seed(0)
    path = tmp_path / "geometry.json"
    chain = _planar_chain()
    chain["links"].append(dict(pos=[0, 0, 0], quat=[1, 0, 0, 0], joint=2, axis=[0, 1, 0], anchor=[0, 0, 0]))
    path.write_text(json.dumps(chain))
    params = DiffusionPolicyParams(
        vision_language_backbone=ViTBackboneParams(img_size=32, patch_size=16, hidden_dim=32, inter_dim=64, n_heads=2,
                                                   n_layers=1, text_tokens=4, text_vocab_size=50),  # fmt: skip
        transformer=TransformerParams(hidden_dim=32, n_heads=2, n_layers=2, vocab_size=64, is_causal=False,
                                      positional_embedding_type="rope4d"),  # fmt: skip
        use_flow_matching_scheduler=True,
        action_dim=4,
        proprioception_dim=4,
        geometry_path=str(path),
        geometry_joints=3,
        depth_hole_fraction=holes,
    )
    policy = create_model(params)
    stats = SimpleNamespace(_get_normalization_params=lambda f: (torch.zeros(4), torch.ones(4)))
    policy.set_geometry_normalization(stats)
    return policy


def _inputs(B=2, images=2, steps=5):
    g = torch.Generator().manual_seed(1)
    points = torch.rand(B, images, 4, 5, generator=g)  # 2 x 2 patches per 32-pixel image
    points[..., 3] = 1
    points[..., 4] = torch.tensor([-20.0, 0.0])[:images, None].expand(images, 4)
    return dict(
        input_ids=torch.randint(1, 50, (B, 6), generator=g),
        pixel_values=torch.rand(B * images, 3, 32, 32, generator=g),
        attention_mask=torch.ones(B, 6, dtype=torch.long),
        attention_mask_images=None,
        actions=torch.randn(B, steps, 4, generator=g),
        noise=torch.randn(B, steps, 4, generator=g),
        past_mask=torch.tensor([[True] + [False] * (steps - 1)] * B),
        future_mask=torch.tensor([[False] + [True] * (steps - 1)] * B),
        proprioception=torch.randn(B, 1, 4, generator=g),
        patch_points=points,
    )


def test_a_policy_reads_its_patch_points_and_places_its_tokens(tmp_path):
    policy = _policy(tmp_path).eval()
    x = _inputs()
    t = torch.full((2,), 300)
    a = policy(**x, timesteps=t)
    assert a.shape == x["actions"].shape and torch.isfinite(a).all()
    moved = dict(x, patch_points=x["patch_points"].clone())
    moved["patch_points"][:, 1, 2, :3] += 0.05  # one patch 5 cm elsewhere
    assert not torch.allclose(a, policy(**moved, timesteps=t))
    holed = dict(x, patch_points=x["patch_points"].clone())
    holed["patch_points"][:, 0, 0, 3] = 0  # a hole: no place, and the no-place embedding
    assert not torch.allclose(a, policy(**holed, timesteps=t))
    out = policy.generate_actions(**{k: v for k, v in x.items() if k not in ("noise", "future_mask")},
                                  num_inference_steps=3)  # fmt: skip
    assert out.shape == x["actions"].shape and torch.isfinite(out).all()
    with pytest.raises(ValueError, match="patch_points"):
        policy(**{k: v for k, v in x.items() if k != "patch_points"}, timesteps=t)


def test_training_draws_holes_and_trains(tmp_path):
    policy = _policy(tmp_path, holes=1 / 6).train()
    x = _inputs()
    out = policy(**x)
    loss = ((out - (x["noise"] - x["actions"])) ** 2).mean()
    loss.backward()
    assert policy.no_place.grad is not None and torch.isfinite(loss)


def test_the_kinematics_and_rope_stay_float32_in_a_bfloat16_policy(tmp_path):
    policy = _policy(tmp_path).to(torch.bfloat16)
    assert policy.fk._host["pos"].dtype == torch.float32
    layer = policy.transformer.layers[0].attention.pos_embed
    assert layer._inv_freq.dtype == torch.float32


def test_the_processor_builds_a_counterparts_patch_points_in_a_batch_of_pairs():
    params = SimpleNamespace(point_fields=["points_front", "points_wrist"], camera_names=["front", "wrist"],
                             image_indices=[-20, 0], pair_suffix="_cf", lowdim_past_timesteps=0)  # fmt: skip
    fake = SimpleNamespace(data_params=params, normalizer=None)
    B = 2
    p = {k: torch.rand(B, 2, 1024) for k in ("points_front", "points_wrist", "points_front_cf", "points_wrist_cf")}
    lowdim = {**p, "action": torch.zeros(B, 3, 7), "state": torch.zeros(B, 3, 7), "action_cf": torch.ones(B, 3, 7),
              "state_cf": torch.ones(B, 3, 7)}  # fmt: skip
    out = RoboticsProcessor.add_action_and_proprioception_fields(fake, {"lowdim": lowdim}, ["action"], ["state"])
    assert out["patch_points"].shape == out["patch_points_cf"].shape == (B, 4, 256, 5)
    assert torch.equal(out["patch_points_cf"][:, 0, :, :4], p["points_front_cf"][:, 0].view(B, 256, 4))
    plain = {k: v for k, v in lowdim.items() if not k.endswith("_cf")}
    plain = RoboticsProcessor.add_action_and_proprioception_fields(fake, {"lowdim": plain}, ["action"], ["state"])
    assert "patch_points_cf" not in plain and "actions_cf" not in plain
