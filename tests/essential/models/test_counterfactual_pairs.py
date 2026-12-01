"""Equivariant counterfactual training (data.pair_suffix, batch_handlers.pair_batch): a sample and its counterpart,
the same instruction in a scene that needs another action, in one batch at the same flow time from the same noise, each
with its own flow loss."""

from types import SimpleNamespace

import pytest
import torch

from vla_foundry.models import create_model
from vla_foundry.models.batch_handlers import DiffusionPolicyBatchHandler, pair_batch
from vla_foundry.params.model_params import DiffusionPolicyParams, TransformerParams, ViTBackboneParams

B, STEPS, ACTION_DIM, IMAGES = 4, 5, 3, 2


def tiny_policy():
    torch.manual_seed(0)
    params = DiffusionPolicyParams(
        vision_language_backbone=ViTBackboneParams(
            img_size=32, patch_size=16, hidden_dim=32, inter_dim=64, n_heads=2, n_layers=1, text_tokens=4,
            text_vocab_size=50,
        ),  # fmt: skip
        transformer=TransformerParams(hidden_dim=32, n_heads=2, n_layers=2, vocab_size=64, is_causal=False),
        use_flow_matching_scheduler=True,
        action_dim=ACTION_DIM,
        proprioception_dim=ACTION_DIM,
    )
    return create_model(params)


def batch(own, other, flat=True):
    g = torch.Generator().manual_seed(1)
    pixels = torch.cat([own, other], dim=1)
    return dict(
        input_ids=torch.randint(1, 50, (B, 6), generator=g),
        pixel_values=pixels.flatten(0, 1) if flat else pixels,
        attention_mask=torch.ones(B, 6, dtype=torch.long),
        attention_mask_images=torch.ones(B, 2 * IMAGES, dtype=torch.bool),
        actions=torch.randn(B, STEPS, ACTION_DIM, generator=g),
        actions_cf=torch.randn(B, STEPS, ACTION_DIM, generator=g),
        noise=torch.randn(B, STEPS, ACTION_DIM, generator=g),
        past_mask=torch.zeros(B, STEPS, dtype=torch.bool),
        future_mask=torch.ones(B, STEPS, dtype=torch.bool),
        proprioception=torch.randn(B, 1, ACTION_DIM, generator=g),
        proprioception_cf=torch.randn(B, 1, ACTION_DIM, generator=g),
    )


@pytest.mark.parametrize("flat", [True, False])
def test_pair_batch_puts_half_the_samples_then_their_counterparts(flat):
    own, other = torch.rand(B, IMAGES, 3, 8, 8), torch.rand(B, IMAGES, 3, 8, 8)
    x = batch(own, other, flat)
    out = pair_batch(x, num_timesteps=1000)
    h = B // 2
    pixels = out["pixel_values"] if not flat else out["pixel_values"].unflatten(0, (B, IMAGES))
    assert torch.equal(pixels, torch.cat([own[:h], other[:h]]))  # as many samples as before, half counterparts
    assert torch.equal(out["actions"], torch.cat([x["actions"][:h], x["actions_cf"][:h]]))
    assert torch.equal(out["proprioception"], torch.cat([x["proprioception"][:h], x["proprioception_cf"][:h]]))
    assert torch.equal(out["input_ids"][:h], out["input_ids"][h:])  # the same instruction
    assert torch.equal(out["noise"][:h], out["noise"][h:])  # the same noise
    assert torch.equal(out["timesteps"][:h], out["timesteps"][h:])  # at the same flow time
    assert out["attention_mask_images"].shape == (B, IMAGES)
    assert "actions_cf" not in out and "proprioception_cf" not in out


def test_the_handler_trains_on_both_halves_with_their_own_targets():
    policy = tiny_policy().train()
    own = torch.rand(B, IMAGES, 3, 32, 32)
    handler = DiffusionPolicyBatchHandler()
    cfg = SimpleNamespace(model=SimpleNamespace(num_action_head_repeats=None, noise_scheduler=SimpleNamespace(
        num_timesteps=1000)))  # fmt: skip
    x = batch(own, torch.rand(B, IMAGES, 3, 32, 32))
    x.pop("noise")
    inputs, targets, _ = handler.prepare_inputs_and_targets(x, "cpu", cfg)
    h = B // 2
    assert torch.equal(targets[:h], inputs["noise"][:h] - x["actions"][:h])
    assert torch.equal(targets[h:], inputs["noise"][:h] - x["actions_cf"][:h])  # the counterpart's own action
    out = policy(**inputs)
    assert out.shape == targets.shape
    loss = handler.compute_loss(out, targets, _mse, cfg)
    loss.backward()
    assert torch.isfinite(loss)


def _mse(input, target, mask=None):
    return ((input - target) ** 2).mean()


def test_given_timesteps_are_used():
    """The model takes the flow time from the batch when it carries one (the pair's shared time)."""
    policy = tiny_policy().eval()
    own = torch.rand(B, IMAGES, 3, 32, 32)
    x = batch(own, own)
    for k in ("actions_cf", "proprioception_cf"):
        x.pop(k)
    x["pixel_values"] = own.flatten(0, 1)
    x["attention_mask_images"] = None
    t = torch.full((B,), 500)
    a = policy(**x, timesteps=t)
    b = policy(**x, timesteps=t.clone())
    c = policy(**x, timesteps=torch.full((B,), 10))
    assert torch.allclose(a, b) and not torch.allclose(a, c)


def test_pairs_of_a_4d_position_policy_carry_their_patch_points():
    own = torch.rand(B, IMAGES, 3, 8, 8)
    x = batch(own, torch.rand(B, IMAGES, 3, 8, 8))
    x["patch_points"], x["patch_points_cf"] = torch.rand(B, IMAGES, 4, 5), torch.rand(B, IMAGES, 4, 5)
    out = pair_batch(x, num_timesteps=1000)
    h = B // 2
    assert torch.equal(out["patch_points"], torch.cat([x["patch_points"][:h], x["patch_points_cf"][:h]]))
    assert "patch_points_cf" not in out
