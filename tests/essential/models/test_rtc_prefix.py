"""Training-time real-time chunking (batch_handlers.committed_prefix, arXiv 2512.05964)."""

import torch

from vla_foundry.models.batch_handlers import committed_prefix


def _inputs(B=256, past=1, T=16):
    past_mask = torch.zeros(B, T)
    past_mask[:, :past] = 1
    return dict(actions=torch.randn(B, T, 7), past_mask=past_mask, future_mask=1 - past_mask)


def test_the_first_future_steps_become_a_committed_prefix():
    inputs = _inputs()
    out = committed_prefix(inputs, max_delay=5, generator=torch.Generator().manual_seed(0))
    d = out["past_mask"].sum(1) - 1  # committed steps beyond the one past step
    assert d.min() == 0 and d.max() == 5 and len(set(d.tolist())) == 6
    for i in range(len(d)):
        k = int(d[i])
        assert out["past_mask"][i, : 1 + k].all() and not out["past_mask"][i, 1 + k :].any()
        assert torch.equal(out["future_mask"][i], 1 - out["past_mask"][i])  # the loss covers the rest
    assert torch.equal(out["actions"], inputs["actions"])


def test_at_least_one_step_is_left_to_learn_and_prob_zero_is_off():
    inputs = _inputs(T=4)
    out = committed_prefix(inputs, max_delay=10)
    assert (out["future_mask"].sum(1) >= 1).all()
    off = committed_prefix(_inputs(), max_delay=8, prob=0.0)
    assert torch.equal(off["past_mask"], _inputs()["past_mask"])
