"""The DAgger disagreement gate (sim/pickup/dagger_gate.py): which frames keep their expert label."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:  # sim/ is not an installed package
    sys.path.insert(0, str(REPOSITORY))

pytest.importorskip("pyarrow")

from sim.pickup.dagger_gate import choose  # noqa: E402

SPREADS = {7: [0.1, 0.9, 0.2], 3: [0.5, 0.05], 11: [0.8, 0.3, 0.01, 0.6]}


def test_gated_keeps_the_most_disputed_frames():
    keep = choose(SPREADS, 3, "gated")
    assert sum(m.sum() for m in keep.values()) == 3
    assert keep[7].tolist() == [False, True, False] and keep[11].tolist() == [True, False, False, True]
    assert keep[3].tolist() == [False, False]  # 0.9, 0.8 and 0.6 come before 0.5
    assert choose(SPREADS, 4, "gated")[3].tolist() == [True, False]


def test_random_keeps_as_many_and_all_keeps_all():
    keep = choose(SPREADS, 4, "random", seed=1)
    assert sum(m.sum() for m in keep.values()) == 4
    assert {k: len(v) for k, v in keep.items()} == {k: len(v) for k, v in SPREADS.items()}
    assert not np.array_equal(np.concatenate(list(keep.values())), np.concatenate(list(choose(SPREADS, 4, "gated").values())))
    assert all(m.all() for m in choose(SPREADS, 0, "all").values())
    assert sum(m.sum() for m in choose(SPREADS, 100, "gated").values()) == 9
