"""The stereo depth-noise model (sim/pickup/depth_noise.py): numpy only."""

import sys
from pathlib import Path

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:  # sim/ is not an installed package
    sys.path.insert(0, str(REPOSITORY))

from sim.pickup.depth_noise import DepthNoise, DepthNoiseConfig, _blobs  # noqa: E402


def _only_axial(level=1.0, seed=0):
    cfg = DepthNoiseConfig(subpixel_bits=-1, edge_drop=0, edge_flying=0, holes={}, flicker=0, scale_jitter=0)
    return DepthNoise(level, seed, cfg)


def test_level_zero_is_exact_depth():
    z = np.random.default_rng(0).uniform(0.05, 2.0, (64, 64)).astype(np.float32)
    assert np.array_equal(DepthNoise(0.0).apply(z), z)


def test_axial_noise_grows_with_distance_squared():
    noise = _only_axial()
    sd = {}
    for z0 in (0.5, 1.0):
        z = np.full((200, 200), z0, dtype=np.float32)
        out = noise.apply(z)
        sd[z0] = out[out > 0].std()
    cfg = noise.cfg
    expected = 1.0**2 * cfg.sigma_disparity / (cfg.focal_px * cfg.baseline)
    assert abs(sd[1.0] - expected) < 0.1 * expected
    assert 3.5 < sd[1.0] / sd[0.5] < 4.5


def test_too_close_is_missing():
    z = np.full((32, 32), 0.12, dtype=np.float32)
    assert not DepthNoise(1.0).apply(z).any()  # 12 cm: inside the minimum depth (20 cm)
    assert DepthNoise(1.0).apply(z + 0.5).mean() > 0


def test_edges_drop_or_fly():
    z = np.full((40, 40), 1.0, dtype=np.float32)
    z[:, 20:] = 0.6
    out = DepthNoise(1.0, config=DepthNoiseConfig(holes={}, flicker=0)).apply(z)
    edge = out[:, 19:21]
    assert (edge == 0).mean() > 0.3
    middle = edge[(edge > 0.65) & (edge < 0.95)]
    assert middle.size > 0  # flying pixels between the two surfaces


def test_holes_cover_their_share_of_a_surface():
    rng = np.random.default_rng(1)
    field = _blobs(rng, 224, 224, 12)
    assert abs((field < 0.3).mean() - 0.3) < 0.01
    z = np.full((224, 224), 0.8, dtype=np.float32)
    classes = np.full((224, 224), "", dtype=object)
    classes[:, :112] = "gripper"
    cfg = DepthNoiseConfig(edge_drop=0, flicker=0)
    out = DepthNoise(1.0, 3, cfg).apply(z, classes)
    gone = (out[:, :112] == 0).mean()
    assert 0.25 < gone < 0.75 and (out[:, 112:] == 0).mean() < 0.01


def test_calibration_error_is_fixed_per_episode():
    noise = DepthNoise(1.0, seed=5)
    a = noise.extrinsic("wrist")
    assert np.allclose(a[0], noise.extrinsic("wrist")[0])
    assert np.allclose(a[0] @ a[0].T, np.eye(3), atol=1e-9)
    noise.reset(6)
    assert not np.allclose(a[1], noise.extrinsic("wrist")[1])
