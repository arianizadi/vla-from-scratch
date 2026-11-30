"""The camera after the lens: what turns Cycles' linear radiance into an 8-bit JPEG a real camera would have sent.

Per camera and episode (looks.camera_pipeline draws the settings): auto-exposure (the episode's first frame brought to
a mid-grey key, then the AE's error in stops), auto-white-balance's error per channel, lens distortion (the wrist
camera's barrel distortion that calibration leaves), vignetting, sensor noise (photon shot noise and read noise, both
scaled by the gain), a tone curve (gamma and a little S-curve), 8-bit quantisation and JPEG at the camera's quality.
"""

import io

import numpy as np
from PIL import Image

KEY = 0.18  # the grey auto-exposure aims the scene's mean luminance at
FULL_WELL = 3000.0  # electrons at full scale for a small-sensor camera at unit gain (sets the shot noise)
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def exposure_scale(first_frame):
    """The auto-exposure's gain from an episode's first linear frame: its luminance's mean, clipped highlights
    discounted (the geometric mean of the brightest-clipped image is what most AE meters approximate)."""
    lum = np.clip(first_frame.astype(np.float32) @ LUMA, 1e-4, None)
    return KEY / float(np.exp(np.mean(np.log(lum))) * 1.6)


def distort(img, k1, k2):
    """Radial (Brown) distortion about the centre: the output pixel at normalised radius r shows the undistorted
    image at r * (1 + k1 r^2 + k2 r^4). Bilinear."""
    if k1 == 0 and k2 == 0:
        return img
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy, f = (w - 1) / 2, (h - 1) / 2, max(w, h) / 2
    x, y = (xx - cx) / f, (yy - cy) / f
    r2 = x * x + y * y
    s = 1 + k1 * r2 + k2 * r2 * r2
    sx, sy = np.clip(x * s * f + cx, 0, w - 1.001), np.clip(y * s * f + cy, 0, h - 1.001)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def camera(linear, p, scale, rng):
    """One frame: linear RGB (H, W, 3) float -> uint8 RGB."""
    x = linear.astype(np.float32) * (scale * 2.0 ** p["ev"])
    x = x * np.asarray(p["wb"], dtype=np.float32)
    x = distort(x, p["k1"], p["k2"])
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
    x = x * (1 - p["vignette"] * r2)[..., None]
    x = np.clip(x, 0, 1)
    electrons = FULL_WELL / p["iso_gain"]
    x = rng.poisson(x * electrons).astype(np.float32) / electrons
    x = x + rng.normal(0, p["read_noise"] * p["iso_gain"] ** 0.5, x.shape).astype(np.float32)
    x = np.clip(x, 0, 1) ** (1 / p["gamma"])
    s = x * x * (3 - 2 * x)  # smoothstep: a mild S-curve
    x = (1 - p["contrast"]) * x + p["contrast"] * s
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def jpeg(img, quality):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def episode_images(linear_frames, p, seed):
    """Every frame of one camera of one episode: the auto-exposure set on the first frame and held."""
    rng = np.random.default_rng(seed)
    scale = exposure_scale(linear_frames[0])
    return [camera(f, p, scale, rng) for f in linear_frames]
