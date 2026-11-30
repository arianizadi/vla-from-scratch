"""Test situations (scenarios): the same robot and plant in a changed world or with a changed task.

A scenario is an option of the environment, applied on top of a task: `PickupEnv("prune", scenario="wind")`, or
`--scenario wind` for collect.py (training data) and eval.py (testing). Several can be combined with commas. Each one
draws its own variation for every episode from a stream of its own, seeded by the episode's seed, so that

  - the plant, the stand and everything else the task draws are the ones the plain task draws for that seed (a
    scenario run and a plain run on the same seeds compare the same layouts);
  - the variation is the same every time the seed is run (a dataset can be rebuilt, a failure replayed).

What was drawn is in `env.scenario_info` after every reset ({name: variation}); eval.py and collect.py record it per
episode. Without a scenario the environment is exactly what it was before scenarios existed.

The spec of one scenario is `name[:mode][/split][@p][+undrawn]`: `mode` pins one of its variations (`lighting:dusk`),
`split` draws from the part kept for training (`train`) or the part held out for testing (`test`; lighting, camera,
bench and distractors have one), `p` applies it to that share of the episodes only (`nothing_to_do@0.2`, for training
data that mixes it in), and `+undrawn` (ties, sick, buds) draws the episode as always, targets and instruction
included, but leaves the look undrawn: no tie, no yellow leaf, no bud (architecture v3's paired control of what a look
costs the fast level). `ties` also takes `+undrawn_target` (every tie drawn but the one on the shoot meant) and
`+undrawn_others` (only the tie on the shoot meant drawn), which tell a tie on the shoot the fast level is sent to from
ties elsewhere on the plant. `+sized` (ties, buds; it can stand beside an `+undrawn` option) draws, in a fifth of the
episodes (SIZED_SHARE), each tie or bud at a scale of its own between half and twice its size (SIZES), for the eyes'
accuracy against the size of what they read (architecture v3, E16); the episode is otherwise the one drawn without it,
and the variation lists the scale of each shoot's look, lowest shoot first (`sizes`); `+size<x>` draws every look at
scale x instead (`ties+size0.5556` is a tie at its true size: ties are drawn at TIE_SCALE), and `+wide` every look of
every episode at a scale of its own between a quarter and twice its size (WIDE_SIZES). The catalogue numbers (B1,
A5, ...) are accepted as names. See tutorial/test-situations.md for the catalogue.

A situation that draws something about each shoot that a program can ask for (a tie, sick leaves, a bud) says what it
drew with `attributes(env)`, {shoot: {"tie": "red"}}; scene.scene_truth writes it per part, with "unreadable" where no
camera shows where it is to be seen.

Robustness situations (the task is unchanged; held out by default):

  lighting   B1  dusk, harsh noon sun with hard shadows, purple grow lights, flickering light
  camera     B2  the front camera knocked a few cm and a few degrees; sometimes slight blur or sensor noise
  wind       B5  the shoots sway gently, or a gust at a random moment
  bump       B6  someone turns the plate 30-120 degrees mid-task, while the gripper is clear of the plant
  sticky     B7  a button whose first press does nothing, or whose motor runs slowly

Reasoning situations (the task changes; the expert solves them):

  nothing_to_do  A5  an already pruned plant: success is no damage and the arm back home
  order          A8  cut the shoots in a given order ("from the top down", "the lowest, then the highest")
  order_heldout  A8  the same with sentence frames no demonstration uses
"""

import json
import os
import zlib
from functools import cache

import mujoco
import numpy as np
from PIL import Image, ImageFilter

from . import env as E

CATALOGUE = {
    "A1": "ties",
    "A3": "sick",
    "A4": "buds",
    "B1": "lighting",
    "B2": "camera",
    "B3": "bench",
    "B3R": "bench_random",
    "B4": "distractors",
    "B5": "wind",
    "B6": "bump",
    "B7": "sticky",
    "A5": "nothing_to_do",
    "A8": "order",
}


def _r(x):
    """Plain, rounded numbers for the record (JSON)."""
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


class Scenario:
    """One situation. Subclasses set `name`, `modes` (the kinds of variation, drawn uniformly unless pinned) and
    override the hooks they need. Every hook acts only in the episodes the scenario applies to (`self.applied`)."""

    name = ""
    catalogue = ""
    modes: tuple[str, ...] = ("default",)
    needs_plant = True
    changes_task = False  # gives its own instruction and success rule (at most one such scenario at a time)
    priority = 0  # order of the hooks within a step (lower first)

    # Held-out split: {"train": modes, "test": modes} (or other ranges, see the subclass) for training on part of a
    # situation and testing on the rest. Empty: the scenario has no split.
    splits: dict = {}
    can_undraw = False  # it has a look that `undrawn` can leave out (ties, sick, buds)
    partial_undraw = False  # `hide` can leave it out on the shoots meant or on the others only (ties)
    can_size = False  # `sized` can draw its look at other scales (ties, buds)

    def __init__(self, mode=None, prob=1.0, split=None, undrawn=False, hide=None, sized=False):
        # several modes joined by "|" (lighting:dusk|noon): the draw is among those
        self.choices = tuple(mode.split("|")) if mode and "|" in mode else None
        if self.choices:
            assert all(m in self.modes for m in self.choices), f"{self.name}: unknown mode in {mode!r}"
            assert split is None or all(m in self.splits[split] for m in self.choices), f"{mode} is not in {split}"
            mode = None
        assert mode is None or mode in self.modes, f"{self.name}: unknown mode {mode!r}; choose from {self.modes}"
        assert 0.0 < prob <= 1.0, f"{self.name}: probability {prob} not in (0, 1]"
        assert split is None or split in self.splits, f"{self.name}: no split {split!r}; it has {sorted(self.splits)}"
        assert mode is None or split is None or mode in self.splits[split], f"{self.name}: {mode} is not in {split}"
        assert not undrawn or self.can_undraw, f"{self.name} has no look to leave undrawn"
        assert hide in (None, "target", "others") and (hide is None or self.partial_undraw), (self.name, hide)
        assert not (undrawn and hide), "+undrawn leaves every look out: not with +undrawn_target or +undrawn_others"
        assert not sized or self.can_size, f"{self.name} has no look to draw at other sizes"
        assert isinstance(sized, bool) or sized == "wide" or 0.1 <= float(sized) <= 4, f"{self.name}: scale {sized}"
        self.mode, self.prob, self.split, self.undrawn = mode, prob, split, bool(undrawn)
        # ties, buds: True, a fifth of the episodes draw each look at a scale of its own; "wide", every episode draws
        # each look at a scale of its own among WIDE_SIZES; a number, every look at it
        self.sized = sized if isinstance(sized, bool) or sized == "wide" else float(sized)
        self.hide = hide  # ties: the tie left out on the shoot meant ("target") or on the other shoots ("others")
        self.applied, self.variation = False, {}

    def spec(self):
        return (
            self.name
            + (f":{self.mode}" if self.mode else "")
            + (f":{'|'.join(self.choices)}" if self.choices else "")
            + (f"/{self.split}" if self.split else "")
            + (f"@{self.prob:g}" if self.prob < 1 else "")
            + ("+undrawn" if self.undrawn else "")
            + (f"+undrawn_{self.hide}" if self.hide else "")
            + (
                "+sized"
                if self.sized is True
                else "+wide"
                if self.sized == "wide"
                else f"+size{self.sized:g}"
                if self.sized
                else ""
            )
        )

    # --------------------------------------------------------------------------------------------------- hooks
    def check(self, env):
        """Raise if the scenario cannot apply to env's task."""
        if self.needs_plant and not env.plant_task:
            raise ValueError(f"scenario {self.name} needs a plant task, not {env.task}")

    def build(self, spec):
        """Change the model before it is compiled (only models built with this scenario)."""

    def init(self, env):
        """Once, after the model is built: look up ids, keep the defaults that restore() puts back."""

    def restore(self, env):
        """At every reset, before the draw: undo what the last episode changed."""

    def draw(self, env, rng, mode):
        """Apply this episode's variation (the plant is drawn and placed, not yet settled). Returns the variation."""
        return {}

    def before_step(self, env, action):
        """Before the physics of a control step."""

    def substep(self, env):
        """Every physics substep, after the turntable's motor has been set by the buttons."""

    def after_step(self, env):
        """After the physics of a control step, before the cameras render."""

    def image(self, env, camera, img):
        return img

    def result(self, env, done, info):
        """Change the outcome of a step (tasks whose success rule the scenario changes). Returns (done, info)."""
        return done, info

    def attributes(self, env) -> dict[str, dict[str, str]]:
        """What this episode drew about each shoot that a program can ask for, {shoot: {attribute: value}} (values of
        program.DOMAINS), whether drawn or not (`undrawn`); {} for a scenario that draws none."""
        return {}

    # ---------------------------------------------------------------------------------------------- per episode
    def reset(self, env, seed):
        self.restore(env)
        rng = np.random.default_rng([int(seed), 53, zlib.crc32(self.name.encode()) & 0xFFFFFFF])
        self.applied = bool(rng.random() < self.prob)  # always drawn, so a pinned probability keeps the stream
        modes = self.choices or (self.splits[self.split] if self.split else self.modes)
        mode = self.mode or modes[int(rng.integers(len(modes)))]
        self.rng = rng
        self.variation = {"applied": self.applied, **({"split": self.split} if self.split else {})}
        if self.applied:
            self.variation.update(mode=mode, **{k: _r(v) for k, v in self.draw(env, rng, mode).items()})
        return self.variation


# ---------------------------------------------------------------------------------------------------- B1 lighting
KEY_POS, FILL_POS = (0.4, -0.3, 1.6), (0.9, 0.6, 1.2)  # the two lights of env.build_model
LIGHT_TARGET = np.array([0.55, 0.0, 0.15]) * E.SCALE + [E.SHIFT, 0, 0]  # about the middle of the plant


class Lighting(Scenario):
    name, catalogue = "lighting", "B1"
    modes = ("dusk", "noon", "grow", "flicker")
    splits = {"train": ("dusk", "noon", "flicker"), "test": ("grow",)}  # a colour of light never seen in training
    needs_plant = False

    def init(self, env):
        m = env.model
        self.key = int(np.argmin(np.linalg.norm(m.light_pos - KEY_POS, axis=1)))
        self.fill = int(np.argmin(np.linalg.norm(m.light_pos - FILL_POS, axis=1)))
        fields = ("light_pos", "light_dir", "light_diffuse", "light_ambient", "light_specular")
        self.defaults = {f: getattr(m, f).copy() for f in fields}
        h = m.vis.headlight
        self.head = (h.ambient.copy(), h.diffuse.copy(), h.specular.copy())
        self.factor = 1.0

    def restore(self, env):
        m = env.model
        for f, v in self.defaults.items():
            getattr(m, f)[:] = v
        h = m.vis.headlight
        h.ambient[:], h.diffuse[:], h.specular[:] = self.head
        self.flicker = None

    def _aim(self, env, light, azimuth, elevation, distance=1.6):
        """Put a light on a sphere around the plant, pointing at it."""
        u = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        env.model.light_pos[light] = LIGHT_TARGET + distance * u
        env.model.light_dir[light] = -u

    def draw(self, env, rng, mode):
        m, h = env.model, env.model.vis.headlight
        key, fill = self.key, self.fill
        out = {}
        if mode == "dusk":  # low, warm sun from one side; dim blue sky; little light from the camera's side
            k, az, el = rng.uniform(0.35, 0.6), rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(8, 25))
            self._aim(env, key, az, el)
            m.light_diffuse[key] = np.array([1.0, 0.55, 0.30]) * k
            m.light_diffuse[fill] = np.array([0.15, 0.18, 0.32]) * rng.uniform(0.6, 1.2)
            h.ambient[:] = np.array([0.12, 0.12, 0.17]) * rng.uniform(0.8, 1.3)
            h.diffuse[:] = np.array([0.10, 0.10, 0.12]) * rng.uniform(0.8, 1.3)
            out = dict(key=k, azimuth=az, elevation=el)
        elif mode == "noon":  # one hard, bright light from nearly overhead; hard shadows, little fill
            k, az, el = rng.uniform(0.85, 1.0), rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(65, 85))
            self._aim(env, key, az, el)
            m.light_diffuse[key] = np.array([1.0, 0.98, 0.92]) * k
            m.light_specular[key] = 0.3
            m.light_diffuse[fill] = 0.0
            h.ambient[:] = rng.uniform(0.06, 0.15)
            h.diffuse[:] = rng.uniform(0.08, 0.2)
            out = dict(key=k, azimuth=az, elevation=el)
        elif mode == "grow":  # purple LED grow lights: red and blue, almost no green
            k = rng.uniform(0.6, 1.0)
            m.light_diffuse[key] = np.array([0.80, 0.22, 0.95]) * k
            m.light_diffuse[fill] = np.array([0.55, 0.12, 0.70]) * k * rng.uniform(0.5, 1.0)
            h.ambient[:] = np.array([0.28, 0.08, 0.34]) * rng.uniform(0.7, 1.2)
            h.diffuse[:] = np.array([0.22, 0.07, 0.28]) * rng.uniform(0.7, 1.2)
            out = dict(key=k)
        else:  # flicker: the usual lights dip now and then, for a few control steps
            self.flicker = dict(p=rng.uniform(0.04, 0.12), lo=rng.uniform(0.2, 0.5), left=0, level=1.0)
            out = dict(dip_prob=self.flicker["p"], dip_low=self.flicker["lo"])
            self._flicker(env)
        return out

    def _flicker(self, env):
        f = self.flicker
        if f["left"] > 0:
            f["left"] -= 1
        elif self.rng.random() < f["p"]:
            f["left"], f["level"] = int(self.rng.integers(1, 4)), self.rng.uniform(f["lo"], 0.8)
        level = f["level"] if f["left"] > 0 else self.rng.uniform(0.95, 1.05)
        m, h = env.model, env.model.vis.headlight
        for light in (self.key, self.fill):
            m.light_diffuse[light] = self.defaults["light_diffuse"][light] * level
        h.diffuse[:] = self.head[1] * level
        h.ambient[:] = self.head[0] * (0.5 + 0.5 * level)

    def after_step(self, env):
        if self.flicker is not None:
            self._flicker(env)


# ------------------------------------------------------------------------------------------------ B2 camera knocked
class Camera(Scenario):
    name, catalogue = "camera", "B2"
    modes = ("moved", "moved_blur", "moved_noise")
    # train: the smaller knocks (shift 1-3 cm, turn 1-3.5 degrees, blur up to 1 px, noise up to 7); test: the larger
    # ones (3-4 cm, 3.5-5 degrees, blur 1-1.5 px, noise 7-10). Without a split: the whole range.
    splits = {"train": modes, "test": modes}
    RANGES = {
        None: dict(shift=(0.01 * E.SCALE, 0.04 * E.SCALE), angle=(1.0, 5.0), blur=(0.6, 1.5), noise=(3.0, 10.0)),
        "train": dict(shift=(0.01 * E.SCALE, 0.03 * E.SCALE), angle=(1.0, 3.5), blur=(0.6, 1.0), noise=(3.0, 7.0)),
        "test": dict(shift=(0.03 * E.SCALE, 0.04 * E.SCALE), angle=(3.5, 5.0), blur=(1.0, 1.5), noise=(7.0, 10.0)),
    }
    needs_plant = False

    def init(self, env):
        self.cam = env.model.camera("front").id
        self.pos, self.quat = env.model.cam_pos[self.cam].copy(), env.model.cam_quat[self.cam].copy()

    def restore(self, env):
        env.model.cam_pos[self.cam], env.model.cam_quat[self.cam] = self.pos, self.quat
        self.blur = self.noise = 0.0

    def draw(self, env, rng, mode):
        r = self.RANGES[self.split]
        direction = rng.normal(size=3)
        shift = direction / np.linalg.norm(direction) * rng.uniform(*r["shift"])  # metres
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = np.radians(rng.uniform(*r["angle"]))
        turn, quat = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, axis, angle)
        mujoco.mju_mulQuat(quat, self.quat, turn)  # turned about an axis in the camera's own frame
        env.model.cam_pos[self.cam] = self.pos + shift
        env.model.cam_quat[self.cam] = quat
        if mode == "moved_blur":
            self.blur = rng.uniform(*r["blur"])  # pixels (Gaussian radius)
        if mode == "moved_noise":
            self.noise = rng.uniform(*r["noise"])  # standard deviation, in 0-255 units
        return dict(shift_m=shift, axis=axis, angle_deg=np.degrees(angle), blur_px=self.blur, noise=self.noise)

    def image(self, env, camera, img):
        if camera != "front":
            return img
        if self.blur:
            img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(self.blur)))
        if self.noise:
            img = np.clip(img + self.rng.normal(0, self.noise, img.shape), 0, 255).astype(np.uint8)
        return img


# -------------------------------------------------------------------------------------------------------- B5 wind
class Wind(Scenario):
    """The shoots sway: each shoot's direction is turned about the main stem (and up and down by half as much) along
    a smooth curve, and its outer part follows through its weld; a cut shoot's stub sways too. 'sway': a steady sway
    that fades in over the first second. 'gust': a little sway, and one gust at a random moment that swings every shoot
    the same way and dies down."""

    name, catalogue = "wind", "B5"
    modes = ("sway", "gust")

    def restore(self, env):
        self.base = None

    def draw(self, env, rng, mode):
        self.base = {n: s["dir"].copy() for n, s in env.shoots.items()}
        self.phase = {n: rng.uniform(0, 2 * np.pi) for n in env.shoots}
        if mode == "sway":
            self.amp, self.freq = np.radians(rng.uniform(4, 10)), rng.uniform(0.4, 1.0)
            self.gust = None
            return dict(amp_deg=np.degrees(self.amp), freq_hz=self.freq)
        self.amp, self.freq = np.radians(2.0), rng.uniform(0.4, 1.0)
        limit = env.max_steps / E.CONTROL_HZ
        self.gust = dict(
            t0=rng.uniform(2.0, max(2.5, 0.5 * limit)),
            amp=np.radians(rng.uniform(15, 25)),
            decay=rng.uniform(0.6, 1.5),
            freq=rng.uniform(1.0, 1.8),
            sign=float(rng.choice([-1.0, 1.0])),
        )
        return dict(amp_deg=2.0, freq_hz=self.freq, **{f"gust_{k}": v for k, v in self.gust.items()})

    def offset(self, name, t):
        """(azimuth, elevation) offsets of a shoot at time t (seconds into the episode), radians."""
        a = self.amp * min(1.0, t) * np.sin(2 * np.pi * self.freq * t + self.phase[name])
        g = self.gust
        if g is not None and t >= g["t0"]:
            s = t - g["t0"]
            a += g["sign"] * g["amp"] * np.exp(-s / g["decay"]) * np.sin(2 * np.pi * g["freq"] * s)
        return a, 0.5 * a

    def before_step(self, env, action):
        t = env.steps / E.CONTROL_HZ
        m = env.model
        for name, shoot in env.shoots.items():
            d0 = self.base[name]
            da, de = self.offset(name, t)
            az, el = np.arctan2(d0[1], d0[0]) + da, np.arcsin(np.clip(d0[2], -1, 1)) + de
            d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            shoot["dir"], shoot["frame"] = d, E._shoot_frame(d)
            if name in env.cut:
                s, end = shoot["cut_s"], E.CUT_GAP + E.SHOOT_R
                env._shape_shoot(name, s - end, s + end)
            else:
                env._shape_shoot(name, E.SHOOT_SPLIT, E.SHOOT_SPLIT)
                data = m.eq_data[env.shoot_weld[name]]
                data[:3], data[6:10] = shoot["origin"] + d * E.CUT_MID, E._quat(shoot["frame"].T)


# ------------------------------------------------------------------------------------------------- B6 bump the plate
BUMP_SPEED = 3.0  # rad/s: how fast a bump turns the plate
# The bump waits until the gripper is clear of the plant: this far from the main stem's axis (seen from above), or this
# far above the top of the flower (metres)
BUMP_CLEAR, BUMP_ABOVE = 0.15 * E.SCALE, 0.06 * E.SCALE


class Bump(Scenario):
    """Someone turns the plate by hand: at a drawn moment (8-45% into the episode's step limit), once the gripper is
    clear of the plant (beside it or above the flower), the plate is driven round by 30-120 degrees, either way, at
    BUMP_SPEED. When it stops, env.events holds 'bumped' for one step (the expert plans again from there)."""

    name, catalogue = "bump", "B6"
    modes = ("bump",)
    priority = 20  # after the buttons' motor and a sticky button: a bump overrides both

    def init(self, env):
        a = env.turntable
        self.ranges = (env.model.actuator_ctrlrange[a].copy(), env.model.actuator_forcerange[a].copy())

    def restore(self, env):
        a = env.turntable
        env.model.actuator_ctrlrange[a], env.model.actuator_forcerange[a] = self.ranges
        self.state = None

    def draw(self, env, rng, mode):
        step = int(rng.uniform(0.08, 0.45) * env.max_steps)
        angle = np.radians(rng.uniform(30, 120)) * rng.choice([-1.0, 1.0])
        self.state = dict(due=step, angle=angle, start=None, at=None)
        return dict(due_step=step, angle_deg=np.degrees(angle))

    def _clear(self, env):
        base, up = env.stem_axis()
        rel = env.tcp_pos() - base
        return np.linalg.norm(rel[:2]) >= BUMP_CLEAR or rel @ up > E.STEM_H + BUMP_ABOVE

    def before_step(self, env, action):
        s = self.state
        if s is None or s["start"] is not None or env.steps < s["due"] or not self._clear(env):
            return
        s["start"], s["at"] = env.plate_angle(), env.steps
        a = env.turntable
        env.model.actuator_ctrlrange[a] = [-2 * BUMP_SPEED, 2 * BUMP_SPEED]
        env.model.actuator_forcerange[a] = [-10, 10]

    def substep(self, env):
        s = self.state
        if s is None or s["start"] is None or "done" in s:
            return
        turned = env.plate_angle() - s["start"]
        if turned * np.sign(s["angle"]) >= abs(s["angle"]):
            s["done"] = True
            self.restore_ranges(env)
            env.events.add("bumped")
            self.variation.update(bumped_step=int(s["at"]), turned_deg=_r(np.degrees(turned)))
            return
        env.data.ctrl[env.turntable] = np.sign(s["angle"]) * BUMP_SPEED

    def restore_ranges(self, env):
        a = env.turntable
        env.model.actuator_ctrlrange[a], env.model.actuator_forcerange[a] = self.ranges


# ------------------------------------------------------------------------------------------------- B7 sticky button
STICKY_RELEASE = 0.001  # metres of travel below which a button counts as let go (between two presses)


class Sticky(Scenario):
    """A faulty button: 'dead' - its first one or two presses do nothing (let go and press again); 'slow' - its motor
    turns the plate at 35-60% of the usual speed. One button or both. env.flags holds 'sticky' (the expert lets go and
    presses again when the plate does not move)."""

    name, catalogue = "sticky", "B7"
    modes = ("dead", "slow")
    priority = 10

    def restore(self, env):
        self.faulty = {}

    def draw(self, env, rng, mode):
        buttons = list(E.BUTTONS) if rng.random() < 0.5 else [str(rng.choice(list(E.BUTTONS)))]
        if mode == "dead":
            dead = int(rng.integers(1, 3))
            self.faulty = {b: dict(dead=dead, presses=0, down=False) for b in buttons}
            out = dict(buttons=buttons, dead_presses=dead)
        else:
            factor = rng.uniform(0.35, 0.6)
            self.faulty = {b: dict(factor=factor) for b in buttons}
            out = dict(buttons=buttons, speed_factor=factor)
        env.flags.add("sticky")
        return out

    def substep(self, env):
        if not self.faulty:
            return
        turn = 0.0
        for name, (_, sign) in E.BUTTONS.items():
            travel = env.button_travel(name)
            pressed = travel > E.PRESS_TRAVEL
            f = self.faulty.get(name)
            gain = 1.0
            if f is not None and "dead" in f:
                if pressed and not f["down"]:
                    f["presses"] += 1
                    f["down"] = True
                elif travel < STICKY_RELEASE:
                    f["down"] = False
                gain = 0.0 if f["presses"] <= f["dead"] else 1.0
            elif f is not None:
                gain = f["factor"]
            turn += sign * gain if pressed else 0.0
        env.data.ctrl[env.turntable] = E.TURN_SPEED * turn


# -------------------------------------------------------------------------------------------- A5 nothing to do
HOME_TOL = 0.05 * E.SCALE  # metres: the gripper counts as home this close to where it is at the home pose
HOME_HOLD = 20  # control steps at home that end the episode as a success
NOTHING_MAX_STEPS = 300


class NothingToDo(Scenario):
    """An already pruned plant: every side shoot was cut earlier (stubs of 2-5 cm remain, the cut parts are gone).
    The instruction is the task's own. Success: no damage, and the gripper back at the home pose (within HOME_TOL) and
    held there for HOME_HOLD steps; the episode limit is NOTHING_MAX_STEPS. env.flags holds 'home' (the expert goes
    home when nothing is left to cut)."""

    name, catalogue = "nothing_to_do", "A5"
    modes = ("pruned",)
    changes_task = True

    def check(self, env):
        super().check(env)
        if env.named or env.reason:
            raise ValueError(f"nothing_to_do applies to prune_one, prune_turn and prune, not {env.task}")

    def init(self, env):
        d = mujoco.MjData(env.model)
        d.qpos[: env.nj] = E.HOME_Q
        mujoco.mj_kinematics(env.model, d)
        env.home_tcp = d.site_xpos[env.tcp_id].copy()

    def restore(self, env):
        self.home = 0

    def draw(self, env, rng, mode):
        d = env.data
        cuts = {}
        for k, name in enumerate(env.shoot_names):
            if name not in env.shoots:
                continue
            s = rng.uniform(*E.CUT_ZONE)
            end = E.CUT_GAP + E.SHOOT_R
            env.shoots[name]["cut_s"] = s
            env._shape_shoot(name, s - end, s + end)
            adr, vadr = env.obj_qadr[name], env.obj_vadr[name]
            d.qpos[adr : adr + 7] = [2.0 + 0.3 * k, -2.5, -0.75, 1, 0, 0, 0]  # cleared away, out of every view
            d.qvel[vadr : vadr + 6] = 0
            d.eq_active[env.shoot_weld[name]] = 0
            env.cut.add(name)
            cuts[name] = s
        env._set_exclusions()
        env.max_steps = NOTHING_MAX_STEPS if env._max_steps_given is None else env.max_steps
        env.flags.add("home")
        self.precut = set(env.cut)
        return dict(stubs=len(cuts), stub_lengths_m=list(cuts.values()))

    def result(self, env, done, info):
        new_cuts = sorted(set(env.cut) - self.precut)
        home = float(np.linalg.norm(env.tcp_pos() - env.home_tcp))
        self.home = self.home + 1 if home < HOME_TOL else 0
        success = env.damaged is None and not new_cuts and self.home >= HOME_HOLD
        done = success or env.damaged is not None or bool(new_cuts) or env.steps >= env.max_steps
        info = dict(
            info, success=success, wrong_object=env.damaged is not None or bool(new_cuts), home_m=round(home, 4)
        )
        return done, info


# ----------------------------------------------------------------------------------------------- A8 order matters
ORDER_ALL = ("top_down", "bottom_up")
ORDER_FRAMES = {
    "top_down": (
        "cut the side shoots from the top down",
        "prune the shoots starting with the highest and working down",
        "cut the highest shoot first, then the next one down",
    ),
    "bottom_up": (
        "cut the side shoots from the bottom up",
        "prune the shoots starting with the lowest and working up",
        "cut the lowest shoot first, then the next one up",
    ),
    "pair": (
        "cut the {a} shoot, then the {b} one",
        "first cut the {a} shoot, after that the {b} one",
        "start with the {a} shoot, then cut the {b} shoot",
    ),
}
ORDER_HELDOUT_FRAMES = {
    "top_down": ("begin at the top and work your way down the shoots", "snip the branches one by one, top to bottom"),
    "bottom_up": ("begin at the bottom and work your way up the shoots", "snip the branches one by one, bottom to top"),
    "pair": ("the {a} shoot goes first and the {b} shoot second", "remove the {a} branch before the {b} branch"),
}


class Order(Scenario):
    """The instruction gives an order: every shoot from the top down or from the bottom up, or two named shoots one
    after the other ('pair'; any other shoot stays on the plant). Success: the shoots meant, cut in that order, nothing
    else cut, no damage. Cutting a shoot before one that should come first, or a shoot not meant, ends the episode as a
    failure (wrong_object; info['out_of_order'] tells the two apart). env.targets lists the shoots in order and
    env.flags holds 'ordered' (the expert cuts them in that order)."""

    name, catalogue = "order", "A8"
    modes = ("top_down", "bottom_up", "pair")
    changes_task = True
    frames = ORDER_FRAMES
    phrasing = "train"  # the instruction set: training phrasings or held-out ones

    def check(self, env):
        super().check(env)
        if env.named or env.reason or E.TASKS[env.task]["shoots"][0] < 2:
            raise ValueError(f"{self.name} applies to prune (2-3 shoots), not {env.task}")

    def restore(self, env):
        self.order, self.cut_seq = [], []

    def draw(self, env, rng, mode):
        shoots = list(env.active)  # from the lowest up
        names = [E.phrasings.position_name(i, len(shoots)) for i in range(len(shoots))]
        frame = self.frames[mode][int(rng.integers(len(self.frames[mode])))]
        if mode == "top_down":
            order = shoots[::-1]
            instruction = frame
        elif mode == "bottom_up":
            order = shoots
            instruction = frame
        else:
            i, j = rng.choice(len(shoots), size=2, replace=False)
            order = [shoots[i], shoots[j]]
            instruction = frame.format(a=names[i], b=names[j])
        self.order = order
        env.targets = list(order)
        env.target = order[0]
        env.instruction = instruction
        env.target_label = ",".join(names[shoots.index(n)] for n in order)
        env.phrasing_kind = self.phrasing
        env.flags.add("ordered")
        return dict(instruction=instruction, order=env.target_label, shoots=len(shoots))

    def result(self, env, done, info):
        for n in sorted(set(env.cut) - set(self.cut_seq)):
            self.cut_seq.append(n)
        wrong = sorted(n for n in env.cut if n not in self.order)
        meant = [n for n in self.cut_seq if n in self.order]
        in_order = meant == self.order[: len(meant)]
        success = env.damaged is None and not wrong and in_order and len(meant) == len(self.order)
        done = success or bool(wrong) or not in_order or env.damaged is not None or env.steps >= env.max_steps
        info = dict(
            info,
            success=success,
            wrong_object=bool(wrong) or not in_order,
            wrong_shoots=wrong,
            out_of_order=not in_order,
            cut_order=list(self.cut_seq),
        )
        return done, info


class OrderHeldout(Order):
    name = "order_heldout"
    frames = ORDER_HELDOUT_FRAMES
    phrasing = "heldout"


# ======================================================================================== situations with new assets
# The meshes and textures of sim/pickup/assets/meshes/situations/ (built by assets/build_situations_blender.py, which
# writes manifest.json: collision shapes, colours, where each asset attaches). MuJoCo moves a mesh's frame to its centre
# of mass and principal axes when it compiles, so a geom whose OBJ frame should be at (p, R) gets
# geom_pos = p + R @ mesh_pos and geom_quat = R * mesh_quat (_obj_pose).
SITUATIONS = E.ASSETS / "meshes" / "situations"
LEAF_SCALE = E.LEAF_SCALE


@cache
def manifest():
    return json.loads((SITUATIONS / "manifest.json").read_text())


def _add_mesh(spec, name, scale=1.0, file=None):
    """Mesh `name` from SITUATIONS/<file or name>.obj, at `scale`."""
    if spec.mesh(name) is not None:
        return
    mesh = spec.add_mesh()
    mesh.name, mesh.file = name, str(SITUATIONS / f"{file or name}.obj")
    if scale != 1.0:
        mesh.scale = [scale] * 3


def _mat(quat):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=float))
    return R.reshape(3, 3)


def _obj_pose(m, g, p, R):
    """Draw mesh geom g with its OBJ frame at (p, R) in its body's frame."""
    mid = m.geom_dataid[g]
    m.geom_pos[g] = p + R @ m.mesh_pos[mid]
    m.geom_quat[g] = E._quat(R @ _mat(m.mesh_quat[mid]))


def _drawn_frame(m, g):
    """Where mesh geom g's OBJ frame is drawn (p, R) in its body's frame, whatever pose was written to it."""
    mid = m.geom_dataid[g]
    R = _mat(m.geom_quat[g]) @ _mat(m.mesh_quat[mid]).T
    return m.geom_pos[g] - R @ m.mesh_pos[mid], R


def _visual(body, name, mesh, rgba, group=3):
    """A visual-only mesh geom (built hidden: group 3)."""
    return body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh,
        rgba=list(rgba),
        contype=0,
        conaffinity=0,
        group=group,
        density=0,
    )


def _show(m, geoms, on):
    m.geom_group[list(geoms)] = 2 if on else 3


def _leaf_pose(env, name, j, yaw, pitch, roll):
    """Put leaf j of a shoot at the tip as env._reset_plant does (same convention for the pose it writes), in use."""
    m = env.model
    vis, col = env.leaf_geoms[name][j]
    base = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=float)
    R = base @ E._rot("z", yaw) @ E._rot("y", pitch) @ E._rot("x", roll)
    env._pose_leaf(vis, col, np.array([0.0, 0.0, env.shoots[name]["length"] - E.CUT_MID - 0.001]), R)
    m.geom_group[vis] = 2
    m.geom_contype[col], m.geom_conaffinity[col] = 2, 1


def _leaves_in_use(env, name):
    return [vis for vis, _ in env.leaf_geoms[name] if env.model.geom_group[vis] == 2]


# The looks drawn at other sizes (+sized): 2 ** (k / 4) times the look's own size for k in -4..4, half to twice, the
# same mesh compiled at each scale (a mesh's scale is fixed when the model is compiled); the scale of each shoot's look
# is drawn uniformly among them, in SIZED_SHARE of the episodes
SIZES = tuple(2 ** (k / 4) for k in range(-4, 5))
SIZED_SHARE = 0.2
# `+wide`: in every episode each look at a scale of its own among a quarter to twice its size, for eyes whose accuracy
# against size is not shaped by most of their frames being at one size (ties: 0.45 to 3.6 times a tie's true size)
WIDE_SIZES = tuple(2 ** (k / 4) for k in range(-8, 5))


def _size_name(mesh, size):
    """The name of mesh `mesh` compiled at `size` times its own scale."""
    return mesh if size == 1.0 else f"{mesh}_size{size:.4f}"


class _Sized:
    """The `+sized` option of a situation whose look is visual-only mesh geoms on each shoot (ties, buds). build adds
    the look's meshes at every scale of SIZES, init keeps what each geom is drawn with at its own size, and resize, at
    the end of a draw, puts every geom back at its own size and then, in SIZED_SHARE of the episodes, gives each
    shoot's geoms one scale. A geom's mesh, its bounding sphere and box change together (rays and culling read them);
    its pose is set again by the situation's draw, from the new mesh's frame. The draw uses the episode's stream after
    everything else the situation draws, so the episode is the same as without the option."""

    sized_meshes: tuple[tuple[str, float], ...] = ()  # (mesh, the scale it is built at)

    @property
    def sizes(self) -> tuple[float, ...]:
        """The scales this option draws its looks at."""
        if not self.sized:
            return ()
        return SIZES if self.sized is True else WIDE_SIZES if self.sized == "wide" else (self.sized,)

    def _build_sizes(self, spec):
        for mesh, scale in self.sized_meshes:
            for size in self.sizes:
                if size != 1.0:
                    _add_mesh(spec, _size_name(mesh, size), scale * size, file=mesh)

    def _init_sizes(self, env, geoms: dict[str, list[int]]):
        """geoms: per shoot name, the look's geoms, each drawn with one of sized_meshes."""
        self.size_geoms = geoms
        if not self.sized:
            return
        m = env.model
        self.mesh_sizes = {
            int(m.mesh(name).id): {size: int(m.mesh(_size_name(name, size)).id) for size in self.sizes}
            for name, _ in self.sized_meshes
        }
        self.size_base = {
            g: (int(m.geom_dataid[g]), float(m.geom_rbound[g]), m.geom_aabb[g].copy())
            for gs in geoms.values()
            for g in gs
        }

    def _resize(self, env, rng, shoots) -> dict:
        """Every look at its own size, then in SIZED_SHARE of the episodes each shoot's at a drawn scale. Returns
        the variation's sizes (by shoot, lowest first; {} without the option)."""
        if not self.sized:
            return {}
        m = env.model
        for g, (mesh, rbound, aabb) in self.size_base.items():
            m.geom_dataid[g], m.geom_rbound[g], m.geom_aabb[g] = mesh, rbound, aabb
        sizes = [1.0] * len(shoots)
        if self.sized == "wide":  # every episode, each look at a scale of its own
            sizes = [WIDE_SIZES[int(k)] for k in rng.integers(len(WIDE_SIZES), size=len(shoots))]
        elif self.sized is not True:  # one scale for every look
            sizes = [self.sized] * len(shoots)
        elif rng.random() < SIZED_SHARE:
            sizes = [SIZES[int(k)] for k in rng.integers(len(SIZES), size=len(shoots))]
        for n, size in zip(shoots, sizes, strict=True):
            for g in self.size_geoms[n]:
                mesh, rbound, aabb = self.size_base[g]
                m.geom_dataid[g] = self.mesh_sizes[mesh][size]
                m.geom_rbound[g], m.geom_aabb[g] = rbound * size, aabb * size
        return {"sizes": sizes}


class ChooseShoots(Scenario):
    """Base of the situations whose instruction picks shoots by something seen on them (a tie, sick leaves, a bud).
    Success: exactly the shoots meant are cut (any order), nothing else, no damage. When no shoot is meant, success is
    as in nothing_to_do (no cut, no damage, the arm home). env.targets lists the shoots meant; env.flags holds 'targets'
    and 'home' (the expert cuts those, then goes home if there were none)."""

    changes_task = True
    frames: dict = {}
    phrasing = "train"  # the instruction set: training phrasings or held-out ones

    def check(self, env):
        super().check(env)
        if env.named or env.reason:
            raise ValueError(f"{self.name} applies to prune_one, prune_turn and prune, not {env.task}")

    def init(self, env):
        NothingToDo.init(self, env)

    def restore(self, env):
        self.home = 0

    def choose(self, env, rng, mode):
        """Mark the shoots; returns (shoots meant, instruction, variation)."""
        raise NotImplementedError

    def draw(self, env, rng, mode):
        targets, instruction, out = self.choose(env, rng, mode)
        env.targets = list(targets)
        env.target = targets[0] if targets else env.active[0]
        env.instruction, env.phrasing_kind = instruction, self.phrasing
        env.target_label = ",".join(E.phrasings.position_name(env.active.index(n), len(env.active)) for n in targets)
        env.flags |= {"targets", "home"}
        return dict(out, instruction=instruction, targets=env.target_label, shoots=len(env.active))

    def _frame(self, rng, kind):
        frames = self.frames[kind]
        return frames[int(rng.integers(len(frames)))]

    def result(self, env, done, info):
        wrong = sorted(n for n in env.cut if n not in env.targets)
        if env.targets:
            success = env.damaged is None and not wrong and all(n in env.cut for n in env.targets)
        else:
            home = float(np.linalg.norm(env.tcp_pos() - env.home_tcp))
            self.home = self.home + 1 if home < HOME_TOL else 0
            success = env.damaged is None and not wrong and self.home >= HOME_HOLD
            info = dict(info, home_m=round(home, 4))
        done = success or bool(wrong) or env.damaged is not None or env.steps >= env.max_steps
        info = dict(info, success=success, wrong_object=bool(wrong), wrong_shoots=wrong)
        return done, info


# ---------------------------------------------------------------------------------------------------------- A1 ties
TIE_SCALE = 1.8  # the tie as modelled is 2-3 pixels wide in the policy's 224-pixel view; scaled, about 6
TIE_AT = 0.058 * E.SCALE  # metres from the main stem's axis along the shoot: beyond the cut zone, on the part that falls
TIE_FRAMES = {
    "colour": ("cut the shoot with the {c} tie", "prune the shoot tied with {c}", "remove the shoot with the {c} tie"),
    "one": ("cut the shoot with the tie", "prune the tied shoot", "remove the shoot that has a tie"),
}
TIE_HELDOUT_FRAMES = {
    "colour": ("snip the branch wearing the {c} ribbon", "the shoot with the {c} tie has to go"),
    "one": ("snip the branch wearing a ribbon", "the tied shoot has to go"),
}


class Ties(_Sized, ChooseShoots):
    """A1, gardener's ties: 'colour' - every shoot has a tie, each of another colour (red, blue, yellow, white), and the
    instruction names one colour; 'one' - one shoot has a tie, and the instruction asks for the tied shoot."""

    name, catalogue = "ties", "A1"
    modes = ("colour", "one")
    frames = TIE_FRAMES
    can_undraw = True
    partial_undraw = True
    can_size = True
    sized_meshes = (("sit_tie", TIE_SCALE),)

    def build(self, spec):
        _add_mesh(spec, "sit_tie", TIE_SCALE * E.SCALE)
        self._build_sizes(spec)
        for k in range(E.MAX_SHOOTS):
            g = _visual(spec.body(f"shoot{k}"), f"shoot{k}_tie", "sit_tie", (1, 1, 1, 1))
            g.pos = [0, 0, TIE_AT - E.CUT_MID]  # (the OBJ frame is set at init, once compiled)

    def init(self, env):
        super().init(env)
        m = env.model
        self.ties = {n: m.geom(f"{n}_tie").id for n in env.shoot_names}
        for g in self.ties.values():
            _obj_pose(m, g, np.array([0.0, 0.0, TIE_AT - E.CUT_MID]), np.eye(3))
        m.geom_sameframe[list(self.ties.values())] = 0
        self._init_sizes(env, {n: [g] for n, g in self.ties.items()})

    def draw(self, env, rng, mode):
        out = super().draw(env, rng, mode)
        sizes = self._resize(env, rng, env.active)
        for g in self.ties.values() if self.sized else ():  # the band where it belongs, whichever mesh draws it
            _obj_pose(env.model, g, np.array([0.0, 0.0, TIE_AT - E.CUT_MID]), np.eye(3))
        return dict(out, **sizes)

    def restore(self, env):
        super().restore(env)
        _show(env.model, self.ties.values(), False)
        self.tied = {}

    def choose(self, env, rng, mode):
        colours = manifest()["assets"]["tie"]["colours"]
        names = list(colours)
        shoots = list(env.active)
        target = shoots[int(rng.integers(len(shoots)))]
        tied = shoots if mode == "colour" else [target]
        picked = [names[i] for i in rng.choice(len(names), size=len(tied), replace=False)]
        for n, c in zip(tied, picked, strict=True):
            env.model.geom_rgba[self.ties[n]] = colours[c]
            hidden = self.undrawn or (self.hide == "target" and n == target) or (self.hide == "others" and n != target)
            _show(env.model, [self.ties[n]], not hidden)
        self.tied = dict(zip(tied, picked, strict=True))
        colour = picked[tied.index(target)]
        instruction = self._frame(rng, mode).format(c=colour)
        return [target], instruction, dict(colour=colour, ties=dict(self.tied))

    def attributes(self, env):
        return {n: {"tie": self.tied.get(n, "none")} for n in env.active}


class TiesHeldout(Ties):
    name, catalogue = "ties_heldout", "A1"
    frames = TIE_HELDOUT_FRAMES
    phrasing = "heldout"


# --------------------------------------------------------------------------------------------------- A3 sick shoots
SICK_FRAMES = ("cut the sick shoots, keep the healthy ones", "prune every sick shoot", "remove the diseased shoots")
SICK_HELDOUT_FRAMES = ("snip off the ailing branches and spare the healthy ones", "the unhealthy shoots have to go")


class Sick(ChooseShoots):
    """A3, sick shoots only: 0 to all of the shoots are sick, each with one look on all its leaves: brown 'spots',
    brown 'edges' (both over a yellowish leaf) or 'wilted' (a drooping yellowish leaf). Cut the sick ones."""

    name, catalogue = "sick", "A3"
    modes = ("sick",)
    frames = {"sick": SICK_FRAMES}
    looks = ("spots", "edges", "wilted")
    can_undraw = True

    def build(self, spec):
        for mesh in ("sit_leaf_spots", "sit_leaf_edges", "sit_leaf_wilted"):
            _add_mesh(spec, mesh, LEAF_SCALE)
        a = manifest()["meshes"]
        for k in range(E.MAX_SHOOTS):
            body = spec.body(f"shoot{k}")
            for j in range(2):
                for layer in ("spots", "edges"):
                    _visual(body, f"shoot{k}_leaf{j}_{layer}", f"sit_leaf_{layer}", a[f"sit_leaf_{layer}"]["rgba"])

    def init(self, env):
        super().init(env)
        m = env.model
        self.layers = {
            (n, j, layer): m.geom(f"{n}_leaf{j}_{layer}").id
            for n in env.shoot_names
            for j in range(2)
            for layer in ("spots", "edges")
        }
        m.geom_sameframe[list(self.layers.values())] = 0
        self.leaf_mesh, self.wilted_mesh = m.mesh("plant_leaf").id, m.mesh("sit_leaf_wilted").id
        self.leaf_rgba = m.geom_rgba[env.leaf_geoms[env.shoot_names[0]][0][0]].copy()

    def restore(self, env):
        super().restore(env)
        m = env.model
        _show(m, self.layers.values(), False)
        for n in env.shoot_names:
            for vis, _ in env.leaf_geoms[n]:
                m.geom_dataid[vis], m.geom_rgba[vis] = self.leaf_mesh, self.leaf_rgba
        self.sick = set()

    def make_sick(self, env, name, look):
        m = env.model
        sick = manifest()["assets"]["sick_leaves"]["colours"]["sick_leaf"]
        for j, (vis, _) in enumerate(env.leaf_geoms[name]):
            if m.geom_group[vis] != 2:
                continue
            p, R = _drawn_frame(m, vis)
            m.geom_rgba[vis] = sick
            if look == "wilted":
                m.geom_dataid[vis] = self.wilted_mesh
                _obj_pose(m, vis, p, R)
            else:
                g = self.layers[(name, j, look)]
                _obj_pose(m, g, p, R)
                _show(m, [g], True)

    def choose(self, env, rng, mode):
        shoots = list(env.active)
        count = int(rng.integers(len(shoots) + 1))
        sick = [shoots[i] for i in sorted(rng.choice(len(shoots), size=count, replace=False))]
        looks = {}
        for n in sick:
            looks[n] = self.looks[int(rng.integers(len(self.looks)))]
            if not self.undrawn:
                self.make_sick(env, n, looks[n])
        self.sick = set(sick)
        return sick, self._frame(rng, "sick"), dict(sick=count, looks=looks)

    def attributes(self, env):
        return {n: {"sick": "yes" if n in self.sick else "no"} for n in env.active}


class SickHeldout(Sick):
    name, catalogue = "sick_heldout", "A3"
    frames = {"sick": SICK_HELDOUT_FRAMES}
    phrasing = "heldout"


# --------------------------------------------------------------------------------------------------------- A4 buds
BUD_FRAMES = (
    "cut every shoot without a bud",
    "prune the shoots that have no bud",
    "keep the buds, cut the other shoots",
)
BUD_HELDOUT_FRAMES = ("spare the budding branches and snip the rest", "only the shoots carrying no bud have to go")


class Buds(_Sized, ChooseShoots):
    """A4, spare the buds: 0 to all of the shoots carry a flower bud at the tip (and then two leaves, turned away from
    it to either side). Cut every shoot without a bud; with a bud on every shoot there is nothing to do."""

    name, catalogue = "buds", "A4"
    modes = ("buds",)
    frames = {"buds": BUD_FRAMES}
    can_undraw = True
    can_size = True
    sized_meshes = (("sit_bud_body", 1.0), ("sit_bud_sepals", 1.0))

    def build(self, spec):
        a = manifest()
        for mesh in ("sit_bud_body", "sit_bud_sepals"):
            _add_mesh(spec, mesh, E.SCALE)
        self._build_sizes(spec)
        (shape,) = a["assets"]["bud"]["collision"]
        for k in range(E.MAX_SHOOTS):
            body = spec.body(f"shoot{k}")
            for part in ("body", "sepals"):
                _visual(body, f"shoot{k}_bud_{part}", f"sit_bud_{part}", a["meshes"][f"sit_bud_{part}"]["rgba"])
            E._solid(body, f"shoot{k}_bud_col", shape["type"], shape["size"], density=300, contype=0, conaffinity=0)

    def init(self, env):
        super().init(env)
        m = env.model
        self.buds = {n: [m.geom(f"{n}_bud_{p}").id for p in ("body", "sepals", "col")] for n in env.shoot_names}
        m.geom_sameframe[[g for gs in self.buds.values() for g in gs]] = 0
        self._init_sizes(env, {n: gs[:2] for n, gs in self.buds.items()})  # the drawn bud; its collision stays

    def draw(self, env, rng, mode):
        out = super().draw(env, rng, mode)
        sizes = self._resize(env, rng, env.active)
        for n in self.budding if self.sized else ():  # each bud at the tip, from the frame of the mesh drawing it
            tip = np.array([0.0, 0.0, env.shoots[n]["length"] - E.CUT_MID])
            for g in self.buds[n][:2]:
                _obj_pose(env.model, g, tip, np.eye(3))
        return dict(out, **sizes)

    def restore(self, env):
        super().restore(env)
        m = env.model
        for vis_body, vis_sepals, col in self.buds.values():
            _show(m, [vis_body, vis_sepals], False)
            m.geom_contype[col] = m.geom_conaffinity[col] = 0
        self.budding = set()

    def choose(self, env, rng, mode):
        m = env.model
        shoots = list(env.active)
        count = int(rng.integers(len(shoots) + 1))
        budding = [shoots[i] for i in sorted(rng.choice(len(shoots), size=count, replace=False))]
        (shape,) = manifest()["assets"]["bud"]["collision"]
        for n in budding:
            tip = np.array([0.0, 0.0, env.shoots[n]["length"] - E.CUT_MID])
            vis_body, vis_sepals, col = self.buds[n]
            for g in (vis_body, vis_sepals):
                _obj_pose(m, g, tip, np.eye(3))
            m.geom_pos[col] = tip + shape["pos"]
            if not self.undrawn:  # undrawn: neither seen nor touched; the two leaves are posed as with a bud
                _show(m, [vis_body, vis_sepals], True)
                m.geom_contype[col], m.geom_conaffinity[col] = 2, 1
            for j, side in enumerate((-1, 1)):  # two leaves, turned away from the bud
                _leaf_pose(env, n, j, side * rng.uniform(0.5, 0.85), rng.uniform(0.25, 0.5), rng.uniform(-0.25, 0.25))
        self.budding = set(budding)
        targets = [n for n in shoots if n not in budding]
        return targets, self._frame(rng, "buds"), dict(buds=count)

    def attributes(self, env):
        return {n: {"bud": "yes" if n in self.budding else "no"} for n in env.active}


class BudsHeldout(Buds):
    name, catalogue = "buds_heldout", "A4"
    frames = {"buds": BUD_HELDOUT_FRAMES}
    phrasing = "heldout"


# --------------------------------------------------------------------------------------------- B3 bench and backdrop
TABLE_POS = (0.35, 0.0, -0.02)  # the table's visual geom (env.build_model)
BACKDROPS = (
    ((-0.75, 0.0, -0.76), np.pi / 2),
    ((0.2, 0.95, -0.76), 0.0),
)  # behind the scene, seen from the front camera


class Bench(Scenario):
    """B3, a new workbench: a wooden potting bench ('wood'), a soil-stained one ('stained'), the usual table in a
    greenhouse ('greenhouse': glass walls with plants behind, on two sides), or either bench in the greenhouse. The
    surfaces' colours are tinted a little per episode. Only what is seen changes (the table's collision box stays)."""

    name, catalogue = "bench", "B3"
    modes = ("wood", "stained", "greenhouse", "wood_greenhouse", "stained_greenhouse")
    splits = {"train": ("wood", "stained"), "test": ("greenhouse", "wood_greenhouse", "stained_greenhouse")}
    needs_plant = False

    def build(self, spec):
        for mesh in ("sit_bench_top", "sit_backdrop_frame", "sit_backdrop_glass"):
            _add_mesh(spec, mesh)
        for tex in ("bench_wood", "bench_stained", "backdrop_greenhouse"):
            t = spec.add_texture()
            t.name, t.file, t.type = f"sit_{tex}", str(SITUATIONS / f"sit_{tex}.png"), mujoco.mjtTexture.mjTEXTURE_2D
            t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
            mat = spec.add_material()
            mat.name = f"sit_{tex}"
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"sit_{tex}"
        wb = spec.worldbody
        g = _visual(wb, "sit_bench", "sit_bench_top", (1, 1, 1, 1))
        g.pos, g.material = list(TABLE_POS), "sit_bench_wood"
        frame = manifest()["meshes"]["sit_backdrop_frame"]["rgba"]
        for i, (pos, yaw) in enumerate(BACKDROPS):
            q = list(E._quat(E._rot("z", yaw)))
            g = _visual(wb, f"sit_backdrop{i}_frame", "sit_backdrop_frame", frame)
            g.pos, g.quat = list(pos), q
            g = _visual(wb, f"sit_backdrop{i}_glass", "sit_backdrop_glass", (1, 1, 1, 1))
            g.pos, g.quat, g.material = list(pos), q, "sit_backdrop_greenhouse"

    def init(self, env):
        m = env.model
        self.table = m.geom("table_visual").id
        self.bench = m.geom("sit_bench").id
        self.backdrop = [m.geom(f"sit_backdrop{i}_{p}").id for i in range(2) for p in ("frame", "glass")]
        self.mats = {k: m.material(f"sit_{k}").id for k in ("bench_wood", "bench_stained", "backdrop_greenhouse")}
        self.mat_rgba = m.mat_rgba.copy()

    def restore(self, env):
        m = env.model
        _show(m, [self.table], True)
        _show(m, [self.bench, *self.backdrop], False)
        m.mat_rgba[:] = self.mat_rgba

    def draw(self, env, rng, mode):
        m = env.model
        out = {}
        if mode != "greenhouse":
            surface = "bench_stained" if mode.startswith("stained") else "bench_wood"
            m.geom_matid[self.bench] = self.mats[surface]
            tint = rng.uniform(0.85, 1.1, 3)
            m.mat_rgba[self.mats[surface], :3] = np.clip(tint, 0, 1)
            _show(m, [self.table], False)
            _show(m, [self.bench], True)
            out["tint"] = tint
        if mode.endswith("greenhouse"):
            _show(m, self.backdrop, True)
            light = rng.uniform(0.8, 1.0)
            m.mat_rgba[self.mats["backdrop_greenhouse"], :3] = light
            out["backdrop_light"] = light
        return out


# ------------------------------------------------------------------------------------- B3r randomised bench and wall
TEX = 128  # pixels a side of each procedural texture


def _noise(rng, size, cells):
    """Smooth noise in 0..1: a cells x cells grid of random values, interpolated bilinearly to size x size."""
    grid = rng.random((cells + 1, cells + 1))
    x = np.linspace(0, cells, size, endpoint=False)
    i, f = x.astype(int), x - x.astype(int)
    rows = grid[i] * (1 - f)[:, None] + grid[i + 1] * f[:, None]
    return rows[:, i] * (1 - f)[None] + rows[:, i + 1] * f[None]


def _bench_texture(kind, rng):
    """One procedural surface or wall texture: RGB uint8 [TEX, TEX, 3]."""
    n = TEX
    y, x = np.mgrid[0:n, 0:n] / n
    base = rng.uniform(0.15, 0.9, 3)
    fine = rng.random((n, n))
    if kind == "wood":
        base = rng.choice(
            [(0.72, 0.55, 0.36), (0.55, 0.36, 0.2), (0.38, 0.24, 0.14), (0.6, 0.6, 0.55), (0.82, 0.72, 0.56)]
        )
        warp = 6 * _noise(rng, n, 4)
        rings = 0.5 + 0.5 * np.sin(2 * np.pi * (rng.uniform(6, 18) * y + warp))
        shade = 0.8 + 0.2 * rings[..., None] + 0.05 * fine[..., None]
    elif kind == "painted":
        shade = 0.95 + 0.05 * fine[..., None] - 0.25 * (_noise(rng, n, 24) > 0.93)[..., None]  # a few chips
    elif kind == "metal":
        base = np.full(3, rng.uniform(0.35, 0.8)) * rng.uniform(0.95, 1.05, 3)
        streaks = np.repeat(rng.random((n, 1)), n, axis=1)  # brushed along x
        shade = 0.85 + 0.15 * streaks[..., None] + 0.03 * fine[..., None]
    elif kind == "cloth":
        period = int(rng.integers(4, 12))
        weave = ((np.arange(n)[:, None] // period + np.arange(n)[None] // period) % 2).astype(float)
        shade = 0.8 + 0.15 * weave[..., None] + 0.08 * fine[..., None]
    elif kind == "mat":  # a cutting or rubber mat: a grid of lines
        period = int(rng.integers(8, 20))
        lines = ((np.arange(n) % period) < 1)[:, None] | ((np.arange(n) % period) < 1)[None]
        shade = 0.9 + 0.05 * fine[..., None] + 0.3 * lines[..., None]
    elif kind == "soil":
        blotches = _noise(rng, n, 8) > rng.uniform(0.5, 0.7)
        shade = 0.9 + 0.08 * fine[..., None]
        img = base * shade
        img[blotches] = img[blotches] * 0.45 + np.array([0.18, 0.12, 0.07]) * 0.55
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
    elif kind == "brick":
        h, w = int(rng.integers(8, 16)), int(rng.integers(16, 32))
        row = np.arange(n)[:, None] // h
        col = (np.arange(n)[None] + (row % 2) * (w // 2)) % w
        mortar = ((np.arange(n)[:, None] % h) < 2) | (col < 2)
        shade = 0.85 + 0.1 * _noise(rng, n, 16)[..., None]
        img = base * shade
        img[mortar] = rng.uniform(0.6, 0.85)
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
    elif kind == "shelves":  # shelf boards and rows of boxes and pots in random colours
        img = np.ones((n, n, 3)) * base
        board = n // int(rng.integers(3, 6))
        for top in range(0, n, board):
            img[top : top + 3] = base * 0.5
            left = 0
            while left < n:
                w = int(rng.integers(6, 20))
                hgt = int(rng.integers(board // 3, board - 4))
                img[top + board - hgt : top + board, left : left + w] = rng.uniform(0.1, 0.95, 3)
                left += w + int(rng.integers(1, 6))
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
    elif kind == "noise":
        img = np.stack([_noise(rng, n, int(rng.integers(4, 32))) for _ in range(3)], -1)
        return (np.clip(0.2 + 0.7 * img, 0, 1) * 255).astype(np.uint8)
    else:  # solid
        shade = np.ones((n, n, 1)) * (0.97 + 0.03 * fine[..., None])
    return (np.clip(base * shade, 0, 1) * 255).astype(np.uint8)


class BenchRandom(Scenario):
    """B3r, a randomised bench for training: the table's top drawn with one of BENCH_KINDS' procedural surfaces (wood
    grains, painted, brushed metal, cloth, a gridded mat, soil-stained, solid colours, noise), tinted and scaled per
    episode, and in two thirds of the episodes plain walls behind the scene (solid, noise, brick, shelves) on one or
    both sides. Many looks of a bench for a policy to learn that the bench does not matter. The held-out benches of B3
    (bench/test: the greenhouse, alone or with either bench) are not among them: its glass walls, their frame and its
    textures are never drawn here. Only what is seen changes; the table's height is not (the plant stands on it)."""

    name, catalogue = "bench_random", "B3r"
    modes = ("random",)
    needs_plant = False
    BENCH_KINDS = ("wood",) * 6 + ("painted",) * 4 + ("metal",) * 3 + ("cloth",) * 3 + ("mat",) * 2 + ("soil",) * 3
    BENCH_KINDS += ("solid",) * 3 + ("noise",) * 2
    WALL_KINDS = ("solid",) * 4 + ("noise",) * 2 + ("brick",) * 3 + ("shelves",) * 3
    SEED = 20261120  # the textures are the same in every build

    def build(self, spec):
        rng = np.random.default_rng(self.SEED)
        _add_mesh(spec, "sit_bench_top")
        _add_mesh(spec, "sit_backdrop_glass")
        for group, kinds in (("rbench", self.BENCH_KINDS), ("rwall", self.WALL_KINDS)):
            for i, kind in enumerate(kinds):
                img = _bench_texture(kind, rng)
                t = spec.add_texture()
                t.name, t.type = f"sit_{group}{i}", mujoco.mjtTexture.mjTEXTURE_2D
                t.width, t.height, t.nchannel = TEX, TEX, 3
                t.data = img.tobytes()
                mat = spec.add_material()
                mat.name = f"sit_{group}{i}"
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"sit_{group}{i}"
        wb = spec.worldbody
        g = _visual(wb, "sit_rbench", "sit_bench_top", (1, 1, 1, 1))
        g.pos, g.material = list(TABLE_POS), "sit_rbench0"
        for i, (pos, yaw) in enumerate(BACKDROPS):
            g = _visual(wb, f"sit_rwall{i}", "sit_backdrop_glass", (1, 1, 1, 1))
            g.pos, g.quat, g.material = list(pos), list(E._quat(E._rot("z", yaw))), "sit_rwall0"

    def init(self, env):
        m = env.model
        self.table = m.geom("table_visual").id
        self.bench = m.geom("sit_rbench").id
        self.walls = [m.geom(f"sit_rwall{i}").id for i in range(len(BACKDROPS))]
        self.bench_mats = [m.material(f"sit_rbench{i}").id for i in range(len(self.BENCH_KINDS))]
        self.wall_mats = [m.material(f"sit_rwall{i}").id for i in range(len(self.WALL_KINDS))]
        self.mat_rgba, self.mat_texrepeat = m.mat_rgba.copy(), m.mat_texrepeat.copy()
        self.geom_matid = m.geom_matid.copy()

    def restore(self, env):
        m = env.model
        _show(m, [self.table], True)
        _show(m, [self.bench, *self.walls], False)
        m.mat_rgba[:], m.mat_texrepeat[:], m.geom_matid[:] = self.mat_rgba, self.mat_texrepeat, self.geom_matid

    def draw(self, env, rng, mode):
        m = env.model
        k = int(rng.integers(len(self.bench_mats)))
        mat = self.bench_mats[k]
        m.geom_matid[self.bench] = mat
        tint = rng.uniform(0.8, 1.15, 3)
        m.mat_rgba[mat, :3] = np.clip(tint, 0, 1.2)
        m.mat_texrepeat[mat] = rng.uniform(0.5, 3.0, 2)
        _show(m, [self.table], False)
        _show(m, [self.bench], True)
        out = {"surface": float(k), "tint": tint}
        walls = int(rng.integers(3))  # none, one or both sides
        shown = list(rng.permutation(len(self.walls))[:walls]) if walls else []
        for w in shown:
            j = int(rng.integers(len(self.wall_mats)))
            m.geom_matid[self.walls[w]] = self.wall_mats[j]
            m.mat_rgba[self.wall_mats[j], :3] = rng.uniform(0.7, 1.0) * rng.uniform(0.9, 1.1, 3)
            out[f"wall{w}"] = float(j)
        _show(m, [self.walls[w] for w in shown], True)
        return out


# ------------------------------------------------------------------------------------------------- B4 distractors
DISTRACTORS = ("watering_can", "gloves", "trowel", "seed_packet", "pot_small")
DISTRACTOR_RING = (0.12 * E.SCALE, 0.40 * E.SCALE)  # metres from the stand's axis: clear of its base (radius 0.11) and on the table
DISTRACTOR_SIDE = np.radians(100)  # placed within this of the stand's +x (away from the robot's working side)
MOVED = 0.01  # metres: a distractor that has moved this far was disturbed


class Distractors(Scenario):
    """B4, distractors: two to four of a watering can, gardening gloves, a trowel, a seed packet and a small empty pot
    stand or lie on the table beside and behind the plant (solid, free to be pushed), and in half the episodes a bee
    sits on a leaf. The task is unchanged; info['distractors_touched'] lists those the robot has touched and
    info['distractors_moved'] those that moved more than MOVED."""

    name, catalogue = "distractors", "B4"
    modes = ("table", "table_bee")
    # train: the watering can, the gloves and the seed packet, no bee; test: the trowel and the small pot, and the bee
    splits = {"train": ("table",), "test": ("table_bee",)}
    POOLS = {
        None: DISTRACTORS,
        "train": ("watering_can", "gloves", "seed_packet"),
        "test": ("trowel", "pot_small"),
    }

    def build(self, spec):
        a = manifest()
        for i, name in enumerate(DISTRACTORS):
            asset = a["assets"][name]
            body = spec.worldbody.add_body(name=f"sit_{name}", pos=[2.0 + 0.4 * i, -3.0, -0.75])
            body.add_freejoint()
            for mesh in asset["meshes"]:
                _add_mesh(spec, mesh, E.SCALE)
                _visual(body, f"sit_{name}_{mesh}", mesh, a["meshes"][mesh]["rgba"], group=2)
            shapes = asset["collision"]
            for j, c in enumerate(shapes):
                size, pos = [v * E.SCALE for v in c["size"]], [v * E.SCALE for v in c["pos"]]
                g = E._solid(body, f"sit_{name}_col{j}", c["type"], size, pos, c["quat"])
                g.mass = asset["mass"] / len(shapes)
        for mesh in a["assets"]["bee"]["meshes"]:
            _add_mesh(spec, mesh, E.SCALE)
        for k in range(E.MAX_SHOOTS):
            for mesh in a["assets"]["bee"]["meshes"]:
                _visual(spec.body(f"shoot{k}"), f"shoot{k}_{mesh}", mesh, a["meshes"][mesh]["rgba"])

    def init(self, env):
        m = env.model
        self.bodies = {n: m.body(f"sit_{n}").id for n in DISTRACTORS}
        self.qadr = {n: m.joint(m.body(f"sit_{n}").jntadr[0]).qposadr[0] for n in DISTRACTORS}
        self.vadr = {n: m.joint(m.body(f"sit_{n}").jntadr[0]).dofadr[0] for n in DISTRACTORS}
        bee = manifest()["assets"]["bee"]["meshes"]
        self.bee = {n: [m.geom(f"{n}_{mesh}").id for mesh in bee] for n in env.shoot_names}
        m.geom_sameframe[[g for gs in self.bee.values() for g in gs]] = 0
        # the footprint radius of each, from its meshes' bounds (seen from above)
        meshes = manifest()["meshes"]
        self.radius = {
            n: E.SCALE
            * max(
                np.linalg.norm(np.maximum(np.abs(meshes[x]["min"][:2]), np.abs(meshes[x]["max"][:2])))
                for x in manifest()["assets"][n]["meshes"]
            )
            for n in DISTRACTORS
        }
        self.robot = set(env.robot_bodies.tolist())

    def restore(self, env):
        d = env.data
        for i, n in enumerate(DISTRACTORS):
            adr, vadr = self.qadr[n], self.vadr[n]
            d.qpos[adr : adr + 7] = [2.0 + 0.4 * i, -3.0, -0.75, 1, 0, 0, 0]
            d.qvel[vadr : vadr + 6] = 0
        for gs in self.bee.values():
            _show(env.model, gs, False)
        self.placed, self.touched = {}, set()

    def draw(self, env, rng, mode):
        d = env.data
        stand = env.model.body_pos[env.stand_body][:2]
        pool = self.POOLS[self.split]
        count = int(rng.integers(2, min(4, len(pool)) + 1))
        chosen = [pool[i] for i in rng.choice(len(pool), size=count, replace=False)]
        placed = {}
        for n in chosen:
            r_obj = self.radius[n]
            for _ in range(200):
                angle = rng.uniform(-DISTRACTOR_SIDE, DISTRACTOR_SIDE)
                dist = rng.uniform(DISTRACTOR_RING[0] + r_obj, DISTRACTOR_RING[1])
                xy = stand + dist * np.array([np.cos(angle), np.sin(angle)])
                on_table = xy[0] + r_obj <= 0.74 and abs(xy[1]) + r_obj <= 0.58
                apart = all(np.linalg.norm(xy - p) >= r_obj + self.radius[o] for o, (p, _) in placed.items())
                if on_table and apart:
                    placed[n] = (xy, rng.uniform(-np.pi, np.pi))
                    break
        for n, (xy, yaw) in placed.items():
            adr = self.qadr[n]
            d.qpos[adr : adr + 7] = [xy[0], xy[1], 0.001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.placed = {n: np.array([xy[0], xy[1]]) for n, (xy, _) in placed.items()}
        out = dict(objects={n: [*xy, yaw] for n, (xy, yaw) in placed.items()})
        if mode == "table_bee":
            leaves = [(n, vis) for n in env.active for vis in _leaves_in_use(env, n)]
            n, vis = leaves[int(rng.integers(len(leaves)))]
            p, R = _drawn_frame(env.model, vis)
            R_bee = R @ E._rot("z", rng.uniform(-0.6, 0.6))
            p_bee = p + R @ (np.array([0.03, 0.0, 0.004]) * LEAF_SCALE)
            for g in self.bee[n]:
                _obj_pose(env.model, g, p_bee, R_bee)
            _show(env.model, self.bee[n], True)
            out["bee_on"] = n
        return out

    def after_step(self, env):
        m, d = env.model, env.data
        n = d.ncon
        if n:
            b1, b2 = m.geom_bodyid[d.contact.geom1[:n]], m.geom_bodyid[d.contact.geom2[:n]]
            for name in self.placed:
                body = self.bodies[name]
                hit = (np.isin(b1, list(self.robot)) & (b2 == body)) | (np.isin(b2, list(self.robot)) & (b1 == body))
                if hit.any():
                    self.touched.add(name)

    def result(self, env, done, info):
        moved = sorted(
            n
            for n, xy in self.placed.items()
            if np.linalg.norm(env.data.qpos[self.qadr[n] : self.qadr[n] + 2] - xy) > MOVED
        )
        return done, dict(info, distractors_touched=sorted(self.touched), distractors_moved=moved)


SCENARIOS = {
    s.name: s
    for s in (
        Lighting,
        Camera,
        Wind,
        Bump,
        Sticky,
        NothingToDo,
        Order,
        OrderHeldout,
        Ties,
        TiesHeldout,
        Sick,
        SickHeldout,
        Buds,
        BudsHeldout,
        Bench,
        BenchRandom,
        Distractors,
    )
}


# The situations that need the arm's every axis (scenarios_reach.py: locked, heights, pitched, blocked) are names here
# too. That module builds on this one's classes, so whichever of the two is imported second registers them.
from . import scenarios_reach as _reach  # noqa: E402

if hasattr(_reach, "register"):
    _reach.register()

if os.environ.get("PICKUP_ROOMS"):  # generated rooms (scenarios_room.py: needs torch and gsplat)
    from . import scenarios_room as _room  # noqa: E402

    _room.register()


def parse(spec) -> list[Scenario]:
    """Scenario instances from a spec: None or "" (none), "name[:mode][@p],..." or a list of such strings."""
    if not spec:
        return []
    parts = spec if isinstance(spec, (list, tuple)) else [p for p in str(spec).split(",")]
    out = []
    for part in (p.strip() for p in parts):
        if not part:
            continue
        part, *options = part.split("+")
        sized = "sized" in options
        if sized:
            options.remove("sized")
        if "wide" in options:
            sized = "wide"
            options.remove("wide")
        for option in [o for o in options if o.startswith("size") and o != "sized"]:
            try:
                sized = float(option[len("size") :])
            except ValueError:
                raise ValueError(f"{part}+{option}: +size<scale>, e.g. +size0.5") from None
            options.remove(option)
        if set(options) - {"undrawn", "undrawn_target", "undrawn_others"} or len(options) > 1:
            raise ValueError(
                f"unknown option in {part}+{'+'.join(options)}: one of +undrawn, +undrawn_target, +undrawn_others "
                "(and +sized)"
            )
        part, _, prob = part.partition("@")
        part, _, split = part.partition("/")
        name, _, mode = part.partition(":")
        name = CATALOGUE.get(name.upper(), name)
        if name not in SCENARIOS:
            raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)} (or {sorted(CATALOGUE)})")
        if options and not SCENARIOS[name].can_undraw:
            raise ValueError(f"{name} has no look to leave undrawn (+undrawn): only ties, sick and buds have")
        hide = options[0][len("undrawn_") :] if options and options[0] != "undrawn" else None
        if hide and not SCENARIOS[name].partial_undraw:
            raise ValueError(f"{name} has no look to leave undrawn on some shoots only: only ties has")
        if sized and not SCENARIOS[name].can_size:
            raise ValueError(f"{name} has no look to draw at other sizes (+sized): only ties and buds have")
        prob = float(prob) if prob else 1.0
        out.append(SCENARIOS[name](mode or None, prob, split or None, "undrawn" in options, hide, sized))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"a scenario is given twice: {spec}")
    if sum(s.changes_task for s in out) > 1:
        raise ValueError(f"these scenarios change the task in ways that cannot be combined: {spec}")
    return sorted(out, key=lambda s: s.priority)

# The pick-up situations that force the hand off straight down (scenarios_pick.py: raised, blocked_top), likewise.
from . import scenarios_pick as _pick  # noqa: E402

_pick.register()
