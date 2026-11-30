"""Pick-up situations that force the hand off its usual straight-down approach (the AR4's full range of grip approaches):

  raised       P1  the target stands on a pedestal (PEDESTAL_H high): the hand comes at it level with the pedestal's
                   top, where a hand pointing straight down from high above, or a hand tilted low, has room.
  blocked_top  P2  a plate hangs above the target (PLATE_GAP above its top, PLATE_HALF wide): a hand coming straight
                   down meets it, so the hand comes in tilted or from the side, under the plate's edge.

Both keep the task's instruction and success rule (lift and hold). env.flags holds 'broad_pick': the expert then picks
with a broad approach (expert.ScriptedExpert._pick_orientation) checked against the scenario's obstacles, diverse or
not. The pedestal and the plate are mocap bodies (static, solid), parked out of view when unused.
"""

import mujoco
import numpy as np

from . import env as E
from . import scenarios as S
from .scenarios import Scenario

PEDESTAL_H = (0.04, 0.12)  # metres: the pedestal's height
PEDESTAL_HALF = 0.025  # metres: half its side (a 5 cm square column)
PLATE_GAP = (0.035, 0.06)  # metres above the target's top
PLATE_HALF = (0.05, 0.05, 0.003)  # half sizes: a 10 x 10 cm plate, 6 mm thick
GREY = (0.55, 0.55, 0.58, 1)
PARK = (2.5, -3.5, -0.7)


class _Prop(Scenario):
    """A solid mocap body near the target, placed per episode."""

    needs_plant = False
    body_name = ""
    half = (0.01, 0.01, 0.01)

    def check(self, env):
        super().check(env)
        if env.plant_task or env.cut_task or E.TASKS[env.task].get("aim"):
            raise ValueError(f"{self.name} applies to the pick-up tasks, not {env.task}")

    def build(self, spec):
        body = spec.worldbody.add_body(name=self.body_name, mocap=True, pos=list(PARK))
        g = body.add_geom(
            name=f"{self.body_name}_col",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(self.half),
            rgba=list(GREY),
            group=2,
            friction=[1.0, 0.005, 0.0001],
            condim=4,
        )
        g.solref, g.solimp = list(E.CONTACT_SOLREF), list(E.CONTACT_SOLIMP)

    def init(self, env):
        m = env.model
        self.mocap = int(m.body(self.body_name).mocapid[0])
        self.geom = m.geom(f"{self.body_name}_col").id

    def restore(self, env):
        env.data.mocap_pos[self.mocap] = PARK
        env.data.mocap_quat[self.mocap] = [1, 0, 0, 0]
        self.used = False

    def obstacles(self, env):
        return [self.geom] if self.used else []


class Raised(_Prop):
    name, catalogue = "raised", "P1"
    body_name = "pedestal"
    half = (PEDESTAL_HALF, PEDESTAL_HALF, PEDESTAL_H[1] / 2)

    def build(self, spec):
        super().build(spec)

    def draw(self, env, rng, mode):
        h = float(rng.uniform(*PEDESTAL_H))
        adr = env.obj_qadr[env.target]
        xy = env.data.qpos[adr : adr + 2].copy()
        # the column is built PEDESTAL_H[1] tall; sunk into the table to stand h high
        env.data.mocap_pos[self.mocap] = [xy[0], xy[1], h - PEDESTAL_H[1] / 2]
        env.data.qpos[adr + 2] += h
        env.flags.add("broad_pick")
        self.used = True
        return dict(height_m=h)


class BlockedTop(_Prop):
    name, catalogue = "blocked_top", "P2"
    body_name = "top_plate"
    half = PLATE_HALF

    def draw(self, env, rng, mode):
        adr = env.obj_qadr[env.target]
        xy = env.data.qpos[adr : adr + 2].copy()
        top = 2 * E.OBJECTS[env.target]["rest_z"]
        gap = float(rng.uniform(*PLATE_GAP))
        shift = rng.uniform(-0.015, 0.015, 2)  # not quite centred over the target
        env.data.mocap_pos[self.mocap] = [xy[0] + shift[0], xy[1] + shift[1], top + gap + PLATE_HALF[2]]
        env.flags.add("broad_pick")
        self.used = True
        return dict(gap_m=gap)


SCENARIOS = {s.name: s for s in (Raised, BlockedTop)}
CATALOGUE = {s.catalogue: s.name for s in SCENARIOS.values()}


def register():
    S.SCENARIOS.update(SCENARIOS)
    S.CATALOGUE.update(CATALOGUE)


register()
