"""Closed-loop evaluation of a policy served by `policy_server.py` in the pickup sim.

Evaluation seeds start at 1_000_000 and are disjoint from the demonstration seeds, so every
evaluated layout is unseen. Writes results.json (+ rollout videos) to --out.

  python -m sim.pickup.eval --task pick_cube --episodes 50 --port 6200 --out results/pickup/<run>

Reasoning tasks (reason_*) are reported by kind, phrasing and number of shoots, with the correct notes (notes.py)
written alongside every rollout. Three ways of running a policy on them:

  plain          the policy reads the instruction (as for every other task)
  reason-then-act  the server's policy writes a note every chunk and acts on it (model type reason_then_act);
                 --notes expert hands it the correct note instead, --notes swap a note about another shoot
  two-level      --subgoals: the served policy reads a sub-goal ("cut the middle shoot") as its instruction, from a
                 reasoner served on --reasoner_port (reasoner), from the correct notes (expert), or about another
                 shoot (swap)

The swap modes are the test that the text matters: if the policy cuts the shoot the note names rather than the one the
instruction means, it acts on the text. With --expert and --reasoner_port, the expert drives and the reasoner's notes
are compared with the correct ones at every chunk; --reason_check does the same with the served policy as the
reasoner (to evaluate a reasoner's checkpoints with eval.sh / eval_checkpoints.sh).

--see expert hands whoever writes the notes (a reasoner, or a policy that writes its own) the `see` field of the
correct note, what is on the stand, and lets it write the rest: how well it reasons when it sees correctly
(tutorial/architecture-v2.md, experiment E0).

--slow_level v2 puts the slow level of architecture v2 (slow_level.py) over the served policy, whose instruction is
then the slow level's sub-goal. Its scene memory takes the simulator's truth (--scene truth) or the percepts of the
eyes (--scene eyes), and it carries out the task's own program (--program gold) or the one a language model writes
(--program writer); the eyes and the writer are served by slow_server.py on --slow_port. While a fact is missing it
holds the arm still; with --recover N it hands the arm to a scripted move when nothing progresses, at most N times per
episode; when the fast level has gone for a shoot it cannot reach it takes the arm back to the start pose, at most
--resets times per episode (2 unless told otherwise; none with --aim); the episode ends once its verdict (complete or
failed) has stood for a while. Each episode records what it decided (per_episode[i]["v2"]), and results.json counts
its false completions apart from the successes.

--slow_level v3 is architecture v3's slow level (tutorial/architecture-v3.md): v2's, with the program evaluated in every
world the unknown facts allow, in stages (program.WorldPlan). --program gold is then the program of the situation the
episode draws (program.from_scenario: prune, order, nothing_to_do, ties, sick, buds and their held-out frames) as well
as a reasoning task's; --scene full gives it the simulator's whole state (every attribute, the card, every part) where
--scene truth gives what the cameras show. A fact about one shoot that is missing is held for (--inspect hold), shown
(--inspect show), or looked for by turning the plate with a scripted press of a button (--inspect turn:
slow_level.Look), bounded by one full turn of the plate; a shoot never seen (fewer than two parts known) is looked for
the same way, within the same bound. On a verdict the arm is taken home and held there (--home_move clear: back to the
lane in front of the plant, up and across, slow_level.HomeMove; line: the straight line in joint space of a reset's
scripted move, as E13 ran), and the episode ends once the verdict has stood and the arm has been home for a second; an
episode whose verdict is Failed is not solved, whatever the situation's success rule says (its record keeps the rule's
own verdict as rule_success). The cut gate (--gate) checks every control step's command to the jaws against the part
the plan authorised, and without --gate what it would have stopped is recorded only. results.json's v3 section counts
the episodes by situation, mode, shoots and cuts meant (slow_level.summary_v3).

--clear_start starts every episode from a pose drawn as --random_start draws it but clear of the plant
(expert.clear_start, --clearance), as architecture v3's evaluations start.

--scenario applies test situations (scenarios.py: lighting, camera, wind, bump, sticky, nothing_to_do, order, ...) on
top of the task; each episode records what its scenarios drew, and results.json counts the outcomes by variation.
Episodes of the same seeds with and without a scenario have the same layouts.

--record_scene DIR records a perception dataset of the rollouts as collect_scene.py writes one (the cameras, the plant
crop and the simulator's truth; eyes_data.py reads it), so that the eyes learn the states a policy reaches and the
expert never does, such as jaws shut beside a shoot they did not cut: every --record_stride-th control step of every
episode, from an offset drawn per episode as collect_scene.py draws it, and the first and the last observation, whoever
drives (the expert, a served policy, the slow level of v2 and its recoveries). Plant tasks only; results.json names the
dataset (record_scene) and is otherwise as without it.

The aim range's drills (aim_*, aim.py) are reported per drill: success, wrong targets, the steps of successful episodes
and how close the gripper came (aim_each takes the drills in turn, for equal numbers of each).
"""

import argparse
import io
import json
import re
import sys
import time
from collections import defaultdict, deque
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from PIL import Image

from . import reasoning
from .diagnostics import GraspProbe, summarize
from .disturb import Disturbance
from .env import BUTTONS, CONTROL_HZ, PRESS_TRAVEL, REACH_AZIMUTH, PickupEnv
from .scenarios_reach import grip_error

AUTHKEY = b"pickup-sim"  # must match policy_server.AUTHKEY (not imported: that module needs torch)
EVAL_SEED_START = 1_000_000


def write_json(path, data, **kwargs):
    """Write through a temporary file, so that a monitor reading `path` never sees half of it."""
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w") as f:
        json.dump(data, f, **kwargs)
    partial.replace(path)


def _jpeg(img, quality=95):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def connect(port, timeout_s=600):
    t0 = time.time()
    while True:
        try:
            return Client(("127.0.0.1", port), authkey=AUTHKEY)
        except (ConnectionRefusedError, OSError):
            if time.time() - t0 > timeout_s:
                raise
            time.sleep(1.0)


def image_offsets(image_names):
    """The frame offsets in a policy's image names ("front_t-20" -> -20), as the policy server reports them."""
    return sorted({int(name.rsplit("_t", 1)[1]) for name in image_names})


class FrameHistory:
    """The observations of an episode that a policy's images can reach back to, newest last.

    at(k) is the observation k control steps before the newest (k <= 0). An offset that reaches back before the first
    observation of the episode gives the first one: the training windows do the same (the preprocessing clips the
    frame index at the start of the episode). Offsets -1 and 0 are always kept, so that every request carries the
    images and joint states at t-1 and t whatever else the policy takes.
    """

    def __init__(self, first_obs, offsets=(-1, 0)):
        self.offsets = sorted({int(k) for k in offsets} | {-1, 0})
        if self.offsets[-1] > 0:
            raise ValueError(f"image offsets must be <= 0 (frames from the future): {self.offsets}")
        self.frames = deque([first_obs], maxlen=1 - self.offsets[0])

    def push(self, obs):
        self.frames.append(obs)

    def at(self, k):
        return self.frames[max(0, len(self.frames) - 1 + k)]


def command_smoothness(executed, seams) -> dict | None:
    """How smoothly the arm was commanded (joints, radians per control step): the mean size of the commands' second
    difference (jerkiness), and the mean jump from one command to the next at the steps where a new chunk took over
    against elsewhere (a seam between chunks)."""
    if len(executed) < 3:
        return None
    a = np.asarray(executed)[:, :-1]  # the arm's joints, not the gripper
    step = np.linalg.norm(np.diff(a, axis=0), axis=1)  # step[i]: from command i to command i + 1
    accel = np.linalg.norm(np.diff(a, n=2, axis=0), axis=1)
    at = sorted({s - 1 for s in seams if 1 <= s < len(a)})
    other = np.setdiff1d(np.arange(len(step)), at)
    return dict(
        second_difference=float(accel.mean()),
        seam_jump=float(step[at].mean()) if at else None,
        other_jump=float(step[other].mean()) if len(other) else None,
    )


def smoothness_summary(episodes) -> dict | None:
    rows = [e["smoothness"] for e in episodes if e.get("smoothness")]
    if not rows:
        return None
    out = {}
    for k in ("second_difference", "seam_jump", "other_jump"):
        values = [r[k] for r in rows if r[k] is not None]
        out[k] = float(np.mean(values)) if values else None
    return out


def infer_request(
    prev_obs,
    obs,
    prev_action,
    instruction,
    flow_steps,
    noise_seed=None,
    images_from=None,
    history=None,
    note_held=None,
    note_now=None,
    see=None,
):
    """The message that asks the policy server for an action chunk: both cameras' images, the joint states at t-1
    and t, the command the robot is under and the instruction. The images are those of `prev_obs` and `obs` (t-1 and
    t), or, with `history` (a FrameHistory whose newest observation is `obs`), one per offset it keeps, for policies
    that look further back. `images_from`: a pair of observations to take the images from instead (to show the policy
    stale images): the second for t, the first for every earlier offset. `note_held` / `note_now`: for a policy that
    writes notes, the note the client holds and a note to use instead of writing one; `see`: the first field of the
    note it is to write, given from outside (policy_server.py)."""
    if history is None:
        history = FrameHistory(prev_obs)
        history.push(obs)
    shown = history
    if images_from is not None:
        shown = FrameHistory(images_from[0], history.offsets)
        shown.push(images_from[1])
    images, points = {}, {}
    for k in history.offsets:
        frame = shown.at(k)
        for cam in PickupEnv.camera_names:
            images[f"{cam}_t{k}"] = _jpeg(frame[cam])
            if f"points_{cam}" in history.at(k):  # depth-lifted patches (env.points_enabled), with the true frame's
                points[f"{cam}_t{k}"] = np.asarray(history.at(k)[f"points_{cam}"]).tolist()
    return dict(
        cmd="infer",
        images=images,
        **({"points": points} if points else {}),
        state=[prev_obs["state"].tolist(), obs["state"].tolist()],
        prev_action=np.asarray(prev_action).tolist(),
        instruction=instruction,
        num_flow_steps=flow_steps,
        noise_seed=noise_seed,
        **({"note_held": note_held} if note_held is not None else {}),
        **({"note_now": note_now} if note_now is not None else {}),
        **({"see": see} if see is not None else {}),
    )


def write_video(path, frames, fps=20):
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        for f in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def trace_step(env, obs, action):
    """One control step of a rollout as plain numbers, recorded before `action` is applied."""

    def r(values):
        return [round(float(v), 4) for v in values]

    return dict(
        tcp=r(env.tcp_pos()),
        yaw=round(env.tcp_yaw(), 4),
        grip=round(float(obs["state"][-1]), 4),
        q=r(obs["state"][:-1]),
        action=r(action),
        objects={n: r([*env.object_pos(n), env.object_yaw(n)]) for n in env.active},
    )


def check_server(info, port, run, number, weights):
    """Stop if the server on `port` is not serving the checkpoint this evaluation is for.

    Two evaluations started on the same port both reach whichever server bound it first. Without this
    check the second one silently evaluates the other run's policy and files the result under its own
    name.
    """
    served = str(info.get("checkpoint", "")).replace("\\", "/")
    parts = served.split("/")
    m = re.fullmatch(r"(ema|checkpoint)_(\d+)\.pt", parts[-1])
    problems = []
    if run is not None and (len(parts) < 3 or parts[-3] != run):
        problems.append(f"run '{run}'")
    if number is not None and (m is None or int(m.group(2)) != number):
        problems.append(f"checkpoint {number}")
    if weights is not None and (m is None or (m.group(1) == "ema") != (weights == "ema")):
        problems.append(f"{weights} weights")
    if problems:
        sys.exit(
            f"[eval] the policy server on port {port} is serving {served}, not {', '.join(problems)}. "
            "Another evaluation is using this port; give each one its own (eval.sh picks a free port "
            "unless PICKUP_PORT is set)."
        )


def _wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _turning_summary(episodes):
    """Pruning: how efficiently the plant was turned. For one-shoot tasks, `needed` is the turn that brings the shoot
    to point at the robot the short way; a first press is `short_way` when it turns that way."""
    eps = [e for e in episodes if e.get("turned_deg") is not None]
    if not eps:
        return None
    pressed = [e for e in eps if e["first_press"] is not None and abs(e["start_offset_deg"]) > 25]
    ok = [e for e in eps if e["success"]]
    return dict(
        mean_turned_deg_success=float(np.mean([e["turned_deg"] for e in ok])) if ok else None,
        mean_needed_deg_success=float(np.mean([abs(e["start_offset_deg"]) for e in ok])) if ok else None,
        first_press_short_way=sum(e["first_press"] == np.sign(e["start_offset_deg"]) for e in pressed) / len(pressed)
        if pressed
        else None,
        pressed_when_out_of_reach=len(pressed) / max(1, sum(abs(e["start_offset_deg"]) > 25 for e in eps)),
    )


def _named_summary(episodes):
    """Named shoots: the named shoot cut cleanly (success), another shoot cut (wrong shoot), the plant damaged and out
    of time, as counts, overall and by phrasing kind ('train', or a kind of held-out phrasing), by named position and
    by the number of shoots on the plant."""

    def counts(eps):
        return dict(
            episodes=len(eps),
            successes=sum(e["success"] for e in eps),
            wrong_shoot=sum(bool(e["wrong_shoots"]) for e in eps),
            damaged=sum(e["damaged"] is not None for e in eps),
            timeout=sum(not e["success"] and not e["wrong_shoots"] and e["damaged"] is None for e in eps),
        )

    def by(field):
        return {str(v): counts([e for e in episodes if e[field] == v]) for v in sorted({e[field] for e in episodes})}

    n = len(episodes)
    total = counts(episodes)
    return dict(
        **total,
        wrong_shoot_rate=total["wrong_shoot"] / n,
        damaged_rate=total["damaged"] / n,
        by_phrasing_kind=by("phrasing_kind"),
        by_position=by("named"),
        by_shoots=by("shoots"),
    )


def _aim_summary(episodes):
    """Aim range: success, wrong targets, time and accuracy per drill (aim.summary)."""
    from .aim import summary

    return summary(episodes)


NOTE_SAME = "same"  # what a policy writes when the note it holds still stands (vla_foundry/data/processor/notes.py)


def note_agreement(written: str, correct: str) -> dict:
    """Which fields of a written note match the correct one (exact text after normalising spaces)."""
    a, b = reasoning.note_fields(written), reasoning.note_fields(correct)
    return {k: " ".join(a.get(k, "").split()) == " ".join(b[k].split()) for k in reasoning.NOTE_FIELDS if k in b}


def cut_place(env, name) -> dict:
    """Where the jaws were when shoot `name` was cut (just after the control step that cut it): the gripper's centre
    from the shoot's axis as grown, in mm, across it and along it from where it leaves the main stem."""
    a, d = env.shoot_axis(name)
    v = env.tcp_pos() - a
    along = float(v @ d)
    across = float(np.linalg.norm(v - along * d))
    return dict(shoot=name, across_mm=round(1000 * across, 1), along_mm=round(1000 * along, 1))


def grip_errors_summary(episodes) -> dict | None:
    """Every grip of the episodes (grip_errors, env.grip_error): the jaws' centre from the intended grip point, mm, in
    all (error_mm) and across the shoot in height (z, in its vertical plane) and laterally (level, across it): median of
    the absolute offset, standard deviation, 90th percentile of the absolute offset, and across the shoot in all (the
    root of both)."""
    cuts = [c for e in episodes for c in e.get("grip_errors", [])]
    if not cuts:
        return None
    z, lat = np.array([c["z_mm"] for c in cuts]), np.array([c["lat_mm"] for c in cuts])
    across = np.hypot(z, lat)
    total = np.array([c.get("error_mm", np.nan) for c in cuts])

    def stats(v, signed=True):
        a = np.abs(v)
        out = dict(median_abs=round(float(np.median(a)), 2), p90_abs=round(float(np.percentile(a, 90)), 2))
        if signed:
            out.update(mean=round(float(v.mean()), 2), sd=round(float(v.std()), 2))
        return out

    return dict(
        grips=len(cuts),
        error_mm=stats(total, signed=False),
        z_mm=stats(z),
        lat_mm=stats(lat),
        across_mm=stats(across, signed=False),
    )


def _approach_summary(episodes, plant):
    """Per approach bin (env.approach), as expert_check.py reports the expert: on the plant the closes and the grips
    made in each bin; on a pick the episodes whose last close was in the bin and how many were solved."""
    from .expert_check import approach_summary

    eps = [
        dict(
            targets=2 if plant else 1,
            grips=e.get("grip_errors", []) if plant else [],
            closes=e.get("approach_closes", []),
            success=e["success"],
        )
        for e in episodes
    ]
    return approach_summary(eps) if any(e["closes"] for e in eps) else None


def swap_shoot(env, seed):
    """For the test that the text matters: a shoot the instruction does not mean, chosen per seed."""
    others = [n for n in env.active if n not in env.targets]
    rng = np.random.default_rng([seed, 41])
    return others[int(rng.integers(len(others)))] if others else None


def _reason_summary(episodes):
    """Reasoning tasks: success, a shoot cut that was not meant, damage and running out of time, overall and by kind, by
    phrasing (train or a kind of held-out instruction), by number of shoots, and for the hidden kind by whether the card
    is out of view once the shoot faces the robot. With notes: how often each field of the policy's notes was right.
    With a swap: how often the policy cut the shoot the note named, and how often one the instruction meant."""

    def counts(eps):
        out = dict(
            episodes=len(eps),
            successes=sum(e["success"] for e in eps),
            wrong_shoot=sum(bool(e["wrong_shoots"]) for e in eps),
            damaged=sum(e["damaged"] is not None for e in eps),
            timeout=sum(not e["success"] and not e["wrong_shoots"] and e["damaged"] is None for e in eps),
        )
        swapped = [e for e in eps if e.get("swap_shoot")]
        if swapped:
            out["cut_note_shoot"] = sum(e["swap_shoot"] in e["cut_order"] for e in swapped)
            out["cut_meant_shoot"] = sum(any(c in e["targets_named"] for c in e["cut_order"]) for e in swapped)
        return out

    def by(field):
        values = sorted({str(e[field]) for e in episodes})
        return {v: counts([e for e in episodes if str(e[field]) == v]) for v in values}

    hidden = [e for e in episodes if e["kind"] == "hidden"]
    agreement = [a for e in episodes for a in e.get("note_agreement", [])]
    return dict(
        **counts(episodes),
        by_kind=by("kind"),
        by_phrasing=by("phrasing"),
        by_shoots=by("shoots"),
        hidden_by_card_at_reach={
            "out of view": counts([e for e in hidden if e["label_hidden_at_reach"]]),
            "in view": counts([e for e in hidden if not e["label_hidden_at_reach"]]),
        }
        if hidden
        else None,
        notes_right={k: float(np.mean([a[k] for a in agreement if k in a])) for k in reasoning.NOTE_FIELDS}
        if agreement
        else None,
        notes_written=sum(len(e.get("notes_written", [])) for e in episodes),
    )


def _scenario_summary(env, episodes):
    """Scenarios: success, damage, a wrong shoot (or a wrong order) and running out of time, overall and by the mode
    each scenario drew (or 'not applied')."""

    def counts(eps):
        return dict(
            episodes=len(eps),
            successes=sum(e["success"] for e in eps),
            damaged=sum(e["damaged"] is not None for e in eps),
            wrong=sum(e["wrong_object"] and e["damaged"] is None for e in eps),
            timeout=sum(not e["success"] and not e["wrong_object"] and e["damaged"] is None for e in eps),
            **(
                dict(
                    distractors_touched=sum(bool(e["distractors_touched"]) for e in eps),
                    distractors_moved=sum(bool(e["distractors_moved"]) for e in eps),
                )
                if eps and "distractors_touched" in eps[0]
                else {}
            ),
        )

    by_mode = {}
    for s in env.scenarios:
        modes = [e["scenario"][s.name].get("mode", "not applied") for e in episodes]
        by_mode[s.name] = {
            m: counts([e for e, x in zip(episodes, modes, strict=True) if x == m]) for m in sorted(set(modes))
        }
    return dict(spec=",".join(s.spec() for s in env.scenarios), **counts(episodes), by_mode=by_mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pick_cube")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed_start", type=int, default=EVAL_SEED_START)
    ap.add_argument("--port", type=int, default=6200)
    ap.add_argument("--exec_horizon", type=int, default=8, help="actions executed per predicted chunk")
    ap.add_argument("--flow_steps", type=int, default=10)
    ap.add_argument(
        "--latency_steps",
        type=int,
        default=0,
        help="asynchronous execution with this inference delay, in control steps (20 per second): a chunk is asked "
        "for when that many commands are left, from the observation then; they are executed while it is computed, and "
        "the chunk is used from that many steps on (0: the arm waits for every chunk, as before)",
    )
    ap.add_argument(
        "--async_mode",
        choices=["naive", "rtc"],
        default="naive",
        help="with --latency_steps: naive (the chunk's first steps are dropped) or rtc (the commands executed "
        "meanwhile are sent as the chunk's committed prefix: real-time chunking, a policy trained with "
        "model.rtc_max_delay)",
    )
    ap.add_argument(
        "--noise",
        choices=["fresh", "episode"],
        default="fresh",
        help="noise the sampler starts each chunk from: fresh every time, or the same for a whole episode",
    )
    ap.add_argument("--max_steps", type=int, default=None, help="episode length limit (default: the task's own)")
    ap.add_argument("--videos", type=int, default=5, help="number of rollouts to save as mp4")
    ap.add_argument(
        "--depth_noise",
        type=float,
        default=0.0,
        help="a policy with 4D positions: a stereo camera's depth errors at this level (depth_noise.py; 1: the OAK-D "
        "S2 as specified, 0: exact depth)",
    )
    ap.add_argument(
        "--points_off",
        nargs="*",
        default=[],
        help="a policy with 4D positions: these cameras' depth missing altogether (every patch without a place)",
    )
    ap.add_argument(
        "--traces",
        type=int,
        default=0,
        help="number of rollouts to save as JSON (per control step: joint angles, gripper, gripper position, "
        "object poses), for replays and plots",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--shutdown_server", action="store_true")
    ap.add_argument("--expert", action="store_true", help="run the scripted expert instead of a served policy")
    ap.add_argument("--expect_run", default=None, help="stop unless the server serves a checkpoint of this run")
    ap.add_argument("--expect_number", type=int, default=None, help="... and this checkpoint number")
    ap.add_argument("--expect_weights", choices=["raw", "ema"], default=None, help="... and this kind of weights")
    # Interventions for finding out what a policy's choices depend on.
    ap.add_argument("--expert_prefix", type=int, default=0, help="the scripted expert drives the first K steps")
    ap.add_argument(
        "--prefix_target",
        choices=["named", "distractor"],
        default="named",
        help="which object the expert prefix heads for: the named one, or another object in the layout",
    )
    ap.add_argument("--stale_images", action="store_true", help="keep sending the first frame's images")
    ap.add_argument(
        "--first_prev_action",
        choices=["hold", "expert"],
        default="hold",
        help="previous action sent with the first query: the hold command the robot is really under, or the "
        "expert's first command (what a training window padded by copying contains)",
    )
    # Disturbances: how does the policy cope when the scene changes under it? (disturb.py)
    ap.add_argument(
        "--disturb",
        choices=["none", "reach", "grasp", "drift"],
        default="none",
        help="move the named object once per episode: 'reach' at --disturb_step, while the gripper is on its way; "
        "'grasp' at the moment the gripper first closes, so that succeeding takes a second attempt; 'drift': the "
        "object keeps sliding on a smooth random path at --drift_cm_s until it is held",
    )
    ap.add_argument("--disturb_step", type=int, default=15)
    ap.add_argument("--disturb_mm", type=float, default=80.0, help="how far the object is moved")
    ap.add_argument(
        "--drift_cm_s",
        type=float,
        default=2.0,
        help="with --disturb drift: how fast the named object slides (cm/s), from the first step until it is held",
    )
    ap.add_argument(
        "--expert_side",
        choices=["clearance", "preferred"],
        default="clearance",
        help="with --expert, stems: which side the expert approaches from (see ScriptedExpert)",
    )
    ap.add_argument(
        "--expert_settle",
        action="store_true",
        help="with --expert, pruning: the expert closes the jaws only once the hand has settled at the cut",
    )
    ap.add_argument(
        "--expert_reactive",
        action="store_true",
        help="with --expert: the expert plans again when the object has moved or a grasp closed on nothing",
    )
    ap.add_argument(
        "--random_start",
        action="store_true",
        help="start every episode from a random gripper pose above the table instead of the home pose",
    )
    ap.add_argument(
        "--swap_positions",
        action="store_true",
        help="pick tasks: in every layout the named object trades places with one of the others (PickupEnv."
        "swap_positions), the instruction unchanged: the swapped-position split. With --seed_start 0 the layouts are "
        "the training demonstrations' own, the named object where another stood in them",
    )
    ap.add_argument(
        "--swap_target",
        action="store_true",
        help="v3, on a situation that picks one shoot by its look (ties): the shoot to cut is another one, chosen per "
        "seed (swap_shoot), named to the fast level by its place; the episode is solved when that shoot is cut and "
        "no other. Tells a fast level that follows its sub-goal from one that goes for the shoot with the look",
    )
    ap.add_argument(
        "--ready_start",
        action="store_true",
        help="start every episode as deployment would (rig.READY): from the home pose, a scripted move to the ready pose "
        "in front, then the policy",
    )
    ap.add_argument(
        "--clear_start",
        action="store_true",
        help="start every episode from a pose drawn as --random_start draws it, kept clear of the plant "
        "(expert.clear_start), as architecture v3's evaluations start",
    )
    ap.add_argument(
        "--clearance",
        type=float,
        default=None,
        help="with --clear_start: metres from the main stem's axis (seen from above) a start must keep below the top "
        "of the flower (default expert.CLEARANCE)",
    )
    # Reasoning tasks (see the module's docstring)
    ap.add_argument(
        "--notes",
        choices=["model", "expert", "swap", "reasoner"],
        default="model",
        help="a policy that writes notes: let it write them (model), hand it the correct ones (expert), notes about "
        "a shoot the instruction does not mean (swap), or the notes of the reasoner on --reasoner_port (reasoner: that "
        "reasoner thinks, the served policy acts)",
    )
    ap.add_argument(
        "--subgoals",
        choices=["none", "reasoner", "expert", "swap"],
        default="none",
        help="two-level: the served policy's instruction is a sub-goal, from the reasoner on --reasoner_port, from the "
        "correct notes, or about a shoot the instruction does not mean",
    )
    ap.add_argument(
        "--see",
        choices=["model", "expert"],
        default="model",
        help="who fills the `see` field of the notes (what is on the stand): the model that writes them, or the "
        "correct note (expert), after which the model writes the rest of each note",
    )
    ap.add_argument(
        "--aim",
        action="store_true",
        help="with --subgoals or --slow_level v2: the sub-goal the served policy is given carries its aim, what the "
        'shoot it names needs ("cut the lowest shoot, in reach", "..., press blue": reasoning.aimed_subgoal), for a '
        "fast level trained on the instruction type aim (dp_vit_lang_reactive_aim.yaml). From the note's aim field "
        "with --subgoals, from the scene memory's bearing of the part with v2",
    )
    ap.add_argument("--reasoner_port", type=int, default=None, help="port of a policy_server.py serving a reasoner")
    ap.add_argument(
        "--expect_reasoner_run", default=None, help="stop unless the reasoner serves a checkpoint of this run"
    )
    ap.add_argument(
        "--reason_check",
        action="store_true",
        help="the served policy is a reasoner: the expert drives and the server writes notes every chunk, compared "
        "with the correct ones",
    )
    ap.add_argument(
        "--scenario",
        default=None,
        help="test situations on top of the task (scenarios.py), comma-separated name[:mode][@p], e.g. 'wind' or "
        "'lighting:dusk,bump'",
    )
    ap.add_argument(
        "--leaf_fix",
        action="store_true",
        help="draw the plant's leaves where their collision boxes are (as in data from collect.py --leaf_fix)",
    )
    ap.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="camera images of this many pixels (square), as the policy was trained on (rerender.py --image_size)",
    )
    # Architecture v2 (see the module's docstring and slow_level.py)
    ap.add_argument(
        "--slow_level",
        choices=["none", "v2", "v3"],
        default="none",
        help="v2: the slow level of architecture v2 gives the served policy its sub-goals as its instruction; v3: that "
        "of architecture v3 (see the module's docstring)",
    )
    ap.add_argument(
        "--scene",
        choices=["truth", "eyes", "full"],
        default="truth",
        help="v2: what its scene memory takes, the simulator's truth or the percepts of the eyes on --slow_port; v3 "
        "also full, the simulator's whole state",
    )
    # Architecture v3 (see the module's docstring and slow_level.py)
    ap.add_argument(
        "--inspect",
        choices=["hold", "show", "turn"],
        default="hold",
        help="v3: a fact about one shoot that is missing, or a shoot never seen: hold (the fast level has no such "
        "skill yet), give the fast level 'show the <position> shoot', or turn the plate with a scripted press "
        "(slow_level.Look)",
    )
    ap.add_argument(
        "--home_move",
        choices=["clear", "line"],
        default="clear",
        help="v3: the arm's way home on a verdict: back to the lane in front of the plant, up and across "
        "(slow_level.HomeMove), or the straight line in joint space of a reset's scripted move (as E13 ran)",
    )
    ap.add_argument(
        "--gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="v3: the cut gate keeps the jaws at the cutting width when they would shut among the shoots anywhere but "
        "at the part authorised, and asks for a reset. Off (the default): what it would stop is recorded only",
    )
    ap.add_argument(
        "--slow_attribute_rule",
        choices=["row", "last", "angles", "sticky"],
        default="row",
        help="v3: when the memory takes an attribute as known: --slow_stable readings in a row (row), the last "
        "reading, a row from angles at least 30 degrees apart, or a row for the first value and a row from such "
        "angles for any change of it (sticky) (scene.SceneMemory, rule 8)",
    )
    ap.add_argument(
        "--slow_witness",
        action="store_true",
        help="v3: a part first seen whole is marked cut only where the jaws have shut at its height since "
        "(scene.SceneMemory, rule 9)",
    )
    ap.add_argument(
        "--program",
        choices=["gold", "writer"],
        default="gold",
        help="v2: the task's own program, or the one the language model on --slow_port writes for the instruction",
    )
    ap.add_argument("--slow_port", type=int, default=None, help="v2: port of a slow_server.py (eyes, writer)")
    ap.add_argument(
        "--slow_stable", type=int, default=None, help="v2: the memory's rows (default 1 for the truth, 3 for the eyes)"
    )
    ap.add_argument("--slow_p_min", type=float, default=0.7, help="v2: the confidence a percept needs to count")
    ap.add_argument(
        "--slow_unseen",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="v2: a part the eyes are sure of counts as being there although they see no camera show it (it is "
        "added, never marked cut by such sightings; scene.SceneMemory unseen). Default: on for --scene eyes, off "
        "for the truth (slow_level.DEFAULTS); --no-slow_unseen turns it off",
    )
    ap.add_argument(
        "--slow_revoke",
        type=int,
        default=None,
        help="v2: a part marked cut is unmarked after this many confident sightings in a row of it not cut "
        "(scene.SceneMemory revoke). 0: a cut is never unmarked. Default: 3 for --scene eyes, 0 for the truth",
    )
    ap.add_argument(
        "--patience", type=int, default=160, help="v2: control steps without progress before a recovery (--recover)"
    )
    ap.add_argument(
        "--recover",
        type=int,
        default=0,
        help="v2: the most recoveries per episode (a scripted move out of the plant); after them the slow level gives "
        "up. 0: none, and no limit on slowness but the episode's own",
    )
    ap.add_argument(
        "--resets",
        type=int,
        default=None,
        help="v2: the most resets per episode: when the fast level has set its jaws to cut a shoot that is out of "
        "reach without turning the plant, the arm is taken back to the start pose and the fast level chooses again "
        "(slow_level.Supervisor, rule e). Default: 2 (slow_level.RESETS), or 0 with --aim. 0: none, as in the runs "
        "made before that default",
    )
    ap.add_argument(
        "--slow_give_up",
        type=int,
        default=None,
        help="v2: control steps a verdict (complete or failed) must stand before the episode ends. Default: 80 for "
        "--scene eyes, 40 for the truth. The eyes' settings before these defaults: --no-slow_unseen --slow_revoke 0 "
        "--slow_give_up 40",
    )
    ap.add_argument(
        "--park_reset",
        action="store_true",
        help="put an unused side shoot back as built at every reset (as in data from collect.py --park_reset)",
    )
    ap.add_argument(
        "--record_scene",
        default=None,
        help="record a perception dataset of the rollouts into this new directory, as collect_scene.py writes one "
        "(the cameras, the plant crop and the simulator's truth), to train the eyes on; plant tasks only",
    )
    ap.add_argument(
        "--record_stride",
        type=int,
        default=4,
        help="with --record_scene: every stride-th control step is recorded (from an offset drawn per episode), and "
        "the first and the last of each episode",
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = PickupEnv(
        args.task,
        max_steps=args.max_steps,
        scenario=args.scenario,
        leaf_fix=args.leaf_fix,
        park_reset=args.park_reset,
        image_size=args.image_size,
    )
    env.swap_positions = args.swap_positions
    v3 = args.slow_level == "v3"
    assert not args.swap_target or (v3 and args.program == "gold"), "--swap_target is for --slow_level v3, gold"
    assert not (args.random_start and args.clear_start), "--random_start or --clear_start, not both"
    assert args.clearance is None or args.clear_start, "--clearance is for --clear_start"
    if not v3:
        assert args.scene != "full", "--scene full is architecture v3's oracle: use --slow_level v3"
        assert args.home_move == "clear", "--home_move is for --slow_level v3"
        assert (args.inspect, args.gate, args.slow_attribute_rule, args.slow_witness) == (
            "hold",
            False,
            "row",
            False,
        ), "--inspect, --gate, --slow_attribute_rule and --slow_witness are for --slow_level v3"
    if args.slow_level in ("v2", "v3"):  # checked before any server is reached
        assert env.plant_task, "--slow_level v2 reads a plant: it needs a plant task"
        assert not args.expert, "--slow_level v2 gives its sub-goals to a served policy: drop --expert"
        assert args.subgoals == "none", "--slow_level v2 is the slow level: it needs --subgoals none"
        assert args.notes != "reasoner" and not args.reason_check, "--slow_level v2 is the slow level: no reasoner"
        assert args.program == "writer" or env.reason or v3, (
            "--program gold is a reasoning task's own: use a reason_* task (or --slow_level v3, for a situation's)"
        )
        assert args.scene != "eyes" and args.program == "gold" or args.slow_port is not None, (
            "--scene eyes and --program writer are served by slow_server.py: give its --slow_port"
        )
        assert args.recover >= 0 and args.patience >= 1, "--recover must be 0 or more and --patience 1 or more"
        assert args.resets is None or args.resets >= 0, "--resets must be 0 or more"
        assert (args.slow_revoke is None or args.slow_revoke >= 0) and (
            args.slow_give_up is None or args.slow_give_up >= 0
        ), "--slow_revoke must be 0 or more and --slow_give_up 0 or more"
    else:
        assert (args.scene, args.program, args.slow_port, args.recover, args.resets) == (
            "truth",
            "gold",
            None,
            0,
            None,
        ), "--scene, --program, --slow_port, --recover and --resets are for --slow_level v2"
        assert (args.slow_unseen, args.slow_revoke, args.slow_give_up) == (None, None, None), (
            "--slow_unseen, --slow_revoke and --slow_give_up are for --slow_level v2"
        )
    recorder = None  # --record_scene: the perception dataset of the rollouts (collect_scene.SceneRecorder)
    if args.record_scene is not None:  # also checked before any server is reached
        dataset = Path(args.record_scene)
        assert env.plant_task, "--record_scene records the scene of a plant: it needs a plant task"
        assert args.record_stride >= 1, "--record_stride must be 1 or more"
        held = [dataset / "meta.json", dataset / "episodes.jsonl", *dataset.glob("episodes/*.parquet")]
        assert not any(path.exists() for path in held), (
            f"{dataset} already holds a perception dataset: record into a new directory rather than mix runs"
        )
        from .collect_scene import SceneRecorder, write_listing  # pyarrow: imported only when a dataset is recorded

        # keep_streams: the plant crop does not change the noise of a knocked camera's images that the policy is shown
        recorder = SceneRecorder(dataset, env, crop=True, stride=args.record_stride, keep_streams=True)
    else:
        assert args.record_stride == 4, "--record_stride is for --record_scene"
    writer = None
    if env.reason:
        from .notes import NoteWriter

        writer = NoteWriter(env)
    reasoner = reasoner_info = None
    if "reasoner" in (args.subgoals, args.notes) or (args.expert and args.reasoner_port is not None):
        assert env.reason and args.reasoner_port is not None, "a reasoner needs a reasoning task and --reasoner_port"
        reasoner = connect(args.reasoner_port)
        reasoner.send({"cmd": "info"})
        reasoner_info = reasoner.recv()
        check_server(reasoner_info, args.reasoner_port, args.expect_reasoner_run, None, None)
        assert reasoner_info.get("reasons"), "the server on --reasoner_port does not write notes"
    assert args.subgoals == "none" or env.reason, "--subgoals needs a reasoning task"
    assert not args.aim or args.subgoals != "none" or args.slow_level in ("v2", "v3"), (
        "--aim is the aim of a sub-goal: it needs --subgoals or --slow_level v2"
    )
    expert = conn = None
    if args.expert:
        from .expert import ScriptedExpert

        expert = ScriptedExpert(
            env, seed=0, reactive=args.expert_reactive, side=args.expert_side, settle=args.expert_settle
        )
        server_info = dict(
            policy="scripted expert", reactive=args.expert_reactive, side=args.expert_side, settle=args.expert_settle
        )
    else:
        conn = connect(args.port)
        conn.send({"cmd": "info"})
        server_info = conn.recv()
        check_server(server_info, args.port, args.expect_run, args.expect_number, args.expect_weights)
    # How far back the policy's images reach (t-1 and t unless its config takes older frames).
    offsets = image_offsets(server_info.get("image_names", [])) if conn is not None else [-1, 0]
    env.points_enabled = bool(server_info.get("points"))  # a policy with 4D positions: depth-lifted patches too
    if args.depth_noise > 0:
        from .depth_noise import DepthNoise

        env.depth_noise = DepthNoise(args.depth_noise)
    env.points_off = tuple(args.points_off)
    rta = conn is not None and bool(server_info.get("reasons"))  # the served policy writes notes itself
    if args.reason_check:
        assert rta and env.reason, "--reason_check needs a server that writes notes and a reasoning task"
        from .expert import ScriptedExpert

        reasoner, reasoner_info = conn, server_info
        expert = ScriptedExpert(
            env, seed=0, reactive=args.expert_reactive, side=args.expert_side, settle=args.expert_settle
        )
    assert args.notes == "model" or rta, "--notes expert / swap need a policy that writes notes"
    assert args.see == "model" or (env.reason and (reasoner is not None or rta)), (
        "--see expert needs a reasoning task and something that writes notes (a reasoner or a policy that does)"
    )
    pilot = None
    if expert is None and (args.expert_prefix > 0 or args.first_prev_action == "expert"):
        from .expert import ScriptedExpert

        pilot = ScriptedExpert(env, seed=0)
    starter = None
    if args.random_start or args.clear_start or args.ready_start:
        from .expert import CLEARANCE, ScriptedExpert, clear_start, random_start, ready_start

        starter = ScriptedExpert(env, seed=0)  # for its inverse kinematics only
        clearance = CLEARANCE if args.clearance is None else args.clearance
    slow = recovery = looking = None  # --slow_level v2: the slow level, a recovery in progress (slow_level.Recovery);
    # v3: a look in progress (slow_level.Look)
    if args.slow_level in ("v2", "v3"):
        from . import slow_level

        served = args.scene == "eyes" or args.program == "writer"
        slow = slow_level.SlowLevel(
            env,
            scene=args.scene,
            program=args.program,
            server=connect(args.slow_port) if served else None,
            stable=args.slow_stable,
            p_min=args.slow_p_min,
            patience=args.patience,
            max_recoveries=args.recover,
            give_up=args.slow_give_up,
            unseen=args.slow_unseen,
            revoke=args.slow_revoke,
            aim=args.aim,
            resets=args.resets,
            **(
                dict(
                    v3=True,
                    inspect=args.inspect,
                    gate=args.gate,
                    attribute_rule=args.slow_attribute_rule,
                    witness=args.slow_witness,
                )
                if v3
                else {}
            ),
        )
    home_hold = None  # v3: the command that holds the arm at the home pose, jaws open
    if v3:
        from .env import HOME_Q
        from .scenarios import HOME_HOLD

        home_hold = np.append(HOME_Q, slow_level.JAWS_OPEN).astype(np.float32)
    # --aim: a sub-goal goes to the served policy with what its shoot needs (the note's aim, or the scene memory's)
    goal_of = reasoning.aimed_subgoal if args.aim else reasoning.subgoal

    episodes, latencies = [], []
    L_async = args.latency_steps  # asynchronous execution (--latency_steps)
    per_target = defaultdict(lambda: [0, 0])
    t_start = time.time()
    for ep in range(args.episodes):
        seed = args.seed_start + ep
        obs, start_yaw = env.reset(seed=seed), 0.0
        if starter is not None and args.ready_start:
            obs, start_yaw = ready_start(env, starter)
        elif starter is not None and args.clear_start:
            obs, start_yaw = clear_start(env, starter, seed, clearance)
        elif starter is not None:
            obs, start_yaw = random_start(env, starter, seed)
        history, queue, frames, trace = FrameHistory(obs, offsets), [], [], []
        executed, seams = [], []  # the commands executed, and the steps where a new chunk's commands begin
        policy_queue, committed = False, []  # the queue holds the policy's commands; those committed to a request
        swapped_from = None  # --swap_target: the shoots the situation meant, before the swap
        if args.swap_target:
            assert len(env.targets) == 1, f"--swap_target needs a situation that means one shoot, not {env.targets}"
            swapped_from, env.targets = list(env.targets), [swap_shoot(env, seed)]
            env.target = env.targets[0]
        env.swapped_from = swapped_from
        cut_places = []  # v3: where the jaws were on each shoot they cut
        grip_errors = []  # plant tasks: each grip's offset from the intended grip point (env.grip_error)
        if slow is not None:  # v2: the episode's program and an empty memory; its own frames, for eyes that look back
            slow.reset()
            slow_history, recovery = FrameHistory(obs, slow.offsets), None
            homing, at_home = False, 0  # v3: the home move made for the verdict that stands; control steps at home
            looking = None  # v3, --inspect turn: the scripted turn of the plate for a look (slow_level.Look)
        if recorder is not None:
            recorder.start(seed)
        wrong_object = False  # a non-target object was lifted at any point in the episode
        caught = False  # the named object was lifted (stems: held) at some step, if only briefly
        probe = GraspProbe(env)
        disturbance = Disturbance(
            env, args.disturb, args.disturb_step, args.disturb_mm / 1000, seed=seed, speed=args.drift_cm_s / 100
        )
        if expert is not None:
            expert.reset(yaw=start_yaw)
        prefix_goal = None
        if pilot is not None:  # plan the prefix toward the chosen object; the instruction is unchanged
            named = env.target
            if args.prefix_target == "distractor":
                env.target = next(n for n in env.active if n != named)
            prefix_goal = env.target
            pilot.reset(yaw=start_yaw)
            env.target = named
        first_obs, first_query = obs, True
        done, info = False, {}
        # pruning efficiency: how far the plate turned, against how far the first shoot had to turn into reach
        turn = None
        if env.plant_task:
            # the shoot to cut first: the lowest in prune_one / prune_turn / prune, the named one in prune_named
            off0 = float(_wrap_pi(REACH_AZIMUTH - env.shoot_azimuth(env.target)))
            turn = dict(plate=env.plate_angle(), turned=0.0, offset0=off0, first_press=None)
        # reasoning tasks: the correct notes, the note the policy (or the reasoner) holds, a shoot to swap in, the
        # sub-goal handed to a two-level policy's fast level, the notes written and how they compare, the cuts in order
        held, subgoal, written, agreement, cut_order = "", None, [], [], []
        reasoned = ("", NOTE_SAME)  # --notes reasoner: the note the reasoner held and what it wrote at the last chunk
        swap = None
        if writer is not None:
            writer.reset()
            if "swap" in (args.notes, args.subgoals):
                swap = swap_shoot(env, seed)
        while not done:
            # --record_scene: what the cameras show and the simulator's truth, at the first step and every stride-th
            if recorder is not None and (env.steps == 0 or recorder.due()):
                recorder.frame(obs)
            if writer is not None:
                writer.update()
            # --see expert: what the correct note says is on the stand, for whoever writes the notes
            see = reasoning.note_fields(writer.note).get("see", "") if args.see == "expert" else None
            fresh = not queue and expert is None and not (pilot is not None and env.steps < args.expert_prefix)
            if reasoner is not None and (fresh or (expert is not None and env.steps % args.exec_horizon == 0)):
                request = infer_request(history.at(-1), obs, env.last_action, env.instruction, 0, history=history)
                reasoner.send({**request, "cmd": "reason", "note_held": held, **({} if see is None else {"see": see})})
                reply = reasoner.recv()
                reasoned = (held, reply["note_now"])  # what the reasoner held and what it wrote (for --notes reasoner)
                if reply["note_now"] != NOTE_SAME:
                    written.append([env.steps, reply["note_now"]])
                held = reply["note"]
                agreement.append(note_agreement(held, writer.note))
                subgoal = goal_of(held) or subgoal
            if slow is not None and fresh and recovery is None:  # v2: it looks where the policy needs a new chunk
                decision = slow.tick(obs, slow_history)
                if looking is not None and (not decision.turn or looking.done):
                    if not decision.turn:  # v3: the look is over: let go of the button, back to the lane, then on
                        looking.release()
                        recovery = None if looking.done else looking
                    looking = None
                if recovery is not None:  # the look's way back first; the next look decides again
                    pass
                elif decision.home:  # v3: a verdict: the arm goes home by a scripted move, and stays there
                    if not homing and not slow.at_home(obs["state"]):
                        if args.home_move == "clear":
                            recovery = slow_level.HomeMove(env)
                        else:
                            recovery = slow_level.Recovery(env, then_home=True)
                    else:
                        queue = [home_hold.copy()]
                    homing = True
                elif decision.turn and not decision.recover:  # v3, --inspect turn: a look; the plate is turned for it
                    homing = False
                    if looking is None:
                        looking = slow_level.Look(env, decision.turn)
                elif decision.recover:  # nothing has progressed for long: a scripted move first, then the policy
                    homing = False
                    recovery = slow_level.Recovery(env, then_home=decision.detail in ("reset", "veto"))
                elif decision.subgoal is None:  # hold the command the robot is under for one step, then look again
                    homing = False
                    queue = [env.last_action.copy()]
                else:  # the verdict withdrawn: the fast level starts again from where the arm is (home)
                    homing = False
            if expert is not None:
                queue = [expert.act()]
            elif pilot is not None and env.steps < args.expert_prefix:
                queue = [pilot.act()]
            elif recovery is not None:  # v2: a recovery's scripted move drives until it is over
                queue = [recovery.act()]
                recovery = None if recovery.done else recovery
            elif looking is not None:  # v3: the look's move, while the slow level looks at every control step
                queue = [looking.act()]
            elif not queue or (L_async and len(queue) <= L_async and policy_queue):
                prev_action = env.last_action
                if first_query and args.first_prev_action == "expert":
                    prev_action = pilot.act()
                first_query = False
                instruction, note_now, rta_held = env.instruction, None, held
                if args.subgoals in ("expert", "swap"):
                    subgoal = goal_of(writer.note if swap is None else writer.text(targets=[swap]))
                if args.subgoals != "none":
                    instruction = subgoal or "stop"
                elif rta and args.notes == "reasoner":
                    rta_held, note_now = reasoned  # the policy acts on the reasoner's note
                elif rta and args.notes != "model":
                    correct = writer.note if args.notes == "expert" else writer.text(targets=[swap])
                    note_now = NOTE_SAME if correct == held else correct
                if slow is not None:  # v2: the slow level's sub-goal, from the look just taken
                    instruction = decision.instruction
                if L_async:  # the commands that will run while this chunk is computed (held still at the start)
                    hold = queue[-1] if queue else env.last_action
                    committed = (list(queue) + [np.array(hold, copy=True)] * L_async)[:L_async]
                request = (
                    infer_request(
                        history.at(-1),
                        obs,
                        prev_action,
                        instruction,
                        args.flow_steps,
                        noise_seed=seed if args.noise == "episode" else None,
                        images_from=(first_obs, first_obs) if args.stale_images else None,
                        history=history,
                        note_held=rta_held if rta else None,
                        note_now=note_now,
                        see=see if rta and note_now is None else None,
                    )
                )
                if L_async and args.async_mode == "rtc":
                    request["committed"] = [np.asarray(a, dtype=np.float32).tolist() for a in committed]
                conn.send(request)
                reply = conn.recv()
                latencies.append(reply["latency_s"])
                if L_async:  # the committed commands run while the chunk is computed; the chunk takes over after them
                    chunk = list(reply["actions"])
                    queue = committed + chunk[L_async : L_async + min(args.exec_horizon, len(chunk) - L_async)]
                    seams.append(env.steps + L_async)
                else:
                    queue = list(reply["actions"][: args.exec_horizon])
                    seams.append(env.steps)
                policy_queue = True
                if rta:
                    if reply["note_now"] != NOTE_SAME and args.notes != "reasoner":  # a reasoner's are recorded above
                        written.append([env.steps, reply["note_now"]])
                    held = reply["note"]
                    if args.notes == "model":
                        agreement.append(note_agreement(held, writer.note))
            if ep < args.videos:
                frames.append(np.concatenate([obs["front"], obs["wrist"]], axis=1))
            action = queue.pop(0)
            executed.append(np.asarray(action, dtype=np.float64))
            if v3 and expert is None:  # rule f: every command to the jaws, whoever gives it
                action = slow.check_cut(action, obs["state"])
            if ep < args.traces:
                trace.append(trace_step(env, obs, action))
            probe.update(action)  # before the disturbance: the first close is judged on the scene it was aimed at
            disturbance.update(action)
            cut_before = set(env.cut) if env.plant_task else None
            obs, done, info = env.step(action)
            history.push(obs)
            if slow is not None:  # v2: its frames; and the episode ends once its verdict has stood (slow.done)
                slow_history.push(obs)
                if v3:  # v3: and the arm has been home for HOME_HOLD control steps (a second)
                    at_home = at_home + 1 if homing and recovery is None and slow.at_home(obs["state"]) else 0
                    done = done or (slow.done and at_home >= HOME_HOLD)
                else:
                    done = done or slow.done
            if cut_before is not None:
                new_cuts = sorted(set(env.cut) - cut_before)
                cut_order += new_cuts
                if v3:
                    cut_places += [cut_place(env, name) for name in new_cuts]
                grip_errors += [dict(shoot=name, **(env.grip_errors.get(name) or grip_error(env, name))) for name in new_cuts]
            if turn is not None:
                angle = env.plate_angle()
                turn["turned"] += abs(angle - turn["plate"])
                turn["plate"] = angle
                if turn["first_press"] is None:
                    down = [b for b in BUTTONS if env.button_travel(b) > PRESS_TRAVEL]
                    turn["first_press"] = BUTTONS[down[0]][1] if down else None
            wrong_object = wrong_object or bool(info["wrong_object"])
            caught = caught or env.target in info["lifted"]
        if recorder is not None:  # the last observation, and the episode's file
            recorder.frame(obs)
            recorder.end(info, env.steps)
        # v3: an episode whose verdict is Failed is not solved, whatever the situation's own rule says (on a plant with
        # nothing meant, that rule asks only for no cut and the arm home)
        rule_success = bool(info["success"])
        solved = slow_level.solved(rule_success, slow.decision) if v3 else rule_success
        episodes.append(
            dict(
                seed=seed,
                target=env.target,
                instruction=env.instruction,
                **({"swapped_with": env.swapped_with} if getattr(env, "swapped_with", None) else {}),
                success=solved,
                smoothness=command_smoothness(executed, seams),
                **(dict(rule_success=rule_success) if v3 else {}),
                steps=env.steps,
                wrong_object=wrong_object,
                damaged=info.get("damaged"),  # pruning: what was damaged, if anything
                # pruning: degrees the plate turned; how far the first shoot pointed from the robot at the start; the
                # turning direction of the first button press (+1 counter-clockwise, which brings a shoot with a
                # positive offset toward the robot the short way)
                turned_deg=round(float(np.degrees(turn["turned"])), 1) if turn else None,
                start_offset_deg=round(float(np.degrees(turn["offset0"])), 1) if turn else None,
                first_press=turn["first_press"] if turn else None,
                caught=caught,
                prefix_goal=prefix_goal,
                disturbed=disturbance.record,
                **probe.result(),
                # named shoots: which shoot was named, how (training phrasing or a kind of held-out one), and among how
                # many shoots; the shoots cut that were not named
                **(
                    dict(
                        named=env.target_label,
                        phrasing_kind=env.phrasing_kind,
                        shoots=len(env.active),
                        wrong_shoots=info.get("wrong_shoots", []),
                    )
                    if env.named
                    else {}
                ),
                # aim range: the drill, the colour named, and how close the gripper came (aim.AimEnv.aim_record)
                **(dict(aim=env.aim_record(info)) if getattr(env, "aim", None) else {}),
                # reasoning tasks: what was asked, what was cut in which order, the notes the policy wrote (control
                # step, text), how its held note compared with the correct one at every chunk, the shoot of a swapped
                # note
                **(
                    dict(
                        kind=env.reason_kind,
                        phrasing=env.phrasing_kind,
                        shoots=len(env.active),
                        targets_named=list(env.targets),
                        target_positions=list(env.reason_task.target_positions),
                        label=env.label_colour,
                        label_hidden_at_reach=bool(env.label_hidden_at_reach()) if env.label_colour else None,
                        wrong_shoots=info.get("wrong_shoots", []),
                        cut_order=cut_order,
                        notes_correct=[[int(t), n] for t, n in writer.written],
                        notes_written=written,
                        note_agreement=agreement,
                        swap_shoot=swap,
                    )
                    if env.reason
                    else {}
                ),
                # scenarios: what each drew this episode, the cuts in order (a reasoning task has them above), and the
                # outcome details they add
                **(
                    dict(
                        scenario=env.scenario_info,
                        **({} if env.reason else dict(cut_order=cut_order)),
                        **{
                            k: info[k]
                            for k in (
                                "out_of_order",
                                "home_m",
                                "wrong_shoots",
                                "distractors_touched",
                                "distractors_moved",
                                "grip_off_band",
                            )
                            if k in info and not (k == "wrong_shoots" and (env.named or env.reason))  # (above)
                        },
                    )
                    if env.scenarios
                    else {}
                ),
                # v3: where the jaws were at each cut; --swap_target: the shoot the situation meant before the swap
                **(dict(cut_places=cut_places) if v3 else {}),
                **(dict(grip_errors=grip_errors) if env.plant_task else {}),
                approach_closes=list(env.closes),  # how the hand came at what it closed on (env.approach), each close
                **(dict(swapped_from=swapped_from) if swapped_from is not None else {}),
                # architecture v2: what the slow level decided, and how its memory compared with the simulator
                **(dict(v2=slow.record(info)) if slow is not None else {}),
            )
        )
        key = env.target_label or env.target  # named shoots: by position (shoot names follow height, not position)
        per_target[key][0] += int(solved)
        per_target[key][1] += 1
        if ep < args.videos:
            write_video(out / f"rollout_{ep:03d}_{env.target}_{'ok' if solved else 'fail'}.mp4", frames)
        if ep < args.traces:
            write_json(
                out / f"trace_{ep:03d}_{env.target}_{'ok' if solved else 'fail'}.json",
                dict(
                    seed=seed,
                    target=env.target,
                    instruction=env.instruction,
                    objects=list(env.active),
                    control_hz=CONTROL_HZ,
                    success=solved,
                    close_step=episodes[-1]["close_step"],
                    disturbed=disturbance.record,
                    steps=trace,
                ),
            )
        done_n = len(episodes)
        print(
            f"[eval] {done_n}/{args.episodes} seed={seed} target={env.target} success={solved} "
            f"steps={env.steps}  running={sum(e['success'] for e in episodes) / done_n:.2f}",
            flush=True,
        )

    recorded = None  # --record_scene: the dataset as results.json names it
    if recorder is not None:
        recorder.close()
        meta = write_listing(
            args.record_scene,
            recorder.records,
            args.task,
            args.record_stride,
            True,
            source="eval",  # a closed-loop evaluation's rollouts, not collect_scene.py's expert
            driver="expert" if args.expert else "policy",
            policy=server_info,
            slow_level=slow.settings() if slow is not None else None,
            random_start=args.random_start,
            scenario=args.scenario,
            seed=args.seed_start,
            first_and_last=True,  # besides every stride-th step, each episode's first and last
            tail_steps=0,
            leaf_fix=args.leaf_fix,
            park_reset=args.park_reset,
            max_steps=args.max_steps,
        )
        recorded = dict(dir=args.record_scene, episodes=meta["episodes"], frames=meta["frames"])
        print(f"[eval] recorded {meta['frames']} frames of {meta['episodes']} episodes -> {args.record_scene}")

    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    p = k / n
    z = 1.96  # Wilson 95% interval
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    results = dict(
        task=args.task,
        episodes=n,
        successes=k,
        success_rate=p,
        success_ci95=[max(0.0, centre - half), min(1.0, centre + half)],
        mean_steps_success=float(np.mean([e["steps"] for e in episodes if e["success"]])) if k else None,
        wrong_object_rate=sum(e["wrong_object"] for e in episodes) / n,
        turning=_turning_summary(episodes),
        caught_rate=sum(e["caught"] for e in episodes) / n,
        per_target={t: dict(successes=s, episodes=m, success_rate=s / m) for t, (s, m) in sorted(per_target.items())},
        grasp=summarize(episodes),
        **({"grip_errors": grip_errors_summary(episodes)} if env.plant_task else {}),
        approach=_approach_summary(episodes, env.plant_task),
        inference_latency_ms=dict(
            mean=1000 * float(np.mean(latencies)),
            p50=1000 * float(np.percentile(latencies, 50)),
            p95=1000 * float(np.percentile(latencies, 95)),
        )
        if latencies
        else None,
        exec_horizon=args.exec_horizon,
        latency_steps=args.latency_steps,
        async_mode=args.async_mode if args.latency_steps else None,
        smoothness=smoothness_summary(episodes),
        flow_steps=args.flow_steps,
        noise=args.noise,
        random_start=args.random_start,
        ready_start=args.ready_start,
        **(dict(clear_start=dict(clearance=clearance)) if args.clear_start else {}),
        **(dict(home_move=args.home_move) if v3 else {}),
        interventions=dict(
            expert_prefix=args.expert_prefix,
            prefix_target=args.prefix_target if args.expert_prefix else None,
            stale_images=args.stale_images,
            first_prev_action=args.first_prev_action,
            disturb=args.disturb,
            disturb_step=args.disturb_step if args.disturb == "reach" else None,
            disturb_mm=args.disturb_mm if args.disturb in ("reach", "grasp") else None,
            drift_cm_s=args.drift_cm_s if args.disturb == "drift" else None,
            disturbed_rate=sum(bool(e["disturbed"] and e["disturbed"]["to_xy"]) for e in episodes) / n,
        ),
        seed_start=args.seed_start,
        wall_time_s=time.time() - t_start,
        server=server_info,
        **(dict(named=_named_summary(episodes)) if env.named else {}),
        **(dict(scenario=_scenario_summary(env, episodes)) if env.scenarios else {}),
        **(dict(leaf_fix=True) if args.leaf_fix else {}),
        **(dict(image_size=args.image_size) if args.image_size != 224 else {}),
        **(dict(park_reset=True) if args.park_reset else {}),
        **(dict(aim=_aim_summary(episodes)) if getattr(env, "aim", None) else {}),
        **(
            dict(
                reasoning=_reason_summary(episodes),
                notes=args.notes if rta else None,
                subgoals=args.subgoals,
                **(dict(aim=True) if args.aim else {}),
                see=args.see,
                reasoner=reasoner_info,
            )
            if env.reason
            else {}
        ),
        **(dict(v2=dict(settings=slow.settings(), **slow_level.summary(episodes))) if slow is not None else {}),
        **(dict(v3=slow_level.summary_v3(episodes)) if v3 else {}),
        **(dict(record_scene=recorded) if recorded is not None else {}),
        per_episode=episodes,
    )
    write_json(out / "results.json", results, indent=2)
    g = results["grasp"]
    print(
        f"[eval] {args.task}: {k}/{n} = {p:.1%} "
        f"(95% CI {results['success_ci95'][0]:.1%}-{results['success_ci95'][1]:.1%}) -> {out / 'results.json'}"
    )
    if g["median_xy_err_target_mm"] is not None:
        print(
            f"[eval] gripper closed in {g['closed_gripper_rate']:.0%} of episodes, "
            f"nearest object was the named one in {g['closed_nearest_is_target_rate']:.0%}; "
            f"median miss {g['median_xy_err_target_mm']:.0f} mm to the named object, "
            f"{g['median_xy_err_nearest_mm']:.0f} mm to the nearest object"
        )
    if reasoner is not None and reasoner is not conn:
        if args.shutdown_server:
            reasoner.send({"cmd": "shutdown"})
            reasoner.recv()
        reasoner.close()
    if conn is not None:
        if args.shutdown_server:
            conn.send({"cmd": "shutdown"})
            conn.recv()
        conn.close()
    if slow is not None:
        slow.close()
        if slow.server is not None:
            if args.shutdown_server:
                slow.server.send({"cmd": "shutdown"})
                slow.server.recv()
            slow.server.close()
    env.close()


if __name__ == "__main__":
    main()
