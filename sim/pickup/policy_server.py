"""Policy server: serves action chunks from a trained VLA Foundry checkpoint over a local socket.

Runs inside the Foundry environment (torch + vla_foundry); the simulator runs in a separate
process/environment and talks to it through `multiprocessing.connection`.

Inputs are pushed through the *same* RoboticsProcessor code path as training
(`process_inputs` -> `add_action_and_proprioception_fields`), so tokenization, image
preprocessing and normalization cannot drift from what the model saw.

  python -m sim.pickup.policy_server --checkpoint_dir experiments/pickup/<run> --port 6200

A reason-then-act policy (model type reason_then_act) also writes notes. An "infer" request may carry note_held, the
note the client holds (None at the start of an episode), and note_now, a note to use instead of writing one; without
note_now the backbone writes it (greedy) before the actions are drawn. The reply then carries note_now (what was
written: a note or "same") and note (the note now held). A "reason" request does only the writing: the slow level of a
two-level policy, served from a reason-then-act checkpoint trained without the action loss.

Either request may carry see: the note's first field, given from outside (what a perception module, or the simulator's
truth, says is there). The backbone then writes the rest of each new note after that field instead of its own
(Policy.write_note): the test of how much of a reasoner's errors come from what it sees.
"""

import argparse
import glob
import os
import re
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

from vla_foundry.data.augmentations.decode_and_augment import fast_image_decoder
from vla_foundry.data.processor.notes import SAME
from vla_foundry.data.processor.robotics_processor import RoboticsProcessor
from vla_foundry.file_utils import load_ema_checkpoint, load_model_checkpoint
from vla_foundry.models import create_model
from vla_foundry.params.train_experiment_params import load_experiment_params_from_yaml
from vla_foundry.precision import get_autocast

from . import reasoning

AUTHKEY = b"pickup-sim"


def rewrite_with_see(now: str, held: str | None, see: str | None) -> bool:
    """Is a note to be written again from a given `see` field on? Yes when one is given and the backbone has just
    written a new note (its own `see` may be wrong), or the note it holds was written for another `see` (what is seen
    has changed, so the note no longer stands, whatever the backbone thinks)."""
    return see is not None and (now != SAME or reasoning.note_fields(held or "").get("see") != see)


def latest_checkpoint(checkpoint_dir: str, prefix: str) -> str:
    paths = glob.glob(os.path.join(checkpoint_dir, "checkpoints", f"{prefix}_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no {prefix}_*.pt under {checkpoint_dir}/checkpoints")
    return max(paths, key=lambda p: int(re.search(r"_(\d+)\.pt$", p).group(1)))


class Policy:
    def __init__(self, checkpoint_dir: str, checkpoint: str | None, device: str, weights: str = "auto"):
        self.cfg = load_experiment_params_from_yaml(os.path.join(checkpoint_dir, "config.yaml"), localize_params=True)
        self.device = torch.device(device)
        self.model = create_model(self.cfg.model, load_pretrained=False)
        # weights: "ema" / "raw" pick the averaged or the directly trained weights of a run trained with
        # --ema.enabled True (both are saved, as ema_N.pt and checkpoint_N.pt); "auto" = EMA when available.
        use_ema = bool(self.cfg.ema.enabled) if weights == "auto" else weights == "ema"
        if checkpoint is not None:  # accept either file of a pair and serve the requested kind
            name = re.sub(r"^(ema|checkpoint)_", "ema_" if use_ema else "checkpoint_", os.path.basename(checkpoint))
            checkpoint = os.path.join(os.path.dirname(checkpoint), name)
        path = checkpoint or latest_checkpoint(checkpoint_dir, "ema" if use_ema else "checkpoint")
        (load_ema_checkpoint if use_ema else load_model_checkpoint)(self.model, path)
        self.checkpoint_path = path
        self.model.to(self.device).eval()
        self.processor = RoboticsProcessor.from_pretrained(checkpoint_dir)
        data = self.cfg.data
        self.past = data.lowdim_past_timesteps
        self.future = data.lowdim_future_timesteps
        self.total = self.past + 1 + self.future
        self.image_names = list(data.image_names)
        assert len(data.action_fields) == 1 and len(data.proprioception_fields) == 1, "expects one field each"
        self.action_field = data.action_fields[0]
        self.state_field = data.proprioception_fields[0]
        self.autocast = get_autocast(self.cfg.hparams.precision)
        self.reasons = self.cfg.model.type == "reason_then_act"  # writes notes (see the module's docstring)
        self.acts = not self.reasons or self.cfg.model.action_loss_weight > 0
        # a policy with 4D positions (model.geometry_path): its forward kinematics undo the data's normalisation, and
        # every request carries the depth-lifted patches of its images (data.point_fields)
        self.point_fields = list(getattr(data, "point_fields", []) or [])
        self.spread = None  # the last request's disagreement between its samples (infer, samples > 1)
        if getattr(self.model, "fk", None) is not None:
            self.model.set_geometry_normalization(self.processor.normalizer, self.action_field, self.state_field)

    def _decode(self, images: dict) -> dict:
        return {name: fast_image_decoder(f"{name}.jpg", images[name]) for name in self.image_names}

    @torch.no_grad()
    def write_note(self, images: dict, instruction: str, held: str | None, see: str | None = None) -> tuple[str, str]:
        """(what the backbone writes after "now:", the note held afterwards).

        `see`: the note's first field, given from outside. The backbone writes as usual first; if it wrote a new note,
        or holds one written for another `see` (rewrite_with_see), the note is written again with that field in place
        and the backbone continuing after it, so that the rest of the note follows from the facts given."""
        if not self.reasons:
            raise ValueError("this checkpoint does not write notes (model type is not reason_then_act)")
        now = self._write(images, instruction, held) or SAME
        if rewrite_with_see(now, held, see):
            start = f"see: {see} |"
            now = f"{start} {self._write(images, instruction, held, start)}".strip()
        return now, (held or "") if now == SAME else now

    def _write(self, images: dict, instruction: str, held: str | None, start: str | None = None) -> str:
        """The text the backbone writes after "now:", or after `start`, the beginning of a note."""
        batch = {
            "images": [self._decode(images)],
            "language_instruction": [instruction],
            "lowdim": [{}],
            "notes": [(held or "", None) if start is None else (held or "", None, start)],
        }
        batch = self.processor.process_inputs(
            batch, image_names=self.image_names, max_text_seq_len=self.cfg.data.max_text_seq_len
        )
        keys = ("input_ids", "pixel_values", "attention_mask", "attention_mask_images", "image_grid_thw")
        inputs = {k: batch[k].to(self.device) for k in keys if isinstance(batch.get(k), torch.Tensor)}
        with self.autocast():
            tokens = self.model.generate_note(**inputs, stop_id=self.processor.note_tokens.stop_id)
        return self.processor.note_tokens.tokenizer.decode(tokens).strip()

    @torch.no_grad()
    def infer(
        self,
        images: dict,
        state,
        prev_action,
        instruction: str,
        num_flow_steps: int = 10,
        noise_seed=None,
        note_held=None,
        note_now=None,
        see=None,
        points=None,
        samples=1,
        committed=None,
    ):
        """images: {"<camera>_t<idx>": jpeg bytes}; state: [past+1, D]; prev_action: [D] last executed command;
        points: {"<camera>_t<idx>": the image's depth-lifted patches} for a policy with 4D positions.
        committed: [k, D] the commands the robot will execute from t on while this chunk is computed (asynchronous
        execution); given to the policy as the chunk's first k actions, kept as they are (real-time chunking, a policy
        trained with model.rtc_max_delay). The chunk returned starts with them.

        noise_seed: seed of the noise the sampler starts from. None draws fresh noise for every chunk.
        Sending the same seed with every query of an episode starts every chunk from the same noise, so
        that where the data offers several ways to act, successive chunks keep choosing the same one.

        Returns the actions, and for a reason-then-act policy also (note_now, note): the note written (or given) and
        the note held afterwards.
        """
        note = None
        if self.reasons:
            if note_now is None:
                note_now, note = self.write_note(images, instruction, note_held, see)
            else:
                note = (note_held or "") if note_now == SAME else note_now
        if noise_seed is not None:
            torch.manual_seed(int(noise_seed))
        state = np.asarray(state, dtype=np.float32)[-(self.past + 1) :]  # no-history policies take only the last
        prev_action = np.asarray(prev_action, dtype=np.float32)
        action_seq = np.zeros((self.total, prev_action.shape[-1]), dtype=np.float32)
        action_seq[: self.past] = prev_action
        n_committed = 0 if committed is None else min(len(committed), self.total - self.past - 1)
        if n_committed:
            action_seq[self.past : self.past + n_committed] = np.asarray(committed, dtype=np.float32)[:n_committed]
        state_seq = np.concatenate([state, np.repeat(state[-1:], self.total - len(state), axis=0)])
        lowdim = {self.action_field: action_seq, self.state_field: state_seq}
        if self.point_fields:  # points_<camera>: one row per image index, as the shards hold them
            if not points:
                raise ValueError("this policy reads depth-lifted patches: the request carries none (env.points_enabled)")
            indices = self.cfg.data.image_indices
            for key in self.point_fields:
                cam = key.removeprefix("points_")
                lowdim[key] = np.asarray([points[f"{cam}_t{i}"] for i in indices], dtype=np.float32)
        batch = {
            "images": [self._decode(images)],
            "language_instruction": [instruction],
            "lowdim": [lowdim],
        }
        if self.reasons:
            batch["notes"] = [(note_held or "", note_now)]
        batch = self.processor.process_inputs(
            batch, image_names=self.image_names, max_text_seq_len=self.cfg.data.max_text_seq_len
        )
        batch = self.processor.add_action_and_proprioception_fields(
            batch, action_fields=[self.action_field], proprioception_fields=[self.state_field]
        )
        inputs = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor) and k != "note_labels"}
        k = max(1, int(samples))
        if k > 1:  # several chunks drawn from fresh noise for the same input (the first is the one executed)
            inputs = {name: v.repeat(k, *([1] * (v.ndim - 1))) for name, v in inputs.items()}
        past_mask = torch.zeros(k, self.total, dtype=torch.bool, device=self.device)
        past_mask[:, : self.past + n_committed] = True
        with self.autocast():
            out = self.model.generate_actions(**inputs, past_mask=past_mask, num_inference_steps=num_flow_steps)
        out = out.float().cpu()
        if self.processor.normalizer is not None:
            out = self.processor.normalizer.denormalize_tensor(out, self.action_field, anchor_timestep=self.past)
        actions = out[0, self.past :].numpy()  # [1 + future, D]: actions for t, t+1, ...
        # the samples' disagreement: per future step, the standard deviation across them, averaged over the joints
        self.spread = out[:, self.past :, :-1].std(dim=0).mean(dim=-1).tolist() if k > 1 else None
        return (actions, note_now, note) if self.reasons else actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--checkpoint", default=None, help="explicit .pt path; default = latest (EMA if enabled)")
    ap.add_argument("--port", type=int, default=6200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"])
    ap.add_argument(
        "--depth_holes",
        type=float,
        default=0.0,
        help="a policy with 4D positions: this share of each image's patches made holes at every query (a robustness "
        "test of the depth; rope4d.depth_holes)",
    )
    args = ap.parse_args()

    # Bind before loading the model: if the port is taken this fails at once, instead of after the
    # client has already connected to whoever holds the port.
    with Listener(("127.0.0.1", args.port), authkey=AUTHKEY) as listener:
        policy = Policy(args.checkpoint_dir, args.checkpoint, args.device, args.weights)
        policy.model.eval_hole_fraction = args.depth_holes
        n_params = sum(p.numel() for p in policy.model.parameters())
        print(f"[policy_server] loaded {policy.checkpoint_path} ({n_params / 1e6:.1f}M params)", flush=True)
        print(f"[policy_server] listening on 127.0.0.1:{args.port}", flush=True)
        while True:
            with listener.accept() as conn:
                while True:
                    try:
                        msg = conn.recv()
                    except EOFError:
                        break
                    if msg["cmd"] == "shutdown":
                        conn.send({"ok": True})
                        return
                    if msg["cmd"] == "info":
                        conn.send(
                            dict(
                                checkpoint=policy.checkpoint_path,
                                params_m=n_params / 1e6,
                                image_names=policy.image_names,
                                past=policy.past,
                                future=policy.future,
                                reasons=policy.reasons,
                                acts=policy.acts,
                                points=bool(policy.point_fields),
                            )
                        )
                        continue
                    t0 = time.perf_counter()
                    if msg["cmd"] == "reason":  # write a note only
                        note_now, note = policy.write_note(
                            msg["images"], msg["instruction"], msg.get("note_held"), msg.get("see")
                        )
                        conn.send(dict(note_now=note_now, note=note, latency_s=time.perf_counter() - t0))
                        continue
                    out = policy.infer(
                        msg["images"],
                        msg["state"],
                        msg["prev_action"],
                        msg["instruction"],
                        msg.get("num_flow_steps", 10),
                        msg.get("noise_seed"),
                        msg.get("note_held"),
                        msg.get("note_now"),
                        msg.get("see"),
                        msg.get("points"),
                        msg.get("samples", 1),
                        msg.get("committed"),
                    )
                    if policy.device.type == "cuda":
                        torch.cuda.synchronize()
                    reply = dict(latency_s=time.perf_counter() - t0)
                    if policy.reasons:
                        out, reply["note_now"], reply["note"] = out
                    reply["actions"] = out.tolist()
                    if policy.spread is not None:  # (a request with samples > 1)
                        reply["spread"] = policy.spread
                    conn.send(reply)


if __name__ == "__main__":
    main()
