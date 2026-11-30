"""Held-out validation loss of a run's checkpoints, computed outside the trainer.

The trainer validates by itself when it is given held-out data (train.sh with PICKUP_VAL_DATASETS: the
flow-matching loss on held-out episodes after every checkpoint, the same noise every time, in the run's log as
"Validation after checkpoint N"). This script does the same for a run trained without it, or after the fact: it
rebuilds the model from the run's resolved config, loads each checkpoint (the trained weights and the averaged ones),
and computes the loss on the held-out shards with the trainer's own routine (vla_foundry.validate, fixed noise). It
runs beside the evaluator.

    python -m sim.pickup.val_loss experiments/pickup/<run> <held-out dataset>[+<dataset>...] [--samples 20000]
        [--checkpoints 3,4] [--weights raw,ema]

Each result is one line appended to experiments/pickup/<run>.val_loss.log, next to the run's training log:
    checkpoint 3 raw: val_loss 0.052113 on 20000 samples (ar4_pick_target_val_pc_1s), train_loss 0.0487
"""

import argparse
import re
import sys
from pathlib import Path

import draccus

from vla_foundry.data.dataloader import get_datastring_input, get_wds_dataloader
from vla_foundry.distributed import get_model_precision
from vla_foundry.file_utils import load_ema_checkpoint, load_model_checkpoint
from vla_foundry.losses import get_loss_function
from vla_foundry.models import create_model
from vla_foundry.params.train_experiment_params import TrainExperimentParams
from vla_foundry.validate import validate_one_checkpoint


def train_loss_before(log: Path, checkpoint: int) -> float | None:
    """The mean training loss logged in the interval that ends at `checkpoint` (from the run's training log)."""
    if not log.exists():
        return None
    losses = [
        float(m.group(2))
        for m in re.finditer(r"Train Checkpoint: (\d+) .*?Loss: ([0-9.]+)", log.read_text(errors="ignore"))
        if int(m.group(1)) == checkpoint - 1
    ]
    return sum(losses) / len(losses) if losses else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="experiments/pickup/<run>")
    ap.add_argument("val", help="held-out preprocessed datasets, joined by +")
    ap.add_argument("--samples", type=int, default=20000, help="held-out windows per checkpoint (the same each time)")
    ap.add_argument("--checkpoints", default="all")
    ap.add_argument("--weights", default="raw,ema")
    args = ap.parse_args()

    run = Path(args.run)
    names = args.val.split("+")
    manifests = [f"data/preprocessed/{n}/shards/manifest.jsonl" for n in names]
    cfg = draccus.parse(
        config_class=TrainExperimentParams,
        config_path=str(run / "config.yaml"),
        args=[
            "--data.val_dataset_manifest",
            str(manifests),
            "--data.val_dataset_weighting",
            str([1.0] * len(names)),
            "--total_val_samples",
            str(args.samples),
        ],
    )
    # one modality per held-out dataset: the dataloader pairs them by position (the run may have had fewer datasets)
    object.__setattr__(cfg.data, "dataset_modality", [(cfg.data.dataset_modality or ["robotics"])[0]] * len(names))
    device = cfg.distributed.device
    model = create_model(cfg.model)
    if getattr(model, "fk", None) is not None:  # rope4d, as main.py
        from vla_foundry.data.robotics.normalization import RoboticsNormalizer
        from vla_foundry.file_utils import json_load

        model.set_geometry_normalization(
            RoboticsNormalizer(
                normalization_params=cfg.data.normalization,
                statistics_data=[json_load(p) for p in cfg.data.dataset_statistics],
            ),
            cfg.data.action_fields[0],
            cfg.data.proprioception_fields[0],
        )
    model = model.to(device, dtype=get_model_precision(cfg))
    loss = get_loss_function(cfg.hparams.loss_function, cfg.hparams)
    datastrings, per_dataset, _, _ = get_datastring_input(
        num_samples=cfg.total_val_samples,
        curr_shard_idx_per_dataset=[0] * len(manifests),
        shard_shuffle_seed_per_dataset=[cfg.hparams.seed] * len(manifests),
        manifest_paths=manifests,
        dataset_weighting=cfg.data.val_dataset_weighting,
        allow_multiple_epochs=True,
        num_workers_per_gpu=cfg.data.num_workers,
        world_size=cfg.distributed.world_size,
    )
    loader = get_wds_dataloader(datastrings, per_dataset, 0, cfg)

    ckdir = run / "checkpoints"
    found = sorted(
        int(m.group(1)) for p in ckdir.glob("checkpoint_*.pt") if (m := re.match(r"checkpoint_(\d+)\.pt", p.name))
    )
    wanted = found if args.checkpoints == "all" else [int(c) for c in args.checkpoints.split(",")]
    out = run.parent / f"{run.name}.val_loss.log"
    done = out.read_text() if out.exists() else ""
    for n in wanted:
        for weights in args.weights.split(","):
            tag = f"checkpoint {n} {weights}:"
            if f"{tag} val_loss" in done and f"({args.val})" in done.split(tag, 1)[1].split("\n", 1)[0]:
                continue  # already measured on this held-out set
            if weights == "ema":
                path = ckdir / f"ema_{n}.pt"
                if not path.exists():
                    continue
                load_ema_checkpoint(model, str(path))
            else:
                load_model_checkpoint(model, str(ckdir / f"checkpoint_{n}.pt"))
            value = validate_one_checkpoint(model, loader, loss, 0, 0, cfg)
            tl = train_loss_before(run.parent / f"{run.name}.train.log", n)
            line = f"{tag} val_loss {value:.6f} on {args.samples} samples ({args.val})" + (
                f", train_loss {tl:.4f}" if tl is not None else ""
            )
            print(line, flush=True)
            with open(out, "a") as f:
                f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
