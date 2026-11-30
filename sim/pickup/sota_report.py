"""Tables for the three research tests (lab notebook, "Three tests from the literature"): per arm and cell, the success of
each seed, their mean and spread, the wrong-object rate, and the grip error of the first close at the named object
(diagnostics.grip_error_summary): the whole offset and height (z) as median and 90th percentile, the level offsets (x,
y) as medians, each the mean over the seeds.

Results are read from results/pickup/<run>/<root>/<cell>/results.json (eval.sh with PICKUP_OUT set so).

  python -m sim.pickup.sota_report --root sota --cells plain camera_test bench_test \\
      --arm "DART only=run_a,run_b,run_c" --arm "DAgger=run_d,run_e,run_f"
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(run: str, root: str, cell: str, results: Path):
    path = results / run / root / cell / "results.json"
    return json.loads(path.read_text()) if path.exists() else None


def row(arm: str, cell: str, runs: list[str], root: str, results: Path) -> str:
    rs = [load(r, root, cell, results) for r in runs]
    have = [r for r in rs if r is not None]
    succ = ["-" if r is None else f"{100 * r['success_rate']:.0f}" for r in rs]
    if not have:
        return f"| {arm} | {cell} | {' / '.join(succ)} | | | | | | |"
    rates = np.array([100 * r["success_rate"] for r in have])
    wrong = np.mean([100 * r["wrong_object_rate"] for r in have])
    grips = [r["grasp"].get("grip_err_mm") for r in have if r["grasp"].get("grip_err_mm")]

    def g(axis, stat):
        return f"{np.mean([x[axis][stat] for x in grips]):.1f}" if grips else "-"

    spread = f"{rates.max() - rates.min():.0f}" if len(rates) > 1 else "-"
    return (
        f"| {arm} | {cell} | {' / '.join(succ)} | {rates.mean():.1f} | {spread} | {wrong:.0f} | "
        f"{g('norm', 'median_abs')} / {g('norm', 'p90_abs')} | {g('z', 'median_abs')} / {g('z', 'p90_abs')} | "
        f"{g('x', 'median_abs')} / {g('y', 'median_abs')} |"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sota")
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--arm", action="append", required=True, help='"name=run,run,run" (seeds in order)')
    ap.add_argument("--results", default="results/pickup")
    args = ap.parse_args()
    print("| arm | cell | success per seed (%) | mean | spread | wrong object (%) | grip mm, median / p90 | "
          "height mm, median / p90 | x / y mm, median |")
    print("|---|---|---|---|---|---|---|---|---|")
    for cell in args.cells:
        for spec in args.arm:
            name, runs = spec.split("=", 1)
            print(row(name, cell, runs.split(","), args.root, Path(args.results)))


if __name__ == "__main__":
    main()
