"""Run multiple full32 target-spec optimization experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from design_loop.full32 import (  # type: ignore
        DanFull32Evaluator,
        TargetSpec,
        run_full32_optimization,
    )
else:
    from .full32 import DanFull32Evaluator, TargetSpec, run_full32_optimization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full32 optimization experiments over specs/proposers.")
    parser.add_argument("--target-spec", action="append", required=True, help="JSON target spec path; repeatable")
    parser.add_argument("--proposer", action="append", default=None, choices=["random", "bo"], help="repeatable")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-initial", type=int, default=4)
    parser.add_argument("--n-candidates", type=int, default=128)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    proposers = args.proposer or ["random", "bo"]
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(__file__).resolve().parents[2] / "results" / "full32-experiments"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluator = DanFull32Evaluator(model_dir=args.model_dir, device=args.device, batch_size=args.batch_size)
    rows: list[dict] = []
    for spec_path in args.target_spec:
        target = TargetSpec.from_json(spec_path)
        for proposer in proposers:
            run_dir = out_dir / target.name / proposer
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"[run] target={target.name} proposer={proposer} budget={args.budget}")
            result = run_full32_optimization(
                target=target,
                evaluator=evaluator,
                proposer_name=proposer,
                budget=args.budget,
                seed=args.seed,
                n_initial=args.n_initial,
                n_candidates=args.n_candidates,
            )
            history = pd.DataFrame(result.history)
            history.to_csv(run_dir / "history.csv", index=False)
            best = {
                "found_valid": result.found_valid,
                "evaluations": result.evaluations,
                "target": target.__dict__,
                "design": result.best_design.summary(),
                "metrics": result.best_eval.metrics,
                "violations": result.best_eval.violations,
                "score": result.best_eval.score,
            }
            (run_dir / "best_design.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
            rows.append(
                {
                    "target": target.name,
                    "proposer": proposer,
                    "found_valid": result.found_valid,
                    "evaluations": result.evaluations,
                    "score": result.best_eval.score,
                    "area_um2": result.best_eval.metrics["area_um2"],
                    "xt_worst_db": result.best_eval.metrics["xt_worst_db"],
                    "loss_worst_db": result.best_eval.metrics["loss_worst_db"],
                    "zchar_mean_ohm": result.best_eval.metrics["characteristic_impedance_mean_ohm"],
                    "route_length_um": result.best_eval.metrics["route_length_um"],
                    "active_points": result.best_design.active_points,
                    "w_sig": result.best_design.w_sig,
                    "w_gnd": result.best_design.w_gnd,
                    "spacing": result.best_design.spacing,
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\n[summary]")
    print(summary.to_string(index=False))
    print(f"\nDone. Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
