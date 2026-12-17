r"""
End-to-end design-synthesis run (proxy surrogate today).

Stages:
  1. Build the surrogate (proxy now; Dan's model later via --surrogate dan).
  2. Build the layout space (bounds tightened to the surrogate's valid domain).
  3. Run the loop with the chosen proposer (random or GA) under budget B.
  4. Save the best valid layout, a convergence plot, and the full history.

Outputs go to the gitignored results/design-loop-out/ directory by default.

Usage (PowerShell):
  Set-Location ...\full32-interconnect-design
  python -m pip install -r requirements.txt
  $env:PYTHONPATH = "$PWD\src"
  python src/design_loop/run_design.py --config cpw --proposer ga --data-rate 32 --budget 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from design_loop import vtf  # type: ignore
    from design_loop.layout import LayoutSpace  # type: ignore
    from design_loop.loop import DesignLoop  # type: ignore
    from design_loop.proposer import GeneticProposer, RandomProposer  # type: ignore
    from design_loop.specs import SpecSet  # type: ignore
    from design_loop.surrogate import DanSurrogate, ProxySurrogate  # type: ignore
    from design_loop.ucie import UCIeLimits  # type: ignore
else:
    from . import vtf
    from .layout import LayoutSpace
    from .loop import DesignLoop
    from .proposer import GeneticProposer, RandomProposer
    from .specs import SpecSet
    from .surrogate import DanSurrogate, ProxySurrogate
    from .ucie import UCIeLimits


def build_surrogate(args):
    if args.surrogate == "proxy":
        return ProxySurrogate(config=args.config, parquet_path=args.parquet, max_designs=args.max_designs)
    if args.surrogate == "dan":
        return DanSurrogate(model_dir=args.model_dir, device=args.device, batch_size=args.batch_size)
    raise ValueError(f"unknown surrogate {args.surrogate!r}")


def build_proposer(args, space, rng):
    if args.proposer == "random":
        return RandomProposer(space, rng)
    if args.proposer == "ga":
        return GeneticProposer(space, rng, n_generations_hint=max(1, args.budget // max(1, args.batch)))
    raise ValueError(f"unknown proposer {args.proposer!r}")


def plot_convergence(history: pd.DataFrame, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(history["evaluation"], history["best_valid_area_um2"], drawstyle="steps-post")
    ax.set_xlabel("evaluations (B)")
    ax.set_ylabel("best valid footprint area (um^2)")
    ax.set_title("Design-loop convergence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "design_convergence.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Interposer layout design loop (proxy now / Dan later).")
    parser.add_argument("--config", default="cpw", help="cpw or ustrip")
    parser.add_argument("--surrogate", default="proxy", choices=["proxy", "dan"])
    parser.add_argument("--parquet", default=None, help="optional local parquet path")
    parser.add_argument("--model-dir", default=None, help="optional Dan model directory for --surrogate dan")
    parser.add_argument("--device", default="cpu", help="torch device for --surrogate dan")
    parser.add_argument("--batch-size", type=int, default=1024, help="Dan surrogate inference batch size")
    parser.add_argument("--max-designs", type=int, default=2000, help="dataset geometries for the proxy NN")
    parser.add_argument("--proposer", default="ga", choices=["random", "ga"])
    parser.add_argument("--n-traces", type=int, default=16)
    parser.add_argument("--data-rate", type=float, default=32.0, help="GT/s (sets Nyquist + Table 5-11 row)")
    parser.add_argument("--budget", type=int, default=300, help="evaluation budget B")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--target-valid", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(__file__).resolve().parents[2] / "results" / "design-loop-out"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[setup] surrogate={args.surrogate} config={args.config} proposer={args.proposer} out_dir={out_dir}")

    rng = np.random.default_rng(args.seed)
    surrogate = build_surrogate(args)
    space = LayoutSpace.default(n_traces=args.n_traces).with_dataset_ranges(surrogate.dataset_ranges())
    print(f"[space] bounds lo={np.round(space.lo,2)} hi={np.round(space.hi,2)} (params=trace_width,spacing,len,pitch,layers)")

    specs = SpecSet(ucie=UCIeLimits(data_rate_gt_s=args.data_rate))
    print(f"[ucie] data_rate={args.data_rate} GT/s  fN={vtf.nyquist_hz(args.data_rate)/1e9:.1f} GHz  mask={specs.ucie.mask}")

    proposer = build_proposer(args, space, rng)
    loop = DesignLoop(specs=specs, surrogate=surrogate, budget=args.budget, batch=args.batch, target_valid=args.target_valid)
    result = loop.run(proposer)

    history = pd.DataFrame(result.history)
    history.to_csv(out_dir / "design_history.csv", index=False)
    plot_convergence(history, out_dir)

    print(f"[loop] evaluations={result.n_evaluations}  valid_found={result.n_valid}")
    if result.best_layout is not None and result.best_eval is not None:
        summary = {
            "found_valid": result.found,
            "data_rate_gt_s": args.data_rate,
            **result.best_layout.summary(),
            **result.best_eval.as_row(),
        }
        (out_dir / "best_layout.json").write_text(json.dumps(summary, indent=2))
        tag = "VALID" if result.found else "best-effort (no valid layout under budget)"
        print(f"[result] {tag}")
        print(f"  footprint_area = {result.best_eval.area_um2:.1f} um^2")
        print(f"  L(fN)={result.best_eval.l_fn_db:.2f} dB  XT(fN)={result.best_eval.xt_fn_db:.2f} dB")
        print(f"  NEXT={result.best_eval.next_db:.2f} dB  FEXT={result.best_eval.fext_db:.2f} dB")
        print(f"  layout = {result.best_layout.summary()}")
    else:
        print("[result] no layouts evaluated")

    print(f"\nDone. Artifacts in {out_dir} (gitignored).")


if __name__ == "__main__":
    main()
