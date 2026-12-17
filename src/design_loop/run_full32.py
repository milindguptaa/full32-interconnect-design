"""Run the full 32-line target-spec optimizer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import importlib.util
import json
import subprocess
import sys
import time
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


DEFAULT_KLAYOUT_EXE = Path.home() / "AppData" / "Roaming" / "KLayout" / "klayout_app.exe"


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _format_design_from_row(row: dict) -> str:
    points = []
    active_points = int(row["active_points"])
    for index in range(1, active_points + 1):
        points.append(f"p{index}=({row[f'polyline_p{index}_x']:.1f},{row[f'polyline_p{index}_y']:.1f})")
    return (
        f"w_sig={row['w_sig']:.1f} w_gnd={row['w_gnd']:.1f} spacing={row['spacing']:.1f} "
        f"active_points={active_points} area={row['area_um2']:.1f} route={row['route_length_um']:.1f} "
        f"polyline=[{'; '.join(points)}]"
    )


def _print_progress(row: dict, budget: int) -> None:
    status = "valid" if row["valid"] else "not valid"
    failed = row["failed_constraint"] or "none"
    print(
        f"[eval {row['evaluation']}/{budget}] {status} | "
        f"close={row['close_pct']:.1f}% | score={row['score']:.4g} | "
        f"worst={failed} | best_close={row['best_so_far_close_pct']:.1f}%"
    )
    print(
        f"  metrics: area={row['area_um2']:.1f} um^2, "
        f"XT={row['xt_worst_db']:.2f} dB, loss={row['loss_worst_db']:.2f} dB, "
        f"Zchar(mean)={row['characteristic_impedance_mean_ohm']:.2f} ohm"
    )
    print(f"  design: {_format_design_from_row(row)}")


def _format_value(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return "none"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1000.0 or (0.0 < abs(value) < 0.001):
            return f"{value:.6g}"
        return f"{value:.4f}"
    return str(value)


def _print_mapping(title: str, values: dict, units: dict[str, str] | None = None) -> None:
    units = units or {}
    print(f"  {title}:")
    width = max((len(str(key)) for key in values), default=0)
    for key, value in values.items():
        unit = units.get(key, "")
        suffix = f" {unit}" if unit else ""
        print(f"    {key:<{width}} : {_format_value(value)}{suffix}")


def _print_final_result(result, target: TargetSpec, out_dir: Path, evaluations_path: Path) -> None:
    tag = "VALID" if result.found_valid else "BEST-EFFORT"
    design = result.best_design.summary()
    metrics = result.best_eval.metrics
    violations = result.best_eval.violations

    target_values = {
        "name": target.name,
        "data_rate_gt_s": target.data_rate_gt_s,
        "ucie_baseline": target.ucie_baseline,
        "max_area_um2": target.max_area_um2,
        "max_xt_db": target.max_xt_db,
        "max_next_db": target.max_next_db,
        "max_fext_db": target.max_fext_db,
        "min_insertion_loss_db": target.min_insertion_loss_db,
        "max_return_loss_db": target.max_return_loss_db,
        "target_characteristic_impedance_ohm": target.target_characteristic_impedance_ohm,
        "characteristic_impedance_tolerance_ohm": target.characteristic_impedance_tolerance_ohm,
    }
    metric_order = [
        "area_um2",
        "route_length_um",
        "loss_worst_db",
        "xt_worst_db",
        "insertion_loss_worst_db",
        "return_loss_worst_db",
        "next_worst_db",
        "fext_worst_db",
        "characteristic_impedance_min_ohm",
        "characteristic_impedance_max_ohm",
        "characteristic_impedance_mean_ohm",
        "nyquist_hz",
        "freq_min_hz",
        "freq_max_hz",
    ]
    design_order = [
        "w_sig",
        "w_gnd",
        "spacing",
        "active_points",
        "line_len",
        "bbox_area_um2",
        "route_length_um",
    ]
    metric_units = {
        "area_um2": "um^2",
        "route_length_um": "um",
        "loss_worst_db": "dB",
        "xt_worst_db": "dB (combined VTF crosstalk)",
        "insertion_loss_worst_db": "dB",
        "return_loss_worst_db": "dB",
        "next_worst_db": "dB (near-end)",
        "fext_worst_db": "dB (far-end)",
        "characteristic_impedance_min_ohm": "ohm",
        "characteristic_impedance_max_ohm": "ohm",
        "characteristic_impedance_mean_ohm": "ohm",
        "nyquist_hz": "Hz",
        "freq_min_hz": "Hz",
        "freq_max_hz": "Hz",
    }
    design_units = {
        "w_sig": "um",
        "w_gnd": "um",
        "spacing": "um",
        "line_len": "um",
        "bbox_area_um2": "um^2",
        "route_length_um": "um",
    }

    print(f"[result] {tag} after {result.evaluations} evaluations")
    print(f"  score: {_format_value(result.best_eval.score)}")
    _print_mapping("target", target_values, {"data_rate_gt_s": "GT/s", "max_area_um2": "um^2"})
    _print_mapping(
        "best metrics",
        {key: metrics[key] for key in metric_order if key in metrics},
        metric_units,
    )
    _print_mapping("constraint violations", violations)
    _print_mapping(
        "best design",
        {key: design[key] for key in design_order if key in design},
        design_units,
    )

    active_points = int(design["active_points"])
    print("  polyline:")
    for index in range(1, active_points + 1):
        x_key = f"polyline_p{index}_x"
        y_key = f"polyline_p{index}_y"
        print(f"    p{index}: ({design[x_key]:.2f}, {design[y_key]:.2f}) um")

    print(f"Done. Artifacts in {out_dir}")
    print(f"  live log={evaluations_path}")
    print(f"  summary={out_dir / 'summary.md'}")


def write_summary_markdown(
    *,
    out_dir: Path,
    command: list[str],
    target_spec_path: str,
    target: TargetSpec,
    result,
    elapsed_s: float,
) -> None:
    tag = "VALID" if result.found_valid else "BEST-EFFORT"
    failed = "none"
    if result.best_eval.violations:
        positive = {k: v for k, v in result.best_eval.violations.items() if v > 0.0}
        if positive:
            failed = max(positive, key=positive.get)
    lines = [
        f"# Full32 Optimization Summary - {target.name}",
        "",
        f"- Result: {tag}",
        f"- Evaluations: {result.evaluations}",
        f"- Elapsed seconds: {elapsed_s:.2f}",
        f"- Target spec file: `{target_spec_path}`",
        f"- Command: `{' '.join(command)}`",
        f"- Final score: {result.best_eval.score:.6g}",
        f"- Worst failing spec: {failed}",
        "",
        "## Target",
        "",
        "```json",
        json.dumps(asdict(target), indent=2, default=_json_default),
        "```",
        "",
        "## Best Design",
        "",
        "```json",
        json.dumps(result.best_design.summary(), indent=2, default=_json_default),
        "```",
        "",
        "## Best Metrics",
        "",
        "```json",
        json.dumps(result.best_eval.metrics, indent=2, default=_json_default),
        "```",
        "",
        "## Constraint Violations",
        "",
        "```json",
        json.dumps(result.best_eval.violations, indent=2, default=_json_default),
        "```",
        "",
        "## Artifacts",
        "",
        "- `evaluations.jsonl` - one JSON object per evaluated design",
        "- `history.csv` - flat table of the same evaluation history",
        "- `best_design.json` - final best design and metrics",
        "- `full32_trends.png` - trend plots",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def plot_trends(history: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    ax = axes[0, 0]
    ax.plot(history["evaluation"], history["score"], marker="o", ms=3)
    ax.set_title("Feasibility score")
    ax.set_xlabel("evaluation")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(history["evaluation"], history["area_um2"], marker="o", ms=3)
    ax.set_title("Bounding-box area")
    ax.set_xlabel("evaluation")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(history["evaluation"], history["xt_worst_db"], label="XT", marker="o", ms=3)
    ax.plot(history["evaluation"], history["loss_worst_db"], label="loss", marker="o", ms=3)
    ax.set_title("Worst window metrics")
    ax.set_xlabel("evaluation")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(history["evaluation"], history["route_length_um"], marker="o", ms=3)
    ax.set_title("Route length")
    ax.set_xlabel("evaluation")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "full32_trends.png", dpi=130)
    plt.close(fig)


def _load_layout_module(module_name: str, filename: str):
    project_root = Path(__file__).resolve().parents[2]
    module_path = project_root / "layout_generation" / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def export_gds_from_best_design(
    *,
    best_design_path: Path,
    gds_path: Path,
    verify: bool,
    open_gds: bool,
    klayout_exe: Path | None,
) -> None:
    generator = _load_layout_module("generate_d2d_layout", "generate_d2d_layout.py")
    design = generator.load_design(best_design_path)
    records = generator.build_layout_records(
        design,
        physical_end_y=generator.DEFAULT_PHYSICAL_END_Y_UM,
        x_margin=generator.DEFAULT_X_MARGIN_UM,
    )
    generator.write_gds(records, gds_path, "layout")
    print(f"[gds] wrote {gds_path} with {len(records.polygons)} metal polygons and {len(records.labels)} port labels")

    if verify:
        verifier = _load_layout_module("verify_d2d_layout", "verify_d2d_layout.py")
        errors = verifier.verify(gds_path, expect_y_max_um=1000.0, y_tolerance_um=0.01)
        if errors:
            for error in errors:
                print(f"[gds] verification error: {error}")
            raise RuntimeError("generated GDS failed structural verification")
        print(f"[gds] verified {gds_path}")

    if open_gds:
        open_gds_in_klayout(gds_path, klayout_exe)


def open_gds_in_klayout(gds_path: Path, klayout_exe: Path | None) -> None:
    exe_path = (klayout_exe or DEFAULT_KLAYOUT_EXE).expanduser()
    gds_path = gds_path.resolve()
    if not exe_path.exists():
        print(f"[gds] KLayout executable not found: {exe_path}")
        print(f"[gds] open manually after installing KLayout: {gds_path}")
        print("[gds] or pass --klayout-exe \"C:\\path\\to\\klayout_app.exe\"")
        return

    try:
        subprocess.Popen([str(exe_path), str(gds_path)], cwd=str(gds_path.parent))
    except Exception as exc:
        print(f"[gds] could not launch KLayout: {exc}")
        print(f"[gds] manual command: \"{exe_path}\" \"{gds_path}\"")
        return
    print(f"[gds] launched KLayout: {exe_path}")
    print(f"[gds] opened layout: {gds_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 32-line CPW target-spec optimizer.")
    parser.add_argument("--target-spec", required=True, help="JSON target spec path")
    parser.add_argument("--proposer", default="bo", choices=["random", "bo"])
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-initial", type=int, default=8, help="random BO warmup evaluations")
    parser.add_argument("--n-candidates", type=int, default=512, help="candidate pool for EI maximization")
    parser.add_argument("--model-dir", default=None, help="optional Dan model directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="print full progress every N evaluations; JSONL is always written for every evaluation",
    )
    parser.add_argument(
        "--export-gds",
        action="store_true",
        help="after optimization, generate a D2D GDS from best_design.json",
    )
    parser.add_argument(
        "--gds-out",
        default=None,
        help="GDS output path; defaults to <out-dir>/layout.gds when --export-gds is set",
    )
    parser.add_argument(
        "--skip-gds-verify",
        action="store_true",
        help="skip structural verification for generated GDS",
    )
    parser.add_argument(
        "--open-gds",
        action="store_true",
        help="open the generated GDS in KLayout after export",
    )
    parser.add_argument(
        "--klayout-exe",
        default=None,
        help=f"KLayout executable path for --open-gds; defaults to {DEFAULT_KLAYOUT_EXE}",
    )
    args = parser.parse_args()

    target = TargetSpec.from_json(args.target_spec)
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(__file__).resolve().parents[2] / "results" / "full32-out" / target.name / args.proposer
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] target={target.name} proposer={args.proposer} budget={args.budget} out_dir={out_dir}")
    evaluator = DanFull32Evaluator(model_dir=args.model_dir, device=args.device, batch_size=args.batch_size)
    evaluations_path = out_dir / "evaluations.jsonl"
    start = time.perf_counter()
    with evaluations_path.open("w", encoding="utf-8") as jsonl:
        def log_evaluation(row: dict) -> None:
            payload = {
                "logged_at": datetime.now().isoformat(timespec="seconds"),
                "target_spec_path": args.target_spec,
                **row,
            }
            jsonl.write(json.dumps(payload, default=_json_default) + "\n")
            jsonl.flush()
            if args.progress_every > 0 and (
                row["evaluation"] == 1
                or row["evaluation"] % args.progress_every == 0
                or row["valid"]
            ):
                _print_progress(row, args.budget)

        result = run_full32_optimization(
            target=target,
            evaluator=evaluator,
            proposer_name=args.proposer,
            budget=args.budget,
            seed=args.seed,
            n_initial=args.n_initial,
            n_candidates=args.n_candidates,
            on_evaluation=log_evaluation,
        )
    elapsed_s = time.perf_counter() - start

    history = pd.DataFrame(result.history)
    history.to_csv(out_dir / "history.csv", index=False)
    plot_trends(history, out_dir)

    best = {
        "found_valid": result.found_valid,
        "evaluations": result.evaluations,
        "target": target.__dict__,
        "design": result.best_design.summary(),
        "metrics": result.best_eval.metrics,
        "violations": result.best_eval.violations,
        "score": result.best_eval.score,
    }
    best_design_path = out_dir / "best_design.json"
    best_design_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
    write_summary_markdown(
        out_dir=out_dir,
        command=sys.argv,
        target_spec_path=args.target_spec,
        target=target,
        result=result,
        elapsed_s=elapsed_s,
    )

    _print_final_result(result, target, out_dir, evaluations_path)

    if args.export_gds or args.open_gds:
        gds_path = Path(args.gds_out) if args.gds_out else out_dir / "layout.gds"
        export_gds_from_best_design(
            best_design_path=best_design_path,
            gds_path=gds_path,
            verify=not args.skip_gds_verify,
            open_gds=args.open_gds,
            klayout_exe=Path(args.klayout_exe) if args.klayout_exe else None,
        )


if __name__ == "__main__":
    main()
