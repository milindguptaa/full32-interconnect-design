"""Verify local parquet rows can feed Dan's CPW surrogate."""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from design_loop import dan_bridge  # type: ignore
else:
    from . import dan_bridge

from wire_search.data import GEOMETRY_COLS, S_PARAM_ORDER  # type: ignore  # noqa: E402

FULL32_ROOT = Path(__file__).resolve().parents[2]
_configured_dataset = os.environ.get("DAN_SURROGATE_DATASET")
DEFAULT_PARQUET = (
    Path(_configured_dataset).expanduser().resolve()
    if _configured_dataset
    else FULL32_ROOT / "private" / "authorized-data" / "cpw_train.parquet"
)
DEFAULT_MODEL_DIR = (
    Path(os.environ["DAN_SURROGATE_RELEASE"]).expanduser().resolve() / "models"
    if os.environ.get("DAN_SURROGATE_RELEASE")
    else FULL32_ROOT / "private" / "dan-surrogate-release" / "models"
)
EPS = 1e-12


def _load_frame(path: Path) -> pd.DataFrame:
    cols = list(GEOMETRY_COLS) + ["sample_index", "frequency", "target_real", "target_imag"]
    return pd.read_parquet(path, columns=cols)


def _truth_matrix(df_geom: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    freqs: list[float] = []
    ordered = df_geom.sort_values(["frequency", "sample_index"], kind="stable")
    for freq, sub in ordered.groupby("frequency", sort=True):
        if float(freq) <= 0.0:
            continue
        values = (sub["target_real"].to_numpy() + 1j * sub["target_imag"].to_numpy()).astype(np.complex128)
        if values.size < 4:
            continue
        freqs.append(float(freq))
        rows.append(values[:4])
    if not rows:
        raise ValueError("no complete positive-frequency S-parameter rows found")
    return np.asarray(freqs, dtype=np.float64), np.vstack(rows)


def _db_mae(pred: np.ndarray, truth: np.ndarray) -> float:
    pred_db = 20.0 * np.log10(np.maximum(np.abs(pred), EPS))
    truth_db = 20.0 * np.log10(np.maximum(np.abs(truth), EPS))
    return float(np.mean(np.abs(pred_db - truth_db)))


def _prediction_matrix(smatrix: np.ndarray) -> np.ndarray:
    return np.column_stack([smatrix[:, 0, i] for i in range(4)]).astype(np.complex128)


def _mae_by_order(pred: np.ndarray, truth: np.ndarray, order: tuple[int, ...]) -> dict[str, float]:
    return {
        name: _db_mae(pred[:, i], truth[:, order[i]])
        for i, name in enumerate(S_PARAM_ORDER)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Dan surrogate against local CPW parquet rows.")
    parser.add_argument("--parquet", default=str(DEFAULT_PARQUET))
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--n-geometries", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    dan_bridge.ensure_dan_import_path()
    from cpw_surrogate import CPWSurrogate  # type: ignore

    parquet = Path(args.parquet)
    print(f"[load] {parquet}")
    df = _load_frame(parquet)
    print(f"[data] rows={len(df):,} unique_geometries={len(df[list(GEOMETRY_COLS)].drop_duplicates()):,}")

    surrogate = CPWSurrogate(model_dir=args.model_dir, device=args.device, batch_size=args.batch_size)
    per_order_totals = {order: [] for order in itertools.permutations(range(4))}
    assumed_rows: list[dict[str, float]] = []

    for idx, df_geom in enumerate(dan_bridge.iter_geometry_groups(df, args.n_geometries, args.seed), start=1):
        geom = dan_bridge.rows_to_pair_geometry(df_geom)
        result = surrogate.simulate_pair(geom)
        pred = _prediction_matrix(result.smatrix)
        truth_freqs, truth = _truth_matrix(df_geom)
        if pred.shape[0] != truth.shape[0] or not np.allclose(result.frequencies_hz, truth_freqs):
            raise ValueError(
                f"frequency mismatch for geometry {idx}: pred={pred.shape[0]} truth={truth.shape[0]}"
            )

        assumed = _mae_by_order(pred, truth, (0, 1, 2, 3))
        assumed_rows.append(assumed)
        for order in per_order_totals:
            values = _mae_by_order(pred, truth, order)
            per_order_totals[order].append(float(np.mean(list(values.values()))))
        print(
            "[geometry {idx}] pair={pair} freqs={n_freq} "
            "MAE_dB S11={S11:.3f} S12={S12:.3f} S13={S13:.3f} S14={S14:.3f}".format(
                idx=idx,
                pair=geom.pair,
                n_freq=result.frequencies_hz.size,
                **assumed,
            )
        )

    mean_assumed = {
        name: float(np.mean([row[name] for row in assumed_rows]))
        for name in S_PARAM_ORDER
    }
    best_order = min(per_order_totals, key=lambda order: float(np.mean(per_order_totals[order])))
    best_score = float(np.mean(per_order_totals[best_order]))
    print(
        "[summary] assumed_order={} mean_MAE_dB S11={S11:.3f} S12={S12:.3f} S13={S13:.3f} S14={S14:.3f}".format(
            S_PARAM_ORDER,
            **mean_assumed,
        )
    )
    print(f"[summary] best_row_order={best_order} best_mean_MAE_dB={best_score:.3f}")


if __name__ == "__main__":
    main()
