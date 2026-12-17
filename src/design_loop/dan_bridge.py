"""Bridge OpenInterconnect parquet rows to Dan's CPW PairGeometry."""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wire_search.data import GEOMETRY_COLS  # type: ignore  # noqa: E402

FULL32_ROOT = Path(__file__).resolve().parents[2]
_configured_release = os.environ.get("DAN_SURROGATE_RELEASE")
DAN_RELEASE = (
    Path(_configured_release).expanduser().resolve()
    if _configured_release
    else FULL32_ROOT / "private" / "dan-surrogate-release"
)


def ensure_dan_import_path() -> None:
    release = str(DAN_RELEASE)
    if release not in sys.path:
        sys.path.insert(0, release)


def polyline_from_row(row: pd.Series) -> tuple[tuple[float, float], ...]:
    """Extract the 2-9 point polyline from padded parquet columns."""
    points: list[tuple[float, float]] = []
    for i in range(1, 10):
        x_col, y_col = f"polyline_p{i}_x", f"polyline_p{i}_y"
        if x_col not in row or y_col not in row:
            continue
        x, y = float(row[x_col]), float(row[y_col])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        points.append((x, y))

    while len(points) > 2 and points[-1] == (0.0, 0.0):
        points.pop()
    if len(points) < 2:
        line_len = float(row.get("line_len", 1.0))
        points = [(0.0, 0.0), (0.0, line_len)]
    return tuple(points[:9])


def geometry_key(row: pd.Series) -> tuple[float, ...]:
    return tuple(float(row[c]) for c in GEOMETRY_COLS if c in row)


def rows_to_pair_geometry(df_geom: pd.DataFrame):
    """Build Dan's PairGeometry for one OpenInterconnect geometry group."""
    ensure_dan_import_path()
    from cpw_surrogate import PairGeometry as DanPairGeometry  # type: ignore

    if df_geom.empty:
        raise ValueError("df_geom is empty")
    row = df_geom.iloc[0]
    freqs = np.sort(df_geom["frequency"].unique().astype(float))
    freqs = freqs[freqs > 0.0]
    if freqs.size == 0:
        raise ValueError("geometry contains no positive frequencies")
    return DanPairGeometry.from_dict(
        {
            "w_sig": float(row["w_sig"]),
            "w_gnd": float(row["w_gnd"]),
            "spacing": float(row["spacing"]),
            "line_len": float(row["line_len"]),
            "pair": (int(round(float(row["pair_a"]))), int(round(float(row["pair_b"])))),
            "polyline": polyline_from_row(row),
            "frequencies_hz": freqs,
        }
    )


def row_to_pair_geometry(row: pd.Series):
    """Single-frequency convenience wrapper for quick smoke tests."""
    df = pd.DataFrame([row])
    return rows_to_pair_geometry(df)


def iter_geometry_groups(df: pd.DataFrame, n: int | None = None, random_state: int = 0) -> Iterable[pd.DataFrame]:
    """Yield full row groups for sampled unique geometries."""
    unique = df[list(GEOMETRY_COLS)].drop_duplicates().reset_index(drop=True)
    if n is not None and n < len(unique):
        unique = unique.sample(n=n, random_state=random_state).reset_index(drop=True)
    for _, row in unique.iterrows():
        mask = np.ones(len(df), dtype=bool)
        for col in GEOMETRY_COLS:
            mask &= df[col].to_numpy() == row[col]
        yield df.loc[mask].copy()
