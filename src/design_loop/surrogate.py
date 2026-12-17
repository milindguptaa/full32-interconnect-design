"""
Surrogate simulator: geometry -> predicted S-parameter Signature.

This is the "surrogate simulator" box in the loop. The loop only depends on the
`SurrogateSimulator` interface, so the proxy used today and Dan's local CPW
surrogate are interchangeable from the design loop's perspective.

`ProxySurrogate` wraps the existing `wire_search.DatasetProxySimulator` (reusing
its OpenInterconnect loading and S-parameter assembly) and answers a cross-section
query by nearest-neighbor lookup over the dataset geometry. This keeps the loop
runnable now and keeps proposals inside the dataset's valid domain.
"""

from __future__ import annotations

import abc
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

# Reuse existing S-parameter primitives and dataset loading helpers.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wire_search.data import (  # type: ignore  # noqa: E402
    DatasetProxySimulator,
    Signature,
)

DEFAULT_MATCH_COLS = ("w_sig", "spacing", "line_len")
FULL32_ROOT = Path(__file__).resolve().parents[2]
_configured_release = os.environ.get("DAN_SURROGATE_RELEASE")
DAN_RELEASE = (
    Path(_configured_release).expanduser().resolve()
    if _configured_release
    else FULL32_ROOT / "private" / "dan-surrogate-release"
)
DEFAULT_DAN_MODEL_DIR = DAN_RELEASE / "models"
S_PARAM_NAMES = ("S11", "S12", "S13", "S14")


class SurrogateSimulator(abc.ABC):
    """Interface: predict an S-parameter Signature for a cross-section query.

    `query` keys are dataset geometry column names (e.g. w_sig, spacing,
    line_len). Implementations return a `Signature` with at least the through and
    coupling terms over the frequency grid.
    """

    @abc.abstractmethod
    def predict(self, query: dict[str, float]) -> Signature: ...

    @abc.abstractmethod
    def dataset_ranges(self) -> dict[str, tuple[float, float]]: ...


class ProxySurrogate(SurrogateSimulator):
    """Nearest-neighbor surrogate over OpenInterconnect (runs today)."""

    def __init__(
        self,
        config: str = "cpw",
        parquet_path: str | Path | None = None,
        max_designs: int | None = 2000,
        match_cols: tuple[str, ...] = DEFAULT_MATCH_COLS,
        random_state: int = 0,
    ) -> None:
        self._sim = DatasetProxySimulator(
            config=config,
            parquet_path=parquet_path,
            max_designs=max_designs,
            random_state=random_state,
        )
        df = self._sim._df  # reuse the already-loaded, design-tagged frame
        present = [c for c in match_cols if c in df.columns]
        if not present:
            raise ValueError(
                f"None of match_cols={match_cols} present in dataset columns. "
                f"Available include: {sorted(df.columns)[:12]}..."
            )
        self.match_cols = tuple(present)

        ids = self._sim.designs()
        geo = np.array(
            [[float(self._sim._design_group(d).iloc[0][c]) for c in self.match_cols] for d in ids],
            dtype=float,
        )
        self._ids = np.asarray(ids)
        self._geo = geo
        self._mean = geo.mean(axis=0)
        self._std = np.where(geo.std(axis=0) > 0, geo.std(axis=0), 1.0)
        from scipy.spatial import cKDTree  # local import keeps module import light

        self._tree = cKDTree((geo - self._mean) / self._std)

    def dataset_ranges(self) -> dict[str, tuple[float, float]]:
        return {
            c: (float(self._geo[:, i].min()), float(self._geo[:, i].max()))
            for i, c in enumerate(self.match_cols)
        }

    def _query_vec(self, query: dict[str, float]) -> tuple[float, ...]:
        # Round to stabilize the cache; values are in um so 1e-3 is sub-nm.
        return tuple(round(float(query.get(c, self._mean[i])), 3) for i, c in enumerate(self.match_cols))

    def predict(self, query: dict[str, float]) -> Signature:
        return self._predict_cached(self._query_vec(query))

    @lru_cache(maxsize=4096)
    def _predict_cached(self, qvec: tuple[float, ...]) -> Signature:
        x = (np.asarray(qvec, dtype=float) - self._mean) / self._std
        _, idx = self._tree.query(x)
        design_id = int(self._ids[int(idx)])
        return self._sim.signature(design_id)


class DanSurrogate(SurrogateSimulator):
    """Wrapper around Dan's released clean CPW surrogate."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device: str = "cpu",
        batch_size: int = 1024,
        max_freq_points: int | None = 64,
    ) -> None:
        release = DAN_RELEASE
        if not release.exists():
            raise FileNotFoundError(f"Dan release not found: {release}")
        release_str = str(release)
        if release_str not in sys.path:
            sys.path.insert(0, release_str)

        from cpw_surrogate import CPWSurrogate, PairGeometry as DanPairGeometry  # type: ignore
        from cpw_surrogate.geometry import SIGNAL_LINES  # type: ignore

        self._pair_geometry_cls = DanPairGeometry
        self._signal_lines = tuple(int(x) for x in SIGNAL_LINES)
        self._model_dir = Path(model_dir) if model_dir is not None else DEFAULT_DAN_MODEL_DIR
        self._cpw = CPWSurrogate(model_dir=self._model_dir, device=device, batch_size=batch_size)
        self._freq_grid = self._make_frequency_grid(max_freq_points)
        self._ranges = self._load_ranges()

    def _make_frequency_grid(self, max_freq_points: int | None) -> np.ndarray:
        freqs = np.asarray(self._cpw.training_frequencies_hz, dtype=np.float64)
        freqs = np.sort(freqs[freqs > 0.0])
        if max_freq_points is not None and max_freq_points > 0 and freqs.size > max_freq_points:
            idx = np.unique(np.linspace(0, freqs.size - 1, max_freq_points).round().astype(int))
            freqs = freqs[idx]
        if freqs.size == 0:
            raise ValueError("Dan surrogate has no positive training frequencies")
        return freqs

    def _load_ranges(self) -> dict[str, tuple[float, float]]:
        with np.load(self._model_dir / "normalization.npz") as archive:
            mean = archive["S11_feature_mean"].astype(float)
            std = archive["S11_feature_std"].astype(float)
        ranges: dict[str, tuple[float, float]] = {}
        for col, idx in (("w_sig", 0), ("spacing", 2), ("line_len", 3)):
            lo = float(mean[idx] - 2.0 * std[idx])
            hi = float(mean[idx] + 2.0 * std[idx])
            ranges[col] = (max(1e-6, lo), max(max(1e-6, lo) + 1e-6, hi))
        return ranges

    def dataset_ranges(self) -> dict[str, tuple[float, float]]:
        return dict(self._ranges)

    def _query_key(self, query: dict[str, float]) -> tuple[float, ...]:
        return (
            round(float(query["w_sig"]), 4),
            round(float(query.get("w_gnd", query["w_sig"])), 4),
            round(float(query["spacing"]), 4),
            round(float(query["line_len"]), 4),
            round(float(query.get("aggressor_offset", 0.0)), 4),
        )

    def predict(self, query: dict[str, float]) -> Signature:
        return self._predict_cached(self._query_key(query))

    @lru_cache(maxsize=4096)
    def _predict_cached(self, key: tuple[float, ...]) -> Signature:
        w_sig, w_gnd, spacing, line_len, offset_value = key
        offset = max(1, int(round(offset_value)))
        victim = self._signal_lines[0]
        aggressor = self._signal_lines[min(offset, len(self._signal_lines) - 1)]
        if aggressor == victim:
            aggressor = self._signal_lines[1]

        geometry = self._pair_geometry_cls(
            w_sig=w_sig,
            w_gnd=w_gnd,
            spacing=max(spacing, 1e-6),
            line_len=max(line_len, 1e-6),
            pair=(victim, aggressor),
            polyline=((0.0, 0.0), (0.0, max(line_len, 1e-6))),
            frequencies_hz=self._freq_grid,
        )
        result = self._cpw.simulate_pair(geometry)
        s_params = {
            name: np.asarray(result.smatrix[:, 0, i], dtype=np.complex128)
            for i, name in enumerate(S_PARAM_NAMES)
        }
        return Signature(
            frequency=np.asarray(result.frequencies_hz, dtype=np.float64),
            s_params=s_params,
            geometry={
                "w_sig": w_sig,
                "w_gnd": w_gnd,
                "spacing": spacing,
                "line_len": line_len,
                "aggressor_offset": float(offset),
                "pair_a": float(victim),
                "pair_b": float(aggressor),
            },
        )
