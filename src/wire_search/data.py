"""
Data layer: swappable tamper-simulator interface + OpenInterconnect proxy.

A `Signature` is the per-geometry S-parameter response: for each S-parameter
(S11, S12, S13, S14) a complex array over the 601-point frequency grid.

`TamperSimulator` is the interface the rest of the pipeline depends on. Today we
run `DatasetProxySimulator` (reinterprets each pair's line B as a stand-in
malicious wire, with line-to-line separation as the distance). When Dan's
simulator arrives, implement `DanSimulator` with the same interface and nothing
else in the pipeline changes.

IMPORTANT ASSUMPTION (verify with Dan): within one `sample_index` group
(a geometry + frequency pair) the 4 rows are the S-parameters in the order
[S11, S12, S13, S14]. See docs/dan-questions.md. The order is configurable via
`S_PARAM_ORDER` should that assumption prove wrong.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DATASET_ID = None

# Row order within a sample_index group. ASSUMPTION — confirm with Dan.
S_PARAM_ORDER = ("S11", "S12", "S13", "S14")

# Geometry columns that define a unique interconnect design.
GEOMETRY_COLS = (
    ["w_sig", "w_gnd", "spacing", "line_len", "pair_a", "pair_b"]
    + [f"polyline_p{i}_{ax}" for i in range(1, 10) for ax in ("x", "y")]
)


@dataclass
class Signature:
    """S-parameter response for one geometry over the frequency grid."""

    frequency: np.ndarray  # shape (n_freq,)
    s_params: dict[str, np.ndarray]  # name -> complex array, shape (n_freq,)
    geometry: dict[str, float] = field(default_factory=dict)

    @property
    def n_freq(self) -> int:
        return int(self.frequency.shape[0])

    def magnitude_db(self, name: str) -> np.ndarray:
        """Magnitude of one S-parameter in dB (floored to avoid log(0))."""
        mag = np.abs(self.s_params[name])
        return 20.0 * np.log10(np.maximum(mag, 1e-12))

    def phase_rad(self, name: str) -> np.ndarray:
        return np.angle(self.s_params[name])


class TamperSimulator(abc.ABC):
    """Interface for any source of tamper signatures.

    Mirrors the project inverse loop: a candidate wire -> a signature f(theta).
    Implementations must define how a reference (clean) design looks, how a
    candidate wire perturbs it, and the ground-truth distance used for the
    correlation study and recall@K scoring.
    """

    @abc.abstractmethod
    def designs(self) -> list[int]:
        """Identifiers for the reference designs available."""

    @abc.abstractmethod
    def reference_signature(self, design_id: int) -> Signature:
        """Signature of the untampered design (baseline for mismatch features)."""

    @abc.abstractmethod
    def candidates(self, design_id: int) -> list["Candidate"]:
        """Candidate wire placements to score for this design."""

    @abc.abstractmethod
    def simulate(self, design_id: int, candidate: "Candidate") -> Signature:
        """f(theta): signature with a (proxy or real) wire at the candidate."""

    @abc.abstractmethod
    def true_distance(self, design_id: int, candidate: "Candidate") -> float:
        """Ground-truth distance from candidate to the true malicious wire."""


@dataclass(frozen=True)
class Candidate:
    """A candidate wire placement.

    `coord` is a parameterized location used by search policies. For the proxy
    it is the (route-relative) position implied by line index / spacing; for the
    real simulator it will be the inserted-wire coordinate along the route.
    """

    design_id: int
    index: int
    coord: tuple[float, ...]
    meta: dict[str, float] = field(default_factory=dict)


def _assemble_from_group(group: pd.DataFrame) -> Signature:
    """Build a Signature from all rows of one geometry (many freqs x 4 S-params).

    Rows are grouped by (geometry, frequency) via sample_index; within each
    group the 4 rows are taken in S_PARAM_ORDER. We pivot to per-S-parameter
    complex spectra ordered by frequency.
    """
    freqs = np.sort(group["frequency"].unique())
    s_params: dict[str, np.ndarray] = {
        name: np.zeros(freqs.shape[0], dtype=np.complex128) for name in S_PARAM_ORDER
    }

    for sidx, sub in group.groupby("sample_index"):
        sub = sub.reset_index(drop=True)
        freq = float(sub.loc[0, "frequency"])
        f_pos = int(np.searchsorted(freqs, freq))
        # The 4 rows in this (geometry, frequency) group are S11..S14 by order.
        for row_pos in range(min(len(sub), len(S_PARAM_ORDER))):
            name = S_PARAM_ORDER[row_pos]
            re = float(sub.loc[row_pos, "target_real"])
            im = float(sub.loc[row_pos, "target_imag"])
            s_params[name][f_pos] = complex(re, im)

    geom = {c: float(group.iloc[0][c]) for c in GEOMETRY_COLS if c in group.columns}
    return Signature(frequency=freqs, s_params=s_params, geometry=geom)


class DatasetProxySimulator(TamperSimulator):
    """Proxy provider over OpenInterconnect (works today, no real simulator).

    Reinterpretation: each pair's second conductor (line B) stands in for a
    "malicious wire." The line-to-line separation (spacing / inter-line index
    distance) is the proxy distance. Because crosstalk physically decays with
    separation, the correlation study has a known ground truth to validate the
    pipeline before real tamper data exists.

    Loads only from an explicitly supplied local parquet. No dataset is bundled
    or downloaded by the public repository.
    """

    def __init__(
        self,
        config: str = "cpw",
        parquet_path: str | Path | None = None,
        max_designs: int | None = None,
        random_state: int = 0,
    ) -> None:
        self.config = config
        self.random_state = random_state
        self._df = self._load(config, parquet_path)
        # Map each unique geometry to an integer design id.
        geo_keys = self._df[list(GEOMETRY_COLS)].drop_duplicates().reset_index(drop=True)
        geo_keys["_design_id"] = np.arange(len(geo_keys))
        self._df = self._df.merge(geo_keys, on=list(GEOMETRY_COLS), how="left")
        ids = sorted(self._df["_design_id"].unique().tolist())
        if max_designs is not None:
            rng = np.random.default_rng(random_state)
            ids = sorted(rng.choice(ids, size=min(max_designs, len(ids)), replace=False).tolist())
            self._df = self._df[self._df["_design_id"].isin(ids)].copy()
        self._ids = ids

    @staticmethod
    def _load(config: str, parquet_path: str | Path | None) -> pd.DataFrame:
        if parquet_path is not None and Path(parquet_path).exists():
            return pd.read_parquet(parquet_path)
        raise FileNotFoundError(
            "No public dataset is bundled. Pass an authorized local parquet "
            "through parquet_path."
        )

    def designs(self) -> list[int]:
        return list(self._ids)

    @lru_cache(maxsize=256)
    def _design_group(self, design_id: int) -> pd.DataFrame:
        return self._df[self._df["_design_id"] == design_id]

    def reference_signature(self, design_id: int) -> Signature:
        """Proxy 'clean' baseline: the weakest-coupling design in the family.

        We approximate the untampered response by zeroing the coupling terms
        (S13/S14) of this geometry — i.e. the limit where the second wire is
        infinitely far. Self terms (S11/S12) are kept as the intrinsic line
        response. This yields a meaningful mismatch baseline for the proxy.
        """
        sig = self.signature(design_id)
        ref = Signature(
            frequency=sig.frequency.copy(),
            s_params={k: v.copy() for k, v in sig.s_params.items()},
            geometry=dict(sig.geometry),
        )
        for coupling in ("S13", "S14"):
            if coupling in ref.s_params:
                ref.s_params[coupling] = np.zeros_like(ref.s_params[coupling])
        return ref

    def signature(self, design_id: int) -> Signature:
        return _assemble_from_group(self._design_group(design_id))

    def candidates(self, design_id: int) -> list[Candidate]:
        """One proxy candidate per design: the actual line-B placement.

        The proxy has a single realized placement per geometry, so candidates()
        returns that single point. Search policies operate across designs (each
        design = one separation), so the candidate's coord encodes separation.
        """
        g = self._design_group(design_id).iloc[0]
        sep = self._separation(g)
        return [
            Candidate(
                design_id=design_id,
                index=0,
                coord=(sep,),
                meta={"spacing": float(g.get("spacing", np.nan))},
            )
        ]

    def simulate(self, design_id: int, candidate: Candidate) -> Signature:
        # For the proxy, the "tampered" signature is just the realized geometry.
        return self.signature(design_id)

    @staticmethod
    def _separation(row: pd.Series) -> float:
        """Proxy distance: inter-line index distance, falling back to spacing."""
        if "pair_a" in row and "pair_b" in row:
            return float(abs(row["pair_a"] - row["pair_b"]))
        return float(row.get("spacing", 0.0))

    def true_distance(self, design_id: int, candidate: Candidate) -> float:
        g = self._design_group(design_id).iloc[0]
        return self._separation(g)


class DanSimulator(TamperSimulator):
    """Stub for Dan's real tamper simulator. Implement when it arrives.

    Expected behavior (documented for swap-in):
      - designs(): enumerate reference (untampered) interconnect designs.
      - reference_signature(d): simulate design d with no malicious wire.
      - candidates(d): enumerate parameterized wire placements theta along
        interconnect routes (Option A: interconnect_id, segment, side, length).
      - simulate(d, c): insert wire c into design d, return the S-parameter
        signature f(theta).
      - true_distance(d, c): along-route Euclidean distance from c to the known
        injected wire (for synthetic evaluation / recall@K).
    """

    def __init__(self, *args, **kwargs) -> None:  # noqa: D401
        raise NotImplementedError(
            "DanSimulator is a placeholder. Implement against Dan's simulator API "
            "using the documented TamperSimulator interface; the rest of the "
            "wire_search pipeline requires no changes."
        )

    def designs(self) -> list[int]:  # pragma: no cover - stub
        raise NotImplementedError

    def reference_signature(self, design_id: int) -> Signature:  # pragma: no cover
        raise NotImplementedError

    def candidates(self, design_id: int) -> list[Candidate]:  # pragma: no cover
        raise NotImplementedError

    def simulate(self, design_id: int, candidate: Candidate) -> Signature:  # pragma: no cover
        raise NotImplementedError

    def true_distance(self, design_id: int, candidate: Candidate) -> float:  # pragma: no cover
        raise NotImplementedError
