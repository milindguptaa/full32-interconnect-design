"""
Parameterized interposer layout (the "design proposal" box in the loop).

A `Layout` is an abstract, low-dimensional description of how `n_traces` signal
wires route in parallel across a routing channel between two chips on an
interposer. It is deliberately NOT a full place-and-route: it captures only the
variables that drive the two things we care about —

  - footprint area (the "minimize space" objective), and
  - trace-to-trace coupling (NEXT/FEXT), which the surrogate predicts from each
    coupled pair's cross-section.

The same `Layout`/`LayoutSpace` abstraction can later be swapped for a richer
grid or continuous place-and-route without changing the search loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable

import numpy as np

# Continuous design variables, in vector order (n_layers is rounded on decode).
LAYOUT_PARAMS = ("trace_width", "trace_spacing", "channel_len", "bump_pitch", "n_layers")

# Dataset cross-section column names the surrogate matches against.
W_COL, W_GND_COL, SPACING_COL, LEN_COL = "w_sig", "w_gnd", "spacing", "line_len"
AGGRESSOR_OFFSET_COL = "aggressor_offset"


@dataclass(frozen=True)
class PairGeometry:
    """Cross-section of one victim/aggressor coupled pair, as a surrogate query.

    `offset` is the neighbor index (1 = nearest neighbor); `query` uses dataset
    column names so any `SurrogateSimulator` consumes it without translation.
    """

    offset: int
    query: dict[str, float]


@dataclass
class Layout:
    """One candidate interposer layout."""

    trace_width: float      # um (signal conductor width -> dataset w_sig)
    trace_spacing: float    # um edge-to-edge gap between adjacent traces
    channel_len: float      # um parallel-run length -> dataset line_len
    bump_pitch: float       # um micro-bump pitch
    n_layers: int           # routing layers the traces are split across
    n_traces: int           # number of signal wires to route (fixed config)

    @property
    def pitch(self) -> float:
        """Center-to-center spacing of adjacent traces on a layer (um)."""
        return self.trace_width + self.trace_spacing

    @property
    def traces_per_layer(self) -> int:
        return max(1, ceil(self.n_traces / max(1, self.n_layers)))

    @property
    def routing_width(self) -> float:
        """In-plane width consumed by one layer's trace bank (um)."""
        return self.traces_per_layer * self.pitch

    def footprint_area(self) -> float:
        """Routing-channel footprint in um^2 (the space we minimize).

        Tighter spacing / fewer layers shrink this but worsen coupling, which is
        exactly the tension the optimizer must resolve against the UCIe mask.
        """
        return self.routing_width * self.channel_len

    def aggressor_geometries(self, max_aggressors: int = 19) -> list[PairGeometry]:
        """Up to `max_aggressors` coupled pairs seen by a center victim trace.

        Aggressors are taken outward on both sides (offsets 1,1,2,2,...). Each
        sits at `offset * pitch` center-to-center, so the edge-to-edge spacing
        fed to the surrogate grows with distance and coupling decays naturally.
        UCIe's VTF crosstalk power-sums the 19 largest aggressors (5.7.1).
        """
        per_layer = self.traces_per_layer
        pairs: list[PairGeometry] = []
        offset = 1
        while len(pairs) < max_aggressors and offset < per_layer:
            sides = 2 if offset < per_layer - offset else 1
            for _ in range(sides):
                if len(pairs) >= max_aggressors:
                    break
                edge_to_edge = offset * self.pitch - self.trace_width
                pairs.append(
                    PairGeometry(
                        offset=offset,
                        query={
                            W_COL: self.trace_width,
                            W_GND_COL: self.trace_width,
                            SPACING_COL: max(edge_to_edge, 1e-3),
                            LEN_COL: self.channel_len,
                            AGGRESSOR_OFFSET_COL: float(offset),
                        },
                    )
                )
            offset += 1
        return pairs

    def victim_query(self) -> dict[str, float]:
        """Cross-section for the victim's own through path (loss)."""
        return {
            W_COL: self.trace_width,
            W_GND_COL: self.trace_width,
            SPACING_COL: self.trace_spacing,
            LEN_COL: self.channel_len,
            AGGRESSOR_OFFSET_COL: 0.0,
        }

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.trace_width, self.trace_spacing, self.channel_len, self.bump_pitch, float(self.n_layers)],
            dtype=float,
        )

    @classmethod
    def from_vector(cls, vec: np.ndarray, n_traces: int) -> "Layout":
        tw, ts, cl, bp, nl = (float(x) for x in vec)
        return cls(
            trace_width=tw,
            trace_spacing=ts,
            channel_len=cl,
            bump_pitch=bp,
            n_layers=max(1, int(round(nl))),
            n_traces=n_traces,
        )

    def summary(self) -> dict[str, float]:
        return {
            "trace_width_um": self.trace_width,
            "trace_spacing_um": self.trace_spacing,
            "channel_len_um": self.channel_len,
            "bump_pitch_um": self.bump_pitch,
            "n_layers": self.n_layers,
            "n_traces": self.n_traces,
            "traces_per_layer": self.traces_per_layer,
            "routing_width_um": self.routing_width,
            "footprint_area_um2": self.footprint_area(),
        }


@dataclass
class LayoutSpace:
    """Box bounds for the design variables, with sampling and clipping."""

    n_traces: int
    lo: np.ndarray  # per-param lower bounds, in LAYOUT_PARAMS order
    hi: np.ndarray  # per-param upper bounds

    @classmethod
    def default(
        cls,
        n_traces: int = 16,
        trace_width=(2.0, 10.0),
        trace_spacing=(2.0, 20.0),
        channel_len=(200.0, 3000.0),
        bump_pitch=(25.0, 55.0),
        n_layers=(1, 4),
    ) -> "LayoutSpace":
        lo = np.array([trace_width[0], trace_spacing[0], channel_len[0], bump_pitch[0], n_layers[0]], dtype=float)
        hi = np.array([trace_width[1], trace_spacing[1], channel_len[1], bump_pitch[1], n_layers[1]], dtype=float)
        return cls(n_traces=n_traces, lo=lo, hi=hi)

    def with_dataset_ranges(self, ranges: dict[str, tuple[float, float]]) -> "LayoutSpace":
        """Tighten width/spacing/length bounds to the surrogate's valid domain.

        Keeps proposals inside the region the proxy/surrogate can actually
        predict, avoiding extrapolation. `ranges` maps dataset column names to
        (min, max).
        """
        lo, hi = self.lo.copy(), self.hi.copy()
        for col, idx in ((W_COL, 0), (SPACING_COL, 1), (LEN_COL, 2)):
            if col in ranges:
                rmin, rmax = ranges[col]
                lo[idx], hi[idx] = max(lo[idx], rmin), min(hi[idx], rmax)
                if lo[idx] >= hi[idx]:  # dataset domain disjoint from defaults
                    lo[idx], hi[idx] = rmin, rmax
        return LayoutSpace(n_traces=self.n_traces, lo=lo, hi=hi)

    def clip(self, vec: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(vec, self.lo), self.hi)

    def sample(self, rng: np.random.Generator) -> Layout:
        vec = self.lo + (self.hi - self.lo) * rng.random(self.lo.shape[0])
        return Layout.from_vector(vec, self.n_traces)
