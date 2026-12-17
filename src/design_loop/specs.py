"""
Spec evaluation: turn a Layout + surrogate into UCIe pass/fail + objective.

Separation of concerns (the key idea from UCIe 5.7.1 / Table 5-11):

  - FEASIBILITY is the VTF loss-crosstalk mask at Nyquist (loss and crosstalk
    judged jointly). A layout is valid only if every mask + physical rule passes.
  - The OPTIMIZATION SIGNAL is footprint area (for feasible layouts) and the raw
    NEXT (S13) / FEXT (S14) margins, which drive the search toward and through the
    feasible region.

The through term (loss) is S12; NEXT is S13 (port1->port3); FEXT is S14
(port1->port4) per the project's S-parameter convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import vtf
from .layout import Layout
from .surrogate import SurrogateSimulator
from .ucie import UCIeLimits

THROUGH, NEXT, FEXT = "S12", "S13", "S14"


@dataclass
class Evaluation:
    """Result of scoring one layout."""

    area_um2: float
    l_fn_db: float
    xt_fn_db: float
    next_db: float
    fext_db: float
    violations: dict[str, float]
    n_aggressors: int

    @property
    def total_violation(self) -> float:
        return float(sum(max(0.0, v) for v in self.violations.values()))

    @property
    def met(self) -> bool:
        return self.total_violation <= 0.0

    def optimization_score(self) -> float:
        """Lower is better. Feasible -> area; infeasible -> penalized by violation.

        The constant offset keeps every infeasible layout worse than every
        feasible one, so the GA drives into the legal region first, then shrinks
        area within it.
        """
        if self.met:
            return self.area_um2
        return 1e12 + self.total_violation

    def as_row(self) -> dict[str, float]:
        row = {
            "area_um2": self.area_um2,
            "L_fN_db": self.l_fn_db,
            "XT_fN_db": self.xt_fn_db,
            "NEXT_db": self.next_db,
            "FEXT_db": self.fext_db,
            "n_aggressors": self.n_aggressors,
            "total_violation": self.total_violation,
            "met": float(self.met),
        }
        row.update({f"viol_{k}": v for k, v in self.violations.items()})
        return row


@dataclass
class SpecSet:
    """Bundles the UCIe limits and the VTF termination model."""

    ucie: UCIeLimits = field(default_factory=UCIeLimits)
    term: vtf.Termination = field(default_factory=vtf.Termination)
    max_aggressors: int = 19  # UCIe 5.7.1 power-sums the 19 largest aggressors

    def evaluate(self, layout: Layout, surrogate: SurrogateSimulator) -> Evaluation:
        f_n = vtf.nyquist_hz(self.ucie.data_rate_gt_s)

        # Victim through path -> VTF loss at Nyquist.
        victim = surrogate.predict(layout.victim_query())
        freq_hz = vtf.to_hz(victim.frequency)
        loss_db = vtf.vtf_loss_db(victim.s_params[THROUGH], freq_hz, self.term)
        l_fn = vtf.value_at(freq_hz, loss_db, f_n)

        # Aggressors -> VTF crosstalk power sum at Nyquist (NEXT + FEXT per pair).
        pairs = layout.aggressor_geometries(self.max_aggressors)
        couplings: list[np.ndarray] = []
        next_nearest = fext_nearest = -300.0
        for p in pairs:
            sig = surrogate.predict(p.query)
            if NEXT in sig.s_params:
                couplings.append(sig.s_params[NEXT])
            if FEXT in sig.s_params:
                couplings.append(sig.s_params[FEXT])
            if p.offset == 1:  # nearest neighbor -> reported NEXT/FEXT
                if NEXT in sig.s_params:
                    next_nearest = vtf.value_at(freq_hz, sig.magnitude_db(NEXT), f_n)
                if FEXT in sig.s_params:
                    fext_nearest = vtf.value_at(freq_hz, sig.magnitude_db(FEXT), f_n)

        xt_db = vtf.vtf_crosstalk_db(couplings, freq_hz, self.term)
        xt_fn = vtf.value_at(freq_hz, xt_db, f_n)

        violations = self.ucie.check(layout, l_fn, xt_fn)
        return Evaluation(
            area_um2=layout.footprint_area(),
            l_fn_db=l_fn,
            xt_fn_db=xt_fn,
            next_db=next_nearest,
            fext_db=fext_nearest,
            violations=violations,
            n_aggressors=len(pairs),
        )
