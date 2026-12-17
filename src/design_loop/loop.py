"""
The design-synthesis loop (the hand-drawn flowchart).

    specs (UCIe) --> propose design --> surrogate simulate --> meets specs?
        ^                                                        |  no
        |________________________________________________________|
                                                                 | yes
                                                          valid design

`DesignLoop.run` repeatedly asks the proposer for layouts, evaluates each through
the surrogate + UCIe VTF mask, feeds scores back, and tracks the most compact
mask-passing ("valid") layout under an evaluation budget B. It stops early once
`target_valid` valid layouts have been found AND no further area improvement is
expected from the remaining budget is not assumed - it simply runs the budget to
keep minimizing area, returning the best valid layout seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import Layout
from .proposer import DesignProposer
from .specs import Evaluation, SpecSet
from .surrogate import SurrogateSimulator


@dataclass
class LoopResult:
    best_layout: Layout | None
    best_eval: Evaluation | None
    n_evaluations: int
    n_valid: int
    history: list[dict] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return self.best_layout is not None and self.best_eval is not None and self.best_eval.met


@dataclass
class DesignLoop:
    specs: SpecSet
    surrogate: SurrogateSimulator
    budget: int = 300
    batch: int = 24
    target_valid: int | None = None  # stop after this many valid layouts (None = use full budget)

    def run(self, proposer: DesignProposer) -> LoopResult:
        evaluations = 0
        n_valid = 0
        best_layout: Layout | None = None
        best_eval: Evaluation | None = None
        best_area = np.inf
        best_violation = np.inf
        history: list[dict] = []

        while evaluations < self.budget:
            n = min(self.batch, self.budget - evaluations)
            layouts = proposer.ask(n)
            scores: list[float] = []
            for layout in layouts:
                ev = self.specs.evaluate(layout, self.surrogate)
                evaluations += 1
                scores.append(ev.optimization_score())

                if ev.met:
                    n_valid += 1
                    if ev.area_um2 < best_area:  # most compact valid layout wins
                        best_area, best_layout, best_eval = ev.area_um2, layout, ev
                elif best_layout is None and ev.total_violation < best_violation:
                    # No valid layout yet: keep the closest-to-feasible as fallback.
                    best_violation, best_layout, best_eval = ev.total_violation, layout, ev

                history.append(
                    {
                        "evaluation": evaluations,
                        "best_valid_area_um2": best_area if np.isfinite(best_area) else np.nan,
                        **ev.as_row(),
                    }
                )

            proposer.tell(layouts, scores)

            if self.target_valid is not None and n_valid >= self.target_valid:
                break

        return LoopResult(
            best_layout=best_layout,
            best_eval=best_eval,
            n_evaluations=evaluations,
            n_valid=n_valid,
            history=history,
        )
