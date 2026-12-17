"""
Design proposers: the "design proposal" box, with feedback from the spec check.

A proposer follows an ask/tell protocol:
  - ask(n)  -> propose n candidate Layouts to evaluate next.
  - tell(layouts, scores) -> learn from their optimization scores (lower better).

`RandomProposer` is the uniform baseline. `GeneticProposer` is a Sengupta-style
GA: it keeps the best layouts seen and breeds the next batch by tournament
selection, blend crossover, and a decaying Gaussian mutation. Because the score
is feasibility-first (see specs.Evaluation.optimization_score), the GA naturally
drives proposals into the UCIe-legal region, then shrinks area within it.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np

from .layout import Layout, LayoutSpace


class DesignProposer(abc.ABC):
    def __init__(self, space: LayoutSpace, rng: np.random.Generator) -> None:
        self.space = space
        self.rng = rng

    @abc.abstractmethod
    def ask(self, n: int) -> list[Layout]: ...

    def tell(self, layouts: list[Layout], scores: list[float]) -> None:
        """Default: stateless proposers ignore feedback."""


class RandomProposer(DesignProposer):
    """Uniform sampling in the layout space (the floor to beat)."""

    def ask(self, n: int) -> list[Layout]:
        return [self.space.sample(self.rng) for _ in range(n)]


@dataclass
class _Member:
    vec: np.ndarray
    score: float


class GeneticProposer(DesignProposer):
    """Sengupta-style GA over the layout vector."""

    def __init__(
        self,
        space: LayoutSpace,
        rng: np.random.Generator,
        pop_size: int = 24,
        elite: int = 4,
        tournament: int = 3,
        mutation_rate0: float = 0.3,
        mutation_rate_min: float = 0.02,
        n_generations_hint: int = 20,
    ) -> None:
        super().__init__(space, rng)
        self.pop_size = pop_size
        self.elite = min(elite, pop_size)
        self.tournament = tournament
        self.mutation_rate0 = mutation_rate0
        self.mutation_rate_min = mutation_rate_min
        self.n_generations_hint = max(1, n_generations_hint)
        self._pop: list[_Member] = []
        self._gen = 0
        self._last_asked: list[np.ndarray] = []

    def _mutation_rate(self) -> float:
        frac = min(1.0, self._gen / self.n_generations_hint)
        return self.mutation_rate0 + (self.mutation_rate_min - self.mutation_rate0) * frac

    def ask(self, n: int) -> list[Layout]:
        if not self._pop:  # first generation: random init
            vecs = [self.space.clip(self.space.sample(self.rng).to_vector()) for _ in range(n)]
        else:
            vecs = [self._breed() for _ in range(n)]
        self._last_asked = vecs
        return [Layout.from_vector(v, self.space.n_traces) for v in vecs]

    def _breed(self) -> np.ndarray:
        a, b = self._select(), self._select()
        child = self._crossover(a.vec, b.vec)
        child = self._mutate(child)
        return self.space.clip(child)

    def _select(self) -> _Member:
        contenders = self.rng.choice(len(self._pop), size=min(self.tournament, len(self._pop)), replace=False)
        return min((self._pop[i] for i in contenders), key=lambda m: m.score)

    def _crossover(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        alpha = self.rng.random(x.shape[0])  # blend (BLX-style) per gene
        return alpha * x + (1.0 - alpha) * y

    def _mutate(self, vec: np.ndarray) -> np.ndarray:
        span = self.space.hi - self.space.lo
        rate = self._mutation_rate()
        mask = self.rng.random(vec.shape[0]) < rate
        noise = self.rng.normal(0.0, 0.15 * span, size=vec.shape[0])
        return vec + mask * noise

    def tell(self, layouts: list[Layout], scores: list[float]) -> None:
        new = [_Member(vec=l.to_vector(), score=float(s)) for l, s in zip(layouts, scores)]
        self._pop = sorted(self._pop + new, key=lambda m: m.score)[: self.pop_size]
        self._gen += 1
