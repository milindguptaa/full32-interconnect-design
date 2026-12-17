"""Full 32-line target-spec optimizer.

This module is deliberately separate from the older low-dimensional
``Layout`` loop. It proposes one full CPW connector design, evaluates it through
Dan's ``FullGeometry`` surrogate path, extracts metrics, and scores whether the
target specs are satisfied.
"""

from __future__ import annotations

import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import vtf
from .route_rules import MIN_SEGMENT_Y_UM, next_heading, validate_45_degree_route
from .surrogate import DAN_RELEASE, DEFAULT_DAN_MODEL_DIR
from .ucie import UCIeLimits

DISCRETE_UM = np.asarray([1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0], dtype=float)
X_MIN_UM = -1088.3739013671875
X_MAX_UM = 1076.228515625
P2_Y_MIN_UM = 100.06488037109375
P2_Y_MAX_UM = 299.9844970703125
LINE_LEN_UM = 1000.0
ROUTE_END_Y_UM = 1200.0
MAX_POLYLINE_POINTS = 9
ACTIVE_POINTS_MIN = 6
ACTIVE_POINTS_MAX = 9
Z0_OHM = 50.0


def _ensure_dan_path() -> None:
    release = str(DAN_RELEASE)
    if release not in sys.path:
        sys.path.insert(0, release)


def _snap_discrete(value: float) -> float:
    return float(DISCRETE_UM[np.abs(DISCRETE_UM - float(value)).argmin()])


def _db20(values: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(values), 1e-15))


def _right_multiply_inverse(denominator: np.ndarray, numerator: np.ndarray) -> np.ndarray:
    result = np.empty_like(numerator)
    for index in range(numerator.shape[0]):
        try:
            result[index] = np.linalg.solve(denominator[index].T, numerator[index].T).T
        except np.linalg.LinAlgError:
            result[index] = numerator[index] @ np.linalg.pinv(denominator[index])
    return result


def s_to_z(s_matrices: np.ndarray, z0: float = Z0_OHM) -> np.ndarray:
    identity = np.eye(s_matrices.shape[1], dtype=np.complex128)[None, :, :]
    return _right_multiply_inverse(identity - s_matrices, z0 * (identity + s_matrices))


@dataclass(frozen=True)
class Full32Design:
    """One full-connector candidate.

    ``polyline`` stores exactly 9 points for parquet/Dan shape compatibility.
    Only ``active_points`` leading points are active; unused trailing slots are
    padded with ``(0, 0)``.
    """

    w_sig: float
    w_gnd: float
    spacing: float
    active_points: int
    polyline: tuple[tuple[float, float], ...]
    line_len: float = LINE_LEN_UM

    def __post_init__(self) -> None:
        if not ACTIVE_POINTS_MIN <= self.active_points <= ACTIVE_POINTS_MAX:
            raise ValueError(
                f"active_points must be in [{ACTIVE_POINTS_MIN}, {ACTIVE_POINTS_MAX}]"
            )
        if len(self.polyline) != MAX_POLYLINE_POINTS:
            raise ValueError(f"polyline must contain exactly {MAX_POLYLINE_POINTS} point slots")
        validate_45_degree_route(self.active_polyline)

    @property
    def active_polyline(self) -> tuple[tuple[float, float], ...]:
        return tuple(self.polyline[: self.active_points])

    @property
    def bbox_area_um2(self) -> float:
        points = self.active_polyline
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return float((max(xs) - min(xs)) * (max(ys) - min(ys)))

    @property
    def route_length_um(self) -> float:
        points = self.active_polyline
        total = 0.0
        for a, b in zip(points, points[1:]):
            total += float(np.hypot(b[0] - a[0], b[1] - a[1]))
        return total

    def summary(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "w_sig": self.w_sig,
            "w_gnd": self.w_gnd,
            "spacing": self.spacing,
            "active_points": self.active_points,
            "line_len": self.line_len,
            "bbox_area_um2": self.bbox_area_um2,
            "route_length_um": self.route_length_um,
        }
        for index, (x, y) in enumerate(self.polyline, start=1):
            row[f"polyline_p{index}_x"] = float(x)
            row[f"polyline_p{index}_y"] = float(y)
        return row

    def to_full_geometry(self, frequencies_hz: np.ndarray):
        _ensure_dan_path()
        from cpw_surrogate import FullGeometry  # type: ignore

        return FullGeometry(
            w_sig=self.w_sig,
            w_gnd=self.w_gnd,
            spacing=self.spacing,
            line_len=self.line_len,
            polyline=self.active_polyline,
            frequencies_hz=np.asarray(frequencies_hz, dtype=np.float64),
        )


@dataclass(frozen=True)
class Full32Space:
    """Fixed-dimensional BO space for dataset-native 45-degree routes.

    The final eleven controls are five normalized intermediate-y positions and
    six finite-state heading controls. Headings are restricted to vertical or
    +/-45 degrees from vertical, with no direct diagonal reversal.
    """

    lo: np.ndarray = field(default_factory=lambda: np.asarray(
        [
            DISCRETE_UM.min(),
            DISCRETE_UM.min(),
            DISCRETE_UM.min(),
            ACTIVE_POINTS_MIN,
            P2_Y_MIN_UM,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=float,
    ))
    hi: np.ndarray = field(default_factory=lambda: np.asarray(
        [
            DISCRETE_UM.max(),
            DISCRETE_UM.max(),
            DISCRETE_UM.max(),
            ACTIVE_POINTS_MAX,
            P2_Y_MAX_UM,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ],
        dtype=float,
    ))

    @property
    def dim(self) -> int:
        return int(self.lo.size)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return self.lo + (self.hi - self.lo) * rng.random(self.dim)

    def clip(self, vec: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(np.asarray(vec, dtype=float), self.lo), self.hi)

    def decode(self, vec: np.ndarray) -> Full32Design:
        vec = self.clip(vec)
        w_sig = _snap_discrete(vec[0])
        w_gnd = _snap_discrete(vec[1])
        spacing = _snap_discrete(vec[2])
        active_points = int(np.clip(round(vec[3]), ACTIVE_POINTS_MIN, ACTIVE_POINTS_MAX))
        p2_y = float(np.clip(vec[4], P2_Y_MIN_UM, P2_Y_MAX_UM))

        n_intermediate = active_points - 4
        normalized_y = np.sort(np.asarray(vec[5 : 5 + n_intermediate], dtype=float))
        min_segment_y = MIN_SEGMENT_Y_UM
        free_y = LINE_LEN_UM - p2_y - min_segment_y * (n_intermediate + 1)
        if free_y < 0.0:
            raise ValueError(
                f"cannot fit {active_points} route points between p2.y={p2_y:.6g} and "
                f"y={LINE_LEN_UM:.6g} with minimum dy={min_segment_y:.6g} um"
            )
        intermediate_y = [
            float(p2_y + min_segment_y * (index + 1) + control * free_y)
            for index, control in enumerate(normalized_y)
        ]

        target_y = intermediate_y + [LINE_LEN_UM]
        heading_controls = vec[10:16]
        previous_heading = 0
        x = 0.0
        active: list[tuple[float, float]] = [(0.0, 0.0), (0.0, p2_y)]
        current_y = p2_y
        for control, next_y in zip(heading_controls, target_y):
            heading = next_heading(previous_heading, float(control))
            delta_y = next_y - current_y
            x += heading * delta_y
            active.append((float(x), float(next_y)))
            current_y = next_y
            previous_heading = heading
        active.append((float(x), ROUTE_END_Y_UM))

        if len(active) != active_points:
            raise RuntimeError(
                f"45-degree route decoder produced {len(active)} points, expected {active_points}"
            )
        validate_45_degree_route(active)

        padded = list(active)
        while len(padded) < MAX_POLYLINE_POINTS:
            padded.append((0.0, 0.0))
        return Full32Design(
            w_sig=w_sig,
            w_gnd=w_gnd,
            spacing=spacing,
            active_points=active_points,
            polyline=tuple(padded[:MAX_POLYLINE_POINTS]),
        )


@dataclass(frozen=True)
class TargetSpec:
    name: str
    data_rate_gt_s: float
    max_area_um2: float
    ucie_baseline: bool = True
    max_xt_db: float | None = None
    max_next_db: float | None = None
    max_fext_db: float | None = None
    min_insertion_loss_db: float | None = None
    max_return_loss_db: float | None = None
    target_characteristic_impedance_ohm: float | None = None
    characteristic_impedance_tolerance_ohm: float | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "TargetSpec":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        constraints = payload.get("constraints", {})
        if "max_area_um2" not in constraints:
            raise ValueError("target spec requires constraints.max_area_um2")
        return cls(
            name=str(payload.get("name", Path(path).stem)),
            data_rate_gt_s=float(payload.get("data_rate_gt_s", 32.0)),
            max_area_um2=float(constraints["max_area_um2"]),
            ucie_baseline=bool(constraints.get("ucie_baseline", constraints.get("ucie_table_5_11", True))),
            max_xt_db=_optional_float(constraints.get("max_xt_db", constraints.get("max_xt_fn_db"))),
            max_next_db=_optional_float(constraints.get("max_next_db")),
            max_fext_db=_optional_float(constraints.get("max_fext_db")),
            min_insertion_loss_db=_optional_float(constraints.get("min_insertion_loss_db")),
            max_return_loss_db=_optional_float(constraints.get("max_return_loss_db")),
            target_characteristic_impedance_ohm=_optional_float(
                constraints.get("target_characteristic_impedance_ohm")
            ),
            characteristic_impedance_tolerance_ohm=_optional_float(
                constraints.get("characteristic_impedance_tolerance_ohm")
            ),
        )

    @property
    def nyquist_hz(self) -> float:
        return vtf.nyquist_hz(self.data_rate_gt_s)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class EvaluationResult:
    valid: bool
    score: float
    metrics: dict[str, float]
    violations: dict[str, float]


class DanFull32Evaluator:
    """Dan full-structure surrogate plus metric extraction."""

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        device: str = "cpu",
        batch_size: int = 4096,
        window_pct: float = 0.05,
    ) -> None:
        _ensure_dan_path()
        from cpw_surrogate import CPWSurrogate  # type: ignore

        self._model_dir = Path(model_dir) if model_dir is not None else DEFAULT_DAN_MODEL_DIR
        self._cpw = CPWSurrogate(model_dir=self._model_dir, device=device, batch_size=batch_size)
        self.window_pct = float(window_pct)

    def frequency_window(self, target: TargetSpec) -> np.ndarray:
        freqs = np.asarray(self._cpw.training_frequencies_hz, dtype=np.float64)
        freqs = np.sort(freqs[freqs > 0.0])
        f_n = target.nyquist_hz
        lo, hi = f_n * (1.0 - self.window_pct), f_n * (1.0 + self.window_pct)
        window = freqs[(freqs >= lo) & (freqs <= hi)]
        if window.size:
            return window
        return np.asarray([freqs[np.abs(freqs - f_n).argmin()]], dtype=np.float64)

    def evaluate(self, design: Full32Design, target: TargetSpec) -> EvaluationResult:
        freqs = self.frequency_window(target)
        full_geometry = design.to_full_geometry(freqs)
        result = self._cpw.simulate_full(full_geometry)
        metrics = extract_metrics(design, result.smatrix, result.frequencies_hz, target)
        violations = constraint_violations(metrics, target)
        score = float(sum(max(0.0, value) for value in violations.values()))
        return EvaluationResult(valid=score <= 0.0, score=score, metrics=metrics, violations=violations)


def extract_metrics(
    design: Full32Design,
    smatrix: np.ndarray,
    frequencies_hz: np.ndarray,
    target: TargetSpec,
) -> dict[str, float]:
    freq_hz = vtf.to_hz(frequencies_hz)
    term = vtf.Termination()
    through = smatrix[:, 0, 1]
    return_loss = _db20(smatrix[:, 0, 0])
    insertion_loss = _db20(through)
    loss_db = vtf.vtf_loss_db(through, freq_hz, term)

    couplings = [smatrix[:, 0, idx] for idx in range(2, smatrix.shape[1])]
    coupling_strength = np.asarray([np.max(np.abs(c)) for c in couplings])
    top_indices = np.argsort(coupling_strength)[-19:]
    xt_db = vtf.vtf_crosstalk_db([couplings[i] for i in top_indices], freq_hz, term)

    nearest_next = smatrix[:, 0, 2] if smatrix.shape[1] > 2 else np.zeros_like(through)
    nearest_fext = smatrix[:, 0, 3] if smatrix.shape[1] > 3 else np.zeros_like(through)
    zmat = s_to_z(smatrix)
    z_char = np.real(zmat[:, 0, 0])

    return {
        "area_um2": design.bbox_area_um2,
        "route_length_um": design.route_length_um,
        "loss_worst_db": float(np.min(loss_db)),
        "xt_worst_db": float(np.max(xt_db)),
        "insertion_loss_worst_db": float(np.min(insertion_loss)),
        "return_loss_worst_db": float(np.max(return_loss)),
        "next_worst_db": float(np.max(_db20(nearest_next))),
        "fext_worst_db": float(np.max(_db20(nearest_fext))),
        "characteristic_impedance_min_ohm": float(np.min(z_char)),
        "characteristic_impedance_max_ohm": float(np.max(z_char)),
        "characteristic_impedance_mean_ohm": float(np.mean(z_char)),
        "nyquist_hz": target.nyquist_hz,
        "freq_min_hz": float(np.min(freq_hz)),
        "freq_max_hz": float(np.max(freq_hz)),
    }


def constraint_violations(metrics: dict[str, float], target: TargetSpec) -> dict[str, float]:
    violations: dict[str, float] = {
        "area": (metrics["area_um2"] - target.max_area_um2) / max(target.max_area_um2, 1.0),
    }
    if target.ucie_baseline:
        mask = UCIeLimits(data_rate_gt_s=target.data_rate_gt_s).mask
        loss = metrics["loss_worst_db"]
        xt = metrics["xt_worst_db"]
        violations["ucie_loss"] = max(0.0, mask.loss_min_db - loss) / max(abs(mask.loss_min_db), 1.0)
        violations["ucie_xt_line"] = max(0.0, xt - (mask.xt_slope * loss + mask.xt_intercept)) / 20.0
        violations["ucie_xt_cap"] = max(0.0, xt - mask.xt_cap_db) / 20.0
    if target.max_xt_db is not None:
        violations["max_xt"] = max(0.0, metrics["xt_worst_db"] - target.max_xt_db) / 20.0
    if target.max_next_db is not None:
        violations["max_next"] = max(0.0, metrics["next_worst_db"] - target.max_next_db) / 20.0
    if target.max_fext_db is not None:
        violations["max_fext"] = max(0.0, metrics["fext_worst_db"] - target.max_fext_db) / 20.0
    if target.min_insertion_loss_db is not None:
        violations["insertion_loss"] = (
            max(0.0, target.min_insertion_loss_db - metrics["insertion_loss_worst_db"]) / 20.0
        )
    if target.max_return_loss_db is not None:
        violations["return_loss"] = (
            max(0.0, metrics["return_loss_worst_db"] - target.max_return_loss_db) / 20.0
        )
    if target.target_characteristic_impedance_ohm is not None:
        tol = target.characteristic_impedance_tolerance_ohm
        if tol is None or tol <= 0.0:
            raise ValueError("characteristic impedance target requires positive tolerance")
        target_z = target.target_characteristic_impedance_ohm
        z_min = metrics["characteristic_impedance_min_ohm"]
        z_max = metrics["characteristic_impedance_max_ohm"]
        violations["characteristic_impedance_lo"] = max(0.0, (target_z - tol) - z_min) / tol
        violations["characteristic_impedance_hi"] = max(0.0, z_max - (target_z + tol)) / tol
    return violations


class RandomFull32Proposer:
    def __init__(self, space: Full32Space, rng: np.random.Generator) -> None:
        self.space = space
        self.rng = rng

    def ask(self) -> np.ndarray:
        return self.space.sample(self.rng)

    def tell(self, vec: np.ndarray, score: float) -> None:
        return None


class BayesianFull32Proposer(RandomFull32Proposer):
    """Small GP/EI proposer over the fixed full32 vector."""

    def __init__(
        self,
        space: Full32Space,
        rng: np.random.Generator,
        *,
        n_initial: int = 8,
        n_candidates: int = 512,
    ) -> None:
        super().__init__(space, rng)
        self.n_initial = int(n_initial)
        self.n_candidates = int(n_candidates)
        self._x: list[np.ndarray] = []
        self._y: list[float] = []

    def tell(self, vec: np.ndarray, score: float) -> None:
        self._x.append(self.space.clip(vec))
        self._y.append(float(score))

    def ask(self) -> np.ndarray:
        if len(self._x) < self.n_initial:
            return self.space.sample(self.rng)

        from scipy.stats import norm
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel

        x_train = np.vstack(self._x)
        y_train = np.asarray(self._y, dtype=float)
        x_norm = self._normalize(x_train)
        candidates = np.vstack([self.space.sample(self.rng) for _ in range(self.n_candidates)])
        c_norm = self._normalize(candidates)

        kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=0, n_restarts_optimizer=1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
            gp.fit(x_norm, y_train)
        mu, sigma = gp.predict(c_norm, return_std=True)
        best = float(np.min(y_train))
        sigma = np.maximum(sigma, 1e-9)
        improvement = best - mu
        z = improvement / sigma
        ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
        return candidates[int(np.argmax(ei))]

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        span = np.where(self.space.hi > self.space.lo, self.space.hi - self.space.lo, 1.0)
        return (np.asarray(values, dtype=float) - self.space.lo) / span


@dataclass(frozen=True)
class Full32RunResult:
    best_design: Full32Design
    best_eval: EvaluationResult
    found_valid: bool
    evaluations: int
    history: list[dict[str, Any]]


def worst_violation(violations: dict[str, float]) -> tuple[str | None, float]:
    positive = {name: float(value) for name, value in violations.items() if float(value) > 0.0}
    if not positive:
        return None, 0.0
    name = max(positive, key=positive.get)
    return name, positive[name]


def closeness_pct(violations: dict[str, float]) -> float:
    """Readable progress score based on the single worst failed constraint."""

    _, worst = worst_violation(violations)
    return float(max(0.0, min(100.0, 100.0 * (1.0 - worst))))


def run_full32_optimization(
    *,
    target: TargetSpec,
    evaluator: DanFull32Evaluator,
    proposer_name: str,
    budget: int,
    seed: int = 0,
    n_initial: int = 8,
    n_candidates: int = 512,
    on_evaluation: Callable[[dict[str, Any]], None] | None = None,
) -> Full32RunResult:
    rng = np.random.default_rng(seed)
    space = Full32Space()
    if proposer_name == "random":
        proposer: RandomFull32Proposer = RandomFull32Proposer(space, rng)
    elif proposer_name == "bo":
        proposer = BayesianFull32Proposer(space, rng, n_initial=n_initial, n_candidates=n_candidates)
    else:
        raise ValueError(f"unknown proposer {proposer_name!r}")

    best_design: Full32Design | None = None
    best_eval: EvaluationResult | None = None
    best_score = np.inf
    history: list[dict[str, Any]] = []

    for evaluation in range(1, budget + 1):
        vec = proposer.ask()
        design = space.decode(vec)
        ev = evaluator.evaluate(design, target)
        proposer.tell(vec, ev.score)
        failed_constraint, worst_failed_violation = worst_violation(ev.violations)
        close_pct = closeness_pct(ev.violations)
        is_best_so_far = ev.score < best_score
        if is_best_so_far:
            best_score_for_row = ev.score
            best_close_pct_for_row = close_pct
        elif best_eval is not None:
            best_score_for_row = best_score
            best_close_pct_for_row = closeness_pct(best_eval.violations)
        else:
            best_score_for_row = ev.score
            best_close_pct_for_row = close_pct
        row = {
            "evaluation": evaluation,
            "proposer": proposer_name,
            "seed": seed,
            "target_name": target.name,
            "budget": budget,
            "n_initial": n_initial,
            "n_candidates": n_candidates,
            "score": ev.score,
            "valid": bool(ev.valid),
            "close_pct": close_pct,
            "failed_constraint": failed_constraint,
            "worst_failed_violation": worst_failed_violation,
            "is_best_so_far": bool(is_best_so_far),
            "best_so_far_score": float(best_score_for_row),
            "best_so_far_close_pct": float(best_close_pct_for_row),
            **design.summary(),
            **ev.metrics,
            **{f"viol_{k}": v for k, v in ev.violations.items()},
        }
        history.append(row)
        if on_evaluation is not None:
            on_evaluation(row)
        if is_best_so_far:
            best_score = ev.score
            best_design = design
            best_eval = ev
        if ev.valid:
            return Full32RunResult(design, ev, True, evaluation, history)

    if best_design is None or best_eval is None:
        raise RuntimeError("no evaluations completed")
    return Full32RunResult(best_design, best_eval, False, budget, history)
