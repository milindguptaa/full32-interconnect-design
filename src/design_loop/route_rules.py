"""Dataset-native routing rules for the full32 CPW connector."""

from __future__ import annotations

from typing import Sequence


Point = tuple[float, float]

SOURCE_ABS_TOL_UM = 1e-6
SOURCE_REL_TOL = 1e-6
MIN_SEGMENT_Y_UM = 100.0


def _segment_tolerance(dx: float, dy: float, abs_tol: float, rel_tol: float) -> float:
    return max(float(abs_tol), float(rel_tol) * max(abs(dx), abs(dy), 1.0))


def segment_heading(
    start: Point,
    end: Point,
    *,
    segment_index: int | None = None,
    abs_tol: float = SOURCE_ABS_TOL_UM,
    rel_tol: float = SOURCE_REL_TOL,
    min_segment_y: float = MIN_SEGMENT_Y_UM,
) -> int:
    """Return -1, 0, or +1 for -45, vertical, or +45 degrees from +y."""

    dx = float(end[0] - start[0])
    dy = float(end[1] - start[1])
    tol = _segment_tolerance(dx, dy, abs_tol, rel_tol)
    label = f"segment p{segment_index}->p{segment_index + 1}" if segment_index else "segment"
    if dy <= tol:
        raise ValueError(
            f"{label} must move forward in y; start={start}, end={end}, dy={dy:.9g} um"
        )
    if dy + tol < min_segment_y:
        raise ValueError(
            f"{label} has dy={dy:.9g} um; every route segment must advance at least "
            f"{min_segment_y:g} um in y"
        )
    if abs(dx) <= tol:
        return 0
    if abs(abs(dx) - dy) <= tol:
        return 1 if dx > 0.0 else -1
    raise ValueError(
        f"{label} is not vertical or +/-45 degrees: start={start}, end={end}, "
        f"dx={dx:.9g} um, dy={dy:.9g} um"
    )


def validate_45_degree_route(
    points: Sequence[Point],
    *,
    abs_tol: float = SOURCE_ABS_TOL_UM,
    rel_tol: float = SOURCE_REL_TOL,
    min_segment_y: float = MIN_SEGMENT_Y_UM,
) -> tuple[int, ...]:
    """Validate dataset-native headings, minimum spans, and bend transitions."""

    if len(points) < 2:
        raise ValueError("polyline must contain at least two points")
    headings = tuple(
        segment_heading(
            start,
            end,
            segment_index=index,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            min_segment_y=min_segment_y,
        )
        for index, (start, end) in enumerate(zip(points, points[1:]), start=1)
    )
    if headings[0] != 0:
        raise ValueError(
            "first segment p1->p2 must be a straight vertical +y run before any diagonal bend"
        )
    for vertex_index, (previous, current) in enumerate(zip(headings, headings[1:]), start=2):
        if abs(current - previous) > 1:
            raise ValueError(
                f"bend at p{vertex_index} changes directly from "
                f"{previous * 45:+d} to {current * 45:+d} degrees from vertical; "
                "insert a vertical segment so each direction change is at most 45 degrees"
            )
    return headings


def next_heading(previous: int, control: float) -> int:
    """Decode one [0, 1] control into an equally likely legal next heading."""

    value = min(max(float(control), 0.0), 1.0)
    if previous == 0:
        if value < 1.0 / 3.0:
            return -1
        if value < 2.0 / 3.0:
            return 0
        return 1
    if previous == -1:
        return -1 if value < 0.5 else 0
    if previous == 1:
        return 0 if value < 0.5 else 1
    raise ValueError(f"previous heading must be -1, 0, or 1, got {previous}")
