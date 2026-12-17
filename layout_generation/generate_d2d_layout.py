"""Generate a D2D interconnect GDS from a full32 optimizer design.

The generator consumes the best_design.json shape emitted by
src/design_loop/run_full32.py and exports a reference-compatible 8-layer,
64-conductor CPW-style layout. Coordinates are interpreted in micrometers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


LAYER_M1 = 31
LAYER_M2 = 32
LAYER_M3 = 33
LAYER_M4 = 34
LAYER_M5 = 35
LAYER_M6 = 36
LAYER_M7 = 37
LAYER_M8 = 38

PIN_M1 = 131
PIN_M2 = 132
PIN_M3 = 133
PIN_M4 = 134
PIN_M5 = 135
PIN_M6 = 136
PIN_M7 = 137
PIN_M8 = 138

METAL_LAYERS = [LAYER_M8, LAYER_M7, LAYER_M6, LAYER_M5, LAYER_M4, LAYER_M3, LAYER_M2, LAYER_M1]
PIN_LAYERS = [PIN_M8, PIN_M7, PIN_M6, PIN_M5, PIN_M4, PIN_M3, PIN_M2, PIN_M1]
PATTERNS = [
    "sgsgsgsg",
    "gsgsgsgs",
    "sgsgsgsg",
    "gsgsgsgs",
    "sgsgsgsg",
    "gsgsgsgs",
    "sgsgsgsg",
    "gsgsgsgs",
]

MAX_POLYLINE_POINTS = 9
DEFAULT_PHYSICAL_END_Y_UM = 1000.0
DEFAULT_X_MARGIN_UM = 10.0
GDS_UNIT_M = 1e-6
GDS_PRECISION_M = 1e-9


Point = tuple[float, float]


def _load_route_validator():
    project_root = Path(__file__).resolve().parents[1]
    module_path = project_root / "src" / "design_loop" / "route_rules.py"
    module_name = "full32_route_rules"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load route rules from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.validate_45_degree_route


validate_45_degree_route = _load_route_validator()


@dataclass(frozen=True)
class OptimizerDesign:
    w_sig: float
    w_gnd: float
    spacing: float
    active_points: int
    polyline: tuple[Point, ...]


@dataclass(frozen=True)
class PolygonRecord:
    layer: int
    points: tuple[Point, ...]


@dataclass(frozen=True)
class LabelRecord:
    layer: int
    text: str
    position: Point


@dataclass(frozen=True)
class LayoutRecords:
    polygons: tuple[PolygonRecord, ...]
    labels: tuple[LabelRecord, ...]


def _as_design_record(payload: dict) -> dict:
    if isinstance(payload.get("design"), dict):
        return payload["design"]
    return payload


def load_design(path: Path) -> OptimizerDesign:
    payload = json.loads(path.read_text(encoding="utf-8"))
    record = _as_design_record(payload)
    missing = [key for key in ("w_sig", "w_gnd", "spacing", "active_points") if key not in record]
    if missing:
        raise ValueError(f"{path} is missing design field(s): {', '.join(missing)}")

    points: list[Point] = []
    for index in range(1, MAX_POLYLINE_POINTS + 1):
        x_key = f"polyline_p{index}_x"
        y_key = f"polyline_p{index}_y"
        if x_key not in record or y_key not in record:
            raise ValueError(f"{path} is missing {x_key}/{y_key}")
        points.append((float(record[x_key]), float(record[y_key])))

    active_points = int(record["active_points"])
    if active_points < 2 or active_points > MAX_POLYLINE_POINTS:
        raise ValueError(f"active_points must be in [2, {MAX_POLYLINE_POINTS}], got {active_points}")

    design = OptimizerDesign(
        w_sig=float(record["w_sig"]),
        w_gnd=float(record["w_gnd"]),
        spacing=float(record["spacing"]),
        active_points=active_points,
        polyline=tuple(points[:active_points]),
    )
    try:
        validate_45_degree_route(design.polyline)
    except ValueError as exc:
        raise ValueError(f"{path} has a noncompliant route: {exc}") from exc
    return design


def _dedupe_consecutive(points: Iterable[Point], tol: float = 1e-9) -> tuple[Point, ...]:
    deduped: list[Point] = []
    for point in points:
        if not deduped:
            deduped.append(point)
            continue
        if abs(point[0] - deduped[-1][0]) > tol or abs(point[1] - deduped[-1][1]) > tol:
            deduped.append(point)
    return tuple(deduped)


def clip_polyline_at_y(points: Sequence[Point], end_y: float) -> tuple[Point, ...]:
    if len(points) < 2:
        raise ValueError("polyline must contain at least 2 points")

    clipped: list[Point] = [points[0]]
    if abs(points[0][1] - end_y) < 1e-9:
        return tuple(clipped)

    for previous, current in zip(points, points[1:]):
        if previous[1] > end_y:
            break
        if current[1] <= end_y + 1e-9:
            clipped.append(current)
            if abs(current[1] - end_y) <= 1e-9:
                break
            continue

        dy = current[1] - previous[1]
        if abs(dy) <= 1e-12:
            clipped.append((current[0], end_y))
        else:
            t = (end_y - previous[1]) / dy
            clipped.append((previous[0] + t * (current[0] - previous[0]), end_y))
        break

    clipped = list(_dedupe_consecutive(clipped))
    if len(clipped) < 2:
        raise ValueError("physical polyline is empty after y clipping")
    if clipped[-1][1] > end_y + 1e-6:
        raise ValueError("failed to clip physical polyline at requested y extent")
    return tuple(clipped)


def conductor_widths(pattern: str, w_sig: float, w_gnd: float) -> list[float]:
    return [w_sig if token == "s" else w_gnd for token in pattern]


def conductor_center_offsets(pattern: str, w_sig: float, w_gnd: float, spacing: float) -> list[float]:
    widths = conductor_widths(pattern, w_sig, w_gnd)
    total_width = sum(widths) + spacing * (len(widths) - 1)
    edge = -0.5 * total_width
    centers: list[float] = []
    for width in widths:
        centers.append(edge + 0.5 * width)
        edge += width + spacing
    return centers


def _segment_normal(a: Point, b: Point) -> Point:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        raise ValueError(f"zero-length polyline segment at {a}")
    return (-dy / length, dx / length)


def _line_intersection(p: Point, r: Point, q: Point, s: Point) -> Point | None:
    cross = r[0] * s[1] - r[1] * s[0]
    if abs(cross) <= 1e-12:
        return None
    qmp = (q[0] - p[0], q[1] - p[1])
    t = (qmp[0] * s[1] - qmp[1] * s[0]) / cross
    return (p[0] + t * r[0], p[1] + t * r[1])


def offset_polyline(points: Sequence[Point], distance: float, miter_limit: float = 20.0) -> tuple[Point, ...]:
    if len(points) < 2:
        raise ValueError("polyline must contain at least 2 points")

    segments: list[tuple[Point, Point, Point, Point]] = []
    for a, b in zip(points, points[1:]):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length <= 1e-12:
            continue
        normal = (-dy / length, dx / length)
        direction = (dx, dy)
        start = (a[0] + distance * normal[0], a[1] + distance * normal[1])
        end = (b[0] + distance * normal[0], b[1] + distance * normal[1])
        segments.append((start, end, direction, normal))

    if not segments:
        raise ValueError("polyline has no nonzero-length segments")

    result: list[Point] = [segments[0][0]]
    for index in range(1, len(segments)):
        previous = segments[index - 1]
        current = segments[index]
        vertex = points[index]
        intersection = _line_intersection(previous[0], previous[2], current[0], current[2])
        max_miter = max(abs(distance) * miter_limit, 1.0)
        if intersection is None or math.hypot(intersection[0] - vertex[0], intersection[1] - vertex[1]) > max_miter:
            normal = (previous[3][0] + current[3][0], previous[3][1] + current[3][1])
            normal_length = math.hypot(normal[0], normal[1])
            if normal_length <= 1e-12:
                intersection = current[0]
            else:
                intersection = (
                    vertex[0] + distance * normal[0] / normal_length,
                    vertex[1] + distance * normal[1] / normal_length,
                )
        result.append(intersection)
    result.append(segments[-1][1])
    return tuple(result)


def conductor_polygon(centerline: Sequence[Point], center_offset: float, width: float) -> tuple[Point, ...]:
    left_edge = offset_polyline(centerline, center_offset + 0.5 * width)
    right_edge = offset_polyline(centerline, center_offset - 0.5 * width)
    return tuple(left_edge + tuple(reversed(right_edge)))


def _clip_polygon_y_max(points: Sequence[Point], y_max: float) -> tuple[Point, ...]:
    if not points:
        return tuple()

    clipped: list[Point] = []
    previous = points[-1]
    previous_inside = previous[1] <= y_max + 1e-9
    for current in points:
        current_inside = current[1] <= y_max + 1e-9
        if current_inside != previous_inside:
            dy = current[1] - previous[1]
            if abs(dy) > 1e-12:
                t = (y_max - previous[1]) / dy
                clipped.append((previous[0] + t * (current[0] - previous[0]), y_max))
        if current_inside:
            clipped.append(current)
        previous = current
        previous_inside = current_inside
    return _dedupe_consecutive(clipped)


def _clip_polygon_y_min(points: Sequence[Point], y_min: float) -> tuple[Point, ...]:
    if not points:
        return tuple()

    clipped: list[Point] = []
    previous = points[-1]
    previous_inside = previous[1] >= y_min - 1e-9
    for current in points:
        current_inside = current[1] >= y_min - 1e-9
        if current_inside != previous_inside:
            dy = current[1] - previous[1]
            if abs(dy) > 1e-12:
                t = (y_min - previous[1]) / dy
                clipped.append((previous[0] + t * (current[0] - previous[0]), y_min))
        if current_inside:
            clipped.append(current)
        previous = current
        previous_inside = current_inside
    return _dedupe_consecutive(clipped)


def clip_polygon_y_bounds(points: Sequence[Point], y_min: float, y_max: float) -> tuple[Point, ...]:
    clipped = _clip_polygon_y_max(points, y_max)
    clipped = _clip_polygon_y_min(clipped, y_min)
    if len(clipped) < 3:
        raise ValueError("metal polygon collapsed while clipping to physical y bounds")
    return clipped


def build_layout_records(design: OptimizerDesign, physical_end_y: float, x_margin: float) -> LayoutRecords:
    validate_45_degree_route(design.polyline)
    centerline = clip_polyline_at_y(design.polyline, physical_end_y)
    polygons: list[PolygonRecord] = []
    labels: list[LabelRecord] = []

    for layer_index, (metal_layer, pin_layer, pattern) in enumerate(zip(METAL_LAYERS, PIN_LAYERS, PATTERNS)):
        widths = conductor_widths(pattern, design.w_sig, design.w_gnd)
        offsets = conductor_center_offsets(pattern, design.w_sig, design.w_gnd, design.spacing)
        for local_index, (token, width, offset) in enumerate(zip(pattern, widths, offsets), start=1):
            port_index = layer_index * 8 + local_index
            metal = conductor_polygon(centerline, offset, width)
            metal = clip_polygon_y_bounds(metal, y_min=0.0, y_max=physical_end_y)
            polygons.append(PolygonRecord(metal_layer, metal))

            port_centerline = offset_polyline(centerline, offset)
            ground_suffix = "g" if token == "g" else ""
            labels.append(LabelRecord(pin_layer, f"p{port_index}a{ground_suffix}", port_centerline[0]))
            labels.append(LabelRecord(pin_layer, f"p{port_index}b{ground_suffix}", port_centerline[-1]))

    return _translate_positive(LayoutRecords(tuple(polygons), tuple(labels)), x_margin)


def _translate_positive(records: LayoutRecords, x_margin: float) -> LayoutRecords:
    xs: list[float] = []
    ys: list[float] = []
    for polygon in records.polygons:
        xs.extend(point[0] for point in polygon.points)
        ys.extend(point[1] for point in polygon.points)
    for label in records.labels:
        xs.append(label.position[0])
        ys.append(label.position[1])

    min_x = min(xs)
    min_y = min(ys)
    shift_x = -min_x + x_margin if min_x < x_margin else 0.0
    shift_y = -min_y if min_y < 0.0 else 0.0

    shifted_polygons = tuple(
        PolygonRecord(polygon.layer, tuple((x + shift_x, y + shift_y) for x, y in polygon.points))
        for polygon in records.polygons
    )
    shifted_labels = tuple(
        LabelRecord(label.layer, label.text, (label.position[0] + shift_x, label.position[1] + shift_y))
        for label in records.labels
    )
    return LayoutRecords(shifted_polygons, shifted_labels)


def write_gds(records: LayoutRecords, output_path: Path, cell_name: str) -> None:
    try:
        import gdspy  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "gdspy is required to write GDS. Install project dependencies with "
            '"C:\\Users\\milind\\miniconda3\\python.exe" -m pip install -r requirements.txt'
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    library = gdspy.GdsLibrary(unit=GDS_UNIT_M, precision=GDS_PRECISION_M)
    gdspy.current_library = library
    cell = library.new_cell(cell_name)
    for polygon in records.polygons:
        cell.add(gdspy.Polygon(polygon.points, layer=polygon.layer))
    for label in records.labels:
        cell.add(gdspy.Label(label.text, label.position, layer=label.layer))
    library.write_gds(str(output_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path, help="Optimizer best_design.json path.")
    parser.add_argument("--out", required=True, type=Path, help="Output GDS path.")
    parser.add_argument("--cell-name", default="layout", help="Top cell name.")
    parser.add_argument(
        "--physical-end-y",
        type=float,
        default=DEFAULT_PHYSICAL_END_Y_UM,
        help="Clip physical metal at this y coordinate in um.",
    )
    parser.add_argument(
        "--x-margin",
        type=float,
        default=DEFAULT_X_MARGIN_UM,
        help="Minimum positive x margin in um after translation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    design = load_design(args.design)
    records = build_layout_records(design, physical_end_y=args.physical_end_y, x_margin=args.x_margin)
    write_gds(records, args.out, args.cell_name)
    print(
        f"wrote {args.out} with {len(records.polygons)} metal polygons "
        f"and {len(records.labels)} port labels"
    )


if __name__ == "__main__":
    main()
