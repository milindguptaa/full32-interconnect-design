"""Structural verifier for generated D2D interconnect GDS files."""

from __future__ import annotations

import argparse
import math
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


METAL_LAYERS = list(range(31, 39))
PIN_LAYERS = list(range(131, 139))
PIN_LAYERS_TOP_TO_BOTTOM = [138, 137, 136, 135, 134, 133, 132, 131]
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

BOUNDARY = 0x08
TEXT = 0x0C
LAYER = 0x0D
XY = 0x10
ENDEL = 0x11
STRING = 0x19
UNITS = 0x03


Point = tuple[float, float]


@dataclass(frozen=True)
class Element:
    kind: str
    layer: int | None
    text: str | None
    xy: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ParsedGds:
    dbu_to_um: float
    elements: tuple[Element, ...]


def _gds_real8(raw: bytes) -> float:
    if len(raw) != 8:
        raise ValueError("GDS real8 requires exactly 8 bytes")
    if raw == b"\0" * 8:
        return 0.0
    first = raw[0]
    sign = -1.0 if first & 0x80 else 1.0
    exponent = (first & 0x7F) - 64
    mantissa = int.from_bytes(raw[1:], byteorder="big", signed=False)
    return sign * (mantissa / float(1 << 56)) * (16.0 ** exponent)


def _decode_ascii(raw: bytes) -> str:
    return raw.rstrip(b"\0").decode("ascii", errors="replace")


def parse_gds(path: Path) -> ParsedGds:
    data = path.read_bytes()
    index = 0
    elements: list[Element] = []
    current_kind: str | None = None
    current_layer: int | None = None
    current_text: str | None = None
    current_xy: tuple[tuple[int, int], ...] = ()
    dbu_to_um = 0.001

    while index + 4 <= len(data):
        record_len, record_type, data_type = struct.unpack(">HBB", data[index : index + 4])
        if record_len < 4:
            raise ValueError(f"invalid GDS record length {record_len} at byte {index}")
        payload = data[index + 4 : index + record_len]

        if record_type == UNITS and len(payload) >= 16:
            meters_per_dbu = _gds_real8(payload[8:16])
            if meters_per_dbu > 0:
                dbu_to_um = meters_per_dbu * 1e6
        elif record_type == BOUNDARY:
            current_kind = "BOUNDARY"
            current_layer = None
            current_text = None
            current_xy = ()
        elif record_type == TEXT:
            current_kind = "TEXT"
            current_layer = None
            current_text = None
            current_xy = ()
        elif record_type == LAYER and len(payload) >= 2:
            current_layer = struct.unpack(">h", payload[:2])[0]
        elif record_type == STRING:
            current_text = _decode_ascii(payload)
        elif record_type == XY and len(payload) % 8 == 0:
            values = struct.unpack(">" + "i" * (len(payload) // 4), payload)
            current_xy = tuple(zip(values[0::2], values[1::2]))
        elif record_type == ENDEL and current_kind is not None:
            elements.append(Element(current_kind, current_layer, current_text, current_xy))
            current_kind = None

        index += record_len

    if index != len(data):
        raise ValueError("GDS parser stopped before end of file")
    return ParsedGds(dbu_to_um=dbu_to_um, elements=tuple(elements))


def expected_labels() -> set[str]:
    labels: set[str] = set()
    for layer_index, pattern in enumerate(PATTERNS):
        for local_index, token in enumerate(pattern, start=1):
            port_index = layer_index * 8 + local_index
            suffix = "g" if token == "g" else ""
            labels.add(f"p{port_index}a{suffix}")
            labels.add(f"p{port_index}b{suffix}")
    return labels


def _points_um(element: Element, dbu_to_um: float) -> list[Point]:
    return [(x * dbu_to_um, y * dbu_to_um) for x, y in element.xy]


def _check_bottom_edge_nonoverlap(boundaries: Sequence[Element], dbu_to_um: float, errors: list[str]) -> None:
    for layer in METAL_LAYERS:
        layer_boundaries = [element for element in boundaries if element.layer == layer]
        intervals: list[tuple[float, float]] = []
        for element in layer_boundaries:
            points = _points_um(element, dbu_to_um)
            if not points:
                continue
            min_y = min(y for _, y in points)
            bottom_xs = [x for x, y in points if abs(y - min_y) <= 1e-3]
            if len(bottom_xs) >= 2:
                intervals.append((min(bottom_xs), max(bottom_xs)))
        if len(intervals) != 8:
            errors.append(f"layer {layer} has {len(intervals)} measurable bottom conductor edges, expected 8")
            continue
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if previous[1] > current[0] + 1e-3:
                errors.append(f"layer {layer} has overlapping bottom conductor intervals")
                break


def _check_metal_edge_angles(
    boundaries: Sequence[Element],
    dbu_to_um: float,
    expect_y_max_um: float,
    errors: list[str],
) -> None:
    edge_tolerance = max(2.0 * dbu_to_um, 1e-6)
    for boundary_index, element in enumerate(boundaries, start=1):
        points = _points_um(element, dbu_to_um)
        if len(points) < 2:
            continue
        for edge_index, (start, end) in enumerate(
            zip(points, points[1:] + points[:1]), start=1
        ):
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            if abs(dx) <= edge_tolerance and abs(dy) <= edge_tolerance:
                continue
            if abs(dy) <= edge_tolerance:
                at_bottom = abs(start[1]) <= edge_tolerance and abs(end[1]) <= edge_tolerance
                at_top = (
                    abs(start[1] - expect_y_max_um) <= edge_tolerance
                    and abs(end[1] - expect_y_max_um) <= edge_tolerance
                )
                if not (at_bottom or at_top):
                    errors.append(
                        f"metal boundary {boundary_index} on layer {element.layer} has an "
                        f"interior horizontal edge {edge_index}: {start} -> {end}"
                    )
                    break
                continue
            if abs(dx) <= edge_tolerance:
                continue
            if abs(abs(dx) - abs(dy)) <= edge_tolerance:
                continue
            errors.append(
                f"metal boundary {boundary_index} on layer {element.layer} has a non-45-degree "
                f"edge {edge_index}: {start} -> {end}"
            )
            break


def verify(path: Path, expect_y_max_um: float, y_tolerance_um: float) -> list[str]:
    parsed = parse_gds(path)
    boundaries = [element for element in parsed.elements if element.kind == "BOUNDARY"]
    texts = [element for element in parsed.elements if element.kind == "TEXT"]
    errors: list[str] = []

    metal_layers = sorted({element.layer for element in boundaries if element.layer is not None})
    pin_layers = sorted({element.layer for element in texts if element.layer is not None})
    if metal_layers != METAL_LAYERS:
        errors.append(f"metal layers are {metal_layers}, expected {METAL_LAYERS}")
    if pin_layers != PIN_LAYERS:
        errors.append(f"pin/text layers are {pin_layers}, expected {PIN_LAYERS}")

    boundary_counts = Counter(element.layer for element in boundaries)
    text_counts = Counter(element.layer for element in texts)
    for layer in METAL_LAYERS:
        if boundary_counts[layer] != 8:
            errors.append(f"metal layer {layer} has {boundary_counts[layer]} boundaries, expected 8")
    for layer in PIN_LAYERS:
        if text_counts[layer] != 16:
            errors.append(f"pin layer {layer} has {text_counts[layer]} text labels, expected 16")

    actual_labels = [element.text for element in texts if element.text is not None]
    label_set = set(actual_labels)
    expected = expected_labels()
    if len(actual_labels) != 128:
        errors.append(f"found {len(actual_labels)} labels, expected 128")
    if label_set != expected:
        missing = sorted(expected - label_set)
        extra = sorted(label_set - expected)
        errors.append(f"label set mismatch; missing={missing[:8]}, extra={extra[:8]}")

    for layer_index, pin_layer in enumerate(PIN_LAYERS_TOP_TO_BOTTOM):
        layer_labels = {element.text for element in texts if element.layer == pin_layer}
        expected_layer_labels = {
            label
            for label in expected
            if int(label[1:].split("a", 1)[0].split("b", 1)[0].rstrip("g")) in range(
                layer_index * 8 + 1, layer_index * 8 + 9
            )
        }
        if layer_labels != expected_layer_labels:
            errors.append(f"pin layer {pin_layer} labels do not match expected port index range")

    all_boundary_points = [point for element in boundaries for point in _points_um(element, parsed.dbu_to_um)]
    if not all_boundary_points:
        errors.append("no metal boundary points found")
    else:
        min_y = min(y for _, y in all_boundary_points)
        max_y = max(y for _, y in all_boundary_points)
        if not math.isclose(min_y, 0.0, abs_tol=y_tolerance_um):
            errors.append(f"minimum metal y is {min_y:.6f} um, expected 0")
        if not math.isclose(max_y, expect_y_max_um, abs_tol=y_tolerance_um):
            errors.append(f"maximum metal y is {max_y:.6f} um, expected {expect_y_max_um}")

    _check_bottom_edge_nonoverlap(boundaries, parsed.dbu_to_um, errors)
    _check_metal_edge_angles(boundaries, parsed.dbu_to_um, expect_y_max_um, errors)
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gds", required=True, type=Path, help="GDS file to verify.")
    parser.add_argument("--expect-y-max", type=float, default=1000.0, help="Expected maximum metal y in um.")
    parser.add_argument("--y-tolerance", type=float, default=0.01, help="Y extent tolerance in um.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    errors = verify(args.gds, expect_y_max_um=args.expect_y_max, y_tolerance_um=args.y_tolerance)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)
    print(f"verified {args.gds}")


if __name__ == "__main__":
    main()
