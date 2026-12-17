from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from design_loop.full32 import (  # noqa: E402
    ACTIVE_POINTS_MAX,
    ACTIVE_POINTS_MIN,
    LINE_LEN_UM,
    MAX_POLYLINE_POINTS,
    ROUTE_END_Y_UM,
    Full32Space,
)
from design_loop.route_rules import MIN_SEGMENT_Y_UM, validate_45_degree_route  # noqa: E402


def _load_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


generator = _load_module(
    "test_generate_d2d_layout",
    "layout_generation/generate_d2d_layout.py",
)
verifier = _load_module(
    "test_verify_d2d_layout",
    "layout_generation/verify_d2d_layout.py",
)


VALID_ROUTE = (
    (0.0, 0.0),
    (0.0, 200.0),
    (-150.0, 350.0),
    (-150.0, 600.0),
    (100.0, 850.0),
    (100.0, 1000.0),
    (100.0, 1200.0),
)


class RouteRuleTests(unittest.TestCase):
    def test_dataset_native_route_is_valid(self) -> None:
        self.assertEqual(validate_45_degree_route(VALID_ROUTE), (0, -1, 0, 1, 0, 0))

    def test_arbitrary_angle_is_rejected(self) -> None:
        route = ((0.0, 0.0), (0.0, 100.0), (25.0, 200.0))
        with self.assertRaisesRegex(ValueError, r"not vertical or \+/-45 degrees"):
            validate_45_degree_route(route)

    def test_direct_diagonal_reversal_is_rejected(self) -> None:
        route = ((0.0, 0.0), (0.0, 100.0), (-100.0, 200.0), (0.0, 300.0))
        with self.assertRaisesRegex(ValueError, "changes directly"):
            validate_45_degree_route(route)

    def test_first_segment_must_be_vertical(self) -> None:
        route = ((0.0, 0.0), (100.0, 100.0), (100.0, 200.0))
        with self.assertRaisesRegex(ValueError, "first segment.*vertical"):
            validate_45_degree_route(route)

    def test_segment_just_below_minimum_y_rise_is_rejected(self) -> None:
        route = ((0.0, 0.0), (0.0, 100.0), (0.0, 199.999))
        with self.assertRaisesRegex(ValueError, "advance at least 100 um in y"):
            validate_45_degree_route(route)

    def test_exact_minimum_y_rise_is_accepted(self) -> None:
        route = ((0.0, 0.0), (0.0, 100.0), (100.0, 200.0))
        self.assertEqual(validate_45_degree_route(route), (0, 1))

    def test_random_decodes_are_always_compliant(self) -> None:
        space = Full32Space()
        rng = np.random.default_rng(17)
        for active_points in range(ACTIVE_POINTS_MIN, ACTIVE_POINTS_MAX + 1):
            for sample_index in range(50):
                with self.subTest(active_points=active_points, sample=sample_index):
                    vec = space.sample(rng)
                    vec[3] = active_points
                    design = space.decode(vec)
                    points = design.active_polyline
                    validate_45_degree_route(points)
                    self.assertEqual(design.active_points, active_points)
                    self.assertEqual(points[0], (0.0, 0.0))
                    self.assertEqual(points[-2][1], LINE_LEN_UM)
                    self.assertEqual(points[-1][1], ROUTE_END_Y_UM)
                    self.assertEqual(points[-2][0], points[-1][0])
                    self.assertTrue(all(a[1] < b[1] for a, b in zip(points, points[1:])))
                    self.assertTrue(
                        all(
                            b[1] - a[1] >= MIN_SEGMENT_Y_UM - 1e-9
                            for a, b in zip(points, points[1:])
                        )
                    )
                    self.assertEqual(len(design.polyline), MAX_POLYLINE_POINTS)
                    self.assertTrue(
                        all(point == (0.0, 0.0) for point in design.polyline[active_points:])
                    )

    def test_nine_point_route_is_feasible_at_maximum_p2_y(self) -> None:
        space = Full32Space()
        vec = space.lo.copy()
        vec[3] = ACTIVE_POINTS_MAX
        vec[4] = space.hi[4]
        vec[5:10] = np.linspace(0.0, 1.0, 5)
        design = space.decode(vec)
        self.assertEqual(design.active_points, ACTIVE_POINTS_MAX)
        self.assertTrue(
            all(
                b[1] - a[1] >= MIN_SEGMENT_Y_UM - 1e-9
                for a, b in zip(design.active_polyline, design.active_polyline[1:])
            )
        )


class LayoutAngleTests(unittest.TestCase):
    def _design(self):
        return generator.OptimizerDesign(
            w_sig=1.6,
            w_gnd=3.6,
            spacing=2.4,
            active_points=len(VALID_ROUTE),
            polyline=VALID_ROUTE,
        )

    def test_standalone_json_loader_rejects_arbitrary_route(self) -> None:
        route = [
            (0.0, 0.0),
            (0.0, 200.0),
            (50.0, 400.0),
            (50.0, 700.0),
            (50.0, 1000.0),
            (50.0, 1200.0),
        ]
        payload = {
            "design": {
                "w_sig": 1.6,
                "w_gnd": 3.6,
                "spacing": 2.4,
                "active_points": len(route),
            }
        }
        for index in range(MAX_POLYLINE_POINTS):
            point = route[index] if index < len(route) else (0.0, 0.0)
            payload["design"][f"polyline_p{index + 1}_x"] = point[0]
            payload["design"][f"polyline_p{index + 1}_y"] = point[1]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best_design.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "noncompliant route"):
                generator.load_design(path)

    def test_standalone_json_loader_rejects_short_segment(self) -> None:
        route = [
            (0.0, 0.0),
            (0.0, 200.0),
            (0.0, 299.0),
            (0.0, 600.0),
            (0.0, 1000.0),
            (0.0, 1200.0),
        ]
        payload = {
            "design": {
                "w_sig": 1.6,
                "w_gnd": 3.6,
                "spacing": 2.4,
                "active_points": len(route),
            }
        }
        for index in range(MAX_POLYLINE_POINTS):
            point = route[index] if index < len(route) else (0.0, 0.0)
            payload["design"][f"polyline_p{index + 1}_x"] = point[0]
            payload["design"][f"polyline_p{index + 1}_y"] = point[1]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short_design.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "advance at least 100 um in y"):
                generator.load_design(path)

    def test_generated_gds_has_only_legal_metal_edges(self) -> None:
        records = generator.build_layout_records(
            self._design(),
            physical_end_y=generator.DEFAULT_PHYSICAL_END_Y_UM,
            x_margin=generator.DEFAULT_X_MARGIN_UM,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layout.gds"
            generator.write_gds(records, path, "layout")
            self.assertEqual(verifier.verify(path, 1000.0, 0.01), [])

    def test_gds_verifier_rejects_non_45_degree_polygon_edge(self) -> None:
        records = generator.build_layout_records(
            self._design(),
            physical_end_y=generator.DEFAULT_PHYSICAL_END_Y_UM,
            x_margin=generator.DEFAULT_X_MARGIN_UM,
        )
        polygons = list(records.polygons)
        points = list(polygons[0].points)
        points[2] = (points[2][0] + 0.123, points[2][1])
        polygons[0] = generator.PolygonRecord(polygons[0].layer, tuple(points))
        altered = generator.LayoutRecords(tuple(polygons), records.labels)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad-angle.gds"
            generator.write_gds(altered, path, "layout")
            errors = verifier.verify(path, 1000.0, 0.01)
            self.assertTrue(any("non-45-degree edge" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
