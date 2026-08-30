#!/usr/bin/env python3
"""Unit tests for parking_geometry.py -- pure math, no rclpy required.

Run directly:
    PYTHONPATH=src/t_parking_sim/scripts python3 -m unittest \
        src/t_parking_sim/test/test_parking_geometry.py -v
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), '..', 'scripts'))

import parking_geometry as pg  # noqa: E402


REAL_VEHICLE = pg.VehicleGeometry(
    length=1.40, width=0.70, wheel_base=0.58,
    front_overhang=0.41, rear_overhang=0.41, max_steering_deg=27.0)


class MinTurningRadiusTest(unittest.TestCase):

    def test_matches_spec_example(self):
        r = pg.min_turning_radius(0.58, math.radians(27.0))
        self.assertAlmostEqual(r, 1.139, places=2)

    def test_larger_steering_gives_smaller_radius(self):
        r27 = pg.min_turning_radius(0.58, math.radians(27.0))
        r35 = pg.min_turning_radius(0.58, math.radians(35.0))
        self.assertLess(r35, r27)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            pg.min_turning_radius(0.0, math.radians(27.0))
        with self.assertRaises(ValueError):
            pg.min_turning_radius(0.58, math.radians(95.0))

    def test_vehicle_geometry_property_matches_function(self):
        self.assertAlmostEqual(
            REAL_VEHICLE.min_turning_radius,
            pg.min_turning_radius(0.58, math.radians(27.0)))


class ValidateGeometryTest(unittest.TestCase):

    def test_valid_real_vehicle_spec(self):
        pg.validate_geometry(REAL_VEHICLE)  # must not raise

    def test_overhang_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            pg.VehicleGeometry(
                length=1.40, width=0.70, wheel_base=0.58,
                front_overhang=0.10, rear_overhang=0.10,
                max_steering_deg=27.0)

    def test_negative_overhang_rejected(self):
        with self.assertRaises(ValueError):
            pg.VehicleGeometry(
                length=1.40, width=0.70, wheel_base=0.58,
                front_overhang=-0.1, rear_overhang=1.11,
                max_steering_deg=27.0)

    def test_steering_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            pg.VehicleGeometry(
                length=1.40, width=0.70, wheel_base=0.58,
                front_overhang=0.41, rear_overhang=0.41,
                max_steering_deg=95.0)


class FootprintTest(unittest.TestCase):

    def test_corners_at_origin_zero_yaw(self):
        corners = pg.footprint_corners((0.0, 0.0, 0.0), REAL_VEHICLE)
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        self.assertAlmostEqual(min(xs), -0.41)
        self.assertAlmostEqual(max(xs), 0.58 + 0.41)
        self.assertAlmostEqual(min(ys), -0.35)
        self.assertAlmostEqual(max(ys), 0.35)

    def test_length_matches_spec(self):
        corners = pg.footprint_corners((0.0, 0.0, 0.0), REAL_VEHICLE)
        xs = [c[0] for c in corners]
        self.assertAlmostEqual(max(xs) - min(xs), 1.40, places=6)
        ys = [c[1] for c in corners]
        self.assertAlmostEqual(max(ys) - min(ys), 0.70, places=6)

    def test_rotation_90deg_swaps_extents(self):
        corners = pg.footprint_corners((0.0, 0.0, math.pi / 2.0), REAL_VEHICLE)
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        self.assertAlmostEqual(max(xs) - min(xs), 0.70, places=6)
        self.assertAlmostEqual(max(ys) - min(ys), 1.40, places=6)

    def test_point_in_rectangle(self):
        corners = pg.footprint_corners((0.0, 0.0, 0.0), REAL_VEHICLE)
        self.assertTrue(pg.point_in_rectangle((0.2, 0.0), corners))
        self.assertFalse(pg.point_in_rectangle((5.0, 5.0), corners))

    def test_margin_grows_rectangle(self):
        base = pg.footprint_corners((0.0, 0.0, 0.0), REAL_VEHICLE)
        grown = pg.footprint_corners((0.0, 0.0, 0.0), REAL_VEHICLE, margin=0.15)
        base_xs = [c[0] for c in base]
        grown_xs = [c[0] for c in grown]
        self.assertGreater(max(grown_xs), max(base_xs))
        self.assertLess(min(grown_xs), min(base_xs))

    def test_swept_footprint_collision_detects_obstacle(self):
        poses = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]

        def is_occupied(x, y):
            return abs(x - 1.9) < 0.05 and abs(y) < 0.05

        # pose[1]=(1,0,0) already reaches x=1.99 (front_overhang+wheel_base),
        # so it is the first pose whose footprint covers x=1.9.
        idx = pg.swept_footprint_collision(poses, REAL_VEHICLE, is_occupied)
        self.assertEqual(idx, 1)

    def test_swept_footprint_collision_clear(self):
        poses = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        idx = pg.swept_footprint_collision(poses, REAL_VEHICLE, lambda x, y: False)
        self.assertIsNone(idx)


class ClassifySlotTypeTest(unittest.TestCase):

    def test_parallel_when_axes_aligned(self):
        result = pg.classify_slot_type(travel_yaw=0.0, slot_long_axis_yaw=0.05,
                                        confidence=0.9)
        self.assertEqual(result, pg.PARALLEL_PARK)

    def test_t_park_when_perpendicular(self):
        result = pg.classify_slot_type(
            travel_yaw=0.0, slot_long_axis_yaw=math.pi / 2.0, confidence=0.9)
        self.assertEqual(result, pg.T_PARK)

    def test_t_park_axis_undirected(self):
        # -90 deg should classify the same as +90 deg (axis has no direction)
        result = pg.classify_slot_type(
            travel_yaw=0.0, slot_long_axis_yaw=-math.pi / 2.0, confidence=0.9)
        self.assertEqual(result, pg.T_PARK)

    def test_angled_in_between(self):
        result = pg.classify_slot_type(
            travel_yaw=0.0, slot_long_axis_yaw=math.radians(45.0),
            confidence=0.9)
        self.assertEqual(result, pg.ANGLED)

    def test_low_confidence_forces_unknown(self):
        result = pg.classify_slot_type(
            travel_yaw=0.0, slot_long_axis_yaw=0.0, confidence=0.1)
        self.assertEqual(result, pg.TYPE_UNKNOWN)


class SlotAcceptsFootprintTest(unittest.TestCase):

    def test_minimum_size_from_spec_example(self):
        # width = 0.70 + 0.20*2 = 1.10, depth = 1.40 + 0.30*2 = 2.00
        self.assertTrue(pg.slot_accepts_footprint(
            slot_width=1.10, slot_depth=2.00, geom=REAL_VEHICLE,
            side_clearance=0.20, front_clearance=0.30, rear_clearance=0.30))

    def test_too_narrow_rejected(self):
        self.assertFalse(pg.slot_accepts_footprint(
            slot_width=1.00, slot_depth=2.00, geom=REAL_VEHICLE,
            side_clearance=0.20, front_clearance=0.30, rear_clearance=0.30))

    def test_too_short_rejected(self):
        self.assertFalse(pg.slot_accepts_footprint(
            slot_width=1.10, slot_depth=1.90, geom=REAL_VEHICLE,
            side_clearance=0.20, front_clearance=0.30, rear_clearance=0.30))


class CurvatureTest(unittest.TestCase):

    def test_straight_line_zero_curvature(self):
        poses = [(float(i), 0.0, 0.0) for i in range(5)]
        self.assertAlmostEqual(pg.max_curvature_of_path(poses), 0.0)

    def test_known_circle_curvature(self):
        radius = 2.0
        poses = []
        for deg in range(0, 30, 5):
            theta = math.radians(deg)
            poses.append((radius * math.sin(theta),
                          radius * (1 - math.cos(theta)), theta))
        curvature = pg.max_curvature_of_path(poses)
        self.assertAlmostEqual(curvature, 1.0 / radius, places=1)

    def test_required_steering_matches_min_radius_at_limit(self):
        curvature = 1.0 / REAL_VEHICLE.min_turning_radius
        steer = pg.required_steering_deg(curvature, REAL_VEHICLE.wheel_base)
        self.assertAlmostEqual(steer, REAL_VEHICLE.max_steering_deg, places=1)

    def test_tighter_than_r_min_exceeds_max_steering(self):
        too_tight_curvature = 1.0 / (REAL_VEHICLE.min_turning_radius * 0.5)
        steer = pg.required_steering_deg(
            too_tight_curvature, REAL_VEHICLE.wheel_base)
        self.assertGreater(steer, REAL_VEHICLE.max_steering_deg)


class MinimumClearanceTest(unittest.TestCase):

    def test_no_obstacles_infinite(self):
        self.assertEqual(
            pg.minimum_clearance((0, 0, 0), REAL_VEHICLE, []), math.inf)

    def test_obstacle_inside_footprint_is_colliding(self):
        clearance = pg.minimum_clearance(
            (0, 0, 0), REAL_VEHICLE, [(0.2, 0.0)])
        self.assertLess(clearance, 0.0)

    def test_far_obstacle_large_clearance(self):
        clearance = pg.minimum_clearance(
            (0, 0, 0), REAL_VEHICLE, [(10.0, 10.0)])
        self.assertGreater(clearance, 5.0)


class RectangleFromSlotTest(unittest.TestCase):

    def test_dimensions(self):
        corners = pg.rectangle_from_slot(0.0, 0.0, 0.0, width=1.10, depth=2.00)
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        self.assertAlmostEqual(max(xs) - min(xs), 2.00, places=6)
        self.assertAlmostEqual(max(ys) - min(ys), 1.10, places=6)


class _FakeQuat:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w


class YawFromQuaternionTest(unittest.TestCase):

    def test_identity_is_zero_yaw(self):
        self.assertAlmostEqual(pg.yaw_from_quaternion(_FakeQuat(0, 0, 0, 1)), 0.0)

    def test_90deg_yaw(self):
        half = math.sin(math.pi / 4.0)
        q = _FakeQuat(0, 0, half, math.cos(math.pi / 4.0))
        self.assertAlmostEqual(pg.yaw_from_quaternion(q), math.pi / 2.0, places=6)


class GridTest(unittest.TestCase):

    def test_grid_index_inside(self):
        idx = pg.grid_index(1.05, 2.05, origin_x=0.0, origin_y=0.0,
                             resolution=0.1, width=50, height=50)
        self.assertEqual(idx, (10, 20))

    def test_grid_index_outside_none(self):
        idx = pg.grid_index(-5.0, -5.0, origin_x=0.0, origin_y=0.0,
                             resolution=0.1, width=50, height=50)
        self.assertIsNone(idx)

    def test_grid_cell_state(self):
        self.assertEqual(pg.grid_cell_state(-1, 65), pg.OCCUPANCY_UNKNOWN)
        self.assertEqual(pg.grid_cell_state(0, 65), pg.FREE)
        self.assertEqual(pg.grid_cell_state(100, 65), pg.BLOCKED)

    def test_evaluate_rectangle_occupancy_all_free(self):
        width, height, resolution = 20, 20, 0.1
        data = [0] * (width * height)
        corners = pg.footprint_corners((1.0, 1.0, 0.0), REAL_VEHICLE)
        free, occupied, unknown, total = pg.evaluate_rectangle_occupancy(
            corners, origin_x=0.0, origin_y=0.0, resolution=resolution,
            width=width, height=height, data=data, occupied_threshold=65)
        self.assertGreater(total, 0)
        self.assertEqual(occupied, 0)
        self.assertEqual(free, total)

    def test_evaluate_rectangle_occupancy_detects_obstacle(self):
        width, height, resolution = 20, 20, 0.1
        data = [0] * (width * height)
        # Mark a block of cells occupied right at the rectangle center (1,1).
        for row in range(8, 12):
            for col in range(8, 12):
                data[row * width + col] = 100
        corners = pg.footprint_corners((1.0, 1.0, 0.0), REAL_VEHICLE)
        free, occupied, unknown, total = pg.evaluate_rectangle_occupancy(
            corners, origin_x=0.0, origin_y=0.0, resolution=resolution,
            width=width, height=height, data=data, occupied_threshold=65)
        self.assertGreater(occupied, 0)

    def test_evaluate_rectangle_occupancy_unknown_outside_grid(self):
        width, height, resolution = 5, 5, 0.1
        data = [0] * (width * height)
        corners = pg.footprint_corners((1.0, 1.0, 0.0), REAL_VEHICLE)
        free, occupied, unknown, total = pg.evaluate_rectangle_occupancy(
            corners, origin_x=0.0, origin_y=0.0, resolution=resolution,
            width=width, height=height, data=data, occupied_threshold=65)
        self.assertGreater(unknown, 0)


class SplitSlotIntoZonesTest(unittest.TestCase):

    def test_three_zones_span_full_depth(self):
        entrance, interior, inner = pg.split_slot_into_zones(
            0.0, 0.0, 0.0, width=1.10, depth=3.00)
        all_xs = [p[0] for zone in (entrance, interior, inner) for p in zone]
        self.assertAlmostEqual(min(all_xs), -1.5, places=6)
        self.assertAlmostEqual(max(all_xs), 1.5, places=6)
        # entrance is the near (negative-x / mouth) third
        entrance_xs = [p[0] for p in entrance]
        inner_xs = [p[0] for p in inner]
        self.assertLess(max(entrance_xs), max(inner_xs))


if __name__ == '__main__':
    unittest.main()
