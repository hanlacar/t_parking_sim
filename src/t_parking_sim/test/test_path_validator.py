#!/usr/bin/env python3
"""Unit tests for parking_path_validator.py -- pure math, no rclpy required."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

import parking_geometry as pg  # noqa: E402
import parking_path_validator as pv  # noqa: E402


REAL_VEHICLE = pg.VehicleGeometry(
    length=1.40, width=0.70, wheel_base=0.58,
    front_overhang=0.41, rear_overhang=0.41, max_steering_deg=27.0)


def straight_path(n=10, step=0.2):
    return [(i * step, 0.0, 0.0) for i in range(n)]


def no_obstacles(x, y):
    return False


class AnalyzePathTest(unittest.TestCase):

    def test_all_forward_no_cusps(self):
        metrics = pv.analyze_path(straight_path(), final_pose=(1.8, 0.0, 0.0))
        self.assertEqual(metrics.cusp_count, 0)
        self.assertGreater(metrics.forward_length, 0.0)
        self.assertEqual(metrics.reverse_length, 0.0)

    def test_one_cusp_forward_then_reverse(self):
        # Realistic Reeds-Shepp-style cusp: heading (yaw) stays continuous
        # at 0 rad (vehicle keeps facing the same way) through the cusp --
        # only the *direction of travel relative to heading* flips, matching
        # the dot-product-with-previous-heading convention this mirrors from
        # auto_t_parking.py's _analyze_path.
        forward = [(i * 0.2, 0.0, 0.0) for i in range(5)]
        reverse = [(0.8 - i * 0.2, 0.0, 0.0) for i in range(1, 5)]
        path = forward + reverse
        metrics = pv.analyze_path(path, final_pose=path[-1])
        self.assertEqual(metrics.cusp_count, 1)
        self.assertGreater(metrics.reverse_length, 0.0)

    def test_final_pose_error(self):
        metrics = pv.analyze_path(straight_path(), final_pose=(5.0, 1.0, math.pi / 2))
        self.assertGreater(metrics.final_position_error, 3.0)
        self.assertGreater(metrics.final_yaw_error, 1.0)


class ValidateAndScoreTest(unittest.TestCase):

    def test_clear_short_path_survives(self):
        path = straight_path(n=5, step=0.3)
        result = pv.validate_and_score(
            'c1', path, final_pose=path[-1], geom=REAL_VEHICLE,
            is_occupied=no_obstacles, obstacle_points=[])
        self.assertFalse(result.rejected)
        self.assertTrue(math.isfinite(result.score))

    def test_collision_hard_rejected(self):
        path = straight_path(n=10, step=0.3)

        def occupied(x, y):
            return abs(x - 1.0) < 0.05 and abs(y) < 0.05

        result = pv.validate_and_score(
            'c2', path, final_pose=path[-1], geom=REAL_VEHICLE,
            is_occupied=occupied, obstacle_points=[])
        self.assertTrue(result.rejected)
        self.assertIn('collision', result.rejection_reason)

    def test_excess_steering_hard_rejected(self):
        # A tight quarter-circle radius smaller than R_min (~1.14m for the
        # real vehicle spec) requires more than 27 deg of steering.
        radius = 0.5
        path = []
        for i in range(20):
            theta = i * (math.pi / 2) / 19
            path.append((radius * math.sin(theta),
                         radius * (1 - math.cos(theta)), theta))
        result = pv.validate_and_score(
            'c3', path, final_pose=path[-1], geom=REAL_VEHICLE,
            is_occupied=no_obstacles, obstacle_points=[])
        self.assertTrue(result.rejected)
        self.assertTrue(
            'steering' in result.rejection_reason
            or 'curvature' in result.rejection_reason)

    def test_wide_turn_within_r_min_survives(self):
        radius = REAL_VEHICLE.min_turning_radius * 1.5
        path = []
        for i in range(20):
            theta = i * (math.pi / 4) / 19
            path.append((radius * math.sin(theta),
                         radius * (1 - math.cos(theta)), theta))
        result = pv.validate_and_score(
            'c4', path, final_pose=path[-1], geom=REAL_VEHICLE,
            is_occupied=no_obstacles, obstacle_points=[])
        self.assertFalse(result.rejected)

    def test_too_many_cusps_rejected(self):
        # 4 direction reversals in a short path.
        path = []
        x = 0.0
        forward = True
        for _ in range(8):
            for _ in range(3):
                x += 0.1 if forward else -0.1
                yaw = 0.0 if forward else math.pi
                path.append((x, 0.0, yaw))
            forward = not forward
        result = pv.validate_and_score(
            'c5', path, final_pose=path[-1], geom=REAL_VEHICLE,
            is_occupied=no_obstacles, obstacle_points=[], max_allowed_cusps=3)
        self.assertTrue(result.rejected)
        self.assertIn('cusps', result.rejection_reason)

    def test_short_path_rejected(self):
        result = pv.validate_and_score(
            'c6', [(0.0, 0.0, 0.0)], final_pose=(0.0, 0.0, 0.0),
            geom=REAL_VEHICLE, is_occupied=no_obstacles)
        self.assertTrue(result.rejected)


class SelectBestTest(unittest.TestCase):

    def test_picks_highest_score_among_survivors(self):
        path = straight_path(n=5, step=0.3)
        good = pv.validate_and_score(
            'good', path, final_pose=path[-1], geom=REAL_VEHICLE,
            is_occupied=no_obstacles)
        bad = pv.ScoredPath('bad', path, good.metrics, score=-10.0, rejected=False)
        rejected = pv.ScoredPath('rejected', path, good.metrics, score=100.0,
                                  rejected=True, rejection_reason='collision')
        best = pv.select_best([good, bad, rejected])
        self.assertEqual(best.candidate_id, 'good')

    def test_all_rejected_returns_none(self):
        rejected = pv.ScoredPath('x', [], None, score=0.0, rejected=True,
                                  rejection_reason='collision')
        self.assertIsNone(pv.select_best([rejected]))

    def test_empty_list_returns_none(self):
        self.assertIsNone(pv.select_best([]))


if __name__ == '__main__':
    unittest.main()
