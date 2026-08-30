#!/usr/bin/env python3
"""Unit tests for parking_execution_manager.split_into_direction_segments."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

import parking_execution_manager as em  # noqa: E402


class SplitIntoDirectionSegmentsTest(unittest.TestCase):

    def test_all_forward_one_segment(self):
        poses = [(i * 0.2, 0.0, 0.0) for i in range(6)]
        segments = em.split_into_direction_segments(poses)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].direction, 1)

    def test_forward_then_reverse_two_segments(self):
        forward = [(i * 0.2, 0.0, 0.0) for i in range(5)]
        reverse = [(0.8 - i * 0.2, 0.0, 0.0) for i in range(1, 5)]
        poses = forward + reverse
        segments = em.split_into_direction_segments(poses)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].direction, 1)
        self.assertEqual(segments[1].direction, -1)

    def test_segment_indices_cover_whole_path(self):
        forward = [(i * 0.2, 0.0, 0.0) for i in range(5)]
        reverse = [(0.8 - i * 0.2, 0.0, 0.0) for i in range(1, 5)]
        poses = forward + reverse
        segments = em.split_into_direction_segments(poses)
        self.assertEqual(segments[0].first_index, 0)
        self.assertEqual(segments[-1].last_index, len(poses) - 1)

    def test_empty_path_no_segments(self):
        self.assertEqual(em.split_into_direction_segments([]), [])
        self.assertEqual(em.split_into_direction_segments([(0, 0, 0)]), [])


class RearSectorClearTest(unittest.TestCase):

    class _FakeScan:
        def __init__(self, ranges, angle_min=-math.pi, angle_increment=None,
                     range_min=0.05, range_max=10.0):
            self.ranges = ranges
            self.angle_min = angle_min
            self.angle_increment = (
                angle_increment if angle_increment is not None
                else (2 * math.pi) / max(1, len(ranges) - 1))
            self.range_min = range_min
            self.range_max = range_max

    def test_none_scan_is_not_clear(self):
        ok, dist, reason = em.rear_sector_clear(
            None, sector_deg=30.0, stop_distance=0.15,
            max_age_sec=1.0, scan_age_sec=0.0)
        self.assertFalse(ok)

    def test_stale_scan_is_not_clear(self):
        scan = self._FakeScan([1.0] * 10)
        ok, dist, reason = em.rear_sector_clear(
            scan, sector_deg=30.0, stop_distance=0.15,
            max_age_sec=1.0, scan_age_sec=5.0)
        self.assertFalse(ok)

    def test_close_obstacle_in_sector_blocks(self):
        n = 360
        ranges = [5.0] * n
        # angle 0 (index at angle_min + i*inc == 0) within +-30deg sector
        for i in range(n):
            angle = -math.pi + i * (2 * math.pi / (n - 1))
            if abs(angle) < math.radians(5.0):
                ranges[i] = 0.10
        scan = self._FakeScan(ranges, angle_min=-math.pi)
        ok, dist, reason = em.rear_sector_clear(
            scan, sector_deg=30.0, stop_distance=0.15,
            max_age_sec=1.0, scan_age_sec=0.0)
        self.assertFalse(ok)
        self.assertLess(dist, 0.15)

    def test_all_clear_to_max_range(self):
        n = 360
        ranges = [math.inf] * n
        scan = self._FakeScan(ranges, angle_min=-math.pi)
        ok, dist, reason = em.rear_sector_clear(
            scan, sector_deg=30.0, stop_distance=0.15,
            max_age_sec=1.0, scan_age_sec=0.0)
        self.assertTrue(ok)


if __name__ == '__main__':
    unittest.main()
