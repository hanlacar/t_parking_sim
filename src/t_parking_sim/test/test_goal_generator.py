#!/usr/bin/env python3
"""Unit tests for parking_goal_generator.py -- pure math, no rclpy required."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

import parking_geometry as pg  # noqa: E402
import parking_goal_generator as gg  # noqa: E402


REAL_VEHICLE = pg.VehicleGeometry(
    length=1.40, width=0.70, wheel_base=0.58,
    front_overhang=0.41, rear_overhang=0.41, max_steering_deg=27.0)
CLEARANCE = pg.ClearanceConfig(
    side_clearance=0.20, front_clearance=0.30, rear_clearance=0.30,
    obstacle_margin=0.15, parallel_angle_tolerance_deg=20.0,
    t_park_angle_tolerance_deg=20.0, classification_min_confidence=0.3)


def t_park_slot(width=1.3, depth=2.4):
    return gg.TrackedSlot(
        slot_id='slot_1', center_x=5.0, center_y=1.0, yaw=math.pi / 2.0,
        width=width, depth=depth, slot_type=pg.T_PARK,
        occupancy_state=pg.FREE, confidence=0.9)


class GenerateCandidatesTest(unittest.TestCase):

    def test_refuses_non_free_slot(self):
        blocked = gg.TrackedSlot(
            slot_id='x', center_x=0, center_y=0, yaw=0, width=1.3, depth=2.4,
            slot_type=pg.T_PARK, occupancy_state=pg.BLOCKED, confidence=0.9)
        with self.assertRaises(ValueError):
            gg.generate_candidates(blocked, REAL_VEHICLE, CLEARANCE)

    def test_produces_multiple_candidates(self):
        candidates = gg.generate_candidates(t_park_slot(), REAL_VEHICLE, CLEARANCE)
        self.assertGreater(len(candidates), 1)

    def test_final_pose_stays_within_slot_width(self):
        slot = t_park_slot()
        candidates = gg.generate_candidates(slot, REAL_VEHICLE, CLEARANCE)
        half_width = slot.width / 2.0
        for c in candidates:
            # final pose is offset laterally from the slot centerline; the
            # lateral component (rotated into the slot frame) must stay
            # inside the slot's own width.
            dx = c.final_pose[0] - slot.center_x
            dy = c.final_pose[1] - slot.center_y
            lateral = -dx * math.sin(slot.yaw) + dy * math.cos(slot.yaw)
            self.assertLessEqual(abs(lateral), half_width + 1e-6)

    def test_both_entry_directions_present_when_allowed(self):
        candidates = gg.generate_candidates(
            t_park_slot(), REAL_VEHICLE, CLEARANCE,
            approach_distance_candidates=(1.5,),
            lateral_offset_candidates=(0.0,),
            center_shift_candidates=(0.0,),
            cusp_budgets=(2,))
        directions = {c.entry_direction for c in candidates}
        self.assertEqual(directions, {'forward', 'reverse'})

    def test_candidate_ids_unique(self):
        candidates = gg.generate_candidates(t_park_slot(), REAL_VEHICLE, CLEARANCE)
        ids = [c.candidate_id for c in candidates]
        self.assertEqual(len(ids), len(set(ids)))

    def test_too_small_slot_still_clamps_without_crashing(self):
        # Slot barely bigger than the footprint -- offsets should clamp to
        # ~0 rather than raise.
        tiny = t_park_slot(width=REAL_VEHICLE.width + 0.05,
                            depth=REAL_VEHICLE.length + 0.05)
        candidates = gg.generate_candidates(tiny, REAL_VEHICLE, CLEARANCE)
        self.assertGreater(len(candidates), 0)
        max_lateral = (tiny.width - REAL_VEHICLE.width) / 2.0  # = 0.025
        for c in candidates:
            self.assertLessEqual(abs(c.center_shift), max_lateral + 1e-6)


if __name__ == '__main__':
    unittest.main()
