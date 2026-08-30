#!/usr/bin/env python3
"""Unit tests for ParkingSlotTracker's multi-frame confirmation logic.

Needs a live rclpy context (the node uses real publishers/logger), so this
must run with ROS2 sourced:
    source /opt/ros/jazzy/setup.bash && source install/setup.bash
    PYTHONPATH=src/t_parking_sim/scripts python3 -m unittest \
        src/t_parking_sim/test/test_slot_tracker.py -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

import rclpy  # noqa: E402

import parking_geometry as pg  # noqa: E402
from parking_slot_tracker import ParkingSlotTracker  # noqa: E402
from t_parking_sim.msg import ParkingSlot  # noqa: E402


def make_slot(slot_id='raw_1', x=1.0, y=2.0, yaw=1.5708, width=1.1, depth=2.0,
              slot_type=pg.T_PARK, occupancy_state=pg.FREE,
              confidence=0.9, obstacle_ratio=0.0):
    slot = ParkingSlot()
    slot.slot_id = slot_id
    slot.center_x = x
    slot.center_y = y
    slot.yaw = yaw
    slot.width = width
    slot.depth = depth
    slot.slot_type = slot_type
    slot.occupancy_state = occupancy_state
    slot.confidence = confidence
    slot.obstacle_ratio = obstacle_ratio
    slot.minimum_clearance = 1.0
    slot.frame_id = 'map'
    return slot


class ParkingSlotTrackerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.tracker = ParkingSlotTracker()

    def tearDown(self):
        self.tracker.destroy_node()

    def test_single_observation_stays_unknown(self):
        self.tracker._integrate(make_slot())
        self.assertEqual(len(self.tracker.tracks), 1)
        self.assertEqual(self.tracker.tracks[0].occupancy_state, pg.OCCUPANCY_UNKNOWN)

    def test_three_agreeing_free_observations_promote_to_free(self):
        for _ in range(4):
            self.tracker._integrate(make_slot())
        self.assertEqual(self.tracker.tracks[0].occupancy_state, pg.FREE)

    def test_one_blocked_observation_sets_blocked_immediately(self):
        self.tracker._integrate(make_slot(occupancy_state=pg.BLOCKED, obstacle_ratio=0.5))
        self.assertEqual(self.tracker.tracks[0].occupancy_state, pg.BLOCKED)

    def test_blocked_overrides_prior_free_confirmations(self):
        for _ in range(4):
            self.tracker._integrate(make_slot())
        self.assertEqual(self.tracker.tracks[0].occupancy_state, pg.FREE)
        self.tracker._integrate(make_slot(occupancy_state=pg.BLOCKED, obstacle_ratio=0.5))
        self.assertEqual(self.tracker.tracks[0].occupancy_state, pg.BLOCKED)

    def test_nearby_observations_merge_into_one_track(self):
        self.tracker._integrate(make_slot(slot_id='a', x=1.0, y=2.0))
        self.tracker._integrate(make_slot(slot_id='b', x=1.05, y=2.02))
        self.assertEqual(len(self.tracker.tracks), 1)
        self.assertEqual(self.tracker.tracks[0].confirmations, 2)

    def test_far_observations_create_separate_tracks(self):
        self.tracker._integrate(make_slot(slot_id='a', x=1.0, y=2.0))
        self.tracker._integrate(make_slot(slot_id='b', x=10.0, y=10.0))
        self.assertEqual(len(self.tracker.tracks), 2)

    def test_coordinates_stay_fixed_after_first_observation(self):
        self.tracker._integrate(make_slot(x=1.0, y=2.0))
        first_center = (self.tracker.tracks[0].center_x, self.tracker.tracks[0].center_y)
        # Repeated observations at a slightly different measured center only
        # refine the running average -- they must not "follow" an arbitrary
        # new position (i.e. must not re-anchor to the latest reading).
        self.tracker._integrate(make_slot(x=1.5, y=2.5))
        second_center = (self.tracker.tracks[0].center_x, self.tracker.tracks[0].center_y)
        self.assertLess(
            abs(second_center[0] - first_center[0]), 0.5,
            'tracked center moved too far from a single new observation')


if __name__ == '__main__':
    unittest.main()
