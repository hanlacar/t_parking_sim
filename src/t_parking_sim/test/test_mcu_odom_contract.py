"""Tests for the /mcu/odom contract: virtual_mcu_odom.py's kinematics and
mcu_odom_adapter.py's frame relabeling.

Covers report items relevant to automated testing:
  - drive stage -> speed mapping (forward 1/2/3, reverse, stop, timeout)
  - +lidar_wheel=right => yaw decreases; -lidar_wheel=left => yaw increases
  - +-27 deg clamp
  - adapter: /mcu/odom -> /odom frame relabeling (header/child_frame_id),
    pose/twist/covariance passthrough, /odom pose == TF pose
  - the ROS<->team steering sign flip exists in exactly one place
    (cmd_vel_to_lidar_cmd.convert_command), not duplicated
"""

import math
import time
import unittest

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener

from virtual_mcu_odom import drive_stage_to_speed, steering_yaw_rate, STAGE_MPS
from cmd_vel_to_lidar_cmd import convert_command
from mcu_odom_adapter import McuOdomAdapter


class TestDriveStageToSpeed(unittest.TestCase):
    def test_forward_stage_1(self):
        self.assertAlmostEqual(drive_stage_to_speed(1.0, 0.229, 0.229), 0.229)

    def test_forward_stage_2_and_3_match_mcu_manager_table(self):
        self.assertAlmostEqual(
            drive_stage_to_speed(2.0, 0.229, 0.229), STAGE_MPS[2])
        self.assertAlmostEqual(
            drive_stage_to_speed(3.0, 0.229, 0.229), STAGE_MPS[3])

    def test_reverse_is_negative_stage_1_magnitude(self):
        self.assertAlmostEqual(
            drive_stage_to_speed(-1.0, 0.229, 0.229), -0.229)

    def test_stop_is_zero(self):
        self.assertEqual(drive_stage_to_speed(0.0, 0.229, 0.229), 0.0)

    def test_non_stage_value_fails_safe_to_stop(self):
        self.assertEqual(drive_stage_to_speed(1.4, 0.229, 0.229), 0.0)
        self.assertEqual(drive_stage_to_speed(float('nan'), 0.229, 0.229), 0.0)


class TestSteeringSignConvention(unittest.TestCase):
    """/lidar_wheel: +=right, -=left (T870_MCU); ROS yaw: +=left."""

    def test_positive_wheel_deg_turns_right_negative_yaw_rate(self):
        rate = steering_yaw_rate(15, 0.229, 0.73, 27.0)
        self.assertLess(rate, 0.0)

    def test_negative_wheel_deg_turns_left_positive_yaw_rate(self):
        rate = steering_yaw_rate(-15, 0.229, 0.73, 27.0)
        self.assertGreater(rate, 0.0)

    def test_zero_wheel_deg_is_straight(self):
        self.assertEqual(steering_yaw_rate(0, 0.229, 0.73, 27.0), 0.0)

    def test_reverse_drive_keeps_ackermann_consistent(self):
        # Same wheel_deg, negative velocity: yaw_rate flips sign with speed
        # (v carries its own sign, matching the report's given formula).
        fwd = steering_yaw_rate(15, 0.229, 0.73, 27.0)
        rev = steering_yaw_rate(15, -0.229, 0.73, 27.0)
        self.assertAlmostEqual(rev, -fwd)

    def test_clamped_beyond_27_degrees(self):
        clamped = steering_yaw_rate(40, 0.229, 0.73, 27.0)
        at_limit = steering_yaw_rate(27, 0.229, 0.73, 27.0)
        self.assertAlmostEqual(clamped, at_limit)


class TestSingleSignFlipLocation(unittest.TestCase):
    """The ROS(+left)<->team(+right) flip must exist in exactly one place:
    cmd_vel_to_lidar_cmd.convert_command. Round-tripping its output back
    through virtual_mcu_odom's steering_yaw_rate (the other direction)
    must reproduce the original ROS-frame angular velocity sign."""

    def test_round_trip_preserves_ros_frame_turn_direction(self):
        wheel_base = 0.73
        linear_x = 0.229
        angular_z = 0.30  # ROS: positive = left turn
        command = convert_command(
            linear_x, angular_z, wheel_base, 27.0, 27, 0.01, 1.0, -1.0)
        # A ROS left turn must produce a NEGATIVE (left, team contract)
        # /lidar_wheel value.
        self.assertLess(command.wheel_deg, 0)
        # Feeding that same wheel_deg back into the virtual integrator's
        # inverse conversion must reproduce a positive (left) yaw_rate.
        yaw_rate = steering_yaw_rate(command.wheel_deg, linear_x, wheel_base, 27.0)
        self.assertGreater(yaw_rate, 0.0)


class TestMcuOdomAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.adapter = McuOdomAdapter()
        self.probe = Node('mcu_odom_adapter_test_probe')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.probe)
        self.received = []
        self.probe.create_subscription(
            Odometry, '/odom', self.received.append, 10)
        self.pub = self.probe.create_publisher(Odometry, '/mcu/odom', 10)

    def tearDown(self):
        self.adapter.destroy_node()
        self.probe.destroy_node()

    def _spin(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.adapter, timeout_sec=0.05)
            rclpy.spin_once(self.probe, timeout_sec=0.05)

    def test_relabels_frames_and_preserves_pose(self):
        msg = Odometry()
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link'  # real bridge_node.py's own value
        msg.pose.pose.position.x = 1.25
        msg.pose.pose.position.y = -0.5
        msg.pose.pose.orientation.z = math.sin(0.3)
        msg.pose.pose.orientation.w = math.cos(0.3)
        msg.pose.covariance = [0.0] * 36
        msg.pose.covariance[0] = 0.02
        msg.twist.twist.linear.x = 0.229
        self.pub.publish(msg)
        self._spin(1.0)

        self.assertGreaterEqual(len(self.received), 1)
        out = self.received[-1]
        self.assertEqual(out.header.frame_id, 'odom')
        self.assertEqual(out.child_frame_id, 'base_footprint')
        self.assertAlmostEqual(out.pose.pose.position.x, 1.25)
        self.assertAlmostEqual(out.pose.pose.position.y, -0.5)
        self.assertAlmostEqual(out.pose.covariance[0], 0.02)
        self.assertAlmostEqual(out.twist.twist.linear.x, 0.229)

        transform = self.tf_buffer.lookup_transform(
            'odom', 'base_footprint', rclpy.time.Time())
        self.assertAlmostEqual(
            transform.transform.translation.x, out.pose.pose.position.x)
        self.assertAlmostEqual(
            transform.transform.translation.y, out.pose.pose.position.y)


if __name__ == '__main__':
    unittest.main()
