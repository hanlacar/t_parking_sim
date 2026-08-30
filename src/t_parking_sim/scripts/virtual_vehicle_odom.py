#!/usr/bin/env python3
"""DEPRECATED, unused by any current launch file -- kept only because a
previous session's fix here is still historically useful reading (see the
TF discussion below). Superseded by the virtual_mcu_odom.py ->
mcu_odom_adapter.py -> /odom pipeline, which matches the real vehicle: the
real MCU bridge publishes /mcu/odom, not /odom, and a real run must never
run a node that publishes /odom or odom->base_footprint on its own (that
is the adapter's job alone, for both real and virtual runs). This file
still publishes /odom and TF directly, which is exactly the shortcut the
new split avoids -- do not add it back to a launch file.

Publish virtual /odom by re-integrating the real /lidar_drive + /lidar_wheel
MCU commands (not a pre-conversion Twist), matching hanlacar/T870_MCU's own
bicycle-model conventions:

  - drive stage -> speed (mcu_manager.py STAGE_MPS): stage 1 = 0.229 m/s,
    reverse (-1) uses the same stage-1 magnitude, sign flipped.
  - /lidar_wheel (Int32, deg, +-27): the team's own steering contract is
    "+ = right, - = left" -- the OPPOSITE of ROS/REP-103 yaw (+ = left,
    CCW). mcu_manager.py's own Twist->wheel conversion is
    ``deg = -degrees(atan(wheel_base * angular_z / v))``; integrating an
    odom straight back out of a published wheel_deg is exactly its
    inverse:

        yaw_rate = -v * tan(radians(lidar_wheel)) / wheel_base

  Using the ROS-standard (unnegated) tan(...) here would turn the vehicle
  the wrong way any time it steers -- this file previously integrated a
  pre-conversion Twist and never exercised this sign at all.

TF: publishes odom -> base_footprint, matching wheel_odom's own convention
in the T870_MCU stack (bridge_node.py publish_tf is left false specifically
so wheel_odom owns odom->base_footprint and the URDF/robot_state_publisher
owns the static base_footprint->base_link beneath it). This package's own
turtle_car.urdf.xacro roots at base_footprint the same way, so publishing
odom->base_link directly here (the old default) gave base_link two
different parents at once (base_footprint from robot_state_publisher AND
odom from this node) -- tf2 then refuses to connect the two trees at all
("Tf has two or more unconnected trees"), which is why RViz's RobotModel
and Global Status showed Error and the vehicle never appeared to move even
though /lidar_drive, /lidar_wheel, and /odom were all publishing correctly.
"""

import math
import time

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Int32
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

# T870_MCU mcu_manager.py: STAGE_MPS = {1: 0.229, 2: 0.526, 3: 0.823}
STAGE_MPS = {1: 0.229, 2: 0.526, 3: 0.823}


def drive_stage_to_speed(drive_value: float) -> float:
    """Match the real MCU stage contract: 0=stop, 1..3=forward gears,
    -1=reverse at the stage-1 magnitude (the only reverse speed the MCU
    protocol defines). Anything else is treated as stop (fail safe)."""
    if not math.isfinite(drive_value):
        return 0.0
    stage = int(round(drive_value))
    if abs(drive_value - stage) > 1e-6:
        return 0.0
    if stage == 0:
        return 0.0
    if stage == -1:
        return -STAGE_MPS[1]
    if stage in STAGE_MPS:
        return STAGE_MPS[stage]
    return 0.0


class VirtualVehicleOdom(Node):
    def __init__(self):
        super().__init__('virtual_vehicle_odom')
        self.declare_parameter('drive_topic', '/lidar_drive')
        self.declare_parameter('wheel_topic', '/lidar_wheel')
        self.declare_parameter('wheel_base', 0.73)
        self.declare_parameter('max_steer_deg', 27.0)
        self.declare_parameter('publish_hz', 50.0)
        self.declare_parameter('command_timeout_sec', 0.50)
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.drive_topic = str(self.get_parameter('drive_topic').value)
        self.wheel_topic = str(self.get_parameter('wheel_topic').value)
        self.wheel_base = float(self.get_parameter('wheel_base').value)
        self.max_steer_deg = float(self.get_parameter('max_steer_deg').value)
        self.publish_hz = float(self.get_parameter('publish_hz').value)
        self.command_timeout = float(
            self.get_parameter('command_timeout_sec').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        if self.wheel_base <= 0.0:
            raise ValueError('wheel_base must be > 0 (MCU measured: 0.73 m)')
        if self.max_steer_deg <= 0.0:
            raise ValueError('max_steer_deg must be > 0')
        if self.publish_hz < 10.0:
            raise ValueError('publish_hz must be at least 10 Hz')
        if self.command_timeout <= 0.0:
            raise ValueError('command_timeout_sec must be positive')

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.linear = 0.0
        self.wheel_deg = 0
        self.last_drive_at = None
        self.last_wheel_at = None
        self.last_update = time.monotonic()
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_subscription(
            Float32, self.drive_topic, self._drive_cb, 10)
        self.create_subscription(
            Int32, self.wheel_topic, self._wheel_cb, 10)
        self.create_service(Trigger, '/virtual_odom/reset', self._reset_cb)
        self.create_timer(1.0 / self.publish_hz, self._tick)
        self.get_logger().info(
            f'virtual odom: {self.drive_topic} + {self.wheel_topic} -> '
            f'/odom + {self.odom_frame}->{self.base_frame} '
            f'(wheel_base={self.wheel_base:.3f}m, '
            'yaw_rate=-v*tan(radians(lidar_wheel))/wheel_base, '
            '+lidar_wheel=right per T870_MCU contract)')

    def _drive_cb(self, msg):
        self.linear = drive_stage_to_speed(float(msg.data))
        self.last_drive_at = time.monotonic()

    def _wheel_cb(self, msg):
        deg = int(msg.data)
        clamped = max(-int(self.max_steer_deg), min(int(self.max_steer_deg), deg))
        if clamped != deg:
            self.get_logger().warning(
                f'/lidar_wheel={deg} exceeds +-{self.max_steer_deg:.0f}deg; '
                f'clamped to {clamped}', throttle_duration_sec=2.0)
        self.wheel_deg = clamped
        self.last_wheel_at = time.monotonic()

    def _reset_cb(self, request, response):
        del request
        self.x = self.y = self.yaw = 0.0
        self.linear = 0.0
        self.wheel_deg = 0
        self.last_drive_at = None
        self.last_wheel_at = None
        self.last_update = time.monotonic()
        response.success = True
        response.message = 'virtual odom reset to (0, 0, 0)'
        return response

    def _tick(self):
        now_steady = time.monotonic()
        dt = min(0.1, max(0.0, now_steady - self.last_update))
        self.last_update = now_steady
        fresh = (
            self.last_drive_at is not None
            and now_steady - self.last_drive_at <= self.command_timeout
            and self.last_wheel_at is not None
            and now_steady - self.last_wheel_at <= self.command_timeout)
        linear = self.linear if fresh else 0.0
        # T870_MCU steering contract: +lidar_wheel = right, -lidar_wheel =
        # left; ROS/REP-103 yaw is the opposite (+yaw = left, CCW). Negate
        # here so a positive (right) wheel command turns the virtual
        # vehicle clockwise (yaw decreasing), exactly like the real one.
        angular = (
            -linear * math.tan(math.radians(self.wheel_deg)) / self.wheel_base
            if fresh else 0.0)

        if abs(angular) < 1e-9:
            self.x += linear * math.cos(self.yaw) * dt
            self.y += linear * math.sin(self.yaw) * dt
        else:
            next_yaw = self.yaw + angular * dt
            radius = linear / angular
            self.x += radius * (math.sin(next_yaw) - math.sin(self.yaw))
            self.y -= radius * (math.cos(next_yaw) - math.cos(self.yaw))
            self.yaw = math.atan2(math.sin(next_yaw), math.cos(next_yaw))

        stamp = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = math.sin(self.yaw * 0.5)
        odom.pose.pose.orientation.w = math.cos(self.yaw * 0.5)
        odom.twist.twist.linear.x = linear
        odom.twist.twist.angular.z = angular
        self.odom_pub.publish(odom)

        transform = TransformStamped()
        transform.header = odom.header
        transform.child_frame_id = self.base_frame
        transform.transform.translation.x = self.x
        transform.transform.translation.y = self.y
        transform.transform.rotation = odom.pose.pose.orientation
        self.tf_broadcaster.sendTransform(transform)


def main(args=None):
    rclpy.init(args=args)
    node = VirtualVehicleOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
