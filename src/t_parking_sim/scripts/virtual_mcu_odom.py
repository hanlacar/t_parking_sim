#!/usr/bin/env python3
"""Publish a virtual /mcu/odom, in the exact same message shape as the real
hanlacar/T870_MCU bridge_node.py, by integrating /lidar_drive + /lidar_wheel
+ /lidar_stop directly (never a pre-conversion Twist).

Sensorless-RViz-only. Publishes /mcu/odom ONLY -- never /odom, never any
TF. mcu_odom_adapter.py is the one place that turns /mcu/odom (real or
this virtual one) into /odom + odom->base_footprint, so this node and the
real MCU bridge are interchangeable upstream of it; a real run must not
have this node running (see launch files' virtual_odom:=false wiring).

Kinematics (T870_MCU steering contract: +lidar_wheel=right, -=left; ROS/
REP-103 yaw: +=left/CCW -- the opposite):

    wheel_deg    = clamp(lidar_wheel, -max_steer_deg, +max_steer_deg)
    steering_ros = -radians(wheel_deg)
    yaw_rate     = velocity * tan(steering_ros) / wheelbase
    x += velocity * cos(yaw) * dt
    y += velocity * sin(yaw) * dt
    yaw += yaw_rate * dt

Drive stage -> speed matches T870_MCU manager_node.py's own
STAGE_MPS = {1: 0.229, 2: 0.526, 3: 0.823}; reverse (-1) uses the stage-1
magnitude, the only reverse speed the MCU protocol defines.
"""

import math
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Int32

# T870_MCU manager_node.py: STAGE_MPS = {1: 0.229, 2: 0.526, 3: 0.823}
STAGE_MPS = {1: 0.229, 2: 0.526, 3: 0.823}


def drive_stage_to_speed(
        drive_value: float, forward_stage_1_mps: float,
        reverse_stage_mps: float) -> float:
    """0=stop, 1..3=forward gears (stage 1 uses forward_stage_1_mps, the
    caller's override; 2/3 use the fixed MCU table), -1=reverse at
    reverse_stage_mps. Anything else is treated as stop (fail safe)."""
    if not math.isfinite(drive_value):
        return 0.0
    stage = int(round(drive_value))
    if abs(drive_value - stage) > 1e-6:
        return 0.0
    if stage == 0:
        return 0.0
    if stage == -1:
        return -abs(reverse_stage_mps)
    if stage == 1:
        return forward_stage_1_mps
    if stage in STAGE_MPS:
        return STAGE_MPS[stage]
    return 0.0


def steering_yaw_rate(
        wheel_deg: int, velocity: float, wheelbase: float,
        max_steer_deg: float) -> float:
    """The exact conversion this node ticks with, factored out for tests.

    wheel_deg    = clamp(lidar_wheel, -max_steer_deg, +max_steer_deg)
    steering_ros = -radians(wheel_deg)     # +lidar_wheel=right (T870_MCU)
                                            # -> -yaw (ROS: +yaw=left)
    yaw_rate     = velocity * tan(steering_ros) / wheelbase
    """
    clamped = max(-int(max_steer_deg), min(int(max_steer_deg), int(wheel_deg)))
    steering_ros = -math.radians(clamped)
    return velocity * math.tan(steering_ros) / wheelbase


class VirtualMcuOdom(Node):
    def __init__(self):
        super().__init__('virtual_mcu_odom')
        self.declare_parameter('drive_topic', '/lidar_drive')
        self.declare_parameter('wheel_topic', '/lidar_wheel')
        self.declare_parameter('stop_topic', '/lidar_stop')
        self.declare_parameter('output_topic', '/mcu/odom')
        self.declare_parameter('odom_frame', 'odom')
        # Matches the real bridge_node.py's own base_frame default/config
        # (t870_mcu.yaml: base_frame: "base_link") -- mcu_odom_adapter.py
        # is what relabels this to base_footprint downstream, so both the
        # real and virtual /mcu/odom sources must agree with each other,
        # not with the final base_footprint contract.
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('wheelbase_m', 0.73)
        self.declare_parameter('max_steering_deg', 27.0)
        self.declare_parameter('forward_stage_1_mps', 0.229)
        self.declare_parameter('reverse_stage_mps', 0.229)
        # T870_MCU bridge_node.py publishes /mcu/odom once per parsed
        # STATUS line, i.e. at roughly its own status_poll_hz (5.0 in
        # t870_mcu.yaml). Matched here by default; override for a smoother
        # RViz demo if needed.
        self.declare_parameter('publish_rate_hz', 5.0)
        self.declare_parameter('command_timeout_sec', 0.5)
        # Real MCU odom always starts at x=y=yaw=0 (T870_MCU convention);
        # these stay at that default for every real run and for
        # preview_start_mode:=full_approach. Only
        # parallel_parking_path_preview.launch.py's
        # preview_start_mode:=approach_only overrides them, to spawn the
        # virtual vehicle already sitting at the planner's own computed
        # approach pose (odom-frame lane_x/park_y+approach_offset/slot.yaw)
        # instead of at the corner-driving start.
        self.declare_parameter('initial_x', 0.0)
        self.declare_parameter('initial_y', 0.0)
        self.declare_parameter('initial_yaw', 0.0)

        self.drive_topic = str(self.get_parameter('drive_topic').value)
        self.wheel_topic = str(self.get_parameter('wheel_topic').value)
        self.stop_topic = str(self.get_parameter('stop_topic').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.wheelbase = float(self.get_parameter('wheelbase_m').value)
        self.max_steer_deg = float(
            self.get_parameter('max_steering_deg').value)
        self.forward_stage_1_mps = float(
            self.get_parameter('forward_stage_1_mps').value)
        self.reverse_stage_mps = float(
            self.get_parameter('reverse_stage_mps').value)
        self.publish_rate_hz = float(self.get_parameter('publish_rate_hz').value)
        self.command_timeout = float(
            self.get_parameter('command_timeout_sec').value)
        self.initial_x = float(self.get_parameter('initial_x').value)
        self.initial_y = float(self.get_parameter('initial_y').value)
        self.initial_yaw = float(self.get_parameter('initial_yaw').value)
        if self.wheelbase <= 0.0:
            raise ValueError('wheelbase_m must be > 0 (MCU measured: 0.73 m)')
        if self.max_steer_deg <= 0.0:
            raise ValueError('max_steering_deg must be > 0')
        if self.publish_rate_hz <= 0.0:
            raise ValueError('publish_rate_hz must be > 0')
        if self.command_timeout <= 0.0:
            raise ValueError('command_timeout_sec must be positive')

        self.x = self.initial_x
        self.y = self.initial_y
        self.yaw = self.initial_yaw
        self.linear = 0.0
        self.wheel_deg = 0
        self.estop = False
        self.last_drive_at = None
        self.last_wheel_at = None
        self.last_update = time.monotonic()

        self.odom_pub = self.create_publisher(Odometry, self.output_topic, 10)
        self.create_subscription(Float32, self.drive_topic, self._drive_cb, 10)
        self.create_subscription(Int32, self.wheel_topic, self._wheel_cb, 10)
        self.create_subscription(Bool, self.stop_topic, self._stop_cb, 10)
        self.create_timer(1.0 / self.publish_rate_hz, self._tick)

        self.get_logger().info(
            f'virtual_mcu_odom: {self.drive_topic} + {self.wheel_topic} + '
            f'{self.stop_topic} -> {self.output_topic} '
            f'(header.frame_id={self.odom_frame}, '
            f'child_frame_id={self.base_frame}, wheelbase={self.wheelbase:.3f}m, '
            'steering_ros=-radians(lidar_wheel), '
            'yaw_rate=velocity*tan(steering_ros)/wheelbase; '
            '+lidar_wheel=right per T870_MCU contract) -- publishes '
            '/mcu/odom ONLY, never /odom or TF directly; '
            f'starting at (x={self.initial_x:.3f}, y={self.initial_y:.3f}, '
            f'yaw={self.initial_yaw:.3f}rad)'
            + (' [real MCU always starts at (0,0,0); nonzero here only '
               'happens under preview_start_mode:=approach_only]'
               if (self.initial_x, self.initial_y, self.initial_yaw) != (0.0, 0.0, 0.0)
               else ''))

    def _drive_cb(self, msg: Float32) -> None:
        self.linear = drive_stage_to_speed(
            float(msg.data), self.forward_stage_1_mps, self.reverse_stage_mps)
        self.last_drive_at = time.monotonic()

    def _wheel_cb(self, msg: Int32) -> None:
        deg = int(msg.data)
        clamped = max(-int(self.max_steer_deg), min(int(self.max_steer_deg), deg))
        if clamped != deg:
            self.get_logger().warning(
                f'{self.wheel_topic}={deg} exceeds +-{self.max_steer_deg:.0f}deg; '
                f'clamped to {clamped}', throttle_duration_sec=2.0)
        self.wheel_deg = clamped
        self.last_wheel_at = time.monotonic()

    def _stop_cb(self, msg: Bool) -> None:
        self.estop = bool(msg.data)
        if self.estop:
            self.linear = 0.0

    def _tick(self) -> None:
        now_steady = time.monotonic()
        dt = min(0.2, max(0.0, now_steady - self.last_update))
        self.last_update = now_steady

        fresh = (
            not self.estop
            and self.last_drive_at is not None
            and now_steady - self.last_drive_at <= self.command_timeout
            and self.last_wheel_at is not None
            and now_steady - self.last_wheel_at <= self.command_timeout)
        velocity = self.linear if fresh else 0.0

        yaw_rate = steering_yaw_rate(
            self.wheel_deg, velocity, self.wheelbase, self.max_steer_deg)

        self.x += velocity * math.cos(self.yaw) * dt
        self.y += velocity * math.sin(self.yaw) * dt
        self.yaw = math.atan2(
            math.sin(self.yaw + yaw_rate * dt),
            math.cos(self.yaw + yaw_rate * dt))

        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.z = math.sin(self.yaw * 0.5)
        odom.pose.pose.orientation.w = math.cos(self.yaw * 0.5)
        odom.twist.twist.linear.x = velocity
        odom.twist.twist.angular.z = yaw_rate

        # Approximate, but present and non-zero like the real bridge's
        # (see bridge_node.py's odom_*_error_ratio accumulation) -- a
        # consumer must never treat an all-zero covariance as "no error".
        big = 1e6
        pose_cov = [0.0] * 36
        twist_cov = [0.0] * 36
        for i, var in ((0, 0.02), (7, 0.02), (14, big), (21, big),
                       (28, big), (35, 0.05)):
            pose_cov[i] = var
        for i, var in ((0, 0.02), (7, 0.02), (14, big), (21, big),
                       (28, big), (35, 0.05)):
            twist_cov[i] = var
        odom.pose.covariance = pose_cov
        odom.twist.covariance = twist_cov

        self.odom_pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = VirtualMcuOdom()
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
