#!/usr/bin/env python3
"""Low-speed, service-armed follower for slam_map_path_preview paths."""

import math
import time
from typing import List, Optional, Tuple

from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w*q.z + q.x*q.y),
                      1.0 - 2.0 * (q.y*q.y + q.z*q.z))


def normalize_angle(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


class PreviewPathFollower(Node):
    def __init__(self):
        super().__init__('preview_path_follower')
        defaults = {
            'wheel_base': 0.73,  # MCU measured (T870_MCU wheelbase_m)
            'max_steering_deg': 27.0,
            'forward_speed_mps': 0.25,
            'reverse_speed_mps': 0.20,
            'lookahead_distance': 0.40,
            'goal_tolerance': 0.12,
            'max_path_error': 0.45,
            'start_position_tolerance': 0.30,
            'start_yaw_tolerance_deg': 15.0,
            'cusp_stop_sec': 1.5,
            'odom_timeout_sec': 0.50,
            'auto_start': False,
            'publish_map_to_odom': False,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.wheel_base = float(self.get_parameter('wheel_base').value)
        self.max_steering = math.radians(float(
            self.get_parameter('max_steering_deg').value))
        self.forward_speed = float(self.get_parameter('forward_speed_mps').value)
        self.reverse_speed = float(self.get_parameter('reverse_speed_mps').value)
        self.lookahead = float(self.get_parameter('lookahead_distance').value)
        self.goal_tolerance = float(self.get_parameter('goal_tolerance').value)
        self.max_path_error = float(self.get_parameter('max_path_error').value)
        self.start_position_tolerance = float(
            self.get_parameter('start_position_tolerance').value)
        self.start_yaw_tolerance = math.radians(float(
            self.get_parameter('start_yaw_tolerance_deg').value))
        self.cusp_stop_sec = float(self.get_parameter('cusp_stop_sec').value)
        self.odom_timeout = float(self.get_parameter('odom_timeout_sec').value)
        self.auto_start = bool(self.get_parameter('auto_start').value)
        self.publish_map_to_odom = bool(
            self.get_parameter('publish_map_to_odom').value)

        transient = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Path, '/t_parking/forward_path',
                                 self._forward_path_cb, transient)
        self.create_subscription(Path, '/t_parking/reverse_path',
                                 self._reverse_path_cb, transient)
        self.create_subscription(Path, '/t_parking/exit_path',
                                 self._exit_path_cb, transient)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.cmd_pub = self.create_publisher(Twist, '/t_parking/preview_cmd_vel', 10)
        self.stop_request_pub = self.create_publisher(
            Bool, '/t_parking/emergency_stop_request', 10)
        self.status_pub = self.create_publisher(
            String, '/t_parking/follower_status', transient)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_service(Trigger, '/t_parking/start_following', self._start_cb)
        self.create_service(Trigger, '/t_parking/stop_following', self._stop_cb)
        self.create_timer(0.05, self._tick)

        self.forward_path: List[Tuple[float, float, float]] = []
        self.reverse_path: List[Tuple[float, float, float]] = []
        self.exit_path: List[Tuple[float, float, float]] = []
        self.odom_pose: Optional[Tuple[float, float, float]] = None
        self.last_odom_time: Optional[float] = None
        self.alignment: Optional[Tuple[float, float, float]] = None
        self.state = 'WAITING'
        self.index = 0
        self.cusp_started = 0.0
        self.auto_start_attempted = False
        self._publish_status('WAITING_FOR_PATH_AND_ODOM')

    @staticmethod
    def _decode_path(msg: Path):
        return [(p.pose.position.x, p.pose.position.y,
                 yaw_from_quaternion(p.pose.orientation)) for p in msg.poses]

    def _forward_path_cb(self, msg):
        self.forward_path = self._decode_path(msg)
        self._maybe_prealign()

    def _reverse_path_cb(self, msg):
        self.reverse_path = self._decode_path(msg)

    def _exit_path_cb(self, msg):
        self.exit_path = self._decode_path(msg)

    def _odom_cb(self, msg):
        pose = msg.pose.pose
        self.odom_pose = (pose.position.x, pose.position.y,
                          yaw_from_quaternion(pose.orientation))
        self.last_odom_time = time.monotonic()
        self._maybe_prealign()

    @staticmethod
    def _compute_alignment(px, py, pyaw, ox, oy, oyaw):
        rotation = normalize_angle(pyaw - oyaw)
        c, s = math.cos(rotation), math.sin(rotation)
        return px - (c*ox-s*oy), py - (s*ox+c*oy), rotation

    def _maybe_prealign(self):
        """Publish map->odom as soon as the forward path and /odom both
        exist, well before start_following is called, so RViz's
        Fixed Frame=map shows the vehicle sitting at the path's own start
        pose instead of not appearing at all. _arm() recomputes the same
        value once driving actually starts (harmless: odom has not moved
        yet either way), so there is still exactly one map->odom writer.
        """
        if self.state != 'WAITING' or self.alignment is not None:
            return
        if len(self.forward_path) < 1 or self.odom_pose is None:
            return
        px, py, pyaw = self.forward_path[0]
        ox, oy, oyaw = self.odom_pose
        self.alignment = self._compute_alignment(px, py, pyaw, ox, oy, oyaw)

    def _publish_status(self, text):
        self.status_pub.publish(String(data=text))
        self.get_logger().info(text)

    def _stop_command(self):
        self.cmd_pub.publish(Twist())

    def _set_emergency_stop(self, active):
        self.stop_request_pub.publish(Bool(data=bool(active)))

    def _start_cb(self, request, response):
        del request
        ok, reason = self._arm()
        response.success, response.message = ok, reason
        return response

    def _stop_cb(self, request, response):
        del request
        self.state = 'STOPPED'
        self._stop_command()
        self._publish_status('STOPPED_BY_SERVICE')
        response.success, response.message = True, 'stopped'
        return response

    def _arm(self):
        if (len(self.forward_path) < 2 or len(self.reverse_path) < 2
                or len(self.exit_path) < 2):
            return False, 'forward/reverse/exit paths are not available'
        if self.odom_pose is None or self.last_odom_time is None:
            return False, '/odom is not available'
        if time.monotonic() - self.last_odom_time > self.odom_timeout:
            return False, '/odom is stale'
        # The vehicle is physically placed at the green path start. Align the
        # current odom pose with that saved-map pose without requiring AMCL.
        px, py, pyaw = self.forward_path[0]
        ox, oy, oyaw = self.odom_pose
        self.alignment = self._compute_alignment(px, py, pyaw, ox, oy, oyaw)
        self._set_emergency_stop(False)
        self.index = 0
        self.state = 'FORWARD'
        self._publish_status('RUNNING_FORWARD')
        return True, 'following started'

    def _map_pose(self):
        if self.odom_pose is None or self.alignment is None:
            return None
        ox, oy, oyaw = self.odom_pose
        tx, ty, rotation = self.alignment
        c, s = math.cos(rotation), math.sin(rotation)
        return tx+c*ox-s*oy, ty+s*ox+c*oy, normalize_angle(oyaw+rotation)

    def _publish_alignment_tf(self):
        if not self.publish_map_to_odom or self.alignment is None:
            return
        tx, ty, rotation = self.alignment
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'map'
        transform.child_frame_id = 'odom'
        transform.transform.translation.x = tx
        transform.transform.translation.y = ty
        transform.transform.rotation.z = math.sin(rotation * 0.5)
        transform.transform.rotation.w = math.cos(rotation * 0.5)
        self.tf_broadcaster.sendTransform(transform)

    def _active_path(self):
        if self.state == 'FORWARD':
            return self.forward_path
        if self.state == 'REVERSE':
            return self.reverse_path
        return self.exit_path

    def _fault(self, reason):
        self.state = 'FAULT'
        self._stop_command()
        self._set_emergency_stop(True)
        self._publish_status(f'FAULT: {reason}')

    def _tick(self):
        self._publish_alignment_tf()
        if (self.auto_start and not self.auto_start_attempted
                and self.forward_path and self.reverse_path and self.exit_path
                and self.odom_pose):
            self.auto_start_attempted = True
            ok, reason = self._arm()
            if not ok:
                self._fault(reason)
        if self.state not in (
                'FORWARD', 'REVERSE', 'EXIT', 'CUSP_STOP', 'PARKED_STOP'):
            self._stop_command()
            return
        if (self.last_odom_time is None
                or time.monotonic() - self.last_odom_time > self.odom_timeout):
            self._fault('/odom timeout')
            return
        if self.state == 'CUSP_STOP':
            self._stop_command()
            if time.monotonic() - self.cusp_started >= self.cusp_stop_sec:
                self.state = 'REVERSE'
                self.index = 0
                self._publish_status('RUNNING_REVERSE')
            return
        if self.state == 'PARKED_STOP':
            self._stop_command()
            if time.monotonic() - self.cusp_started >= self.cusp_stop_sec:
                self.state = 'EXIT'
                self.index = 0
                self._publish_status('RUNNING_FORWARD_EXIT')
            return

        current = self._map_pose()
        path = self._active_path()
        x, y, yaw = current
        search_end = min(len(path), self.index + 50)
        nearest = min(range(self.index, search_end),
                      key=lambda i: math.hypot(path[i][0]-x, path[i][1]-y))
        self.index = max(self.index, nearest)
        error = math.hypot(path[nearest][0]-x, path[nearest][1]-y)
        if error > self.max_path_error:
            self._fault(f'path error {error:.2f}m > {self.max_path_error:.2f}m')
            return
        end_distance = math.hypot(path[-1][0]-x, path[-1][1]-y)
        if self.index >= len(path)-4 and end_distance <= self.goal_tolerance:
            self._stop_command()
            if self.state == 'FORWARD':
                self.state = 'CUSP_STOP'
                self.cusp_started = time.monotonic()
                self._publish_status('CUSP_STOP')
            elif self.state == 'REVERSE':
                self.state = 'PARKED_STOP'
                self.cusp_started = time.monotonic()
                self._publish_status('PARKED_STOP')
            else:
                self.state = 'FINISHED'
                self._publish_status('FINISHED')
            return

        target = self.index
        accumulated = 0.0
        while target + 1 < len(path) and accumulated < self.lookahead:
            accumulated += math.hypot(path[target+1][0]-path[target][0],
                                      path[target+1][1]-path[target][1])
            target += 1
        dx, dy = path[target][0]-x, path[target][1]-y
        local_y = -math.sin(yaw)*dx + math.cos(yaw)*dy
        distance2 = max(dx*dx + dy*dy, 1e-4)
        steering = math.atan2(2.0*self.wheel_base*local_y, distance2)
        steering = max(-self.max_steering, min(self.max_steering, steering))
        speed = (-self.reverse_speed if self.state == 'REVERSE'
                 else self.forward_speed)
        command = Twist()
        command.linear.x = speed
        command.angular.z = speed / self.wheel_base * math.tan(steering)
        self.cmd_pub.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = PreviewPathFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop_command()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
