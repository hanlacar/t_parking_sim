#!/usr/bin/env python3
"""Republish /mcu/odom (real or virtual) as the standard /odom + TF.

This is the ONE place in the package that owns /odom and the
odom->base_footprint transform, for both the real vehicle and the
sensorless RViz test:

    real:    T870_MCU bridge_node.py -> /mcu/odom -> this adapter -> /odom
    virtual: virtual_mcu_odom.py     -> /mcu/odom -> this adapter -> /odom

hanlacar/T870_MCU's own bridge_node.py (config/t870_mcu.yaml:
pub_topic_odom: "/mcu/odom", odom_frame: "odom", base_frame: "base_link",
publish_tf: false) publishes /mcu/odom with header.frame_id="odom" and
child_frame_id="base_link", and does not publish any TF itself -- by that
repo's own design, a separate wheel_odom node is meant to own
odom->base_footprint, with the URDF/robot_state_publisher owning the fixed
base_footprint->base_link beneath it. This adapter IS that missing piece
for the parking stack: it relabels child_frame_id from "base_link" to
"base_footprint" (the numeric pose/twist/covariance are not touched --
bridge_node.py's dead-reckoning is already expressed in a frame called
"odom", so no rotation or translation is applied, only the frame name),
and republishes both /odom and odom->base_footprint from the exact same
pose and timestamp so they can never disagree.

It is intentionally passive: it emits exactly once per received /mcu/odom
message and never re-publishes stale data on a timer. If input goes
stale beyond timeout_sec it stops publishing (not "publishes zero") and
logs a throttled warning -- downstream readiness checks are expected to
treat a stopped /odom the same as no odom at all.
"""

import time

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class McuOdomAdapter(Node):
    def __init__(self):
        super().__init__('mcu_odom_adapter')
        self.declare_parameter('input_topic', '/mcu/odom')
        self.declare_parameter('output_topic', '/odom')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('timeout_sec', 0.5)
        self.declare_parameter('expected_input_frame', 'odom')

        self.input_topic = str(self.get_parameter('input_topic').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.timeout_sec = float(self.get_parameter('timeout_sec').value)
        self.expected_input_frame = str(
            self.get_parameter('expected_input_frame').value)
        if self.timeout_sec <= 0.0:
            raise ValueError('timeout_sec must be > 0')

        self.odom_pub = self.create_publisher(Odometry, self.output_topic, 10)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None
        self.last_msg_at = None
        self._stale_warned = False
        self._frame_warned = False

        self.create_subscription(
            Odometry, self.input_topic, self._odom_cb, 10)
        self.create_timer(0.2, self._watchdog)

        self.get_logger().info(
            f'mcu_odom_adapter: {self.input_topic} -> {self.output_topic} '
            f'(header.frame_id={self.odom_frame}, '
            f'child_frame_id={self.base_frame}); '
            f'{"also publishing" if self.publish_tf else "NOT publishing"} '
            f'{self.odom_frame}->{self.base_frame} TF')

    def _odom_cb(self, msg: Odometry) -> None:
        self.last_msg_at = time.monotonic()
        self._stale_warned = False

        if msg.header.frame_id and msg.header.frame_id != self.expected_input_frame:
            if not self._frame_warned:
                self._frame_warned = True
                self.get_logger().warning(
                    f'{self.input_topic}.header.frame_id='
                    f'{msg.header.frame_id!r}, expected '
                    f'{self.expected_input_frame!r}; republishing pose '
                    'unchanged (no coordinate transform is applied -- fix '
                    'the source if this is not actually the odom frame)',
                    throttle_duration_sec=5.0)
        else:
            self._frame_warned = False

        # Pose, twist, and covariance are carried through byte-for-byte;
        # only the frame names and this node's own stamp differ.
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.odom_frame
        out.child_frame_id = self.base_frame
        out.pose = msg.pose
        out.twist = msg.twist
        self.odom_pub.publish(out)

        if self.tf_broadcaster is not None:
            transform = TransformStamped()
            transform.header.stamp = out.header.stamp
            transform.header.frame_id = self.odom_frame
            transform.child_frame_id = self.base_frame
            transform.transform.translation.x = out.pose.pose.position.x
            transform.transform.translation.y = out.pose.pose.position.y
            transform.transform.translation.z = out.pose.pose.position.z
            transform.transform.rotation = out.pose.pose.orientation
            self.tf_broadcaster.sendTransform(transform)

    def _watchdog(self) -> None:
        if self.last_msg_at is None:
            return
        age = time.monotonic() - self.last_msg_at
        if age > self.timeout_sec and not self._stale_warned:
            self._stale_warned = True
            self.get_logger().warning(
                f'{self.input_topic} has not been received for '
                f'{age:.2f}s (timeout {self.timeout_sec:.2f}s); '
                f'{self.output_topic} and {self.odom_frame}->'
                f'{self.base_frame} are no longer being republished '
                '(stale data is never repeated)',
                throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = McuOdomAdapter()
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
