#!/usr/bin/env python3
"""Continuously publish the MCU vehicle mode used by parking."""

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class ParkingModePublisher(Node):
    def __init__(self):
        super().__init__('parking_mode_publisher')
        self.declare_parameter('mode', 'T_PARK')
        self.declare_parameter('publish_hz', 2.0)
        self.mode = str(self.get_parameter('mode').value)
        frequency = max(1.0, float(self.get_parameter('publish_hz').value))
        self.publisher = self.create_publisher(String, '/vehicle_mode', 10)
        self.timer = self.create_timer(1.0 / frequency, self.publish_mode)

    def publish_mode(self):
        message = String()
        message.data = self.mode
        self.publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = ParkingModePublisher()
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
