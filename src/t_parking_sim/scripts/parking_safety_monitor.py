#!/usr/bin/env python3
"""Watch for the failure conditions in spec §10 while a parking path is
executing, and trip an emergency stop through the existing, already-wired
MCU stop chain when one occurs.

This node never publishes `/lidar_stop` directly. The project's real MCU
contract (confirmed by reading cmd_vel_to_lidar_cmd.py) is:
`/t_parking/emergency_stop_request` (std_msgs/Bool) -> cmd_vel_to_lidar_cmd.py
-> `/lidar_stop` (std_msgs/Bool) = True + zeroed `/lidar_drive`/`/lidar_wheel`.
So this monitor only ever publishes onto `/t_parking/emergency_stop_request`,
reusing that existing bridge instead of adding a second `/lidar_stop`
publisher (there is no `/estop_lock` anywhere in this repo).

Tripped-until-cleared, never-auto-resume: once tripped, this node keeps
asserting the stop request. It only *stops* asserting once the triggering
condition itself is gone AND an explicit `/parking/safety_reset` (Bool=True)
is received -- actually resuming motion (re-validating the slot, re-planning
from the current pose) is deliberately left to the execution layer, not this
node, per "장애물이 제거되었다고 즉시 출발하지 말고 슬롯을 다시 검증한 뒤
현재 위치에서 경로를 재생성해라."

Monitored conditions (spec §10):
  - front/rear LiDAR data timeout
  - TF (map->base_frame) / odom timeout
  - the actively-targeted slot flips to BLOCKED (fed via /parking/active_slot_id)
  - a new obstacle appears on the active path's swept footprint
    (fed via /parking/active_path)
  - sustained steering-command saturation at the +/-27deg limit
    (best-effort "MCU response anomaly" signal -- no MCU acknowledgement/
    telemetry topic exists in this repo yet, only the feedforward
    /lidar_drive+/lidar_wheel+/lidar_stop contract, so genuine MCU-side fault
    reporting is out of scope until such a topic exists; documented as a
    known gap in the final report)
  - /lidar_drive or /lidar_wheel going stale while armed (heartbeat loss)
"""

import time
from typing import Optional, Tuple

from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    qos_profile_sensor_data,
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Int32, String
import tf2_ros

import parking_geometry as pg
import parking_path_validator as pv
from t_parking_sim.msg import ParkingSlotArray


class ParkingSafetyMonitor(Node):

    def __init__(self) -> None:
        super().__init__('parking_safety_monitor')
        self._declare_parameters()
        self._read_parameters()
        self.vehicle_geom = pg.load_vehicle_geometry(self)

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched_qos = QoSProfile(
            depth=5, reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST)

        self.estop_pub = self.create_publisher(
            Bool, '/t_parking/emergency_stop_request', 10)
        self.status_pub = self.create_publisher(String, '/parking/safety_status', 10)

        self.map_msg: Optional[OccupancyGrid] = None
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, latched_qos)
        self.front_scan: Optional[LaserScan] = None
        self.front_scan_time = 0.0
        # /scan and /scan_rear are bridged from legacy simulator with SENSOR_DATA
        # (best-effort) QoS (config/bridge.yaml); a default-QoS (reliable)
        # subscriber would fail to match and silently receive nothing.
        self.create_subscription(
            LaserScan, self.front_scan_topic, self._front_scan_cb,
            qos_profile_sensor_data)
        self.rear_scan: Optional[LaserScan] = None
        self.rear_scan_time = 0.0
        self.create_subscription(
            LaserScan, self.rear_scan_topic, self._rear_scan_cb,
            qos_profile_sensor_data)
        self.odom_time = 0.0
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)

        self.tracked_slots: dict = {}
        self.create_subscription(
            ParkingSlotArray, '/parking/slots', self._slots_cb, latched_qos)
        self.active_slot_id: Optional[str] = None
        self.create_subscription(
            String, '/parking/active_slot_id', self._active_slot_cb, 10)

        self.active_path: Optional[Path] = None
        self.create_subscription(
            Path, '/parking/active_path', self._active_path_cb, latched_qos)

        self.last_wheel_deg = 0
        self.wheel_saturated_since: Optional[float] = None
        self.last_lidar_drive_time = 0.0
        self.last_lidar_wheel_time = 0.0
        self.armed = False
        self.create_subscription(Int32, '/lidar_wheel', self._wheel_cb, 10)
        self.create_subscription(Float32, '/lidar_drive', self._drive_cb, 10)
        self.create_subscription(Bool, '/parking/safety_armed', self._armed_cb, 10)
        self.create_subscription(Bool, '/parking/safety_reset', self._reset_cb, 10)

        self.tripped = False
        self.trip_reason = ''
        self.create_timer(self.check_period_sec, self._check)

        self.get_logger().info(
            '[SAFETY_MONITOR] watching scan/TF/odom timeouts, active-slot '
            'BLOCKED transitions, swept-path obstacles, steering saturation, '
            'and lidar_drive/lidar_wheel heartbeat; trips via '
            '/t_parking/emergency_stop_request')

    def _declare_parameters(self) -> None:
        pg.declare_vehicle_spec_parameters(self)
        defaults = {
            'base_frame': 'base_link',
            'map_frame': 'map',
            'front_scan_topic': '/scan',
            'rear_scan_topic': '/scan_rear',
            'scan_timeout_sec': 1.0,
            'tf_timeout_sec': 1.0,
            'odom_timeout_sec': 1.0,
            'steering_saturation_deg': 27.0,
            'steering_saturation_sustain_sec': 2.0,
            'mcu_heartbeat_timeout_sec': 1.0,
            'check_period_sec': 0.1,
            'occupied_threshold': 65,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _read_parameters(self) -> None:
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base_frame = str(g('base_frame'))
        self.map_frame = str(g('map_frame'))
        self.front_scan_topic = str(g('front_scan_topic'))
        self.rear_scan_topic = str(g('rear_scan_topic'))
        self.scan_timeout_sec = float(g('scan_timeout_sec'))
        self.tf_timeout_sec = float(g('tf_timeout_sec'))
        self.odom_timeout_sec = float(g('odom_timeout_sec'))
        self.steering_saturation_deg = float(g('steering_saturation_deg'))
        self.steering_saturation_sustain_sec = float(
            g('steering_saturation_sustain_sec'))
        self.mcu_heartbeat_timeout_sec = float(g('mcu_heartbeat_timeout_sec'))
        self.check_period_sec = float(g('check_period_sec'))
        self.occupied_threshold = int(g('occupied_threshold'))

    # -- subscriptions --------------------------------------------------

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg

    def _front_scan_cb(self, msg: LaserScan) -> None:
        self.front_scan = msg
        self.front_scan_time = time.monotonic()

    def _rear_scan_cb(self, msg: LaserScan) -> None:
        self.rear_scan = msg
        self.rear_scan_time = time.monotonic()

    def _odom_cb(self, msg: Odometry) -> None:
        self.odom_time = time.monotonic()

    def _slots_cb(self, msg: ParkingSlotArray) -> None:
        self.tracked_slots = {slot.slot_id: slot for slot in msg.slots}

    def _active_slot_cb(self, msg: String) -> None:
        self.active_slot_id = msg.data or None

    def _active_path_cb(self, msg: Path) -> None:
        self.active_path = msg

    def _wheel_cb(self, msg: Int32) -> None:
        self.last_wheel_deg = int(msg.data)
        self.last_lidar_wheel_time = time.monotonic()
        if abs(self.last_wheel_deg) >= int(self.steering_saturation_deg):
            if self.wheel_saturated_since is None:
                self.wheel_saturated_since = time.monotonic()
        else:
            self.wheel_saturated_since = None

    def _drive_cb(self, msg) -> None:
        self.last_lidar_drive_time = time.monotonic()

    def _armed_cb(self, msg: Bool) -> None:
        self.armed = bool(msg.data)
        if self.armed:
            self.get_logger().info('[SAFETY_MONITOR] armed for active execution')
        else:
            self.get_logger().info('[SAFETY_MONITOR] disarmed (no active execution)')

    def _reset_cb(self, msg: Bool) -> None:
        if not bool(msg.data):
            return
        if not self.tripped:
            return
        ok, reason = self._evaluate()
        if ok:
            self.tripped = False
            self.trip_reason = ''
            self._publish_stop(False)
            self.get_logger().info('[SAFETY_MONITOR] reset accepted, no active trigger')
        else:
            self.get_logger().warning(
                f'[SAFETY_MONITOR] reset refused, still tripped: {reason}')

    # -- evaluation -------------------------------------------------

    def _evaluate(self) -> Tuple[bool, str]:
        """Returns (ok, reason). ok=False means a trip condition is active."""
        now = time.monotonic()

        if self.front_scan is None or now - self.front_scan_time > self.scan_timeout_sec:
            return False, 'front LiDAR timeout'
        if self.rear_scan is None or now - self.rear_scan_time > self.scan_timeout_sec:
            return False, 'rear LiDAR timeout'
        if self.odom_time == 0.0 or now - self.odom_time > self.odom_timeout_sec:
            return False, 'odometry timeout'

        try:
            self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time(),
                timeout=Duration(seconds=0.02))
        except tf2_ros.TransformException:
            return False, 'TF (map->base_frame) lookup failed'

        if self.active_slot_id is not None:
            slot = self.tracked_slots.get(self.active_slot_id)
            if slot is not None and slot.occupancy_state == pg.BLOCKED:
                return False, f'active slot {self.active_slot_id} is now BLOCKED'

        if self.active_path is not None and self.armed:
            collision = self._check_path_collision()
            if collision is not None:
                return False, f'new obstacle on active path at pose {collision}'

        if (self.wheel_saturated_since is not None
                and now - self.wheel_saturated_since
                > self.steering_saturation_sustain_sec):
            return False, (
                f'steering command sustained at saturation '
                f'({self.last_wheel_deg}deg) for over '
                f'{self.steering_saturation_sustain_sec:.1f}s')

        if self.armed:
            if now - self.last_lidar_drive_time > self.mcu_heartbeat_timeout_sec:
                return False, '/lidar_drive heartbeat lost while armed'
            if now - self.last_lidar_wheel_time > self.mcu_heartbeat_timeout_sec:
                return False, '/lidar_wheel heartbeat lost while armed'

        return True, ''

    def _check_path_collision(self) -> Optional[int]:
        if self.map_msg is None or self.active_path is None:
            return None
        poses = pv.nav2_path_to_poses2d(self.active_path)
        info = self.map_msg.info

        def is_occupied(x: float, y: float) -> bool:
            idx = pg.grid_index(x, y, info.origin.position.x, info.origin.position.y,
                                 info.resolution, info.width, info.height)
            if idx is None:
                return False
            value = pg.grid_value(self.map_msg.data, info.width, idx[0], idx[1])
            return pg.grid_cell_state(value, self.occupied_threshold) == pg.BLOCKED

        return pg.swept_footprint_collision(poses, self.vehicle_geom, is_occupied)

    # -- main loop ----------------------------------------------------

    def _check(self) -> None:
        ok, reason = self._evaluate()
        if not ok and not self.tripped:
            self.tripped = True
            self.trip_reason = reason
            self._publish_stop(True)
            self.get_logger().error(f'[SAFETY_MONITOR] TRIPPED: {reason}')
        elif not ok and self.tripped and reason != self.trip_reason:
            self.trip_reason = reason
            self.get_logger().error(f'[SAFETY_MONITOR] still tripped: {reason}')

        status = String()
        status.data = (
            f'tripped={self.tripped} reason="{self.trip_reason}" armed={self.armed}')
        self.status_pub.publish(status)

    def _publish_stop(self, value: bool) -> None:
        msg = Bool()
        msg.data = value
        self.estop_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ParkingSafetyMonitor()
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
