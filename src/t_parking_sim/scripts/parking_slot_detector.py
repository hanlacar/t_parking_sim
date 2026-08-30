#!/usr/bin/env python3
"""Detect candidate parking slots by tracking the corridor boundary as the
vehicle drives past it, using /scan, /scan_rear, /map, /odom and TF.

This node only *proposes* candidates (§5 steps 1-8 of the spec): it does not
decide anything is finally FREE on its own -- that multi-frame confirmation
is `parking_slot_tracker.py`'s job. Raw candidates are only emitted once a
gap has been observed opening and then closing (i.e. the vehicle has driven
past the whole thing), never from a single frame.

Algorithm summary (see also the design notes in
/home/qor/.claude/plans/noble-wandering-liskov.md):

1. For each side (left/right) and each of the front/rear LiDARs, take the
   minimum range within a fixed angular sector pointing to that side, and
   track a rolling-median "wall baseline" distance.
2. When the side range jumps `gap_open_margin` above baseline, a candidate
   opens; while open, its along-track extent (from /odom-derived arclength)
   and boundary points (in map frame, via TF) accumulate.
3. A brief re-close (e.g. a cone gap or a LiDAR dropout) within
   `cluster_merge_gap` of along-track distance does not end the candidate --
   it keeps accumulating. Only a close that stays closed longer than that is
   treated as the candidate ending.
4. On close, candidates shorter than `min_gap_length` or observed for less
   than `min_gap_observation_time` are discarded as noise (cone gaps, brief
   dropouts), not published.
5. Surviving candidates get a geometric slot rectangle (center/yaw/width/
   depth), a T/PARALLEL/ANGLED/UNKNOWN guess from the along-track-extent vs.
   recess-depth aspect ratio (cross-checked against
   parking_geometry.classify_slot_type), and an initial occupancy_state from
   independently checking the entrance/interior/inner-boundary sub-zones
   against /map (with raw LiDAR points as a second, independent check).
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from geometry_msgs.msg import Point as PointMsg
from geometry_msgs.msg import Vector3
from nav_msgs.msg import OccupancyGrid, Odometry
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
from std_msgs.msg import ColorRGBA, Header
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray

import parking_geometry as pg
from t_parking_sim.msg import ParkingSlot, ParkingSlotArray


@dataclass
class _OpenCandidate:
    side: str  # 'left' | 'right'
    start_arclength: float
    start_time: float
    last_seen_arclength: float
    last_seen_time: float
    boundary_points: List[Tuple[float, float]] = field(default_factory=list)
    vehicle_track: List[Tuple[float, float, float]] = field(default_factory=list)
    max_recess: float = 0.0
    baseline_at_open: float = 0.0
    closed_since_arclength: Optional[float] = None


class ParkingSlotDetector(Node):

    def __init__(self) -> None:
        super().__init__('parking_slot_detector')
        self._declare_parameters()
        self._read_parameters()

        self.vehicle_geom = pg.load_vehicle_geometry(self)
        self.clearance = pg.load_clearance_config(self)

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        transient_qos = QoSProfile(
            depth=5,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
        )
        self.raw_pub = self.create_publisher(
            ParkingSlotArray, '/parking/slot_candidates_raw', transient_qos)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/parking/detector_markers', 10)

        self.map_msg: Optional[OccupancyGrid] = None
        self.create_subscription(
            OccupancyGrid, '/map', self._map_callback,
            QoSProfile(depth=1, reliability=QoSReliabilityPolicy.RELIABLE,
                       durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))

        self.front_scan: Optional[LaserScan] = None
        self.rear_scan: Optional[LaserScan] = None
        # /scan and /scan_rear are bridged from legacy simulator with SENSOR_DATA
        # (best-effort) QoS (config/bridge.yaml); a default-QoS (reliable)
        # subscriber would fail to match and silently receive nothing.
        self.create_subscription(
            LaserScan, self.front_scan_topic, self._front_scan_callback,
            qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, self.rear_scan_topic, self._rear_scan_callback,
            qos_profile_sensor_data)

        self.last_odom_xy: Optional[Tuple[float, float]] = None
        self.travelled_distance = 0.0
        self.create_subscription(Odometry, '/odom', self._odom_callback, 10)

        self.baseline: Dict[str, List[float]] = {'left': [], 'right': []}
        self.open_candidates: Dict[str, Optional[_OpenCandidate]] = {
            'left': None, 'right': None}
        self._raw_slot_counter = 0

        self.create_timer(0.2, self._process_tick)

        self.get_logger().info(
            '[SLOT_DETECTOR] tracking corridor boundaries on '
            f'{self.front_scan_topic} + {self.rear_scan_topic}, '
            f'sector=+/-{self.side_sector_half_width_deg:.0f}deg, '
            f'gap_open_margin={self.gap_open_margin:.2f}m, '
            f'min_gap_length={self.min_gap_length:.2f}m')

    # -- parameters ---------------------------------------------------

    def _declare_parameters(self) -> None:
        pg.declare_vehicle_spec_parameters(self)
        defaults = {
            'base_frame': 'base_link',
            'map_frame': 'map',
            'front_scan_topic': '/scan',
            'rear_scan_topic': '/scan_rear',
            'side_sector_half_width_deg': 20.0,
            'baseline_window_size': 30,
            'gap_open_margin': 0.35,
            'gap_close_margin': 0.15,
            'min_gap_length': 0.9,
            'min_gap_observation_time': 0.5,
            'cluster_merge_gap': 0.4,
            'max_valid_range': 8.0,
            'occupied_threshold': 65,
            'unknown_ratio_threshold': 0.4,
            'obstacle_ratio_threshold': 0.12,
            't_depth_min': 1.0,
            'parallel_length_min': 1.2,
            'scan_timeout_sec': 1.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _read_parameters(self) -> None:
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.base_frame = str(g('base_frame'))
        self.map_frame = str(g('map_frame'))
        self.front_scan_topic = str(g('front_scan_topic'))
        self.rear_scan_topic = str(g('rear_scan_topic'))
        self.side_sector_half_width_deg = float(g('side_sector_half_width_deg'))
        self.baseline_window_size = int(g('baseline_window_size'))
        self.gap_open_margin = float(g('gap_open_margin'))
        self.gap_close_margin = float(g('gap_close_margin'))
        self.min_gap_length = float(g('min_gap_length'))
        self.min_gap_observation_time = float(g('min_gap_observation_time'))
        self.cluster_merge_gap = float(g('cluster_merge_gap'))
        self.max_valid_range = float(g('max_valid_range'))
        self.occupied_threshold = int(g('occupied_threshold'))
        self.unknown_ratio_threshold = float(g('unknown_ratio_threshold'))
        self.obstacle_ratio_threshold = float(g('obstacle_ratio_threshold'))
        self.t_depth_min = float(g('t_depth_min'))
        self.parallel_length_min = float(g('parallel_length_min'))
        self.scan_timeout_sec = float(g('scan_timeout_sec'))

    # -- subscriptions --------------------------------------------------

    def _map_callback(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg

    def _front_scan_callback(self, msg: LaserScan) -> None:
        self.front_scan = msg

    def _rear_scan_callback(self, msg: LaserScan) -> None:
        self.rear_scan = msg

    def _odom_callback(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if self.last_odom_xy is not None:
            self.travelled_distance += math.hypot(
                x - self.last_odom_xy[0], y - self.last_odom_xy[1])
        self.last_odom_xy = (x, y)

    # -- pose helper ------------------------------------------------

    def _current_map_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            transform = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time(),
                timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException:
            return None
        yaw = pg.yaw_from_quaternion(transform.transform.rotation)
        return (transform.transform.translation.x,
                transform.transform.translation.y, yaw)

    # -- sector range extraction -----------------------------------

    @staticmethod
    def _sector_min_range(scan: LaserScan, center_deg: float,
                           half_width_deg: float,
                           max_valid_range: float) -> Optional[float]:
        """Minimum valid range within +/-half_width_deg of center_deg,
        wrap-safe via parking_geometry.normalize_angle so a sector that
        straddles +/-pi (e.g. centered near +/-180deg) still works."""
        center = math.radians(center_deg)
        half = math.radians(half_width_deg)
        best = None
        n = len(scan.ranges)
        for i in range(n):
            angle_i = scan.angle_min + i * scan.angle_increment
            diff = pg.normalize_angle(angle_i - center)
            if abs(diff) > half:
                continue
            r = scan.ranges[i]
            if not math.isfinite(r) or r <= scan.range_min:
                continue
            r = min(r, max_valid_range)
            if best is None or r < best:
                best = r
        return best

    def _side_range(self, side: str) -> Optional[Tuple[float, float]]:
        """Returns (range, angle_center_deg_used) for the given side, fusing
        front and rear LiDAR (min of whichever sees the side clearly)."""
        center_deg = 90.0 if side == 'left' else -90.0
        candidates = []
        now = self.get_clock().now()
        for scan, topic in ((self.front_scan, self.front_scan_topic),
                             (self.rear_scan, self.rear_scan_topic)):
            if scan is None:
                continue
            stamp = Time.from_msg(scan.header.stamp)
            age = (now - stamp).nanoseconds / 1e9
            if age > self.scan_timeout_sec:
                continue
            r = self._sector_min_range(
                scan, center_deg, self.side_sector_half_width_deg,
                self.max_valid_range)
            if r is not None:
                candidates.append(r)
        if not candidates:
            return None
        return min(candidates), center_deg

    def _peek_baseline(self, side: str, fallback: float) -> float:
        """Current wall-distance baseline (median of learned history),
        without mutating it. Falls back to `fallback` (the live reading)
        before any history exists."""
        history = self.baseline[side]
        if not history:
            return fallback
        sorted_history = sorted(history)
        return sorted_history[len(sorted_history) // 2]

    def _learn_baseline(self, side: str, value: float) -> None:
        """Feed one confirmed *non-gap* reading into the rolling baseline.

        Deliberately NOT called while a candidate is open for this side --
        otherwise the in-gap (recessed) readings themselves would pull the
        median baseline up toward the gap's own distance, making the gap
        look like it is "closing" on its own even though the vehicle is
        still driving past open space (baseline drift bug found and fixed
        during synthetic-data integration testing).
        """
        history = self.baseline[side]
        history.append(value)
        if len(history) > self.baseline_window_size:
            history.pop(0)

    # -- main loop ----------------------------------------------------

    def _process_tick(self) -> None:
        pose = self._current_map_pose()
        if pose is None:
            return
        now_sec = self.get_clock().now().nanoseconds / 1e9
        for side in ('left', 'right'):
            self._process_side(side, pose, now_sec)

    def _process_side(self, side: str, pose: Tuple[float, float, float],
                       now_sec: float) -> None:
        reading = self._side_range(side)
        open_candidate = self.open_candidates[side]
        if reading is None:
            # No fresh data: don't close on missing data alone (LiDAR
            # dropout tolerance), just skip this tick.
            return
        side_range, _ = reading
        clamped_range = min(side_range, self.max_valid_range)
        baseline = self._peek_baseline(side, clamped_range)

        sign = 1.0 if side == 'left' else -1.0
        boundary_point = self._boundary_point(pose, side_range, sign)

        recess = side_range - baseline
        gap_open = recess > self.gap_open_margin
        gap_closed_now = recess < self.gap_close_margin

        if open_candidate is None:
            if not gap_open:
                # Only learn the wall reference from confirmed non-gap
                # readings; see _learn_baseline's docstring.
                self._learn_baseline(side, clamped_range)
            if gap_open:
                self.open_candidates[side] = _OpenCandidate(
                    side=side,
                    start_arclength=self.travelled_distance,
                    start_time=now_sec,
                    last_seen_arclength=self.travelled_distance,
                    last_seen_time=now_sec,
                    boundary_points=[boundary_point],
                    vehicle_track=[pose],
                    max_recess=recess,
                    baseline_at_open=baseline,
                )
                self._publish_open_marker(side, boundary_point)
            return

        # A candidate is already open for this side.
        if not gap_closed_now:
            open_candidate.last_seen_arclength = self.travelled_distance
            open_candidate.last_seen_time = now_sec
            open_candidate.boundary_points.append(boundary_point)
            open_candidate.vehicle_track.append(pose)
            open_candidate.max_recess = max(open_candidate.max_recess, recess)
            open_candidate.closed_since_arclength = None
            self._publish_open_marker(side, boundary_point)
            return

        # Gap looks closed on this sample -- but don't finalize immediately;
        # tolerate a short re-open (cone gap / dropout) within
        # cluster_merge_gap of along-track distance.
        if open_candidate.closed_since_arclength is None:
            open_candidate.closed_since_arclength = self.travelled_distance
            return

        reopened_gap = self.travelled_distance - open_candidate.closed_since_arclength
        if reopened_gap <= self.cluster_merge_gap:
            return  # still inside the merge window, keep waiting

        # Truly closed: finalize.
        self.open_candidates[side] = None
        self._finalize_candidate(open_candidate)

    def _boundary_point(self, pose: Tuple[float, float, float],
                         side_range: float, sign: float) -> Tuple[float, float]:
        x, y, yaw = pose
        # Perpendicular-left/right ray from the vehicle, in map frame.
        ray_yaw = yaw + sign * (math.pi / 2.0)
        return (x + side_range * math.cos(ray_yaw),
                y + side_range * math.sin(ray_yaw))

    # -- finalization ---------------------------------------------------

    def _finalize_candidate(self, candidate: _OpenCandidate) -> None:
        length = candidate.last_seen_arclength - candidate.start_arclength
        duration = candidate.last_seen_time - candidate.start_time
        if length < self.min_gap_length or duration < self.min_gap_observation_time:
            self.get_logger().debug(
                '[SLOT_DETECTOR] discarded %s candidate: length=%.2fm '
                'duration=%.2fs (below min_gap_length/min_gap_observation_time)'
                % (candidate.side, length, duration))
            return

        travel_yaws = [p[2] for p in candidate.vehicle_track]
        travel_yaw = math.atan2(
            sum(math.sin(a) for a in travel_yaws) / len(travel_yaws),
            sum(math.cos(a) for a in travel_yaws) / len(travel_yaws))

        start_xy = candidate.vehicle_track[0][:2]
        end_xy = candidate.vehicle_track[-1][:2]
        along_center = ((start_xy[0] + end_xy[0]) / 2.0,
                        (start_xy[1] + end_xy[1]) / 2.0)
        recess_depth = max(candidate.max_recess, 0.0)
        sign = 1.0 if candidate.side == 'left' else -1.0
        lateral_offset = candidate.baseline_at_open + recess_depth / 2.0
        ray_yaw = travel_yaw + sign * (math.pi / 2.0)
        center_x = along_center[0] + lateral_offset * math.cos(ray_yaw)
        center_y = along_center[1] + lateral_offset * math.sin(ray_yaw)

        slot_type, long_axis_yaw, width, depth = self._classify(
            length, recess_depth, travel_yaw, sign)

        obstacle_ratio, occupancy_state, min_clearance = self._check_occupancy(
            center_x, center_y, long_axis_yaw, width, depth,
            candidate.boundary_points)

        confidence = self._initial_confidence(length, duration, obstacle_ratio)

        self._raw_slot_counter += 1
        slot_id = f'raw_{candidate.side}_{self._raw_slot_counter}'
        slot = ParkingSlot()
        slot.slot_id = slot_id
        slot.center_x = center_x
        slot.center_y = center_y
        slot.yaw = long_axis_yaw
        slot.width = width
        slot.depth = depth
        slot.slot_type = slot_type
        slot.occupancy_state = occupancy_state
        slot.confidence = confidence
        slot.obstacle_ratio = obstacle_ratio
        slot.minimum_clearance = min_clearance
        slot.timestamp = self.get_clock().now().to_msg()
        slot.frame_id = self.map_frame

        array = ParkingSlotArray()
        array.header = Header()
        array.header.stamp = slot.timestamp
        array.header.frame_id = self.map_frame
        array.slots = [slot]
        self.raw_pub.publish(array)
        self._publish_closed_marker(slot)

        self.get_logger().info(
            '[SLOT_DETECTOR] raw candidate %s: type=%s occupancy=%s '
            'center=(%.2f, %.2f) yaw=%.1fdeg w=%.2fm d=%.2fm '
            'confidence=%.2f obstacle_ratio=%.2f'
            % (slot_id, slot_type, occupancy_state, center_x, center_y,
               math.degrees(long_axis_yaw), width, depth, confidence,
               obstacle_ratio))

    def _classify(self, along_track_length: float, recess_depth: float,
                   travel_yaw: float, sign: float
                   ) -> Tuple[str, float, float, float]:
        """Decide slot orientation from the aspect ratio of what was
        observed, then cross-check with parking_geometry.classify_slot_type.
        """
        t_park_score = recess_depth if recess_depth >= self.t_depth_min else 0.0
        parallel_score = (along_track_length
                           if along_track_length >= self.parallel_length_min
                           and recess_depth < self.t_depth_min else 0.0)

        if t_park_score > 0.0 and t_park_score >= parallel_score:
            long_axis_yaw = pg.normalize_angle(travel_yaw + sign * math.pi / 2.0)
            width = along_track_length
            depth = recess_depth
            guess = pg.T_PARK
        elif parallel_score > 0.0:
            long_axis_yaw = travel_yaw
            width = recess_depth
            depth = along_track_length
            guess = pg.PARALLEL_PARK
        else:
            long_axis_yaw = travel_yaw
            width = recess_depth
            depth = along_track_length
            guess = pg.ANGLED

        confirmed = pg.classify_slot_type(
            travel_yaw, long_axis_yaw, confidence=1.0,
            parallel_tolerance_deg=self.get_parameter(
                'parallel_angle_tolerance_deg').value,
            t_tolerance_deg=self.get_parameter(
                't_park_angle_tolerance_deg').value,
            min_confidence=self.get_parameter(
                'classification_min_confidence').value)
        slot_type = confirmed if confirmed != pg.TYPE_UNKNOWN else guess
        return slot_type, long_axis_yaw, max(width, 0.05), max(depth, 0.05)

    def _check_occupancy(self, center_x: float, center_y: float, yaw: float,
                          width: float, depth: float,
                          boundary_points: List[Tuple[float, float]]
                          ) -> Tuple[float, str, float]:
        if self.map_msg is None:
            return 1.0, pg.OCCUPANCY_UNKNOWN, 0.0

        entrance, interior, inner = pg.split_slot_into_zones(
            center_x, center_y, yaw, width, depth)
        info = self.map_msg.info
        totals = [0, 0, 0]  # free, occupied, unknown
        for zone in (entrance, interior, inner):
            free, occupied, unknown, _ = pg.evaluate_rectangle_occupancy(
                zone, info.origin.position.x, info.origin.position.y,
                info.resolution, info.width, info.height, self.map_msg.data,
                self.occupied_threshold)
            totals[0] += free
            totals[1] += occupied
            totals[2] += unknown
        total = sum(totals) or 1
        obstacle_ratio = totals[1] / total
        unknown_ratio = totals[2] / total

        # Cross-check with the raw LiDAR boundary points captured while the
        # gap was open: any of them landing inside the interior/inner zone
        # is independent evidence of an obstacle the map might not have yet.
        full_corners = pg.rectangle_from_slot(center_x, center_y, yaw, width, depth)
        lidar_hits = sum(
            1 for p in boundary_points if pg.point_in_rectangle(p, full_corners))
        if lidar_hits > 0:
            obstacle_ratio = max(obstacle_ratio, 0.5)

        if unknown_ratio > self.unknown_ratio_threshold:
            occupancy_state = pg.OCCUPANCY_UNKNOWN
        elif obstacle_ratio > self.obstacle_ratio_threshold:
            occupancy_state = pg.BLOCKED
        else:
            occupancy_state = pg.FREE

        min_clearance = pg.minimum_clearance(
            (center_x, center_y, yaw), self.vehicle_geom, boundary_points)
        return obstacle_ratio, occupancy_state, min_clearance

    @staticmethod
    def _initial_confidence(length: float, duration: float,
                             obstacle_ratio: float) -> float:
        length_score = min(1.0, length / 1.5)
        duration_score = min(1.0, duration / 1.5)
        clarity_score = max(0.0, 1.0 - obstacle_ratio)
        return max(0.0, min(1.0, length_score * 0.4 + duration_score * 0.3
                             + clarity_score * 0.3))

    # -- RViz -----------------------------------------------------------

    def _publish_open_marker(self, side: str, point: Tuple[float, float]) -> None:
        marker = Marker()
        marker.header.frame_id = self.map_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'detecting_candidate'
        marker.id = 0 if side == 'left' else 1
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position = PointMsg(x=point[0], y=point[1], z=0.1)
        marker.pose.orientation.w = 1.0
        marker.scale = Vector3(x=0.15, y=0.15, z=0.15)
        marker.color = ColorRGBA(r=1.0, g=0.85, b=0.0, a=0.9)  # yellow: in-progress
        marker.lifetime = Duration(seconds=1.0).to_msg()
        self.marker_pub.publish(MarkerArray(markers=[marker]))

    def _publish_closed_marker(self, slot: ParkingSlot) -> None:
        marker = Marker()
        marker.header.frame_id = self.map_frame
        marker.header.stamp = slot.timestamp
        marker.ns = 'raw_candidate_closed'
        marker.id = self._raw_slot_counter
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position = PointMsg(x=slot.center_x, y=slot.center_y, z=0.05)
        half_yaw = slot.yaw / 2.0
        marker.pose.orientation.z = math.sin(half_yaw)
        marker.pose.orientation.w = math.cos(half_yaw)
        marker.scale = Vector3(x=slot.depth, y=slot.width, z=0.05)
        marker.color = ColorRGBA(r=0.6, g=0.6, b=1.0, a=0.35)  # light blue: raw candidate
        marker.lifetime = Duration(seconds=10.0).to_msg()
        self.marker_pub.publish(MarkerArray(markers=[marker]))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ParkingSlotDetector()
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
