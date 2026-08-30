#!/usr/bin/env python3
"""Fuse raw per-pass slot candidates (from parking_slot_detector.py) across
multiple observations into confidence-scored, map-frame-fixed tracked slots.

Responsible for spec §5 steps 9-10 and the "don't confirm FREE from one
frame" rule: a track is only promoted to FREE after `min_confirmations`
agreeing observations with low obstacle_ratio; BLOCKED can be set faster
(safety bias -- prefer to under-trust a slot rather than over-trust it), and
a track with insufficient/ambiguous evidence stays UNKNOWN indefinitely
rather than defaulting to FREE.

Publishes the full tracked set (any occupancy_state) on `/parking/slots`
(latched) -- downstream planning code (parking_goal_generator.py) is
responsible for filtering to `occupancy_state == FREE` before planning into
one, matching "최종 확정된 공간만 주차 플래너에 전달".
"""

from dataclasses import dataclass, field
import math
from typing import List, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

import parking_geometry as pg
from t_parking_sim.msg import ParkingSlot, ParkingSlotArray


@dataclass
class _Track:
    track_id: str
    center_x: float
    center_y: float
    yaw: float
    width: float
    depth: float
    slot_type: str
    frame_id: str
    confirmations: int = 1
    mismatches: int = 0
    confidence: float = 0.0
    obstacle_ratio: float = 0.0
    minimum_clearance: float = math.inf
    occupancy_state: str = pg.OCCUPANCY_UNKNOWN
    last_seen_stamp: object = None
    history: List[str] = field(default_factory=list)


class ParkingSlotTracker(Node):

    def __init__(self) -> None:
        super().__init__('parking_slot_tracker')
        self._declare_parameters()
        self._read_parameters()

        latched_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(
            ParkingSlotArray, '/parking/slot_candidates_raw',
            self._raw_callback, latched_qos)
        self.slots_pub = self.create_publisher(
            ParkingSlotArray, '/parking/slots', latched_qos)
        self.marker_pub = self.create_publisher(
            MarkerArray, '/parking/tracker_markers', 10)

        self.tracks: List[_Track] = []
        self._track_counter = 0

        self.create_timer(0.5, self._publish_tracks)

        self.get_logger().info(
            '[SLOT_TRACKER] merge_distance=%.2fm min_confirmations=%d '
            'free_confidence_threshold=%.2f'
            % (self.merge_distance, self.min_confirmations,
               self.free_confidence_threshold))

    def _declare_parameters(self) -> None:
        defaults = {
            'merge_distance': 0.6,
            'merge_yaw_tolerance_deg': 30.0,
            'min_confirmations': 3,
            'free_confidence_threshold': 0.65,
            'obstacle_ratio_threshold': 0.12,
            'unknown_streak_limit': 6,
            'confidence_gain': 0.22,
            'confidence_decay': 0.30,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _read_parameters(self) -> None:
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.merge_distance = float(g('merge_distance'))
        self.merge_yaw_tolerance_deg = float(g('merge_yaw_tolerance_deg'))
        self.min_confirmations = int(g('min_confirmations'))
        self.free_confidence_threshold = float(g('free_confidence_threshold'))
        self.obstacle_ratio_threshold = float(g('obstacle_ratio_threshold'))
        self.unknown_streak_limit = int(g('unknown_streak_limit'))
        self.confidence_gain = float(g('confidence_gain'))
        self.confidence_decay = float(g('confidence_decay'))

    # -- association -----------------------------------------------

    def _find_matching_track(self, slot: ParkingSlot) -> Optional[_Track]:
        best = None
        best_dist = self.merge_distance
        for track in self.tracks:
            dist = math.hypot(slot.center_x - track.center_x,
                               slot.center_y - track.center_y)
            if dist > best_dist:
                continue
            yaw_diff = abs(pg.normalize_angle(slot.yaw - track.yaw))
            yaw_diff = min(yaw_diff, math.pi - yaw_diff)  # axis undirected
            if math.degrees(yaw_diff) > self.merge_yaw_tolerance_deg:
                continue
            best = track
            best_dist = dist
        return best

    def _raw_callback(self, msg: ParkingSlotArray) -> None:
        for slot in msg.slots:
            self._integrate(slot)

    def _integrate(self, slot: ParkingSlot) -> None:
        track = self._find_matching_track(slot)
        if track is None:
            self._track_counter += 1
            track = _Track(
                track_id=f'slot_{self._track_counter}',
                center_x=slot.center_x, center_y=slot.center_y,
                yaw=slot.yaw, width=slot.width, depth=slot.depth,
                slot_type=slot.slot_type, frame_id=slot.frame_id or 'map',
                confidence=slot.confidence,
                obstacle_ratio=slot.obstacle_ratio,
                minimum_clearance=slot.minimum_clearance)
            track.history.append(slot.occupancy_state)
            self._update_occupancy(track)
            self.tracks.append(track)
            self.get_logger().info(
                '[SLOT_TRACKER] new track %s at (%.2f, %.2f) type=%s'
                % (track.track_id, track.center_x, track.center_y,
                   track.slot_type))
            return

        # Running-average refinement of geometry (slot coordinates stay
        # fixed in the frame they were first observed in -- map -- we are
        # only refining the estimate, never re-deriving it relative to the
        # vehicle's current pose).
        n = track.confirmations
        track.center_x = (track.center_x * n + slot.center_x) / (n + 1)
        track.center_y = (track.center_y * n + slot.center_y) / (n + 1)
        track.width = (track.width * n + slot.width) / (n + 1)
        track.depth = (track.depth * n + slot.depth) / (n + 1)
        track.obstacle_ratio = (track.obstacle_ratio * n + slot.obstacle_ratio) / (n + 1)
        track.minimum_clearance = min(track.minimum_clearance, slot.minimum_clearance)
        track.confirmations += 1
        if slot.slot_type != pg.TYPE_UNKNOWN:
            track.slot_type = slot.slot_type
        track.history.append(slot.occupancy_state)
        if len(track.history) > 20:
            track.history.pop(0)
        self._update_occupancy(track)

    def _update_occupancy(self, track: _Track) -> None:
        """FREE requires several agreeing low-obstacle observations;
        BLOCKED can be set from fewer (safety-biased); otherwise UNKNOWN."""
        recent = track.history[-self.unknown_streak_limit:]
        blocked_votes = recent.count(pg.BLOCKED)
        free_votes = recent.count(pg.FREE)

        if blocked_votes > 0 or track.obstacle_ratio > self.obstacle_ratio_threshold:
            track.confidence = min(1.0, track.confidence + self.confidence_gain)
            track.occupancy_state = pg.BLOCKED
            return

        if (track.confirmations >= self.min_confirmations
                and free_votes >= self.min_confirmations
                and track.obstacle_ratio <= self.obstacle_ratio_threshold):
            track.confidence = min(1.0, track.confidence + self.confidence_gain)
            if track.confidence >= self.free_confidence_threshold:
                track.occupancy_state = pg.FREE
                return

        track.occupancy_state = pg.OCCUPANCY_UNKNOWN

    # -- publish ----------------------------------------------------

    def _publish_tracks(self) -> None:
        if not self.tracks:
            return
        stamp = self.get_clock().now().to_msg()
        array = ParkingSlotArray()
        array.header = Header()
        array.header.stamp = stamp
        array.header.frame_id = 'map'
        for track in self.tracks:
            slot = ParkingSlot()
            slot.slot_id = track.track_id
            slot.center_x = track.center_x
            slot.center_y = track.center_y
            slot.yaw = track.yaw
            slot.width = track.width
            slot.depth = track.depth
            slot.slot_type = track.slot_type
            slot.occupancy_state = track.occupancy_state
            slot.confidence = track.confidence
            slot.obstacle_ratio = track.obstacle_ratio
            slot.minimum_clearance = (
                0.0 if math.isinf(track.minimum_clearance)
                else track.minimum_clearance)
            slot.timestamp = stamp
            slot.frame_id = track.frame_id
            array.slots.append(slot)
        self.slots_pub.publish(array)
        self._publish_markers(array)

    def _publish_markers(self, array: ParkingSlotArray) -> None:
        colors = {
            pg.FREE: ColorRGBA(r=0.15, g=0.9, b=0.2, a=0.5),
            pg.BLOCKED: ColorRGBA(r=0.9, g=0.15, b=0.15, a=0.5),
            pg.OCCUPANCY_UNKNOWN: ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.4),
        }
        ns_by_state = {
            pg.FREE: 'slot_free',
            pg.BLOCKED: 'slot_blocked',
            pg.OCCUPANCY_UNKNOWN: 'slot_unknown',
        }
        markers = []
        for i, slot in enumerate(array.slots):
            box = Marker()
            box.header.frame_id = slot.frame_id or 'map'
            box.header.stamp = array.header.stamp
            box.ns = ns_by_state[slot.occupancy_state]
            box.id = i
            box.type = Marker.CUBE
            box.action = Marker.ADD
            box.pose.position.x = slot.center_x
            box.pose.position.y = slot.center_y
            box.pose.position.z = 0.05
            half_yaw = slot.yaw / 2.0
            box.pose.orientation.z = math.sin(half_yaw)
            box.pose.orientation.w = math.cos(half_yaw)
            box.scale.x = slot.depth
            box.scale.y = slot.width
            box.scale.z = 0.05
            box.color = colors[slot.occupancy_state]
            markers.append(box)

            centerline = Marker()
            centerline.header = box.header
            centerline.ns = 'slot_centerline'
            centerline.id = i
            centerline.type = Marker.ARROW
            centerline.action = Marker.ADD
            centerline.pose = box.pose
            centerline.scale.x = max(slot.depth * 0.9, 0.2)
            centerline.scale.y = 0.05
            centerline.scale.z = 0.05
            centerline.color = ColorRGBA(r=0.1, g=0.6, b=1.0, a=0.9)
            markers.append(centerline)

            label = Marker()
            label.header = box.header
            label.ns = 'slot_label'
            label.id = i
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position.x = slot.center_x
            label.pose.position.y = slot.center_y
            label.pose.position.z = 0.4
            label.scale.z = 0.25
            label.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.9)
            label.text = (f'{slot.slot_id} {slot.slot_type} '
                          f'{slot.occupancy_state} c={slot.confidence:.2f}')
            markers.append(label)
        self.marker_pub.publish(MarkerArray(markers=markers))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ParkingSlotTracker()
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
