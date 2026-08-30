#!/usr/bin/env python3
"""Drive a Reeds-Shepp path one direction-segment (cusp-to-cusp) at a time,
stopping and confirming zero velocity before every direction change.

This generalizes the pattern already used by
`AutoTParking._execute_segmented_path` / `_wait_until_stopped` /
`_rear_scan_state` in auto_t_parking.py (and the equivalent in
auto_parallel_parking.py) into a standalone, reusable driver for the new
dynamic-mode flow, built on the same `FollowPath` action /
`t_parking_sim::DirectionLockedRPP` controller and the same
`/t_parking/active_segment` (Int32MultiArray: [segment_number, direction,
first_pose, last_pose]) contract those controllers already expect.

NOTE ON SCOPE: `auto_t_parking.py`'s and `auto_parallel_parking.py`'s own
`_execute_segmented_path` implementations are intentionally left untouched
by this module (not replaced in place) -- they are tightly coupled to each
node's own instance state (segment monitors, wheel-inside tracking, rear-scan
diagnostics) and re-wiring them was judged too high-risk for this pass given
the "existing fixed-slot regression must not break" requirement. This module
is what new dynamic-mode driving code should use going forward; folding the
two legacy executors onto it is flagged as follow-up work (see final report).
"""

from dataclasses import dataclass
import math
import threading
from typing import Callable, List, Optional, Sequence, Tuple

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Path
from rclpy.action import ActionClient
from std_msgs.msg import Int32MultiArray

import parking_geometry as pg
import parking_path_validator as pv
from parking_candidate_planner import pose2d_to_stamped, wait_future

Pose2D = Tuple[float, float, float]


@dataclass(frozen=True)
class DirectionSegment:
    first_index: int
    last_index: int
    direction: int  # +1 forward, -1 reverse
    length: float


def split_into_direction_segments(
        poses: Sequence[Pose2D],
        min_segment_length: float = 0.03) -> List[DirectionSegment]:
    """Split a path into cusp-to-cusp runs, using the same sign convention
    as parking_path_validator.direction_signs (dot of displacement with the
    *previous* pose's heading)."""
    if len(poses) < 2:
        return []
    signs = pv.direction_signs(poses)
    segments: List[DirectionSegment] = []
    seg_start = 0
    seg_direction = 0
    seg_length = 0.0
    for i in range(1, len(poses)):
        x0, y0, _ = poses[i - 1]
        x1, y1, _ = poses[i]
        step = math.hypot(x1 - x0, y1 - y0)
        sign = signs[i]
        if sign == 0:
            continue
        if seg_direction == 0:
            seg_direction = sign
        if sign != seg_direction:
            segments.append(DirectionSegment(
                seg_start, i - 1, seg_direction, seg_length))
            seg_start = i - 1
            seg_direction = sign
            seg_length = 0.0
        seg_length += step
    segments.append(DirectionSegment(
        seg_start, len(poses) - 1, seg_direction or 1, seg_length))
    return [s for s in segments if s.length >= min_segment_length or len(segments) == 1]


@dataclass
class ExecutionResult:
    success: bool
    reason: Optional[str] = None
    segments_completed: int = 0


class ExecutionManager:
    """Sends one FollowPath goal per direction-segment, in order, stopping
    and confirming before every cusp.

    Caller-supplied hooks keep this ROS/ambient-state-agnostic:
      - `stop_confirm_fn(timeout_sec) -> bool`: block until the vehicle is
        physically stopped (e.g. N consecutive near-zero /odom samples,
        matching `_wait_until_stopped`), or timeout.
      - `pre_segment_safety_fn(direction) -> (ok, reason)`: called before
        each segment (e.g. rear-LiDAR sector check before reversing,
        matching `_rear_scan_state`); returning not-ok aborts execution.
      - `abort_check_fn() -> bool`: polled between goals; returning True
        aborts execution immediately (external stop/estop).
    """

    def __init__(self, node, action_name: str = '/follow_path',
                 callback_group=None) -> None:
        self.node = node
        self.follow_client = ActionClient(
            node, FollowPath, action_name, callback_group=callback_group)
        self.segment_state_pub = node.create_publisher(
            Int32MultiArray, '/t_parking/active_segment', 10)

    def wait_for_server(self, timeout_sec: float = 5.0) -> bool:
        return self.follow_client.wait_for_server(timeout_sec=timeout_sec)

    def execute(self,
                poses: Sequence[Pose2D],
                frame_id: str,
                forward_controller_id: str,
                reverse_controller_id: str,
                final_goal_checker_id: str,
                cusp_goal_checker_id: str,
                progress_checker_id: str,
                stop_confirm_fn: Callable[[float], bool],
                pre_segment_safety_fn: Optional[Callable[[int], Tuple[bool, str]]] = None,
                abort_check_fn: Optional[Callable[[], bool]] = None,
                cusp_stop_timeout: float = 6.0,
                action_timeout: float = 30.0,
                stop_event: Optional[threading.Event] = None) -> ExecutionResult:
        segments = split_into_direction_segments(poses)
        if not segments:
            return ExecutionResult(False, 'path has no motion segments')

        self.node.get_logger().info(
            f'[EXECUTION_MANAGER] {len(segments)} segment(s), '
            f'{max(0, len(segments) - 1)} cusp(s)')

        for run_number, segment in enumerate(segments, start=1):
            if abort_check_fn is not None and abort_check_fn():
                return ExecutionResult(False, 'aborted', run_number - 1)

            direction = segment.direction
            if pre_segment_safety_fn is not None:
                ok, reason = pre_segment_safety_fn(direction)
                if not ok:
                    return ExecutionResult(
                        False, f'pre-segment safety check failed: {reason}',
                        run_number - 1)

            segment_poses = poses[segment.first_index:segment.last_index + 1]
            path_msg = self._to_path_msg(segment_poses, frame_id)
            controller_id = (
                forward_controller_id if direction > 0 else reverse_controller_id)
            goal_checker_id = (
                final_goal_checker_id if run_number == len(segments)
                else cusp_goal_checker_id)

            segment_state = Int32MultiArray()
            segment_state.data = [
                run_number - 1, direction, segment.first_index, segment.last_index]
            self.segment_state_pub.publish(segment_state)

            self.node.get_logger().info(
                f'[EXECUTION_MANAGER] segment {run_number}/{len(segments)}: '
                f'direction={"REVERSE" if direction < 0 else "FORWARD"} '
                f'controller_id={controller_id} length={segment.length:.3f}m')

            success = self._run_follow_path(
                path_msg, controller_id, goal_checker_id, progress_checker_id,
                action_timeout, stop_event)
            if not success:
                return ExecutionResult(
                    False, f'FollowPath failed on segment {run_number}',
                    run_number - 1)

            if run_number < len(segments):
                self.node.get_logger().info(
                    '[EXECUTION_MANAGER] cusp reached; waiting for stop...')
                if not stop_confirm_fn(cusp_stop_timeout):
                    return ExecutionResult(
                        False, 'vehicle did not settle at cusp before '
                        'reversing -- refusing to switch direction while moving',
                        run_number)

        return ExecutionResult(True, segments_completed=len(segments))

    def _run_follow_path(self, path_msg: Path, controller_id: str,
                          goal_checker_id: str, progress_checker_id: str,
                          action_timeout: float,
                          stop_event: Optional[threading.Event]) -> bool:
        goal = FollowPath.Goal()
        goal.path = path_msg
        goal.controller_id = controller_id
        goal.goal_checker_id = goal_checker_id
        goal.progress_checker_id = progress_checker_id
        send_future = self.follow_client.send_goal_async(goal)
        goal_handle = wait_future(send_future, 5.0, stop_event)
        if goal_handle is None or not goal_handle.accepted:
            self.node.get_logger().error(
                '[EXECUTION_MANAGER] FollowPath goal not accepted')
            return False
        result_future = goal_handle.get_result_async()
        wrapped = wait_future(result_future, action_timeout, stop_event)
        if wrapped is None:
            self.node.get_logger().error(
                '[EXECUTION_MANAGER] FollowPath result timed out/aborted')
            return False
        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.node.get_logger().error(
                f'[EXECUTION_MANAGER] FollowPath non-success status={wrapped.status}')
            return False
        return True

    @staticmethod
    def _to_path_msg(poses: Sequence[Pose2D], frame_id: str) -> Path:
        path = Path()
        path.header.frame_id = frame_id
        stamp = None
        out: List[PoseStamped] = []
        for pose in poses:
            out.append(pose2d_to_stamped(pose, frame_id, stamp=path.header.stamp))
        path.poses = out
        return path


def rear_sector_clear(scan, sector_deg: float, stop_distance: float,
                       max_age_sec: float, scan_age_sec: float) -> Tuple[bool, float, str]:
    """Same rear-safety-sector check as auto_t_parking.py's _rear_scan_state,
    factored out so parking_safety_monitor.py and any new reverse-segment
    caller share one implementation."""
    if scan is None:
        return False, math.inf, 'no rear scan received'
    if scan_age_sec > max_age_sec:
        return False, math.inf, f'rear scan is stale (age={scan_age_sec:.2f}s)'
    sector = math.radians(sector_deg)
    distances = []
    finite_inf_count = 0
    total_in_sector = 0
    for index, value in enumerate(scan.ranges):
        angle = scan.angle_min + index * scan.angle_increment
        if abs(pg.normalize_angle(angle)) > sector:
            continue
        total_in_sector += 1
        if math.isinf(value) and value > 0.0:
            finite_inf_count += 1
            continue
        if math.isfinite(value) and scan.range_min <= value <= scan.range_max:
            distances.append(float(value))
    if distances:
        nearest = min(distances)
        if nearest <= stop_distance:
            return False, nearest, f'obstacle at {nearest:.2f}m within rear sector'
        return True, nearest, 'clear'
    if total_in_sector and finite_inf_count == total_in_sector:
        return True, float(scan.range_max), 'clear to range_max'
    return False, math.inf, 'rear sector has no valid range'
