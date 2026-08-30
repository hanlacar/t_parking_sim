#!/usr/bin/env python3
"""Turn GoalCandidates into Nav2 ComputePathThroughPoses requests.

Reuses the exact planning API already used by auto_t_parking.py /
auto_parallel_parking.py (`nav2_msgs.action.ComputePathThroughPoses` against
`nav2_smac_planner::SmacPlannerHybrid`, `planner_id="GridBased"` by default)
-- this module does not add a second/duplicate planner, it only factors the
repeated action-client boilerplate out of the two node scripts so both the
legacy fixed-slot paths and the new dynamic pipeline share one implementation.

Intended for use from a worker thread while an executor spins the node in
another thread (the same architecture auto_t_parking.py already uses) --
`wait_future` blocks the calling thread without touching rclpy's executor.
"""

from dataclasses import dataclass
import math
import threading
import time
from typing import List, Optional, Tuple

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathThroughPoses
from nav_msgs.msg import Path
from rclpy.action import ActionClient

from parking_goal_generator import GoalCandidate


def wait_future(future, timeout: float, stop_event: Optional[threading.Event] = None):
    """Block the calling thread until `future` completes or times out.

    Does not spin anything itself -- the node's own executor (running on
    another thread, matching auto_t_parking.py's existing architecture) is
    what actually processes the action client callbacks.
    """
    done = threading.Event()

    def mark_done(completed_future):
        try:
            completed_future.exception()
        except Exception:
            pass
        done.set()

    future.add_done_callback(mark_done)
    deadline = time.monotonic() + timeout
    while not done.is_set():
        if (stop_event is not None and stop_event.is_set()) or time.monotonic() >= deadline:
            future.cancel()
            return None
        done.wait(min(0.05, max(0.0, deadline - time.monotonic())))
    try:
        return future.result()
    except Exception:
        return None


def pose2d_to_stamped(pose2d, frame_id: str, stamp) -> PoseStamped:
    x, y, yaw = pose2d
    msg = PoseStamped()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.pose.position.x = x
    msg.pose.position.y = y
    msg.pose.orientation.z = math.sin(yaw / 2.0)
    msg.pose.orientation.w = math.cos(yaw / 2.0)
    return msg


@dataclass
class PlannedCandidate:
    candidate: GoalCandidate
    path: Optional[Path]
    error: Optional[str] = None


class CandidatePlanner:
    """Thin, reusable wrapper around one ComputePathThroughPoses action client."""

    def __init__(self, node, action_name: str = '/compute_path_through_poses',
                 callback_group=None) -> None:
        self.node = node
        self.action_client = ActionClient(
            node, ComputePathThroughPoses, action_name,
            callback_group=callback_group)

    def wait_for_server(self, timeout_sec: float = 5.0) -> bool:
        return self.action_client.wait_for_server(timeout_sec=timeout_sec)

    def plan_one(self, waypoints: List[PoseStamped], planner_id: str,
                 action_timeout: float = 8.0,
                 start_pose: Optional[PoseStamped] = None,
                 stop_event: Optional[threading.Event] = None) -> Optional[Path]:
        goal = ComputePathThroughPoses.Goal()
        goal.goals = list(waypoints)
        goal.planner_id = planner_id
        goal.use_start = start_pose is not None
        if start_pose is not None:
            goal.start = start_pose

        send_future = self.action_client.send_goal_async(goal)
        goal_handle = wait_future(send_future, 5.0, stop_event)
        if goal_handle is None or not goal_handle.accepted:
            self.node.get_logger().warning(
                '[CANDIDATE_PLANNER] ComputePathThroughPoses goal not accepted')
            return None

        result_future = goal_handle.get_result_async()
        wrapped = wait_future(result_future, action_timeout, stop_event)
        if wrapped is None:
            self.node.get_logger().warning(
                '[CANDIDATE_PLANNER] ComputePathThroughPoses result timed out')
            return None
        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.node.get_logger().warning(
                f'[CANDIDATE_PLANNER] non-success status={wrapped.status}')
            return None
        result = wrapped.result
        if result.error_code != ComputePathThroughPoses.Result.NONE:
            self.node.get_logger().warning(
                f'[CANDIDATE_PLANNER] planner error={result.error_code}: '
                f'{result.error_msg}')
            return None
        if not result.path.poses:
            self.node.get_logger().warning(
                '[CANDIDATE_PLANNER] planner returned an empty path')
            return None
        return result.path

    def plan_candidates(
            self, candidates: List[GoalCandidate], planner_id: str,
            frame_id: str = 'map', action_timeout: float = 8.0,
            start_pose: Optional[PoseStamped] = None,
            stop_event: Optional[threading.Event] = None,
            max_candidates: Optional[int] = None
            ) -> List[PlannedCandidate]:
        """Plan every candidate (or up to `max_candidates`, first N), stopping
        early if `stop_event` is set. Failures are kept (with `error` set)
        rather than dropped, so callers/RViz can show why a candidate failed.
        """
        results: List[PlannedCandidate] = []
        stamp = self.node.get_clock().now().to_msg()
        for i, candidate in enumerate(candidates):
            if max_candidates is not None and i >= max_candidates:
                break
            if stop_event is not None and stop_event.is_set():
                break
            waypoints = [
                pose2d_to_stamped(candidate.staging_pose, frame_id, stamp),
                pose2d_to_stamped(candidate.final_pose, frame_id, stamp),
            ]
            path = self.plan_one(
                waypoints, planner_id, action_timeout=action_timeout,
                start_pose=start_pose, stop_event=stop_event)
            error = None if path is not None else 'planner_failed_or_rejected'
            results.append(PlannedCandidate(candidate=candidate, path=path, error=error))
        return results
