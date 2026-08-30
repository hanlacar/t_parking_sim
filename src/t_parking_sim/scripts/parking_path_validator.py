#!/usr/bin/env python3
"""Validate and score planned paths against the §9 candidate-selection
criteria. Pure-Python core (`validate_and_score`, `select_best`) so it is
unit-testable without constructing real nav_msgs/Path messages; a thin
`nav2_path_to_poses2d` adapter is provided for the ROS-facing callers.

Hard rejects (never scored, discarded immediately, per §9):
  - any footprint collision along the swept path
  - required steering angle exceeding `geom.max_steering_deg`
  - curvature tighter than `1 / geom.min_turning_radius`
  - cusp count exceeding `max_allowed_cusps`

Surviving candidates are scored (higher is better) from: obstacle clearance,
cusp count, forward/backward transitions, reverse distance, total length,
slot-entrance clearance, and final-pose error -- matching spec §9 items 1-10
(max curvature / max steering are enforced as hard rejects rather than score
terms, since a candidate that needs more than the vehicle can physically do
is not merely "worse", it is invalid).
"""

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple

import parking_geometry as pg

Pose2D = Tuple[float, float, float]


@dataclass
class PathMetrics:
    total_length: float
    forward_length: float
    reverse_length: float
    cusp_count: int
    direction_changes: int
    max_curvature: float
    max_required_steering_deg: float
    min_clearance: float
    entrance_clearance: float
    final_position_error: float
    final_yaw_error: float


@dataclass
class ScoredPath:
    candidate_id: str
    poses: List[Pose2D]
    metrics: PathMetrics
    score: float
    rejected: bool
    rejection_reason: Optional[str] = None


def direction_signs(poses: Sequence[Pose2D]) -> List[int]:
    """+1/-1/0 per consecutive pose pair, using the dot product of the
    displacement with the *previous* heading (matches _analyze_path in
    auto_t_parking.py / auto_parallel_parking.py)."""
    signs = [0]
    for i in range(1, len(poses)):
        x0, y0, yaw0 = poses[i - 1]
        x1, y1, _ = poses[i]
        dx, dy = x1 - x0, y1 - y0
        dot = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        if abs(dot) < 1e-4:
            signs.append(0)
        else:
            signs.append(1 if dot > 0 else -1)
    return signs


def analyze_path(poses: Sequence[Pose2D],
                  final_pose: Pose2D) -> PathMetrics:
    if len(poses) < 2:
        return PathMetrics(0, 0, 0, 0, 0, 0, 0, math.inf, math.inf,
                            math.inf, math.inf)

    signs = direction_signs(poses)
    forward_length = reverse_length = 0.0
    cusp_count = 0
    direction_changes = 0
    last_nonzero = 0
    for i in range(1, len(poses)):
        x0, y0, _ = poses[i - 1]
        x1, y1, _ = poses[i]
        step = math.hypot(x1 - x0, y1 - y0)
        if signs[i] > 0:
            forward_length += step
        elif signs[i] < 0:
            reverse_length += step
        if signs[i] != 0:
            if last_nonzero != 0 and signs[i] != last_nonzero:
                cusp_count += 1
                direction_changes += 1
            last_nonzero = signs[i]

    max_curvature = pg.max_curvature_of_path(poses)
    # max_required_steering_deg needs the vehicle's wheel_base, which this
    # function does not take (kept geometry-agnostic) -- validate_and_score
    # fills in the real value right after calling this.

    fx, fy, fyaw = final_pose
    lx, ly, lyaw = poses[-1]
    final_position_error = math.hypot(fx - lx, fy - ly)
    final_yaw_error = abs(pg.normalize_angle(fyaw - lyaw))

    return PathMetrics(
        total_length=forward_length + reverse_length,
        forward_length=forward_length,
        reverse_length=reverse_length,
        cusp_count=cusp_count,
        direction_changes=direction_changes,
        max_curvature=max_curvature,
        max_required_steering_deg=0.0,
        min_clearance=math.inf,
        entrance_clearance=math.inf,
        final_position_error=final_position_error,
        final_yaw_error=final_yaw_error,
    )


def validate_and_score(
        candidate_id: str,
        poses: Sequence[Pose2D],
        final_pose: Pose2D,
        geom: pg.VehicleGeometry,
        is_occupied: Callable[[float, float], bool],
        obstacle_points: Sequence[Tuple[float, float]] = (),
        obstacle_margin: float = 0.15,
        max_allowed_cusps: int = 3,
        entrance_zone: Optional[Sequence[Tuple[float, float]]] = None,
        weights: Optional[dict] = None) -> ScoredPath:
    """Hard-reject or score one planned path. `is_occupied(x, y) -> bool`
    should consult both the costmap/occupancy grid and raw LiDAR obstacle
    points (per §7's "LiDAR에서 내부 장애물이 재확인되지 않음" requirement).
    """
    poses = list(poses)
    if len(poses) < 2:
        return ScoredPath(candidate_id, poses,
                           PathMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, math.inf, math.inf),
                           score=-math.inf, rejected=True,
                           rejection_reason='path_too_short')

    collision_idx = pg.swept_footprint_collision(
        poses, geom, is_occupied, margin=obstacle_margin)
    if collision_idx is not None:
        metrics = analyze_path(poses, final_pose)
        return ScoredPath(candidate_id, poses, metrics, score=-math.inf,
                           rejected=True,
                           rejection_reason=f'collision_at_pose_{collision_idx}')

    metrics = analyze_path(poses, final_pose)
    required_steering = pg.required_steering_deg(
        metrics.max_curvature, geom.wheel_base)
    metrics.max_required_steering_deg = required_steering
    if required_steering > geom.max_steering_deg + 1e-6:
        return ScoredPath(candidate_id, poses, metrics, score=-math.inf,
                           rejected=True,
                           rejection_reason=(
                               f'steering {required_steering:.1f}deg exceeds '
                               f'max {geom.max_steering_deg:.1f}deg'))

    min_radius = geom.min_turning_radius
    if metrics.max_curvature > (1.0 / min_radius) + 1e-6:
        return ScoredPath(candidate_id, poses, metrics, score=-math.inf,
                           rejected=True,
                           rejection_reason=(
                               f'curvature {metrics.max_curvature:.3f} exceeds '
                               f'1/R_min ({1.0 / min_radius:.3f})'))

    if metrics.cusp_count > max_allowed_cusps:
        return ScoredPath(candidate_id, poses, metrics, score=-math.inf,
                           rejected=True,
                           rejection_reason=(
                               f'{metrics.cusp_count} cusps exceeds '
                               f'max_allowed_cusps={max_allowed_cusps}'))

    metrics.min_clearance = pg.minimum_clearance(
        poses[-1], geom, obstacle_points, margin=0.0)
    for pose in poses:
        c = pg.minimum_clearance(pose, geom, obstacle_points, margin=0.0)
        metrics.min_clearance = min(metrics.min_clearance, c)

    if entrance_zone is not None:
        entrance_hits = [
            p for p in obstacle_points if pg.point_in_rectangle(p, entrance_zone)]
        metrics.entrance_clearance = (
            math.inf if not entrance_hits else min(
                math.hypot(pose[0] - p[0], pose[1] - p[1])
                for pose in poses for p in entrance_hits))
    else:
        metrics.entrance_clearance = math.inf

    score = _score(metrics, weights or {})
    return ScoredPath(candidate_id, poses, metrics, score=score, rejected=False)


def _score(metrics: PathMetrics, weights: dict) -> float:
    w = {
        'clearance': 3.0,
        'cusp': -2.0,
        'direction_changes': -1.0,
        'reverse_length': -0.5,
        'total_length': -0.3,
        'entrance_clearance': 1.0,
        'final_position_error': -5.0,
        'final_yaw_error': -2.0,
    }
    w.update(weights)
    clearance_term = min(metrics.min_clearance, 2.0)  # cap: don't reward
    entrance_term = min(metrics.entrance_clearance, 2.0) if math.isfinite(
        metrics.entrance_clearance) else 2.0
    return (
        w['clearance'] * clearance_term
        + w['cusp'] * metrics.cusp_count
        + w['direction_changes'] * metrics.direction_changes
        + w['reverse_length'] * metrics.reverse_length
        + w['total_length'] * metrics.total_length
        + w['entrance_clearance'] * entrance_term
        + w['final_position_error'] * metrics.final_position_error
        + w['final_yaw_error'] * metrics.final_yaw_error
    )


def select_best(scored: Sequence[ScoredPath]) -> Optional[ScoredPath]:
    survivors = [s for s in scored if not s.rejected]
    if not survivors:
        return None
    return max(survivors, key=lambda s: s.score)


# ---------------------------------------------------------------------------
# ROS-facing adapter (kept separate so the functions above stay pure/testable)
# ---------------------------------------------------------------------------


def nav2_path_to_poses2d(path) -> List[Pose2D]:
    """Convert a nav_msgs/Path into the plain (x, y, yaw) list used above."""
    poses: List[Pose2D] = []
    for stamped in path.poses:
        yaw = pg.yaw_from_quaternion(stamped.pose.orientation)
        poses.append((stamped.pose.position.x, stamped.pose.position.y, yaw))
    return poses
