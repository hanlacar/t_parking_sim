#!/usr/bin/env python3
"""Sample multiple candidate approach/goal poses for a confirmed FREE slot
(spec §8/§9). Pure Python (x, y, yaw) tuples in, so it is usable both by the
new dynamic pipeline and by unit tests, with no ROS message dependency.

One `TrackedSlot` (the tracker's confirmed slot, in map frame) becomes many
`GoalCandidate`s by varying:
  - approach distance / lateral offset from the slot centerline
  - approach yaw
  - target parking depth inside the slot
  - forward/lateral shift of the final center pose
  - forward vs. reverse entry
  - cusp budget (how many direction changes the candidate path is allowed)

`parking_candidate_planner.py` turns each candidate into a Nav2 path request;
`parking_path_validator.py` scores/filters the results; the caller picks the
best surviving one (or moves on to the next FREE slot -- see §9's last line).
"""

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

import parking_geometry as pg

Pose2D = Tuple[float, float, float]  # (x, y, yaw), rear-axle-referenced


@dataclass(frozen=True)
class TrackedSlot:
    """ROS-free mirror of t_parking_sim/msg/ParkingSlot, one confirmed slot."""

    slot_id: str
    center_x: float
    center_y: float
    yaw: float  # long-axis direction
    width: float
    depth: float
    slot_type: str
    occupancy_state: str
    confidence: float
    frame_id: str = 'map'


@dataclass(frozen=True)
class GoalCandidate:
    candidate_id: str
    slot_id: str
    slot_type: str
    approach_pose: Pose2D
    staging_pose: Pose2D
    final_pose: Pose2D
    entry_direction: str  # 'forward' | 'reverse'
    cusp_budget: int
    approach_lateral_offset: float
    approach_distance: float
    target_depth: float
    center_shift: float


def _pose_along_axis(origin_x: float, origin_y: float, axis_yaw: float,
                      along: float, lateral: float, yaw: float) -> Pose2D:
    cos_y, sin_y = math.cos(axis_yaw), math.sin(axis_yaw)
    x = origin_x + along * cos_y - lateral * sin_y
    y = origin_y + along * sin_y + lateral * cos_y
    return (x, y, yaw)


def generate_candidates(
        slot: TrackedSlot,
        geom: pg.VehicleGeometry,
        clearance: pg.ClearanceConfig,
        approach_distance_candidates: Sequence[float] = (1.2, 1.6, 2.0),
        lateral_offset_candidates: Sequence[float] = (-0.15, 0.0, 0.15),
        target_depth_candidates: Sequence[float] = (0.0,),
        center_shift_candidates: Sequence[float] = (-0.1, 0.0, 0.1),
        cusp_budgets: Sequence[int] = (1, 2, 3),
        prefer_reverse_entry: bool = True) -> List[GoalCandidate]:
    """Sample GoalCandidates for a FREE slot.

    `target_depth_candidates` are offsets (m) applied to the geometrically
    centered parking depth (0.0 = centered in the slot depth-wise, positive
    = further toward the back wall) -- both T-park and parallel share this
    knob, since both need to leave rear/front clearance from the slot ends.
    """
    if slot.occupancy_state != pg.FREE:
        raise ValueError(
            f'refusing to generate goals for a non-FREE slot ({slot.slot_id}: '
            f'{slot.occupancy_state}) -- only fully confirmed FREE slots may '
            'be planned into')

    candidates: List[GoalCandidate] = []
    axis_yaw = slot.yaw  # slot's long (depth) axis
    directions = (['reverse', 'forward'] if prefer_reverse_entry
                  else ['forward', 'reverse'])

    idx = 0
    for depth_offset in target_depth_candidates:
        # Centered final pose sits at the slot's depth-center, biased by
        # depth_offset, leaving front/rear clearance on both sides of the
        # vehicle footprint (rear-axle referenced, so the footprint extends
        # from -rear_overhang to wheel_base+front_overhang around final_pose).
        usable_depth = slot.depth - clearance.front_clearance - clearance.rear_clearance
        max_offset = max(0.0, (usable_depth - geom.length) / 2.0)
        clamped_offset = max(-max_offset, min(max_offset, depth_offset))
        final_along = clamped_offset
        final_yaw = axis_yaw if slot.slot_type != pg.T_PARK else axis_yaw

        for lateral_shift in center_shift_candidates:
            max_lateral = max(0.0, (slot.width - geom.width) / 2.0)
            clamped_lateral = max(-max_lateral, min(max_lateral, lateral_shift))
            final_pose = _pose_along_axis(
                slot.center_x, slot.center_y, axis_yaw,
                final_along, clamped_lateral, final_yaw)

            for direction in directions:
                # Entry axis: for a reverse entry the vehicle backs in along
                # +axis_yaw (i.e. faces -axis_yaw while reversing); for a
                # forward entry it drives straight in facing +axis_yaw.
                entry_facing = (
                    pg.normalize_angle(axis_yaw + math.pi)
                    if direction == 'reverse' else axis_yaw)

                for approach_distance in approach_distance_candidates:
                    for lateral_offset in lateral_offset_candidates:
                        staging_along = -(slot.depth / 2.0 + approach_distance * 0.5)
                        approach_along = -(slot.depth / 2.0 + approach_distance)
                        staging_pose = _pose_along_axis(
                            slot.center_x, slot.center_y, axis_yaw,
                            staging_along, lateral_offset, entry_facing)
                        approach_pose = _pose_along_axis(
                            slot.center_x, slot.center_y, axis_yaw,
                            approach_along, lateral_offset, entry_facing)

                        for cusp_budget in cusp_budgets:
                            idx += 1
                            candidates.append(GoalCandidate(
                                candidate_id=f'{slot.slot_id}_c{idx}',
                                slot_id=slot.slot_id,
                                slot_type=slot.slot_type,
                                approach_pose=approach_pose,
                                staging_pose=staging_pose,
                                final_pose=final_pose,
                                entry_direction=direction,
                                cusp_budget=cusp_budget,
                                approach_lateral_offset=lateral_offset,
                                approach_distance=approach_distance,
                                target_depth=clamped_offset,
                                center_shift=clamped_lateral,
                            ))
    return candidates
