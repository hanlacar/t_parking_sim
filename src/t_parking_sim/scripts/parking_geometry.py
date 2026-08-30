#!/usr/bin/env python3
"""Shared, ROS-free vehicle-geometry and slot-geometry math.

Every collision check, footprint sweep, minimum-turning-radius constraint,
and T/parallel/angled classification used by the dynamic parking pipeline
(`parking_slot_detector.py`, `parking_slot_tracker.py`,
`parking_goal_generator.py`, `parking_candidate_planner.py`,
`parking_path_validator.py`) goes through this module so the math is defined
exactly once and is unit-testable without rclpy (see `test/test_parking_geometry.py`).

Reference frame convention (per the real-vehicle spec): the vehicle-local
frame origin is the **rear axle center**, x positive forward, y positive
left, matching the Ackermann bicycle model used everywhere else in this
package.  A vehicle pose is therefore always `(x, y, yaw)` of the rear axle
in the frame the caller is working in (usually `map`).
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]


# ---------------------------------------------------------------------------
# Vehicle geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VehicleGeometry:
    """Real, physical vehicle dimensions -- all parameterized, nothing hardcoded.

    length = front_overhang + wheel_base + rear_overhang (validated).
    """

    length: float
    width: float
    wheel_base: float
    front_overhang: float
    rear_overhang: float
    max_steering_deg: float

    def __post_init__(self) -> None:
        validate_geometry(self)

    @property
    def max_steering_rad(self) -> float:
        return math.radians(self.max_steering_deg)

    @property
    def min_turning_radius(self) -> float:
        return min_turning_radius(self.wheel_base, self.max_steering_rad)

    @property
    def half_width(self) -> float:
        return self.width / 2.0


def min_turning_radius(wheel_base: float, max_steering_rad: float) -> float:
    """R_min = wheel_base / tan(max_steering_angle).

    Ackermann bicycle model, steering measured at the equivalent single
    front wheel, reference point = rear axle center.
    """
    if wheel_base <= 0.0:
        raise ValueError('wheel_base must be > 0')
    if not (0.0 < max_steering_rad < math.pi / 2.0):
        raise ValueError('max_steering_rad must be in (0, pi/2)')
    return wheel_base / math.tan(max_steering_rad)


def validate_geometry(geom: VehicleGeometry, tolerance: float = 1e-3) -> None:
    """Raise ValueError if the geometry parameters are inconsistent.

    front_overhang + wheel_base + rear_overhang must equal length: the
    overhangs are measured from the front/rear axle to the corresponding
    bumper, so together with the wheelbase they must reconstruct the total
    vehicle length.
    """
    if geom.length <= 0.0 or geom.width <= 0.0:
        raise ValueError('vehicle length and width must be > 0')
    if geom.wheel_base <= 0.0:
        raise ValueError('wheel_base must be > 0')
    if geom.front_overhang < 0.0 or geom.rear_overhang < 0.0:
        raise ValueError('overhangs must be >= 0')
    if not (0.0 < geom.max_steering_deg < 90.0):
        raise ValueError('max_steering_deg must be in (0, 90)')
    reconstructed = geom.front_overhang + geom.wheel_base + geom.rear_overhang
    if abs(reconstructed - geom.length) > tolerance:
        raise ValueError(
            'front_overhang + wheel_base + rear_overhang '
            f'({reconstructed:.4f} m) does not match vehicle_length '
            f'({geom.length:.4f} m); front/rear overhang parameters are '
            'wrong or need re-measuring')


# ---------------------------------------------------------------------------
# Footprint geometry (rear-axle-referenced rectangle)
# ---------------------------------------------------------------------------


def footprint_corners(pose: Tuple[float, float, float],
                       geom: VehicleGeometry,
                       margin: float = 0.0) -> List[Point]:
    """Four corners of the vehicle rectangle in world/map frame.

    `pose` = (x, y, yaw) of the rear axle center. `margin` inflates the
    rectangle uniformly on all sides (e.g. obstacle_margin), and may be
    negative to shrink it.

    Corner order: rear-left, rear-right, front-right, front-left (CCW is
    not guaranteed -- callers doing polygon area/point-in-poly should not
    assume winding order beyond "a simple closed rectangle").
    """
    x, y, yaw = pose
    rear = -geom.rear_overhang - margin
    front = geom.wheel_base + geom.front_overhang + margin
    half_w = geom.half_width + margin
    local = [
        (rear, -half_w),
        (rear, half_w),
        (front, half_w),
        (front, -half_w),
    ]
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    return [
        (x + lx * cos_y - ly * sin_y, y + lx * sin_y + ly * cos_y)
        for lx, ly in local
    ]


def footprint_samples(pose: Tuple[float, float, float],
                       geom: VehicleGeometry,
                       resolution: float = 0.05,
                       margin: float = 0.0) -> List[Point]:
    """Dense grid of points covering the vehicle rectangle (world frame).

    Used for costmap/occupancy-grid collision sampling, where checking only
    the four corners can miss a thin obstacle poking into an edge.
    """
    x, y, yaw = pose
    rear = -geom.rear_overhang - margin
    front = geom.wheel_base + geom.front_overhang + margin
    half_w = geom.half_width + margin
    length = front - rear
    width = 2.0 * half_w
    nx = max(2, int(math.ceil(length / resolution)) + 1)
    ny = max(2, int(math.ceil(width / resolution)) + 1)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    points: List[Point] = []
    for i in range(nx):
        lx = rear + (length * i / (nx - 1) if nx > 1 else 0.0)
        for j in range(ny):
            ly = -half_w + (width * j / (ny - 1) if ny > 1 else 0.0)
            points.append((
                x + lx * cos_y - ly * sin_y,
                y + lx * sin_y + ly * cos_y,
            ))
    return points


def point_in_rectangle(point: Point, corners: Sequence[Point]) -> bool:
    """True if `point` lies inside the (possibly rotated) rectangle."""
    px, py = point
    inside = True
    n = len(corners)
    for i in range(n):
        x1, y1 = corners[i]
        x2, y2 = corners[(i + 1) % n]
        edge_x, edge_y = x2 - x1, y2 - y1
        # Cross product sign of edge x (point - v1); must be consistent
        # for a convex rectangle regardless of winding direction.
        cross = edge_x * (py - y1) - edge_y * (px - x1)
        if i == 0:
            sign = cross >= 0
        elif (cross >= 0) != sign:
            inside = False
            break
    return inside


def swept_footprint_collision(poses: Sequence[Tuple[float, float, float]],
                               geom: VehicleGeometry,
                               is_occupied,
                               margin: float = 0.0,
                               resolution: float = 0.05) -> Optional[int]:
    """Check every pose's footprint against an occupancy predicate.

    `is_occupied(x, y) -> bool` should consult the costmap/occupancy grid
    and/or raw LiDAR obstacle points. Returns the index of the first
    colliding pose, or None if the whole swept path is clear.
    """
    for idx, pose in enumerate(poses):
        for point in footprint_samples(pose, geom, resolution=resolution,
                                        margin=margin):
            if is_occupied(*point):
                return idx
    return None


def minimum_clearance(pose: Tuple[float, float, float],
                       geom: VehicleGeometry,
                       obstacle_points: Sequence[Point],
                       margin: float = 0.0) -> float:
    """Smallest distance from the footprint boundary to any obstacle point.

    Positive = clear, more negative = deeper penetration. Approximate:
    uses the distance from each obstacle point to the nearest footprint
    corner/edge sample rather than an exact polygon distance, which is
    sufficient for ranking/validating candidates.
    """
    if not obstacle_points:
        return math.inf
    corners = footprint_corners(pose, geom, margin=margin)
    best = math.inf
    for ox, oy in obstacle_points:
        if point_in_rectangle((ox, oy), corners):
            return -1e-6  # obstacle inside the footprint: treat as touching
        for cx, cy in corners:
            d = math.hypot(ox - cx, oy - cy)
            best = min(best, d)
    return best


# ---------------------------------------------------------------------------
# Slot classification (T / parallel / angled / unknown)
# ---------------------------------------------------------------------------

T_PARK = 'T_PARK'
PARALLEL_PARK = 'PARALLEL_PARK'
ANGLED = 'ANGLED'
TYPE_UNKNOWN = 'UNKNOWN'

FREE = 'FREE'
BLOCKED = 'BLOCKED'
OCCUPANCY_UNKNOWN = 'UNKNOWN'


def yaw_from_quaternion(quat) -> float:
    """Extract yaw from a geometry_msgs/Quaternion-like object (duck-typed:
    anything with .x/.y/.z/.w). Identical formula to the one already used in
    auto_t_parking.py / auto_parallel_parking.py, centralized here.
    """
    siny_cosp = 2.0 * (quat.w * quat.z + quat.x * quat.y)
    cosy_cosp = 1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def classify_slot_type(travel_yaw: float,
                        slot_long_axis_yaw: float,
                        confidence: float = 1.0,
                        parallel_tolerance_deg: float = 20.0,
                        t_tolerance_deg: float = 20.0,
                        min_confidence: float = 0.3) -> str:
    """Classify a slot from the angle between the travel/corridor axis and
    the slot's own long axis (§6): ~0deg -> PARALLEL_PARK, ~90deg -> T_PARK,
    otherwise ANGLED. Low confidence always returns UNKNOWN regardless of
    angle, since a noisy detection should not be trusted to plan into.
    """
    if confidence < min_confidence:
        return TYPE_UNKNOWN
    diff = abs(normalize_angle(travel_yaw - slot_long_axis_yaw))
    diff = min(diff, math.pi - diff)  # axis is undirected (0 == pi)
    diff_deg = math.degrees(diff)
    if diff_deg <= parallel_tolerance_deg:
        return PARALLEL_PARK
    if abs(diff_deg - 90.0) <= t_tolerance_deg:
        return T_PARK
    return ANGLED


def slot_accepts_footprint(slot_width: float,
                            slot_depth: float,
                            geom: VehicleGeometry,
                            side_clearance: float,
                            front_clearance: float,
                            rear_clearance: float) -> bool:
    """Coarse necessary-but-not-sufficient size check (§7): the slot must at
    least be big enough for the footprint plus the requested safety margins.
    This is NOT sufficient on its own to declare a slot usable -- the actual
    Hybrid-A* path result and swept-footprint clearance check
    (parking_path_validator.py) are the final authority, especially for
    parallel slots which need extra maneuvering length beyond this minimum.
    """
    required_width = geom.width + 2.0 * side_clearance
    required_depth = geom.length + front_clearance + rear_clearance
    return slot_width >= required_width and slot_depth >= required_depth


def rectangle_from_slot(center_x: float, center_y: float, yaw: float,
                         width: float, depth: float) -> List[Point]:
    """Slot rectangle corners: yaw is the slot's long (depth) axis."""
    half_w = width / 2.0
    half_d = depth / 2.0
    local = [
        (-half_d, -half_w),
        (-half_d, half_w),
        (half_d, half_w),
        (half_d, -half_w),
    ]
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    return [
        (center_x + lx * cos_y - ly * sin_y,
         center_y + lx * sin_y + ly * cos_y)
        for lx, ly in local
    ]


def max_curvature_of_path(poses: Sequence[Tuple[float, float, float]]) -> float:
    """Approximate max path curvature from three-point circumradius, used to
    reject candidates that require a turn tighter than R_min (§9/§10).
    Returns 0.0 for paths with fewer than 3 poses.
    """
    if len(poses) < 3:
        return 0.0
    worst = 0.0
    for i in range(1, len(poses) - 1):
        x1, y1, _ = poses[i - 1]
        x2, y2, _ = poses[i]
        x3, y3, _ = poses[i + 1]
        a = math.hypot(x2 - x1, y2 - y1)
        b = math.hypot(x3 - x2, y3 - y2)
        c = math.hypot(x3 - x1, y3 - y1)
        if a < 1e-6 or b < 1e-6 or c < 1e-6:
            continue
        area2 = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if area2 < 1e-9:
            continue  # collinear -> curvature 0 here
        radius = (a * b * c) / (2.0 * area2)
        if radius > 1e-6:
            worst = max(worst, 1.0 / radius)
    return worst


def required_steering_deg(curvature: float, wheel_base: float) -> float:
    """Steering angle (deg) an Ackermann vehicle needs to achieve a given
    path curvature at the rear axle: delta = atan(wheel_base * curvature)."""
    return math.degrees(math.atan(wheel_base * curvature))


# ---------------------------------------------------------------------------
# OccupancyGrid math (plain ints/floats in, no ROS message types -- callers
# pass in `msg.info.origin.position.x/y`, `msg.info.resolution`,
# `msg.info.width/height`, and `msg.data` directly).
# ---------------------------------------------------------------------------

GRID_UNKNOWN = -1


def grid_index(x: float, y: float, origin_x: float, origin_y: float,
                resolution: float, width: int, height: int) -> Optional[Tuple[int, int]]:
    """World (x, y) -> (col, row) grid index, or None if outside the grid."""
    if resolution <= 0.0:
        return None
    col = int(math.floor((x - origin_x) / resolution))
    row = int(math.floor((y - origin_y) / resolution))
    if col < 0 or row < 0 or col >= width or row >= height:
        return None
    return col, row


def grid_value(data: Sequence[int], width: int, col: int, row: int) -> int:
    """Raw OccupancyGrid cell value: -1 unknown, 0 free, 100 fully occupied."""
    return data[row * width + col]


def grid_cell_state(value: int, occupied_threshold: int) -> str:
    if value < 0:
        return OCCUPANCY_UNKNOWN
    if value >= occupied_threshold:
        return BLOCKED
    return FREE


def rectangle_bounds(corners: Sequence[Point]) -> Tuple[float, float, float, float]:
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return min(xs), max(xs), min(ys), max(ys)


def evaluate_rectangle_occupancy(
        corners: Sequence[Point],
        origin_x: float, origin_y: float, resolution: float,
        width: int, height: int, data: Sequence[int],
        occupied_threshold: int, sample_step: Optional[float] = None):
    """Sample every grid cell whose center falls inside `corners` and return
    (free_count, occupied_count, unknown_count, total_count). Used to
    independently check a slot's entrance / interior / inner-boundary
    sub-rectangles (§5 step 7-8).
    """
    step = sample_step or resolution
    min_x, max_x, min_y, max_y = rectangle_bounds(corners)
    free = occupied = unknown = total = 0
    y = min_y
    while y <= max_y:
        x = min_x
        while x <= max_x:
            if point_in_rectangle((x, y), corners):
                idx = grid_index(x, y, origin_x, origin_y, resolution, width, height)
                total += 1
                if idx is None:
                    unknown += 1
                else:
                    value = grid_value(data, width, idx[0], idx[1])
                    state = grid_cell_state(value, occupied_threshold)
                    if state == FREE:
                        free += 1
                    elif state == BLOCKED:
                        occupied += 1
                    else:
                        unknown += 1
            x += step
        y += step
    return free, occupied, unknown, total


def split_slot_into_zones(center_x: float, center_y: float, yaw: float,
                           width: float, depth: float
                           ) -> Tuple[List[Point], List[Point], List[Point]]:
    """Split a slot rectangle along its depth (long) axis into three equal
    zones: (entrance, interior, inner_boundary) -- the mouth of the bay,
    the middle, and the far wall -- each checked independently per §5 step 7.
    """
    half_d = depth / 2.0
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    def zone(d_lo: float, d_hi: float) -> List[Point]:
        local = [
            (d_lo, -width / 2.0), (d_lo, width / 2.0),
            (d_hi, width / 2.0), (d_hi, -width / 2.0),
        ]
        return [
            (center_x + lx * cos_y - ly * sin_y,
             center_y + lx * sin_y + ly * cos_y)
            for lx, ly in local
        ]

    third = (2.0 * half_d) / 3.0
    entrance = zone(-half_d, -half_d + third)
    interior = zone(-half_d + third, half_d - third)
    inner_boundary = zone(half_d - third, half_d)
    return entrance, interior, inner_boundary


# ---------------------------------------------------------------------------
# ROS2 parameter glue (kept separate from the pure math above so this module
# stays importable -- and unit-testable -- without rclpy).
# ---------------------------------------------------------------------------

_VEHICLE_SPEC_DEFAULTS = {
    'vehicle_length': 1.40,
    'vehicle_width': 0.80,
    'wheel_base': 0.73,  # MCU measured (T870_MCU wheelbase_m)
    'front_overhang': 0.335,
    'rear_overhang': 0.335,
    'max_steering_deg': 27.0,
    'side_clearance': 0.20,
    'front_clearance': 0.30,
    'rear_clearance': 0.30,
    'obstacle_margin': 0.15,
    'parallel_angle_tolerance_deg': 20.0,
    't_park_angle_tolerance_deg': 20.0,
    'classification_min_confidence': 0.3,
}


def declare_vehicle_spec_parameters(node, namespace: str = '') -> None:
    """Declare every vehicle_spec.yaml parameter with its documented default.

    `namespace` lets a node that loads vehicle_spec.yaml under a sub-node
    name (e.g. launched with `--ros-args -r __ns:=...`) still call this with
    a plain name; normally leave it empty and rely on the yaml file itself
    supplying the values via `ros__parameters`.
    """
    prefix = f'{namespace}.' if namespace else ''
    for name, default in _VEHICLE_SPEC_DEFAULTS.items():
        full = f'{prefix}{name}'
        if not node.has_parameter(full):
            node.declare_parameter(full, default)


def load_vehicle_geometry(node, namespace: str = '') -> VehicleGeometry:
    """Build a validated VehicleGeometry from a node's declared parameters.

    Raises ValueError (via VehicleGeometry.__post_init__) if the geometry is
    inconsistent -- callers should let that propagate and fail node startup
    rather than silently continue with bad numbers.
    """
    prefix = f'{namespace}.' if namespace else ''

    def value(name: str) -> float:
        return float(node.get_parameter(f'{prefix}{name}').value)

    geom = VehicleGeometry(
        length=value('vehicle_length'),
        width=value('vehicle_width'),
        wheel_base=value('wheel_base'),
        front_overhang=value('front_overhang'),
        rear_overhang=value('rear_overhang'),
        max_steering_deg=value('max_steering_deg'),
    )
    node.get_logger().info(
        '[VEHICLE_SPEC] length=%.3fm width=%.3fm wheel_base=%.3fm '
        'front_overhang=%.3fm rear_overhang=%.3fm max_steering=%.1fdeg '
        'R_min=%.3fm'
        % (geom.length, geom.width, geom.wheel_base, geom.front_overhang,
           geom.rear_overhang, geom.max_steering_deg, geom.min_turning_radius))
    return geom


@dataclass(frozen=True)
class ClearanceConfig:
    side_clearance: float
    front_clearance: float
    rear_clearance: float
    obstacle_margin: float
    parallel_angle_tolerance_deg: float
    t_park_angle_tolerance_deg: float
    classification_min_confidence: float


def load_clearance_config(node, namespace: str = '') -> ClearanceConfig:
    prefix = f'{namespace}.' if namespace else ''

    def value(name: str) -> float:
        return float(node.get_parameter(f'{prefix}{name}').value)

    return ClearanceConfig(
        side_clearance=value('side_clearance'),
        front_clearance=value('front_clearance'),
        rear_clearance=value('rear_clearance'),
        obstacle_margin=value('obstacle_margin'),
        parallel_angle_tolerance_deg=value('parallel_angle_tolerance_deg'),
        t_park_angle_tolerance_deg=value('t_park_angle_tolerance_deg'),
        classification_min_confidence=value('classification_min_confidence'),
    )
