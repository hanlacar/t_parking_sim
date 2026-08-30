#!/usr/bin/env python3
"""Generate and publish a motionless T-parking preview from a saved SLAM map."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import yaml


@dataclass
class MapData:
    free: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float


@dataclass
class TGeometry:
    axis: np.ndarray
    normal: np.ndarray
    center: np.ndarray
    road_center_t: float
    road_s_min: float
    road_s_max: float
    opening_s_min: float
    opening_s_max: float
    inward_sign: float
    branch_tip_t: float


def _read_pgm(path: Path) -> np.ndarray:
    with path.open('rb') as stream:
        def read_tokens(required):
            values = []
            while len(values) < required:
                line = stream.readline()
                if not line:
                    raise ValueError('unexpected end of PGM header')
                values.extend(line.split(b'#', 1)[0].split())
            return values
        magic = read_tokens(1)[0]
        width, height = map(int, read_tokens(2))
        maximum = int(read_tokens(1)[0])
        if magic == b'P5':
            dtype = np.uint8 if maximum < 256 else '>u2'
            image = np.frombuffer(stream.read(), dtype=dtype, count=width * height)
        elif magic == b'P2':
            image = np.fromstring(stream.read().decode(), sep=' ', dtype=np.uint16)
        else:
            raise ValueError(f'unsupported PGM format {magic!r}')
        if image.size != width * height:
            raise ValueError('truncated PGM image')
        return image.reshape((height, width)).astype(float) * (255.0 / maximum)


def load_map(yaml_path: str) -> MapData:
    path = Path(yaml_path).expanduser().resolve()
    with path.open('r', encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    image_path = Path(config['image'])
    if not image_path.is_absolute():
        image_path = path.parent / image_path
    image = _read_pgm(image_path)
    probability = (image / 255.0 if bool(config.get('negate', 0))
                   else (255.0 - image) / 255.0)
    free = probability < float(config.get('free_thresh', 0.196))
    origin = config.get('origin', [0.0, 0.0, 0.0])
    return MapData(free, float(config['resolution']), float(origin[0]), float(origin[1]))


def free_world_points(data: MapData) -> np.ndarray:
    rows, cols = np.nonzero(data.free)
    height = data.free.shape[0]
    x = data.origin_x + (cols + 0.5) * data.resolution
    y = data.origin_y + (height - rows - 0.5) * data.resolution
    return np.column_stack((x, y))


def detect_t_geometry(data: MapData, vehicle_length: float) -> TGeometry:
    points = free_world_points(data)
    if len(points) < 100:
        raise ValueError('map has too little known free space')
    center = np.mean(points, axis=0)
    values, vectors = np.linalg.eigh(np.cov((points - center).T))
    axes = [vectors[:, int(np.argmax(values))], vectors[:, int(np.argmin(values))]]
    best = None
    for axis in axes:
        axis = axis / np.linalg.norm(axis)
        # Saved occupancy maps normally keep corridors axis-aligned. PCA on a
        # T shape is biased toward the branch, so remove that small bias.
        angle = math.atan2(axis[1], axis[0])
        snapped = round(angle / (math.pi / 2.0)) * (math.pi / 2.0)
        if abs(math.atan2(math.sin(angle-snapped), math.cos(angle-snapped))) < math.radians(15):
            axis = np.array([math.cos(snapped), math.sin(snapped)])
        if axis[0] < 0.0:
            axis = -axis
        normal = np.array([-axis[1], axis[0]])
        s = (points - center) @ axis
        t = (points - center) @ normal
        width = max(0.15, data.resolution * 3.0)
        edges = np.arange(float(np.min(s)), float(np.max(s)) + width, width)
        records = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sample = t[(s >= lo) & (s < hi)]
            if len(sample) >= 4:
                records.append(((lo + hi) * 0.5, float(np.percentile(sample, 3)),
                                float(np.percentile(sample, 97))))
        if len(records) < 10:
            continue
        rec = np.asarray(records)
        outer = np.abs(rec[:, 0]) > np.percentile(np.abs(rec[:, 0]), 55)
        if np.count_nonzero(outer) < 4:
            continue
        base_lo = float(np.median(rec[outer, 1]))
        base_hi = float(np.median(rec[outer, 2]))
        base_width = base_hi - base_lo
        ext_pos = rec[:, 2] - base_hi
        ext_neg = base_lo - rec[:, 1]
        pos_depth, neg_depth = float(np.max(ext_pos)), float(np.max(ext_neg))
        depth = max(pos_depth, neg_depth)
        # The main road is the long, comparatively narrow axis. Multiplying
        # by branch depth can incorrectly promote the T branch itself.
        score = float(np.ptp(rec[:, 0])) / max(base_width, 0.1)
        candidate = (score, axis, normal, rec, base_lo, base_hi,
                     1.0 if pos_depth >= neg_depth else -1.0, depth)
        if best is None or score > best[0]:
            best = candidate
    if best is None or best[7] < max(vehicle_length * 0.75, 0.8):
        raise ValueError('a clear T-shaped branch was not found')
    _, axis, normal, rec, base_lo, base_hi, sign, depth = best
    extension = rec[:, 2] - base_hi if sign > 0 else base_lo - rec[:, 1]
    indices = np.flatnonzero(extension > max(0.35, depth * 0.25))
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    group = max(groups, key=lambda g: float(np.sum(extension[g])))
    road_t = 0.5 * (base_lo + base_hi)
    return TGeometry(
        axis, normal, center, road_t, float(np.min(rec[:, 0])),
        float(np.max(rec[:, 0])), float(np.min(rec[group, 0])),
        float(np.max(rec[group, 0])), sign,
        (base_hi + depth) if sign > 0 else (base_lo - depth))


def st_to_world(geometry: TGeometry, s: float, t: float) -> np.ndarray:
    return geometry.center + geometry.axis * s + geometry.normal * t


def _bezier(p0, p1, p2, p3, count=120):
    values = []
    for u in np.linspace(0.0, 1.0, count):
        q = ((1-u)**3*p0 + 3*(1-u)**2*u*p1 + 3*(1-u)*u*u*p2 + u**3*p3)
        d = (3*(1-u)**2*(p1-p0) + 6*(1-u)*u*(p2-p1) + 3*u*u*(p3-p2))
        values.append((float(q[0]), float(q[1]), math.atan2(d[1], d[0])))
    return values


def _curvature(points: Sequence) -> float:
    maximum = 0.0
    for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
        ab, bc = math.hypot(b[0]-a[0], b[1]-a[1]), math.hypot(c[0]-b[0], c[1]-b[1])
        ac = math.hypot(c[0]-a[0], c[1]-a[1])
        area2 = abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
        if ab * bc * ac > 1e-8:
            maximum = max(maximum, 2.0 * area2 / (ab * bc * ac))
    return maximum


def _is_free(data: MapData, x: float, y: float) -> bool:
    col = int(math.floor((x - data.origin_x) / data.resolution))
    rb = int(math.floor((y - data.origin_y) / data.resolution))
    row = data.free.shape[0] - 1 - rb
    return (0 <= row < data.free.shape[0] and 0 <= col < data.free.shape[1]
            and bool(data.free[row, col]))


def _footprint_free(data, pose, length, width, margin):
    x, y, yaw = pose
    cy, sy = math.cos(yaw), math.sin(yaw)
    return all(_is_free(data, x+lx*cy-ly*sy, y+lx*sy+ly*cy)
               for lx in np.linspace(-length/2-margin, length/2+margin, 7)
               for ly in np.linspace(-width/2-margin, width/2+margin, 5))


def make_paths(data, geometry, start_side, vehicle_length, vehicle_width,
               wheel_base, steering_deg, margin):
    side = start_side.lower()
    if side not in ('left', 'right'):
        raise ValueError('start_side must be left or right')
    direction = 1.0 if side == 'left' else -1.0
    start_s = (geometry.road_s_min + vehicle_length * 0.75 if side == 'left'
               else geometry.road_s_max - vehicle_length * 0.75)
    setup_s = (geometry.opening_s_max + vehicle_length * 0.75 if side == 'left'
               else geometry.opening_s_min - vehicle_length * 0.75)
    heading_vec = geometry.axis * direction
    heading = math.atan2(heading_vec[1], heading_vec[0])
    # Map ends often contain an unmapped wedge where SLAM began. Move the
    # preview start inward until the complete vehicle footprint is known-free.
    for shift in np.arange(0.0, max(0.0, abs(setup_s-start_s)-vehicle_length), 0.05):
        candidate_s = start_s + direction * shift
        candidate = st_to_world(geometry, candidate_s, geometry.road_center_t)
        if _footprint_free(data, (candidate[0], candidate[1], heading),
                           vehicle_length, vehicle_width, margin):
            start_s = candidate_s
            break
    start = st_to_world(geometry, start_s, geometry.road_center_t)
    setup = st_to_world(geometry, setup_s, geometry.road_center_t)
    distance = float(np.linalg.norm(setup-start))
    forward = [(float(p[0]), float(p[1]), heading) for p in
               (start*(1-u)+setup*u for u in np.linspace(0, 1, max(2, int(distance/.05)+1)))]
    inward = geometry.normal * geometry.inward_sign
    depth = abs(geometry.branch_tip_t-geometry.road_center_t)
    final_t = geometry.road_center_t + geometry.inward_sign * max(
        vehicle_length*.60, depth-vehicle_length*.70-margin)
    final = st_to_world(geometry, .5*(geometry.opening_s_min+geometry.opening_s_max), final_t)
    curvature_limit = math.tan(math.radians(steering_deg))/wheel_base
    best = None
    for lead in np.linspace(.7, 3.0, 13):
        for tail in np.linspace(.7, 3.0, 13):
            curve = _bezier(setup, setup-heading_vec*lead, final-inward*tail, final)
            reverse = [(x, y, yaw+math.pi) for x, y, yaw in curve]
            kappa = _curvature(curve)
            if (kappa <= curvature_limit*1.02 and all(_footprint_free(
                    data, pose, vehicle_length, vehicle_width, margin)
                    for pose in reverse)):
                score = kappa + .01*(lead+tail)
                if best is None or score < best[0]:
                    best = (score, reverse)
    if not all(_footprint_free(data, p, vehicle_length, vehicle_width, margin)
               for p in forward[::3]):
        raise ValueError('automatic start/forward path collides with the map')
    if best is None:
        raise ValueError('no collision-free reverse curve satisfies steering limit')
    return forward, best[1]


def make_exit_path(data, geometry, start_side, parking_reverse, vehicle_length,
                   vehicle_width, wheel_base, steering_deg, margin):
    """Build a forward exit toward the same map side used for the start."""
    side = start_side.lower()
    direction = 1.0 if side == 'right' else -1.0
    road_direction = geometry.axis * direction
    road_heading = math.atan2(road_direction[1], road_direction[0])
    parked_pose = parking_reverse[-1]
    start = np.array([parked_pose[0], parked_pose[1]])
    start_direction = np.array([
        math.cos(parked_pose[2]), math.sin(parked_pose[2])])
    merge_s = (geometry.opening_s_max + vehicle_length * 0.75
               if side == 'right'
               else geometry.opening_s_min - vehicle_length * 0.75)
    merge = st_to_world(geometry, merge_s, geometry.road_center_t)
    curvature_limit = math.tan(math.radians(steering_deg)) / wheel_base
    best = None
    for lead in np.linspace(0.7, 3.0, 13):
        for tail in np.linspace(0.7, 3.0, 13):
            curve = _bezier(start, start+start_direction*lead,
                            merge-road_direction*tail, merge)
            kappa = _curvature(curve)
            if (kappa <= curvature_limit*1.02 and all(_footprint_free(
                    data, pose, vehicle_length, vehicle_width, margin)
                    for pose in curve[::3])):
                score = kappa + .01*(lead+tail)
                if best is None or score < best[0]:
                    best = (score, curve)
    if best is not None:
        curve = best[1]
        far_s = (geometry.road_s_max - vehicle_length * 0.75
                 if side == 'right'
                 else geometry.road_s_min + vehicle_length * 0.75)
        for u_end in np.linspace(1.0, 0.25, 16):
            end_s = merge_s + (far_s-merge_s)*u_end
            end = st_to_world(geometry, end_s, geometry.road_center_t)
            distance = float(np.linalg.norm(end-merge))
            straight = [(float(p[0]), float(p[1]), road_heading) for p in
                        (merge*(1-u)+end*u for u in np.linspace(
                            0, 1, max(2, int(distance/.05)+1)))]
            exit_path = curve + straight[1:]
            if all(_footprint_free(data, p, vehicle_length, vehicle_width, margin)
                   for p in exit_path[::3]):
                return exit_path

    # A same-side turn can be impossible in a narrow T. The exact reverse of
    # the validated parking curve is always the safest forward escape. It
    # exits toward the opposite road side and preserves vehicle orientation.
    fallback = list(reversed(parking_reverse))
    fallback_side = 'left' if side == 'right' else 'right'
    fallback_direction = -1.0 if fallback_side == 'left' else 1.0
    fallback_heading = math.atan2(
        geometry.axis[1]*fallback_direction,
        geometry.axis[0]*fallback_direction)
    merge = np.array([fallback[-1][0], fallback[-1][1]])
    far_s = (geometry.road_s_min+vehicle_length*.75 if fallback_side == 'left'
             else geometry.road_s_max-vehicle_length*.75)
    current_s = float((merge-geometry.center) @ geometry.axis)
    for u_end in np.linspace(1.0, 0.25, 16):
        end_s = current_s + (far_s-current_s)*u_end
        end = st_to_world(geometry, end_s, geometry.road_center_t)
        distance = float(np.linalg.norm(end-merge))
        straight = [(float(p[0]), float(p[1]), fallback_heading) for p in
                    (merge*(1-u)+end*u for u in np.linspace(
                        0, 1, max(2, int(distance/.05)+1)))]
        exit_path = fallback + straight[1:]
        if all(_footprint_free(data, p, vehicle_length, vehicle_width, margin)
               for p in exit_path[::3]):
            return exit_path
    raise ValueError('no collision-free forward exit satisfies steering limit')


def path_message(points, stamp):
    msg = PathMsg()
    msg.header.frame_id, msg.header.stamp = 'map', stamp
    for x, y, yaw in points:
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        msg.poses.append(pose)
    return msg


class SlamMapPathPreview(Node):
    def __init__(self):
        super().__init__('slam_map_path_preview')
        defaults = {'map_yaml': '', 'start_side': 'right', 'vehicle_length': 1.40,
                    'vehicle_width': 0.80, 'wheel_base': 0.73,
                    'max_steering_deg': 27.0, 'safety_margin': 0.05}
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.full_pub = self.create_publisher(PathMsg, '/t_parking/planned_path', qos)
        self.forward_pub = self.create_publisher(PathMsg, '/t_parking/forward_path', qos)
        self.reverse_pub = self.create_publisher(PathMsg, '/t_parking/reverse_path', qos)
        self.exit_pub = self.create_publisher(PathMsg, '/t_parking/exit_path', qos)
        self.status_pub = self.create_publisher(String, '/t_parking/preview_status', qos)
        self.done = False
        self.create_timer(0.5, self._publish_once)

    def _publish_once(self):
        if self.done:
            return
        self.done = True
        try:
            g = lambda n: self.get_parameter(n).value
            data = load_map(str(g('map_yaml')))
            geometry = detect_t_geometry(data, float(g('vehicle_length')))
            forward, reverse = make_paths(data, geometry, str(g('start_side')),
                float(g('vehicle_length')), float(g('vehicle_width')),
                float(g('wheel_base')), float(g('max_steering_deg')),
                float(g('safety_margin')))
            exit_path = make_exit_path(
                data, geometry, str(g('start_side')), reverse,
                float(g('vehicle_length')), float(g('vehicle_width')),
                float(g('wheel_base')), float(g('max_steering_deg')),
                float(g('safety_margin')))
            stamp = self.get_clock().now().to_msg()
            self.forward_pub.publish(path_message(forward, stamp))
            self.reverse_pub.publish(path_message(reverse, stamp))
            self.exit_pub.publish(path_message(exit_path, stamp))
            self.full_pub.publish(path_message(
                forward + reverse + exit_path, stamp))
            status = String(data=(f'VALID side={g("start_side")} '
                                  f'forward={len(forward)} '
                                  f'reverse={len(reverse)} '
                                  f'exit={len(exit_path)}'))
            self.status_pub.publish(status)
            self.get_logger().info(status.data)
        except Exception as exc:
            status = String(data=f'INVALID: {exc}')
            self.status_pub.publish(status)
            self.get_logger().error(status.data)


def main(args=None):
    rclpy.init(args=args)
    node = SlamMapPathPreview()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
