"""Sensorless RViz virtual test for parallel parking.

Reuses auto_parallel_parking.py's own path-generation/execution logic
unchanged (entry S-curve, ForwardExit) against the saved real_parking_map,
the same no-lidar Nav2 stack (nav2_no_lidar_params.yaml) already proven by
no_lidar_path_test.launch.py for T-parking, and the same
robot_state_publisher/joint_state_publisher/URDF wiring. virtual_mcu_odom.py
+ mcu_odom_adapter.py close the odom loop from cmd_vel_to_lidar_cmd.py's own
/lidar_drive + /lidar_wheel output -- the same pipeline real-vehicle mode
uses -- so the vehicle actually moves instead of only publishing Path
topics.

preview_start_mode selects between three independent, hand-measured start
poses / slot placements. Each is a self-contained (map->odom, slot_1
override, lane/approach offset, virtual_mcu_odom initial pose) tuple; ALL
of them are computed here, in this one _MODES table, so nothing is a bare
hardcoded literal reused across modes by accident.

  full_approach (default): the ORIGINAL, UNCHANGED corner-driving test.
    Start at the stem's T-park-shared corridor entrance (world (9.98,
    -0.03), heading west), drive the existing staging/corner route
    (auto_parallel_parking.py's _drive_to_approach/_staging_waypoints,
    untouched) into the T-branch stem, then reverse-park. See the module
    history below for the stem's own measurements.

  stem_approach (the mode this file used to call "approach_only"): same
    stem slot as full_approach, but auto_parallel_parking.py's
    skip_staging_drive=true skips calling _drive_to_approach() and the
    virtual vehicle spawns already at the approach pose that function
    would have driven to -- _drive_to_approach and its corner-arc
    waypoints are not touched, only their invocation is skipped.

  right_slot_approach: a different physical location -- the map's
    main east-west corridor (the horizontal bar of the T, NOT the stem),
    spawning at its west safe limit, facing east (world yaw=0, "an ordinary
    heading" per REP-103 x-forward), with the slot on the vehicle's right
    (south) side, matching the requested photo layout. It drives straight
    forward to the entry approach, stops, then reverse-parks; it never uses
    the staging corner route.

    Measured directly from maps/real_parking_map.pgm (resolution 0.05 m,
    origin x=-2.17, negate=0), not from the rendered image. Across the
    complete 0.80 m-wide footprint at map y=-0.05, the most restrictive
    first-free column is 43, whose left edge is map x=-0.02. Therefore the
    1.40 m vehicle centre's leftmost safe coordinate with 0.20 m clearance
    is -0.02 + 0.20 + 1.40/2 = 0.88 m.

    The road centre y=-0.05 cannot retain the old west slot: shifting its
    1.50 m depth south overlaps the corridor wall. A 0.05 m PGM-grid search
    of the T's south opening therefore moves the slot longitudinally. The
    first fully-free slot has parked reference x=4.20 and map bounds
    x=[3.17,5.27], y=[-1.70,-0.20]. The asymmetric x bounds account for
    body_center_x=0.02 and leave exactly 0.35 m at both vehicle ends; the
    1.50 m depth leaves 0.35 m on both sides. Its approach is x=6.80, so
    the centreline forward approach from x=0.88 is 5.92 m.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# right_slot_approach start derived from real_parking_map.pgm, not an
# RViz/photo estimate. PGM column 43 is the most restrictive first-free
# column over the full y=[-0.45, 0.35] vehicle-width strip at map y=-0.05.
_REAL_MAP_ORIGIN_X = -2.170
_REAL_MAP_RESOLUTION = 0.050
_RIGHT_FIRST_FREE_COLUMN = 43
_RIGHT_LEFT_FREE_EDGE_X = (
    _REAL_MAP_ORIGIN_X + _RIGHT_FIRST_FREE_COLUMN * _REAL_MAP_RESOLUTION)
_RIGHT_WALL_CLEARANCE = 0.20
_RIGHT_VEHICLE_LENGTH = 1.40
_RIGHT_START_MAP_X = (
    _RIGHT_LEFT_FREE_EDGE_X + _RIGHT_WALL_CLEARANCE
    + 0.5 * _RIGHT_VEHICLE_LENGTH)
_RIGHT_ROAD_CENTER_Y = -0.05
_RIGHT_ODOM_LANE_X = 0.50
_RIGHT_MAP_TO_ODOM_Y = _RIGHT_ROAD_CENTER_Y + _RIGHT_ODOM_LANE_X
_RIGHT_PARK_MAP_X = 4.20
_RIGHT_SLOT_REAR_X = _RIGHT_PARK_MAP_X - 1.03
_RIGHT_SLOT_FRONT_X = _RIGHT_PARK_MAP_X + 1.07
_RIGHT_APPROACH_MAP_X = _RIGHT_PARK_MAP_X + 2.60
_RIGHT_APPROACH_OFFSET = _RIGHT_APPROACH_MAP_X - _RIGHT_PARK_MAP_X
_RIGHT_FORWARD_DISTANCE = _RIGHT_APPROACH_MAP_X - _RIGHT_START_MAP_X

# One self-contained config per preview_start_mode. Nothing here is shared
# by reference between modes -- each tuple is independently measured (see
# the module docstring for right_slot_approach's derivation; full_approach/
# stem_approach are the unchanged values from earlier sessions).
_MODES = {
    'full_approach': {
        'skip_staging_drive': False,
        # world (9.98, -0.03, yaw=pi): T-park's own corridor entrance, the
        # stem-shared start full_approach has always used.
        'map_to_odom': (9.00, 0.10, 0.0, 3.14159265359),
        'slot_1': {
            'odom_x': 3.8, 'odom_y': 4.95, 'yaw': 1.57079632679,
            'min_x': 3.8, 'max_x': 5.3, 'min_y': 4.00, 'max_y': 6.00,
        },
        'lane_offset_candidates': [0.20], 'lane_min_x': 3.1, 'lane_max_x': 4.1,
        'approach_offset_candidates': [2.80],
        'entry_turning_radius': 2.00, 'minimum_turning_radius': 1.52,
        'exit_lane_offset': 0.20, 'exit_lead_candidates': [1.20, 1.80, 2.50],
        'corner_entry_odom_x': 1.70, 'corner_exit_odom_y': 1.90,
        'corner_arc_radius': 1.90, 'staging_hop_distance': 1.5,
        'wheel_inside_confirm_count': 3,
        'initial_x': 0.0, 'initial_y': 0.0, 'initial_yaw': 0.0,
    },
    'stem_approach': {
        'skip_staging_drive': True,
        'map_to_odom': (9.00, 0.10, 0.0, 3.14159265359),
        'slot_1': {
            'odom_x': 3.8, 'odom_y': 4.95, 'yaw': 1.57079632679,
            'min_x': 3.8, 'max_x': 5.3, 'min_y': 4.00, 'max_y': 6.00,
        },
        'lane_offset_candidates': [0.20], 'lane_min_x': 3.1, 'lane_max_x': 4.1,
        'approach_offset_candidates': [2.80],
        'entry_turning_radius': 2.00, 'minimum_turning_radius': 1.52,
        'exit_lane_offset': 0.20, 'exit_lead_candidates': [1.20, 1.80, 2.50],
        'corner_entry_odom_x': 1.70, 'corner_exit_odom_y': 1.90,
        'corner_arc_radius': 1.90, 'staging_hop_distance': 1.5,
        'wheel_inside_confirm_count': 3,
        # lane_x=3.60, park_y=4.95, approach_y=park_y+2.80=7.75, slot.yaw.
        'initial_x': 3.60, 'initial_y': 7.75, 'initial_yaw': 1.57079632679,
    },
    'right_slot_approach': {
        'skip_staging_drive': True,
        'forward_approach_from_start': True,
        'reject_unknown_exit': True,
        # World (0.00, 0.45), yaw=-90deg: odom+Y (the Slot class's "length
        # along the lane" axis) then maps to world +X (east, the direction
        # of travel), and odom+X ("depth") maps to world -Y (south, the
        # vehicle's right side while heading east) -- see the module
        # docstring for the corridor measurement this is built from.
        'map_to_odom': (
            0.00, _RIGHT_MAP_TO_ODOM_Y, 0.0, -1.57079632679),
        'slot_1': {
            'odom_x': 1.40, 'odom_y': _RIGHT_PARK_MAP_X,
            'yaw': 1.57079632679,
            'min_x': 0.65, 'max_x': 2.15,
            'min_y': _RIGHT_SLOT_REAR_X, 'max_y': _RIGHT_SLOT_FRONT_X,
        },
        # lane_min_x/lane_max_x must bracket the APPROACH FOOTPRINT's full
        # extent in the depth axis (_approach_inside_lane checks every
        # footprint corner, not just the centreline), so this is
        # lane_x +/- 0.5 -- the same margin pattern stem_approach/
        # full_approach already use around their own lane_x=3.60.
        'lane_offset_candidates': [0.15], 'lane_min_x': 0.00, 'lane_max_x': 1.00,
        'approach_offset_candidates': [_RIGHT_APPROACH_OFFSET],
        'entry_turning_radius': 2.00, 'minimum_turning_radius': 1.52,
        'exit_lane_offset': 0.15, 'exit_lead_candidates': [1.20, 1.80, 2.50],
        # Unused (skip_staging_drive=true means _drive_to_approach/
        # _staging_waypoints are never called), kept at a valid value.
        'corner_entry_odom_x': 1.70, 'corner_exit_odom_y': 1.90,
        'corner_arc_radius': 1.90, 'staging_hop_distance': 1.5,
        'wheel_inside_confirm_count': 3,
        # PGM-derived map start=(0.88,-0.05,0). Under map->odom yaw=-pi/2
        # this is odom=(0.50,0.88,pi/2). It drives 5.92 m forward to the
        # T-opening reverse-entry approach at map x=6.80.
        'initial_x': 0.50, 'initial_y': _RIGHT_START_MAP_X,
        'initial_yaw': 1.57079632679,
    },
}


def _build_mode_nodes(context, *args, **kwargs):
    mode = LaunchConfiguration('preview_start_mode').perform(context)
    if mode not in _MODES:
        raise RuntimeError(
            f'preview_start_mode must be one of {sorted(_MODES)}, got {mode!r}')
    cfg = _MODES[mode]

    share = FindPackageShare('t_parking_sim')
    use_sim_time = LaunchConfiguration('use_sim_time')
    execute = LaunchConfiguration('execute')
    auto_start = LaunchConfiguration('auto_start')
    exit_mode = LaunchConfiguration('exit_mode')
    virtual_odom = LaunchConfiguration('virtual_odom')
    parking_params = PathJoinSubstitution([share, 'config', 'parallel_parking_auto.yaml'])
    vehicle_spec = PathJoinSubstitution([share, 'config', 'vehicle_spec.yaml'])

    map_to_odom = Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='map_to_odom_no_lidar', output='screen', arguments=[
            '--x', str(cfg['map_to_odom'][0]), '--y', str(cfg['map_to_odom'][1]),
            '--z', str(cfg['map_to_odom'][2]), '--yaw', str(cfg['map_to_odom'][3]),
            '--pitch', '0.0', '--roll', '0.0',
            '--frame-id', 'map', '--child-frame-id', 'odom'])

    slot_overrides = {f"slot_1.{k}": v for k, v in cfg['slot_1'].items()}
    parking = Node(
        package='t_parking_sim', executable='auto_parallel_parking.py',
        name='parallel_parking_auto', output='screen',
        parameters=[parking_params, vehicle_spec, dict(slot_overrides, **{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            'no_lidar_mode': True,
            'skip_staging_drive': cfg['skip_staging_drive'],
            'forward_approach_from_start': cfg.get(
                'forward_approach_from_start', False),
            'reject_unknown_exit': cfg.get('reject_unknown_exit', False),
            'target_slot': 'slot_1',
            'auto_start': ParameterValue(auto_start, value_type=bool),
            'execute': ParameterValue(execute, value_type=bool),
            'exit_mode': exit_mode,
            'freeze_slam_during_execution': False,
            'staging_via_odom_y': 0.0,
            'staging_hop_distance': cfg['staging_hop_distance'],
            'corner_entry_odom_x': cfg['corner_entry_odom_x'],
            'corner_exit_odom_y': cfg['corner_exit_odom_y'],
            'corner_arc_radius': cfg['corner_arc_radius'],
            'lane_offset_candidates': cfg['lane_offset_candidates'],
            'lane_min_x': cfg['lane_min_x'], 'lane_max_x': cfg['lane_max_x'],
            'approach_offset_candidates': cfg['approach_offset_candidates'],
            'entry_turning_radius': cfg['entry_turning_radius'],
            'minimum_turning_radius': cfg['minimum_turning_radius'],
            'exit_lane_offset': cfg['exit_lane_offset'],
            'exit_lead_candidates': cfg['exit_lead_candidates'],
            'wheel_inside_confirm_count': cfg['wheel_inside_confirm_count'],
        })])

    virtual_mcu_odom_node = Node(
        package='t_parking_sim', executable='virtual_mcu_odom.py',
        name='virtual_mcu_odom', output='screen',
        condition=IfCondition(virtual_odom), parameters=[{
            'wheelbase_m': 0.73, 'max_steering_deg': 27.0,
            'publish_rate_hz': 5.0, 'command_timeout_sec': 0.50,
            'initial_x': cfg['initial_x'], 'initial_y': cfg['initial_y'],
            'initial_yaw': cfg['initial_yaw'],
        }])

    return [map_to_odom, parking, virtual_mcu_odom_node]


def generate_launch_description():
    share = FindPackageShare('t_parking_sim')
    urdf_xacro = PathJoinSubstitution([share, 'urdf', 'turtle_car.urdf.xacro'])
    use_sim_time = LaunchConfiguration('use_sim_time')
    map_yaml = LaunchConfiguration('map')

    default_map = PathJoinSubstitution([share, 'maps', 'real_parking_map.yaml'])
    nav_params = PathJoinSubstitution([share, 'config', 'nav2_no_lidar_params.yaml'])

    robot_description = ParameterValue(
        Command([FindExecutable(name='xacro'), ' ', urdf_xacro]), value_type=str)
    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        name='robot_state_publisher', output='screen', parameters=[{
            'robot_description': robot_description,
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}])
    joint_state_publisher = Node(
        package='joint_state_publisher', executable='joint_state_publisher',
        name='joint_state_publisher', output='screen', parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}])

    map_server = Node(package='nav2_map_server', executable='map_server',
                      name='map_server', output='screen',
                      parameters=[{'yaml_filename': map_yaml,
                                   'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}])
    localization_lifecycle = Node(
        package='nav2_lifecycle_manager', executable='lifecycle_manager',
        name='lifecycle_manager_localization', output='screen', parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            'autostart': True, 'node_names': ['map_server']}])

    nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [share, 'launch', 'nav2_minimal.launch.py'])), launch_arguments={
                'use_sim_time': use_sim_time, 'params_file': nav_params,
                'cmd_vel_output_topic': '/t_parking/cmd_vel_control'}.items())

    converter = Node(
        package='t_parking_sim', executable='cmd_vel_to_lidar_cmd.py',
        name='cmd_vel_to_lidar_cmd', output='screen', parameters=[{
            'input_topic': '/t_parking/cmd_vel_control', 'wheel_base': 0.73,
            'steering_limit_deg': 27.0, 'mcu_wheel_limit_deg': 27,
            'output_frequency': 10.0, 'input_timeout_sec': 0.50}])
    # Closes the loop: cmd_vel_to_lidar_cmd.py's own /lidar_drive +
    # /lidar_wheel (the same two topics a real MCU bridge would receive)
    # drive a virtual /mcu/odom, which mcu_odom_adapter.py turns into the
    # real /odom + odom->base_footprint -- the same two-node pipeline
    # real-vehicle mode uses, just with virtual_mcu_odom.py standing in
    # for hanlacar/T870_MCU's bridge_node.py. This node itself is mode-
    # independent; its initial_x/y/yaw come from _build_mode_nodes above.
    mcu_odom_adapter_node = Node(
        package='t_parking_sim', executable='mcu_odom_adapter.py',
        name='mcu_odom_adapter', output='screen', parameters=[{
            'input_topic': '/mcu/odom', 'output_topic': '/odom',
            'odom_frame': 'odom', 'base_frame': 'base_footprint',
            'publish_tf': True, 'timeout_sec': 0.5}])
    mode = Node(
        package='t_parking_sim', executable='parking_mode_publisher.py',
        name='parking_mode_publisher', output='screen',
        parameters=[{'mode': 'PARALLEL_PARK', 'publish_hz': 2.0}])
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2',
                output='screen', arguments=['-d', PathJoinSubstitution(
                    [share, 'rviz', 'nav2_mapping.rviz'])],
                condition=IfCondition(LaunchConfiguration('start_rviz')))

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('map', default_value=default_map),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('execute', default_value='true'),
        DeclareLaunchArgument('virtual_odom', default_value='true'),
        DeclareLaunchArgument('exit_mode', default_value='forward'),
        DeclareLaunchArgument('slot_side', default_value='right'),
        DeclareLaunchArgument('start_rviz', default_value='true'),
        DeclareLaunchArgument('preview_start_mode', default_value='full_approach'),
        robot_state_publisher, joint_state_publisher,
        map_server, localization_lifecycle, nav,
        OpaqueFunction(function=_build_mode_nodes),
        converter, mcu_odom_adapter_node, mode, rviz])
