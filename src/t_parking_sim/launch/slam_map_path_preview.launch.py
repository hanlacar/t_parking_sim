"""Display a generated T-parking path from a saved ROS occupancy map."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import (
    Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('t_parking_sim')
    map_yaml = LaunchConfiguration('map')
    urdf_xacro = PathJoinSubstitution([share, 'urdf', 'turtle_car.urdf.xacro'])
    # Gazebo-free kinematic model so the vehicle actually renders in RViz
    # (Fixed Frame = map) alongside the forward/reverse/exit paths below.
    robot_description = ParameterValue(
        Command([FindExecutable(name='xacro'), ' ', urdf_xacro]), value_type=str)
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=PathJoinSubstitution(
            [share, 'maps', 'real_parking_map.yaml'])),
        DeclareLaunchArgument('start_side', default_value='right'),
        DeclareLaunchArgument('vehicle_length', default_value='1.40'),
        DeclareLaunchArgument('vehicle_width', default_value='0.80'),
        # MCU measured (hanlacar/T870_MCU t870_mcu.yaml: wheelbase_m).
        DeclareLaunchArgument('wheel_base', default_value='0.73'),
        DeclareLaunchArgument('max_steering_deg', default_value='27.0'),
        DeclareLaunchArgument('safety_margin', default_value='0.05'),
        DeclareLaunchArgument('execute', default_value='false'),
        DeclareLaunchArgument('virtual_odom', default_value='false'),
        # RViz Fixed Frame=map needs map->odom to exist at all; the sole
        # test-mode publisher is preview_path_follower.py, which aligns it
        # to the path's own start pose as soon as both are available (see
        # _maybe_prealign), not just after start_following is called.
        DeclareLaunchArgument('publish_map_to_odom', default_value='true'),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('forward_speed_mps', default_value='0.25'),
        DeclareLaunchArgument('reverse_speed_mps', default_value='0.20'),
        DeclareLaunchArgument('start_rviz', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='robot_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description,
                          'use_sim_time': False}]),
        Node(package='joint_state_publisher', executable='joint_state_publisher',
             name='joint_state_publisher', output='screen',
             parameters=[{'use_sim_time': False}]),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             output='screen', parameters=[{'yaml_filename': map_yaml}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_map', output='screen', parameters=[
                 {'autostart': True, 'node_names': ['map_server']}]),
        Node(package='t_parking_sim', executable='slam_map_path_preview.py',
             name='slam_map_path_preview', output='screen', parameters=[{
                 'map_yaml': map_yaml,
                 'start_side': LaunchConfiguration('start_side'),
                 'vehicle_length': ParameterValue(LaunchConfiguration('vehicle_length'), value_type=float),
                 'vehicle_width': ParameterValue(LaunchConfiguration('vehicle_width'), value_type=float),
                 'wheel_base': ParameterValue(LaunchConfiguration('wheel_base'), value_type=float),
                 'max_steering_deg': ParameterValue(LaunchConfiguration('max_steering_deg'), value_type=float),
                 'safety_margin': ParameterValue(LaunchConfiguration('safety_margin'), value_type=float),
             }]),
        Node(package='t_parking_sim', executable='preview_path_follower.py',
             name='preview_path_follower', output='screen',
             condition=IfCondition(LaunchConfiguration('execute')), parameters=[{
                 'wheel_base': ParameterValue(LaunchConfiguration('wheel_base'), value_type=float),
                 'max_steering_deg': ParameterValue(LaunchConfiguration('max_steering_deg'), value_type=float),
                 'forward_speed_mps': ParameterValue(LaunchConfiguration('forward_speed_mps'), value_type=float),
                 'reverse_speed_mps': ParameterValue(LaunchConfiguration('reverse_speed_mps'), value_type=float),
                 'auto_start': ParameterValue(LaunchConfiguration('auto_start'), value_type=bool),
                 'publish_map_to_odom': ParameterValue(
                     LaunchConfiguration('publish_map_to_odom'), value_type=bool),
             }]),
        # Sensorless-only source of truth for motion: re-integrates the
        # REAL /lidar_drive + /lidar_wheel + /lidar_stop MCU commands (not
        # a pre-conversion Twist) into a virtual /mcu/odom, in the exact
        # message shape hanlacar/T870_MCU's own bridge_node.py publishes.
        # Never runs in real-vehicle mode (virtual_odom:=false) -- the
        # real bridge is the only /mcu/odom source there.
        Node(package='t_parking_sim', executable='virtual_mcu_odom.py',
             name='virtual_mcu_odom', output='screen',
             condition=IfCondition(LaunchConfiguration('virtual_odom')),
             parameters=[{
                 'wheelbase_m': ParameterValue(LaunchConfiguration('wheel_base'), value_type=float),
                 'max_steering_deg': ParameterValue(LaunchConfiguration('max_steering_deg'), value_type=float),
                 # Matches the real bridge_node.py's own status_poll_hz
                 # (t870_mcu.yaml: 5.0) -- see virtual_mcu_odom.py.
                 'publish_rate_hz': 5.0,
                 'command_timeout_sec': 0.50,
             }]),
        # The ONE place /odom + odom->base_footprint come from, real or
        # virtual (see mcu_odom_adapter.py's module docstring).
        Node(package='t_parking_sim', executable='mcu_odom_adapter.py',
             name='mcu_odom_adapter', output='screen',
             parameters=[{
                 'input_topic': '/mcu/odom', 'output_topic': '/odom',
                 'odom_frame': 'odom', 'base_frame': 'base_footprint',
                 'publish_tf': True, 'timeout_sec': 0.5,
             }]),
        Node(package='t_parking_sim', executable='cmd_vel_to_lidar_cmd.py',
             name='preview_cmd_vel_to_lidar_cmd', output='screen',
             condition=IfCondition(LaunchConfiguration('execute')), parameters=[{
                 'input_topic': '/t_parking/preview_cmd_vel',
                 'wheel_base': ParameterValue(LaunchConfiguration('wheel_base'), value_type=float),
                 'steering_limit_deg': ParameterValue(LaunchConfiguration('max_steering_deg'), value_type=float),
                 'mcu_wheel_limit_deg': 27,
                 # /lidar_drive contract: forward=1.00, reverse=-1.00, stop=0.00
                 # (see final report §11). No separate "straight" stage here --
                 # keep forward_straight_drive_stage equal to forward_drive_stage
                 # so this virtual-test converter always emits exactly 1.0,
                 # matching auto_t_parking.launch.py's real-vehicle converter.
                 'forward_drive_stage': 1.0,
                 'forward_straight_drive_stage': 1.0,
                 'turn_threshold_deg': 5.0,
                 'reverse_drive_stage': -1.0,
                 'output_frequency': 10.0,
                 'input_timeout_sec': 0.50,
             }]),
        Node(package='rviz2', executable='rviz2', name='rviz2', output='screen',
             arguments=['-d', PathJoinSubstitution([share, 'rviz', 'nav2_mapping.rviz'])],
             condition=IfCondition(LaunchConfiguration('start_rviz'))),
    ])
