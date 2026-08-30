"""Real-vehicle T-parking using a saved SLAM map, AMCL, Nav2, and LiDAR."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare('t_parking_sim')
    use_sim_time = LaunchConfiguration('use_sim_time')
    start_rviz = LaunchConfiguration('start_rviz')
    map_yaml = LaunchConfiguration('map')
    initial_pose_x = LaunchConfiguration('initial_pose_x')
    initial_pose_y = LaunchConfiguration('initial_pose_y')
    initial_pose_yaw = LaunchConfiguration('initial_pose_yaw')
    auto_start = LaunchConfiguration('auto_start')
    execute = LaunchConfiguration('execute')
    return_to_entrance = LaunchConfiguration('return_to_entrance')

    default_map = PathJoinSubstitution([package_share, 'maps', 'real_parking_map.yaml'])
    vehicle_spec = PathJoinSubstitution([package_share, 'config', 'vehicle_spec.yaml'])
    parking_params = PathJoinSubstitution([package_share, 'config', 't_parking_auto.yaml'])

    localization_and_nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            package_share, 'launch', 'saved_map_nav.launch.py'])),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'start_rviz': start_rviz,
            'map': map_yaml,
            'initial_pose_x': initial_pose_x,
            'initial_pose_y': initial_pose_y,
            'initial_pose_yaw': initial_pose_yaw,
            'cmd_vel_output_topic': '/t_parking/cmd_vel_control',
        }.items())

    slot_detection = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            package_share, 'launch', 'dynamic_slot_detection.launch.py'])),
        launch_arguments={'use_sim_time': use_sim_time}.items())

    auto_parking = Node(
        package='t_parking_sim', executable='auto_t_parking.py', name='t_parking_auto',
        output='screen', parameters=[parking_params, vehicle_spec, {
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            'auto_start': ParameterValue(auto_start, value_type=bool),
            'execute': ParameterValue(execute, value_type=bool),
            'slot_source': 'dynamic',
            'return_to_entrance': ParameterValue(return_to_entrance, value_type=bool),
            'freeze_slam_during_execution': False,
        }])

    command_converter = Node(
        package='t_parking_sim', executable='cmd_vel_to_lidar_cmd.py',
        name='cmd_vel_to_lidar_cmd', output='screen', parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            'input_topic': '/t_parking/cmd_vel_control',
            'wheel_base': 0.73,  # MCU measured (T870_MCU wheelbase_m)
            'steering_limit_deg': 27.0,
            'mcu_wheel_limit_deg': 27,
            'stopped_speed_epsilon': 0.01,
            'forward_drive_stage': 1.0,
            'reverse_drive_stage': -1.0,
            'output_frequency': 10.0,
            'input_timeout_sec': 0.50,
        }])

    mode_publisher = Node(
        package='t_parking_sim', executable='parking_mode_publisher.py',
        name='parking_mode_publisher', output='screen', parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
            'mode': 'T_PARK', 'publish_hz': 2.0,
        }])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('start_rviz', default_value='true'),
        DeclareLaunchArgument('map', default_value=default_map),
        DeclareLaunchArgument('initial_pose_x', default_value='0.0'),
        DeclareLaunchArgument('initial_pose_y', default_value='0.0'),
        DeclareLaunchArgument('initial_pose_yaw', default_value='0.0'),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('execute', default_value='false'),
        # Parking-only ("PARKED" and stop) is NOT the completed task -- the
        # vehicle must also exit. Default true so a real run drives the
        # forward-right exit and only reports SUCCESS after it returns to
        # the course entrance; override with return_to_entrance:=false to
        # deliberately stop and hold PARKED instead.
        DeclareLaunchArgument('return_to_entrance', default_value='true'),
        localization_and_nav, slot_detection, auto_parking,
        command_converter, mode_publisher,
    ])
