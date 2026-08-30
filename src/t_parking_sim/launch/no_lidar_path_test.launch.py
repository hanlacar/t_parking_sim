"""Bench-only saved-map path and command validation without LiDAR."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('t_parking_sim')
    urdf_xacro = PathJoinSubstitution([share, 'urdf', 'turtle_car.urdf.xacro'])
    use_sim_time = LaunchConfiguration('use_sim_time')
    map_yaml = LaunchConfiguration('map')
    x = LaunchConfiguration('initial_pose_x')
    y = LaunchConfiguration('initial_pose_y')
    yaw = LaunchConfiguration('initial_pose_yaw')
    execute = LaunchConfiguration('execute')
    auto_start = LaunchConfiguration('auto_start')
    target_slot = LaunchConfiguration('target_slot')

    default_map = PathJoinSubstitution([share, 'maps', 'real_parking_map.yaml'])
    nav_params = PathJoinSubstitution([share, 'config', 'nav2_no_lidar_params.yaml'])
    parking_params = PathJoinSubstitution([share, 'config', 't_parking_auto.yaml'])
    vehicle_spec = PathJoinSubstitution([share, 'config', 'vehicle_spec.yaml'])

    # Gazebo-free kinematic model for RViz only; see saved_map_nav.launch.py
    # for the identical robot_state_publisher/joint_state_publisher wiring
    # used in real-vehicle mode.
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

    # MCU odom must start at x=y=yaw=0. This fixed transform places that odom
    # origin at the explicitly supplied pose in the saved map.
    map_to_odom = Node(
        package='tf2_ros', executable='static_transform_publisher',
        name='map_to_odom_no_lidar', output='screen', arguments=[
            '--x', x, '--y', y, '--z', '0.0', '--yaw', yaw,
            '--pitch', '0.0', '--roll', '0.0',
            '--frame-id', 'map', '--child-frame-id', 'odom'])

    nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [share, 'launch', 'nav2_minimal.launch.py'])), launch_arguments={
                'use_sim_time': use_sim_time, 'params_file': nav_params,
                'cmd_vel_output_topic': '/t_parking/cmd_vel_control'}.items())

    parking = Node(
        package='t_parking_sim', executable='auto_t_parking.py',
        name='t_parking_auto', output='screen', parameters=[
            parking_params, vehicle_spec, {
                'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
                'no_lidar_mode': True, 'slot_source': 'fixed',
                'target_slot': target_slot,
                'auto_start': ParameterValue(auto_start, value_type=bool),
                'execute': ParameterValue(execute, value_type=bool),
                'return_to_entrance': False,
                'freeze_slam_during_execution': False}])
    converter = Node(
        package='t_parking_sim', executable='cmd_vel_to_lidar_cmd.py',
        name='cmd_vel_to_lidar_cmd', output='screen', parameters=[{
            'input_topic': '/t_parking/cmd_vel_control', 'wheel_base': 0.73,
            'steering_limit_deg': 27.0, 'mcu_wheel_limit_deg': 27,
            'output_frequency': 10.0, 'input_timeout_sec': 0.50}])
    # Same virtual-MCU-odom -> adapter pipeline as the other sensorless
    # launches, so the vehicle actually moves here too instead of only
    # validating paths against a stationary pose.
    virtual_mcu_odom = Node(
        package='t_parking_sim', executable='virtual_mcu_odom.py',
        name='virtual_mcu_odom', output='screen',
        condition=IfCondition(LaunchConfiguration('virtual_odom')),
        parameters=[{
            'wheelbase_m': 0.73, 'max_steering_deg': 27.0,
            'publish_rate_hz': 5.0, 'command_timeout_sec': 0.50}])
    mcu_odom_adapter = Node(
        package='t_parking_sim', executable='mcu_odom_adapter.py',
        name='mcu_odom_adapter', output='screen', parameters=[{
            'input_topic': '/mcu/odom', 'output_topic': '/odom',
            'odom_frame': 'odom', 'base_frame': 'base_footprint',
            'publish_tf': True, 'timeout_sec': 0.5}])
    mode = Node(
        package='t_parking_sim', executable='parking_mode_publisher.py',
        name='parking_mode_publisher', output='screen',
        parameters=[{'mode': 'T_PARK', 'publish_hz': 2.0}])
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2',
                output='screen', arguments=['-d', PathJoinSubstitution(
                    [share, 'rviz', 'nav2_mapping.rviz'])],
                condition=IfCondition(LaunchConfiguration('start_rviz')))

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('map', default_value=default_map),
        DeclareLaunchArgument('initial_pose_x', default_value='0.0'),
        DeclareLaunchArgument('initial_pose_y', default_value='0.0'),
        DeclareLaunchArgument('initial_pose_yaw', default_value='0.0'),
        DeclareLaunchArgument('target_slot', default_value='slot_1'),
        DeclareLaunchArgument('auto_start', default_value='false'),
        DeclareLaunchArgument('execute', default_value='false'),
        DeclareLaunchArgument('start_rviz', default_value='true'),
        DeclareLaunchArgument('virtual_odom', default_value='true'),
        robot_state_publisher, joint_state_publisher,
        map_server, localization_lifecycle, map_to_odom, nav, parking,
        converter, virtual_mcu_odom, mcu_odom_adapter, mode, rviz])
