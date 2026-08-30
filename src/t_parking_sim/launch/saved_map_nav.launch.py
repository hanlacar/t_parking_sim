"""Saved-map localization and minimal Nav2 for the real vehicle."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetLaunchConfiguration, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _validate_saved_map(context):
    requested = LaunchConfiguration('map').perform(context)
    map_yaml = os.path.abspath(os.path.expandvars(os.path.expanduser(requested)))
    if not os.path.isfile(map_yaml):
        raise RuntimeError(f'Saved map YAML does not exist: {map_yaml}')
    image_name = None
    with open(map_yaml, encoding='utf-8') as stream:
        for line in stream:
            key, separator, value = line.partition(':')
            if separator and key.strip() == 'image':
                image_name = value.strip().strip('"\'')
                break
    if not image_name:
        raise RuntimeError(f'Saved map YAML has no image entry: {map_yaml}')
    image_path = os.path.expandvars(os.path.expanduser(image_name))
    if not os.path.isabs(image_path):
        image_path = os.path.join(os.path.dirname(map_yaml), image_path)
    if not os.path.isfile(image_path):
        raise RuntimeError(f'Saved map image does not exist: {image_path}')
    return [SetLaunchConfiguration('map', map_yaml)]


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    start_rviz = LaunchConfiguration('start_rviz')
    map_yaml = LaunchConfiguration('map')
    initial_pose_x = LaunchConfiguration('initial_pose_x')
    initial_pose_y = LaunchConfiguration('initial_pose_y')
    initial_pose_yaw = LaunchConfiguration('initial_pose_yaw')
    cmd_vel_output_topic = LaunchConfiguration('cmd_vel_output_topic')
    package_share = FindPackageShare('t_parking_sim')
    default_map = PathJoinSubstitution([package_share, 'maps', 'real_parking_map.yaml'])
    nav2_params = PathJoinSubstitution([package_share, 'config', 'nav2_params.yaml'])
    rviz_config = PathJoinSubstitution([package_share, 'rviz', 'nav2_mapping.rviz'])
    urdf_xacro = PathJoinSubstitution([package_share, 'urdf', 'turtle_car.urdf.xacro'])

    # Gazebo-free kinematic model: robot_state_publisher turns the xacro into
    # /robot_description + the fixed base_link->laser_link/rear_laser_link
    # TFs that RViz's RobotModel display and auto_t_parking.py's rear-scan
    # TF lookups both depend on. joint_state_publisher supplies the zero
    # steering/wheel joint states robot_state_publisher needs for the
    # non-fixed joints (no real joint feedback exists on this vehicle).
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

    # Real vehicle: hanlacar/T870_MCU's bridge_node.py (run separately, on
    # ~/T870_MCU/install/setup.bash) publishes /mcu/odom only, not /odom --
    # this adapter is the one place /odom + odom->base_footprint come from,
    # matching the identical wiring the sensorless launches use with
    # virtual_mcu_odom.py standing in for the real bridge.
    mcu_odom_adapter = Node(
        package='t_parking_sim', executable='mcu_odom_adapter.py',
        name='mcu_odom_adapter', output='screen', parameters=[{
            'input_topic': '/mcu/odom', 'output_topic': '/odom',
            'odom_frame': 'odom', 'base_frame': 'base_footprint',
            'publish_tf': True, 'timeout_sec': 0.5}])

    scan_filter = Node(package='t_parking_sim', executable='scan_filter.py', name='scan_filter', output='screen', parameters=[{
        'use_sim_time': ParameterValue(use_sim_time, value_type=bool), 'odom_frame': 'odom'}])
    map_server = Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen', parameters=[{
        'use_sim_time': ParameterValue(use_sim_time, value_type=bool), 'yaml_filename': map_yaml}])
    amcl = Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen', parameters=[nav2_params, {
        'use_sim_time': ParameterValue(use_sim_time, value_type=bool),
        'initial_pose.x': ParameterValue(initial_pose_x, value_type=float),
        'initial_pose.y': ParameterValue(initial_pose_y, value_type=float),
        'initial_pose.yaw': ParameterValue(initial_pose_yaw, value_type=float),
    }], remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')])
    localization_lifecycle = Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
        name='lifecycle_manager_localization', output='screen', parameters=[{
            'use_sim_time': ParameterValue(use_sim_time, value_type=bool), 'autostart': True,
            'node_names': ['map_server', 'amcl']}])
    navigation = IncludeLaunchDescription(PythonLaunchDescriptionSource(PathJoinSubstitution([
        package_share, 'launch', 'nav2_minimal.launch.py'])), launch_arguments={
            'use_sim_time': use_sim_time, 'params_file': nav2_params, 'log_level': 'info',
            'cmd_vel_output_topic': cmd_vel_output_topic}.items())
    rviz = Node(package='rviz2', executable='rviz2', name='t_parking_real_rviz', output='screen',
        arguments=['-d', rviz_config], parameters=[{'use_sim_time': ParameterValue(use_sim_time, value_type=bool)}],
        condition=IfCondition(start_rviz))

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('start_rviz', default_value='true'),
        DeclareLaunchArgument('map', default_value=default_map),
        DeclareLaunchArgument('initial_pose_x', default_value='0.0'),
        DeclareLaunchArgument('initial_pose_y', default_value='0.0'),
        DeclareLaunchArgument('initial_pose_yaw', default_value='0.0'),
        DeclareLaunchArgument('cmd_vel_output_topic', default_value='/cmd_vel'),
        OpaqueFunction(function=_validate_saved_map),
        robot_state_publisher, joint_state_publisher, mcu_odom_adapter,
        scan_filter, map_server, amcl,
        localization_lifecycle, TimerAction(period=3.0, actions=[navigation]),
        TimerAction(period=5.0, actions=[rviz]),
    ])
