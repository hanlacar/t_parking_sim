"""Bring up the LiDAR/SLAM dynamic parking-slot detection pipeline:
parking_slot_detector.py -> parking_slot_tracker.py, plus
parking_safety_monitor.py watching the run for the spec's stop conditions.

Included by auto_t_parking.launch.py / auto_parallel_parking.launch.py when
launched with slot_source:=dynamic; can also be run standalone (e.g. for
RViz-only inspection of what the detector sees while driving manually).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare('t_parking_sim')
    use_sim_time = LaunchConfiguration('use_sim_time')
    vehicle_spec_yaml = PathJoinSubstitution(
        [package_share, 'config', 'vehicle_spec.yaml'])

    detector = Node(
        package='t_parking_sim',
        executable='parking_slot_detector.py',
        name='parking_slot_detector',
        output='screen',
        parameters=[
            vehicle_spec_yaml,
            {'use_sim_time': ParameterValue(use_sim_time, value_type=bool)},
        ],
    )

    tracker = Node(
        package='t_parking_sim',
        executable='parking_slot_tracker.py',
        name='parking_slot_tracker',
        output='screen',
        parameters=[
            {'use_sim_time': ParameterValue(use_sim_time, value_type=bool)},
        ],
    )

    safety_monitor = Node(
        package='t_parking_sim',
        executable='parking_safety_monitor.py',
        name='parking_safety_monitor',
        output='screen',
        parameters=[
            vehicle_spec_yaml,
            {'use_sim_time': ParameterValue(use_sim_time, value_type=bool)},
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        detector,
        tracker,
        safety_monitor,
    ])
