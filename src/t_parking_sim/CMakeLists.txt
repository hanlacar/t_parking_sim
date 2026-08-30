cmake_minimum_required(VERSION 3.8)
project(t_parking_sim)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_core REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_regulated_pure_pursuit_controller REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ParkingSlot.msg"
  "msg/ParkingSlotArray.msg"
  DEPENDENCIES builtin_interfaces std_msgs
)

add_library(direction_locked_rpp SHARED
  controller/direction_locked_rpp.cpp
)
target_compile_features(direction_locked_rpp PUBLIC cxx_std_17)
target_include_directories(direction_locked_rpp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(direction_locked_rpp
  geometry_msgs
  nav2_core
  nav2_costmap_2d
  nav2_regulated_pure_pursuit_controller
  nav_msgs
  pluginlib
  rclcpp
  std_msgs
  tf2
)
pluginlib_export_plugin_description_file(nav2_core direction_locked_rpp_plugin.xml)

install(
  DIRECTORY
    launch
    config
    behavior_trees
    rviz
    maps
    urdf
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  TARGETS direction_locked_rpp
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(PROGRAMS
  scripts/auto_parallel_parking.py
  scripts/auto_t_parking.py
  scripts/cmd_vel_to_lidar_cmd.py
  scripts/compute_path_test.py
  scripts/lidar_visibility_check.py
  scripts/mcu_odom_adapter.py
  scripts/parking_candidate_planner.py
  scripts/parking_execution_manager.py
  scripts/parking_geometry.py
  scripts/parking_goal_generator.py
  scripts/parking_mode_publisher.py
  scripts/parking_path_validator.py
  scripts/parking_safety_monitor.py
  scripts/parking_slot_detector.py
  scripts/parking_slot_tracker.py
  scripts/preview_path_follower.py
  scripts/scan_filter.py
  scripts/slam_map_path_preview.py
  scripts/virtual_mcu_odom.py
  scripts/virtual_vehicle_odom.py
  DESTINATION lib/${PROJECT_NAME}
)
# The parking_* helper modules above (parking_geometry.py, etc.) are plain
# importable modules, not just node entry points: `ros2 run` executes an
# installed script directly (via its shebang), which is equivalent to
# `python3 <script>`, so Python puts that script's own directory
# (lib/${PROJECT_NAME}) at the front of sys.path -- `import parking_geometry`
# from auto_t_parking.py etc. therefore resolves without any extra PYTHONPATH
# setup, and scripts/ is also added to PYTHONPATH by the BUILD_TESTING block
# below so the unittest modules can import them without a colcon install.

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  file(GLOB parking_unit_tests test/test_*.py)
  foreach(_test_file ${parking_unit_tests})
    get_filename_component(_test_name ${_test_file} NAME_WE)
    add_test(
      NAME ${_test_name}
      COMMAND ${Python3_EXECUTABLE} -m unittest discover
              -s ${CMAKE_CURRENT_SOURCE_DIR}/test -p "${_test_name}.py" -v
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    # test_slot_tracker.py imports the rosidl-generated t_parking_sim.msg
    # package (ParkingSlot/ParkingSlotArray); that module only exists under
    # the build tree's rosidl_generator_py output (or the install space)
    # until this package is installed, so it must be on PYTHONPATH here too.
    set_tests_properties(${_test_name} PROPERTIES
      ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/scripts:${CMAKE_BINARY_DIR}/rosidl_generator_py:$ENV{PYTHONPATH}")
  endforeach()
endif()

ament_package()
