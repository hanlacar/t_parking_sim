# t_parking_sim

ROS 2 Jazzy 실차용 저장 지도 위치추정, LiDAR 주차공간 판단, T주차 경로 생성 및 MCU 명령 변환 패키지입니다.

기본 실행 파일은 `launch/auto_t_parking.launch.py`, 기본 지도는 `maps/real_parking_map.yaml`입니다. 실행 방법과 안전 절차는 워크스페이스 최상위 `README.md`를 참고하십시오.

경로 표시 전용 실행 파일은 `launch/slam_map_path_preview.launch.py`입니다.
임의의 T형 ROS 저장 지도를 `map:=/절대경로/map.yaml`로 전달하고,
`start_side:=left` 또는 `right`를 선택합니다. 이 실행은 구동 명령을 발행하지
않습니다.
# LiDAR 없는 경로/명령 검증 모드

`no_lidar_path_test.launch.py`는 저장 지도와 MCU의 `/odom`만 사용합니다.
AMCL과 장애물 검출은 사용하지 않으며, 지정한 지도 좌표에 odom 원점을
고정합니다. 실제 실내 장애물은 전혀 보지 못하므로 **차량 바퀴를 띄우거나
구동 전원을 차단한 벤치 테스트에서만** 사용하십시오.

MCU는 시작할 때 `/odom`이 `(0, 0, 0)`이어야 합니다. `initial_pose_*`는
RViz의 `2D Pose Estimate`가 아니라 저장 지도 위에서 차량을 놓을 가상
좌표입니다. 먼저 `execute:=false`로 경로만 확인합니다.

```bash
ros2 launch t_parking_sim no_lidar_path_test.launch.py \
  map:=$HOME/t_parking_ws/src/t_parking_sim/maps/real_parking_map.yaml \
  initial_pose_x:=0.0 initial_pose_y:=0.0 initial_pose_yaw:=0.0 \
  target_slot:=slot_1 auto_start:=false execute:=false

ros2 service call /t_parking/start std_srvs/srv/Trigger "{}"
ros2 topic echo /t_parking/planned_path --once
```

경로가 RViz에서 정상인 것을 확인한 뒤, 바퀴를 띄운 상태에서만 launch의
`execute:=true`로 다시 실행하십시오. 출력 확인 토픽은 `/lidar_drive`,
`/lidar_wheel`, `/lidar_stop`입니다.
