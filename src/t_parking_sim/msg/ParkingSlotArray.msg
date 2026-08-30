# header.frame_id is informational only; each ParkingSlot carries its own
# frame_id since candidates may briefly be expressed in "odom" before the
# tracker freezes them into "map".
std_msgs/Header header
ParkingSlot[] slots
