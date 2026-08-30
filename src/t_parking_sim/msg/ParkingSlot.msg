# A single detected/tracked parking-slot candidate, expressed in `frame_id`
# (always "map" once confirmed -- see parking_slot_tracker.py). Produced by
# parking_slot_detector.py (raw candidates) and parking_slot_tracker.py
# (multi-frame-confirmed candidates).

string slot_id

# Slot center and long-axis orientation, meters / radians, in frame_id.
float64 center_x
float64 center_y
float64 yaw

# Slot footprint size, meters. width = short (lateral) extent,
# depth = long (into-the-bay) extent.
float64 width
float64 depth

# One of: T_PARK, PARALLEL_PARK, ANGLED, UNKNOWN
string slot_type

# One of: FREE, BLOCKED, UNKNOWN
string occupancy_state

# [0.0, 1.0] multi-frame confidence accumulated by the tracker.
float64 confidence

# Fraction of interior slot cells/points classified as occupied, [0.0, 1.0].
float64 obstacle_ratio

# Smallest clearance, meters, observed between the slot boundary and any
# nearby obstacle (entrance, interior, and inner-boundary checks combined).
float64 minimum_clearance

builtin_interfaces/Time timestamp
string frame_id

# --- slot_type string constants ---
string T_PARK=T_PARK
string PARALLEL_PARK=PARALLEL_PARK
string ANGLED=ANGLED
string TYPE_UNKNOWN=UNKNOWN

# --- occupancy_state string constants ---
string FREE=FREE
string BLOCKED=BLOCKED
string OCCUPANCY_UNKNOWN=UNKNOWN
