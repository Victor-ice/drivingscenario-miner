"""Every threshold used by the tag rules, in one place. Starting points, checked on real data."""

# pedestrian_in_path: a pedestrian centre this far ahead of the ego (metres, ego x)...
PED_PATH_X_MAX = 20.0
# ...and this close to its centreline (metres, |ego y|).
PED_PATH_Y_MAX = 2.5
# pedestrian_on_crosswalk / cyclist: only look at things within this distance of the ego (m).
NEAR_RADIUS = 30.0
# stopped / first_in_line: speed below this counts as standing still (m/s).
STOPPED_SPEED = 0.5
# hard_braking: strongest deceleration around the sample at or below this (m/s^2, braking < 0).
HARD_BRAKE_ACCEL = -3.0
# turning_left / turning_right: yaw rate magnitude at or above this (rad/s, about 6 deg/s)...
TURN_YAW_RATE = 0.1
# ...while moving at least this fast (m/s), so a stationary ego does not "turn".
TURN_MIN_SPEED = 1.0
# cut_in: a vehicle was at least this far from the ego centreline earlier (m)...
CUT_IN_Y_FROM = 2.0
# ...and is now within this lateral distance (m)...
CUT_IN_Y_TO = 1.0
# ...and ahead of the ego by no more than this (m).
CUT_IN_X_MAX = 30.0
# cut_in: how far back in the scene to look for the earlier lateral position (s).
HISTORY_SECONDS = 3.0
# first_in_line: a stop line this far ahead of the ego (m)...
FIRST_IN_LINE_X_MAX = 15.0
# ...and within this lateral distance (m).
FIRST_IN_LINE_Y_MAX = 3.0
# first_in_line: half width of the corridor between ego and stop line that must hold no vehicle (m).
CORRIDOR_HALF_WIDTH = 1.75
# congestion: ego slower than this (m/s)...
CONGESTION_SPEED = 2.0
# ...with at least this many vehicles ahead...
CONGESTION_MIN_VEHICLES = 3
# ...within this lateral distance (m).
CONGESTION_Y_MAX = 5.5
# night: CAM_FRONT mean grey level (0-255) below this. Chosen from mini's per-sample brightness:
# the 7 non-night scenes span 93.2-114.5 (lowest: scene-0061 at 93.2); the 3 'Night' scenes
# (1077: 27.7-65.0, 1100: 59.5-75.8, 1094: 48.7-102.7) lie below 83.5 except 13
# lit-street samples of scene-1094 at 93.4-102.7. Nothing falls between 83.5 and 93.2, so 90
# sits in that gap: 27 of scene-1094's 40 samples, all of 1077 and 1100, no day sample.
NIGHT_BRIGHTNESS = 90.0
# Stamped on every rule tag row so a later rule change is distinguishable.
RULES_VERSION = "rules-v1"
