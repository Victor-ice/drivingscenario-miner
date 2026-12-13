"""Every threshold used by the tag rules, in one place. Starting points, checked on real data.

Values marked "Adjusted after judging" were changed once, after the owner judged up to 10
sampled hits per tag by eye (2026-12-13). Precision after a fix was not re-judged.
"""

# pedestrian_in_path: a pedestrian centre at least this far ahead of the ego origin (m, ego x)...
# Adjusted after judging: none (any x > 0) -> 3.5. The ego origin is the rear axle and the
# front bumper is ~3.4 m ahead of it (Renault Zoe), so x < 3.5 is beside the car, not in its
# path. Judged 9/10; the one wrong hit was a pedestrian at x = 0.38, y = 2.39. The 9 correct
# hits all had x >= 8.0. On mini this removes 1 of 53 hits.
PED_PATH_X_MIN = 3.5
# ...and at most this far ahead (metres, ego x)...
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
# cut_in / congestion: a vehicle counts only if its heading is within this of the ego's (deg).
# Adjusted after judging: no heading check -> 30. cut_in was judged 2/18: the 16 wrong hits
# were crossing or oncoming traffic, heading 42-156 deg off ours; the 2 correct hits (one car
# pulling out in scene-0103) were at 18 and 27 deg. congestion was judged 0/3: every vehicle
# it counted was oncoming (about -153 to -158 deg).
SAME_DIRECTION_DEG = 30.0
# cut_in: how far back in the scene to look for the earlier lateral position (s).
HISTORY_SECONDS = 3.0
# first_in_line: a stop line this far ahead of the ego (m)...
FIRST_IN_LINE_X_MAX = 15.0
# ...and within this lateral distance (m).
FIRST_IN_LINE_Y_MAX = 3.0
# first_in_line: half width of the corridor between ego and stop line that must hold no
# vehicle (m)...
CORRIDOR_HALF_WIDTH = 1.75
# ...starting this far ahead of the ego origin (m, ego x). The origin is the rear axle and the
# front bumper is ~3.4 m ahead, so this start lies inside our own car: unchanged since rules-v1.
# On mini every stopped sample with a stop line ahead has it 1.4-4.27 m ahead, so the corridor
# never held a vehicle centre: the check rejected 0 of 106 stopped samples.
FIRST_IN_LINE_CORRIDOR_X_MIN = 2.0
# congestion: ego slower than this (m/s)...
CONGESTION_SPEED = 2.0
# ...with at least this many vehicles ahead...
CONGESTION_MIN_VEHICLES = 3
# ...within this lateral distance (m)...
CONGESTION_Y_MAX = 5.5
# ...at most this far ahead of the ego origin (m, ego x; same range as cut_in)...
CONGESTION_X_MAX = 30.0
# ...and at least this far ahead of the ego origin (m, ego x): in front of our front bumper.
# Adjusted after judging together with SAME_DIRECTION_DEG (one condition: "vehicles ahead of
# us going our way"); before, any x > 0 counted, including cars beside us (x = 0.19, 1.04).
CONGESTION_X_MIN = 3.5
# night: CAM_FRONT mean grey level (0-255) below this. Chosen from mini's per-sample brightness:
# the 7 non-night scenes span 93.2-114.5 (lowest: scene-0061 at 93.2); the 3 'Night' scenes
# (1077: 27.7-65.0, 1100: 59.5-75.8, 1094: 48.7-102.7) lie below 83.5 except 13
# lit-street samples of scene-1094 at 93.4-102.7. Nothing falls between 83.5 and 93.2, so 90
# sits in that gap: 27 of scene-1094's 40 samples, all of 1077 and 1100, no day sample.
NIGHT_BRIGHTNESS = 90.0
# rain: these scene-description phrases mention rain but do not mean it is raining.
# Adjusted after judging: none -> "after rain". Judged 0/10: every hit was scene-1094
# "Night, after rain", a wet road with no falling rain. Mini has no raining scene, so rain
# now has 0 hits on mini (a data limit, not a bug).
NOT_RAIN_PHRASES = ("after rain",)
# Stamped on every rule tag row so a later rule change is distinguishable.
# rules-v1: the rules as first written, which the owner judged. rules-v2: after the four
# judged fixes (pedestrian_in_path, rain, cut_in, congestion). `tag` replaces every
# source='rules' row, so only the current version is ever stored.
RULES_VERSION = "rules-v2"
