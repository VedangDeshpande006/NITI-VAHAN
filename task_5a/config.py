# config.py - every number you may want to tune, in one place.
# TO REWRITE IT YOURSELF: start here. First pins, then servo limits, then speeds, then KP / KD.
# Change ONE value at a time and compare the run logs before and after.

# --- Motor Pins (DRV8835) ---
LEFT_MOTOR_PIN_1 = 17
LEFT_MOTOR_PIN_2 = 27
RIGHT_MOTOR_PIN_1 = 22
RIGHT_MOTOR_PIN_2 = 23

DRIVER_MODE = "IN_IN"
INVERT_LEFT_MOTOR = True
INVERT_RIGHT_MOTOR = True

# --- Servo Settings (MG90S) ---
SERVO_PIN = 13
# Fitted to two track laps: wheels are straight at ~1538 (at 1560 the car pulled to the left).
# The steering is mounted inverted: a LOWER pulse turns RIGHT. Inner-lane bends need a 30 cm radius.
SERVO_CENTER_US = 1538
SERVO_MIN_US = 1105
SERVO_MAX_US = 2015
INVERT_STEERING = True

# --- Camera Settings ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- Automatic Brightness ---
# Measured: exposure 40 / 80 / 130 / 200 gave dash brightness 87 / 156 / 205 / 246 (255 = clipped).
DASH_LEVEL_LOW = 150         # dashes darker than this: expose longer
DASH_LEVEL_HIGH = 210        # dashes brighter than this: expose shorter
EXPOSURE_MIN = 20            # units of 100 us
EXPOSURE_MAX = 200           # 20 ms; longer smears the dashes while driving
GAIN_MAX = 40                # extra amplification, only used when EXPOSURE_MAX is not enough

# --- Driving & PD Tuning ---
# Speeds are motor PWM duty: 0.0 = stop, 1.0 = full battery voltage.
BASE_SPEED = 0.50           # straights
TURN_SPEED = 0.40           # tight bends
LOST_SPEED = 0.20           # no lane lines in this frame
SPEED_STEP_UP = 0.04        # max speed increase per frame; slowing down is immediate
LOOKAHEAD_CM = 40.0         # steering target distance ahead of the rear axle
TURN_LATER_CM = 10.0        # act on a target this much later; more = turns start later (14+ swings)
CM_PER_S = 57.0             # real speed = (speed setting + SPEED_OFFSET) * CM_PER_S, fitted to
SPEED_OFFSET = 0.13         #   the lap times at 0.35 and 0.50
# PD steering:  steering = KP * error + KD * (change of error)
#   error > 0 means the lane centre is to our right, so we steer right (+).
#   steering is a fraction of full lock: -1.0 = full left, 0 = straight, +1.0 = full right.
# Why KP = 0.0019 (pure pursuit geometry):
#   A target x cm to the side at L = 40 cm needs a turning radius of L*L / (2*x).
#   Fitted to the logs: full right steering gives a radius of about 28 cm.
#   steering = 28 / radius = 28 * 2*x / (40*40) = 0.035 * x
#   The error is in pixels at 18.4 px per cm  ->  0.035 / 18.4 = 0.0019 per pixel.
KP = 0.0019
KD = 0.0057                 # per nominal 20 fps frame, dt-corrected & filtered in controller.py
STEER_LEFT_GAIN = 0.80      # left turns need less steering; higher = closer to the kerb at N7-N9
STEER_RATE = 8.0            # max steering change per second (full left to full right in 0.25 s)

# --- Stop After One Lap ---
LAP_CM = {"outer": 755.0}   # lap length along the lane centre; a lane not listed here keeps driving

# --- Lost-Lane Safety Stop ---
LOST_LANE_STOP_FRAMES = 15   # consecutive HOLD frames (0.5 s at 30 fps) before motors stop
MISSED_FRAMES_BRAKE = 2      # camera reads without a picture (0.2 s each) before motors stop

# --- HSV Color Ranges  ---
# Dashes measured blue-tinted on track (S ~96, V ~183), so S <= 50 never matched at any exposure
# HSV = hue (colour, 0-180), saturation (0 = grey, 255 = pure colour), value (brightness).
# These ranges are only used by the display/log solver in vision.py, not for steering.
WHITE_LOWER = (0, 0, 100)
WHITE_UPPER = (180, 110, 255)
YELLOW_LOWER = (15, 55, 100)
YELLOW_UPPER = (42, 255, 255)
