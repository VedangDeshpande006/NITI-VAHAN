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
DASH_LEVEL_LOW = 180         # dashes darker than this: expose longer
DASH_LEVEL_HIGH = 235        # dashes brighter than this: expose shorter
EXPOSURE_MIN = 20            # units of 100 us
EXPOSURE_MAX = 180           # 18 ms; longer smears the dashes while driving
KERB_TO_DASH = 1.5           # the dashes look this much brighter than the yellow line (median of 5 laps)
GAIN_MAX = 60                # extra amplification, only used when EXPOSURE_MAX is not enough

# --- Driving & PD Tuning ---
# Speeds are motor PWM duty: 0.0 = stop, 1.0 = full battery voltage.
BASE_SPEED = 0.55           # straights
TURN_SPEED = 0.43           # tight bends
LOST_SPEED = 0.20           # no lane lines in this frame
SPEED_STEP_UP = 0.04        # max speed increase per frame; slowing down is immediate
AIM_RIGHT_CM = {"outer": 1.0, "inner": -0.6}  # aim this far right of the lane middle
LOOKAHEAD_CM = 40.0         # steering target distance ahead of the rear axle
TURN_LATER_RIGHT_CM = 6.0   # act on a target to the right this much later; more = right turns start later
TURN_LATER_LEFT_CM = 10.0   # same for targets to the left (the tight bend N7-N8); too small cuts onto yellow
CM_PER_S = 57.0             # real speed = (speed setting + SPEED_OFFSET) * CM_PER_S, fitted to
SPEED_OFFSET = 0.13         #   the lap times at 0.35 and 0.50
# PD steering:  steering = KP * error + KD * (change of error)
#   error > 0 means the lane centre is to our right, so we steer right (+).
#   steering is a fraction of full lock: -1.0 = full left, 0 = straight, +1.0 = full right.
# Where KP comes from (pure pursuit geometry):
#   A target x cm to the side at L = 40 cm needs a turning radius of L*L / (2*x).
#   Fitted to the logs: full right steering gives a radius of about 28 cm.
#   steering = 28 / radius = 28 * 2*x / (40*40) = 0.035 * x
#   The error is in pixels at 18.4 px per cm  ->  0.035 / 18.4 = 0.0019 per pixel.
#   On the track 0.0019 ran towards the yellow line in right bends (target 17-20 cm to the side instead
#   of 16) and 0.0022 towards the dashes (15 cm), so we use the value in between.
#   Fine-tuned on two laps filmed from above (2 Jan), by measuring the tyres in every frame.
KP = 0.00197
KD = 0.0063                 # per nominal 20 fps frame, dt-corrected & filtered in controller.py
STEER_LEFT_GAIN = 0.84      # filmed from above: full left turns in 22 cm, full right in 31 cm; 0.88 cut onto yellow at N7-N8
STEER_RATE = 8.0            # max steering change per second (full left to full right in 0.25 s)

# --- Stop After One Lap ---
FINISH_SPEED = 0.25         # top speed once the start is in view; faster rolls past it (0.50: 22 cm, 0.35: 15 cm)
FINISH_ON_FLOOR = ("inner",)  # these lanes measure the distance to the start from the marks on the floor
FINISH_SLOW_CM = 22.0       # slow down this far before the start
FINISH_ROLL_CM = 3.0        # stop command this far before it: reaction time and rolling
LAP_CM = {"outer": 755.0, "inner": 650.0}   # lap length; a lane not listed here keeps driving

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

# --- Inner Lane ---
# The values above are for the outer lane. The inner lane has tighter right bends (30 cm radius), so it
# gets its own values. The real steering was measured by comparing a filmed lap (rec4I) with its log:
# it turns sharper than assumed, reacts about 0.25 s late and pulls slightly left when "straight".
# With the old values the car therefore swung from line to line.
LANE_SETTINGS = {
    "inner": {
        "BASE_SPEED": 0.55,
        "TURN_SPEED": 0.45,
        "SERVO_CENTER_US": 1512,
        "LOOKAHEAD_CM": 32.0,
        "KP": 0.00297,
        "KD": 0.0074,
        "STEER_LEFT_GAIN": 0.90,
        "TURN_LATER_RIGHT_CM": 2.0,
        "TURN_LATER_LEFT_CM": 4.0,
    },
}


def use_lane(lane_mode):
    """Switch to the values of this lane. The outer lane uses the values at the top."""
    globals().update(LANE_SETTINGS.get(lane_mode, {}))
