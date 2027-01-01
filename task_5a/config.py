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
# Measured on track: wheels are straight at ~1560, and 1200 gave only a 36 cm turning radius
# while the inner-lane bend needs 30 cm.
SERVO_CENTER_US = 1560
SERVO_MIN_US = 1105
SERVO_MAX_US = 2015
INVERT_STEERING = True

# --- Camera Settings ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- Driving & PD Tuning ---
# Speeds are motor PWM duty: 0.0 = stop, 1.0 = full battery voltage.
BASE_SPEED = 0.70           # straights
TURN_SPEED = 0.45           # tight bends
LOST_SPEED = 0.20           # no lane lines in this frame
SPEED_STEP_UP = 0.04        # max speed increase per frame; slowing down is immediate
LOOKAHEAD_CM = 35.0         # steering target distance ahead of the rear axle
# PD steering:  steering = KP * error + KD * (change of error)
#   error > 0 means the lane centre is to our right, so we steer right (+).
#   steering is a fraction of full lock: -1.0 = full left, 0 = straight, +1.0 = full right.
# Why KP = 0.0028 (pure pursuit geometry):
#   wheel angle = atan(2 * wheelbase * x / lookahead^2), wheelbase = 12 cm, lookahead = 35 cm
#   x = 1 cm  ->  about 0.020 rad.  Full lock is about 0.40 rad, so 1 cm = 0.05 of full lock.
#   The error is in pixels at 18.4 px per cm  ->  0.05 / 18.4 = 0.0027 per pixel.
KP = 0.0028          # geometric gain for a 35 cm lookahead and 12 cm wheelbase
KD = 0.0030          # per nominal 20 fps frame, dt-corrected & filtered in controller.py

# --- Lost-Lane Safety Stop ---
LOST_LANE_STOP_FRAMES = 15   # consecutive near-row HOLD frames (~0.75 s) before motors stop

# --- HSV Color Ranges  ---
# Dashes measured blue-tinted on track (S ~96, V ~183), so S <= 50 never matched at any exposure
# HSV = hue (colour, 0-180), saturation (0 = grey, 255 = pure colour), value (brightness).
# These ranges are only used by the display/log solver in vision.py, not for steering.
WHITE_LOWER = (0, 0, 100)
WHITE_UPPER = (180, 110, 255)
YELLOW_LOWER = (15, 55, 100)
YELLOW_UPPER = (42, 255, 255)
