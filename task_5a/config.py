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
SERVO_CENTER_US = 1500
SERVO_MIN_US = 1200
SERVO_MAX_US = 1800
INVERT_STEERING = True

# --- Camera Settings ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# --- Driving & PD Tuning ---
BASE_SPEED = 0.16
TURN_SPEED = 0.15
KP = 0.0100
KD = 0.0400          # per nominal 20 fps frame, dt-corrected & filtered in controller.py

# --- Lost-Lane Safety Stop ---
LOST_LANE_STOP_FRAMES = 15   # consecutive near-row HOLD frames (~0.75 s) before motors stop

# --- HSV Color Ranges  ---
# Dashes measured blue-tinted on track (S ~96, V ~183), so S <= 50 never matched at any exposure
WHITE_LOWER = (0, 0, 140)
WHITE_UPPER = (180, 90, 255)
YELLOW_LOWER = (15, 55, 100)
YELLOW_UPPER = (42, 255, 255)
