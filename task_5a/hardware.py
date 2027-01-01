import time
import pigpio
import config

# --- 1. Raspberry Pi GPIO Setup ---
pi = pigpio.pi()
if not pi.connected:
    raise RuntimeError("pigpio daemon nahi chal raha! Pehle 'sudo pigpiod' run karo.")

MOTOR_PINS = [
    config.LEFT_MOTOR_PIN_1,
    config.LEFT_MOTOR_PIN_2,
    config.RIGHT_MOTOR_PIN_1,
    config.RIGHT_MOTOR_PIN_2,
]

for pin in MOTOR_PINS:
    pi.set_mode(pin, pigpio.OUTPUT)
    pi.set_PWM_dutycycle(pin, 0)


# --- 2. Servo Control  ---
def set_steering(value):
    value = max(-1.0, min(1.0, value))

    if config.INVERT_STEERING:
        value = -value

    if value >= 0:
        pulse = config.SERVO_CENTER_US + value * (config.SERVO_MAX_US - config.SERVO_CENTER_US)
    else:
        pulse = config.SERVO_CENTER_US + value * (config.SERVO_CENTER_US - config.SERVO_MIN_US)

    pi.set_servo_pulsewidth(config.SERVO_PIN, int(pulse))


# Motors Control ---
def _drive_motor(pin1, pin2, speed):
    duty = int(abs(speed) * 255)

    if config.DRIVER_MODE == "IN_IN":
        if speed > 0:
            pi.set_PWM_dutycycle(pin1, duty)
            pi.set_PWM_dutycycle(pin2, 0)
        elif speed < 0:
            pi.set_PWM_dutycycle(pin1, 0)
            pi.set_PWM_dutycycle(pin2, duty)
        else:
            pi.set_PWM_dutycycle(pin1, 0)
            pi.set_PWM_dutycycle(pin2, 0)
    else:
        # PHASE/ENABLE mode: pin1 = direction (0/1), pin2 = speed PWM
        pi.write(pin1, 1 if speed >= 0 else 0)
        pi.set_PWM_dutycycle(pin2, duty)


def set_speed(speed):
    speed = max(-1.0, min(1.0, speed))

    left_speed = -speed if config.INVERT_LEFT_MOTOR else speed
    right_speed = -speed if config.INVERT_RIGHT_MOTOR else speed

    _drive_motor(config.LEFT_MOTOR_PIN_1, config.LEFT_MOTOR_PIN_2, left_speed)
    _drive_motor(config.RIGHT_MOTOR_PIN_1, config.RIGHT_MOTOR_PIN_2, right_speed)


# --- 4. Safe Stop ---
def stop_all():
    for pin in MOTOR_PINS:
        pi.set_PWM_dutycycle(pin, 0)
    pi.set_servo_pulsewidth(config.SERVO_PIN, 0)
    pi.stop()


# --- 5. Akela Hardware Test ---
if __name__ == "__main__":
    try:
        print("Center...")
        set_steering(0.0)
        time.sleep(1.5)

        print("Full Left...")
        set_steering(-1.0)
        time.sleep(1.5)

        print("Full Right...")
        set_steering(1.0)
        time.sleep(1.5)

        print("Center + Forward 40%...")
        set_steering(0.0)
        set_speed(0.4)
        time.sleep(2.0)

        print("Stop!")
        set_speed(0.0)
        time.sleep(0.5)
    finally:
        stop_all()
        print("Hardware cleanly stopped.")