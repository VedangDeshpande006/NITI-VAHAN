# controller.py - turns "how far off are we" into a steering angle and a speed.
# Input : cte  (cross-track error, in pixels), bend (radians the road turns ahead), lost (True/False)
# Output: steering -1..+1 and speed 0..1
# TO REWRITE IT YOURSELF: P only at speed 0.20 -> add D -> add the slowing down for bends.

import time
from collections import deque

import config

# Previous frame state
_prev_cte = 0.0
_prev_time = None
_deriv_filt = 0.0
_drive_frames = 0
_prev_speed = 0.0
_prev_steering = 0.0
_travelled = 0.0          # estimated distance driven, cm
_targets = deque()        # (distance at which it was seen, cte)

# Steering and bend (radians of direction change ahead) at which the car is down to TURN_SPEED
STEER_FULL = 0.80
BEND_FULL = 1.0

# Derivative timing & smoothing
NOMINAL_DT = 1.0 / 20.0   # expected loop period (s); run logs average 51 ms per frame
DERIV_ALPHA = 0.35        # derivative low-pass: lower = smoother, more lag


def reset_controller():
    """Clear previous frame memory before starting a new lap."""
    global _prev_cte, _prev_time, _deriv_filt, _drive_frames, _prev_speed, _prev_steering, _travelled
    _prev_speed = 0.0
    _prev_steering = 0.0
    _travelled = 0.0
    _targets.clear()
    _prev_cte = 0.0
    _prev_time = None
    _deriv_filt = 0.0
    _drive_frames = 0


def _target_ago(distance_cm):
    """The target that was seen distance_cm of travel ago (or the oldest one we have)."""
    value = _targets[0][1]
    for seen_at, cte in _targets:
        if seen_at > _travelled - distance_cm:
            break
        value = cte
    return value


def _wait_for_target(cte, dt):
    """
    Act on targets a little later than they are seen. The camera only sees the road from 36 cm on,
    so reacting at once starts every turn too early and cuts the inside of the bend. Right and left
    have their own distance: the left bend at N7-N8 is much tighter than the right bends.
    """
    global _travelled
    if _prev_speed > 0.0:
        _travelled += (_prev_speed + config.SPEED_OFFSET) * config.CM_PER_S * dt
    _targets.append((_travelled, cte))
    longest = max(config.TURN_LATER_RIGHT_CM, config.TURN_LATER_LEFT_CM)
    while len(_targets) > 1 and _targets[1][0] <= _travelled - longest:
        _targets.popleft()
    return max(_target_ago(config.TURN_LATER_RIGHT_CM), 0.0) + min(_target_ago(config.TURN_LATER_LEFT_CM), 0.0)


def get_control(cte, bend=0.0, lost=False):
    """
    Calculate steering and motor speed from the lane error (cte), the sharpest bend visible
    ahead (radians), and whether the lane is lost in this frame.

    cte > 0 : lane center is to the right -> steer right (+ve)
    cte < 0 : lane center is to the left  -> steer left  (-ve)
    """
    global _prev_cte, _prev_time, _deriv_filt, _drive_frames, _prev_speed, _prev_steering

    # D term: how fast is the error changing? It damps the swinging that P alone causes.
    # Dividing by the real dt keeps it correct when a frame arrives late, and the low-pass filter
    # (DERIV_ALPHA) stops small measurement noise from shaking the servo.
    now = time.monotonic()
    dt = NOMINAL_DT
    if _prev_time is not None:
        dt = max(1e-3, min(0.25, now - _prev_time))
    cte = _wait_for_target(cte, dt)
    if _prev_time is not None:
        raw = (cte - _prev_cte) * (NOMINAL_DT / dt)  # px per nominal frame, dt-corrected
        _deriv_filt += DERIV_ALPHA * (raw - _deriv_filt)

    _prev_time = now
    _prev_cte = cte
    _drive_frames += 1

    # P pulls the car towards the centre, D slows that pull down before it overshoots.
    # PD steering calculation
    steering = (config.KP * cte) + (config.KD * _deriv_filt)
    if steering < 0.0:
        steering *= config.STEER_LEFT_GAIN       # the wheels turn further to the left than to the right
    steering = max(-1.0, min(1.0, steering))

    # One bad frame must not throw the wheels from side to side
    step = config.STEER_RATE * dt
    steering = max(_prev_steering - step, min(_prev_steering + step, steering))
    _prev_steering = steering

    # sharpness: 0 = straight road, 1 = sharp bend. Small values (below 0.3) are ignored, then the
    # speed is blended in a straight line between BASE_SPEED and TURN_SPEED.
    # Full speed when the road ahead is straight, TURN_SPEED when it bends by BEND_FULL or more
    sharpness = max(abs(steering) / STEER_FULL, bend / BEND_FULL)
    sharpness = max(0.0, min(1.0, (sharpness - 0.3) / 0.7))
    speed = config.BASE_SPEED - sharpness * (config.BASE_SPEED - min(config.TURN_SPEED, config.BASE_SPEED))
    if lost:
        speed = min(speed, config.LOST_SPEED)
    if _drive_frames <= 5:
        speed = max(min(speed, 0.30), 0.23)  # short pulse to break static friction
    else:
        speed = min(speed, _prev_speed + config.SPEED_STEP_UP)
    _prev_speed = speed

    return steering, speed


if __name__ == "__main__":
    reset_controller()
    for err in [0.0, 10.0, 25.0, 60.0, 110.0, 40.0, 0.0]:
        steer, spd = get_control(err)
        time.sleep(NOMINAL_DT)  # the derivative is time-based, so mimic the real frame rate
        print(f"CTE: {err:+6.1f} px  ->  Steering: {steer:+.3f}  |  Speed: {spd:.2f}")
