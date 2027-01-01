import time
import config

# Previous frame state
_prev_cte = 0.0
_prev_time = None
_deriv_filt = 0.0
_drive_frames = 0

# Switch to TURN_SPEED when steering exceeds 20%
TURN_STEER_THRESHOLD = 0.20

# Derivative timing & smoothing
NOMINAL_DT = 1.0 / 20.0   # expected loop period (s); run logs average 51 ms per frame
DERIV_ALPHA = 0.35        # derivative low-pass: lower = smoother, more lag


def reset_controller():
    """Clear previous frame memory before starting a new lap."""
    global _prev_cte, _prev_time, _deriv_filt, _drive_frames
    _prev_cte = 0.0
    _prev_time = None
    _deriv_filt = 0.0
    _drive_frames = 0


def get_control(cte):
    """
    Calculate steering and slow, steady motor speed from the lane error (cte).

    cte > 0 : lane center is to the right -> steer right (+ve)
    cte < 0 : lane center is to the left  -> steer left  (-ve)
    """
    global _prev_cte, _prev_time, _deriv_filt, _drive_frames

    now = time.monotonic()
    if _prev_time is not None:
        dt = max(1e-3, min(0.25, now - _prev_time))
        raw = (cte - _prev_cte) * (NOMINAL_DT / dt)  # px per nominal frame, dt-corrected
        _deriv_filt += DERIV_ALPHA * (raw - _deriv_filt)

    _prev_time = now
    _prev_cte = cte
    _drive_frames += 1

    # PD steering calculation
    steering = (config.KP * cte) + (config.KD * _deriv_filt)
    steering = max(-1.0, min(1.0, steering))

    # Reduced speed (~45% slower for smooth tracking & easy live note-taking),
    # with gentle anti-stall torque compensation only at heavy steering lock.
    abs_steer = abs(steering)
    if _drive_frames <= 5:
        # Brief 5-frame (~0.18s) pulse to overcome static wheel friction cleanly from standstill
        speed = max(config.BASE_SPEED, 0.23)
    elif abs_steer > TURN_STEER_THRESHOLD:
        speed = config.TURN_SPEED
        if abs_steer > 0.55:
            # Compensate front-tire scrub drag at sharp lock so the bot never stalls on tight curves
            speed += 0.06 * ((abs_steer - 0.55) / 0.45)
    else:
        speed = config.BASE_SPEED

    return steering, speed


if __name__ == "__main__":
    reset_controller()
    for err in [0.0, 10.0, 25.0, 60.0, 110.0, 40.0, 0.0]:
        steer, spd = get_control(err)
        time.sleep(NOMINAL_DT)  # the derivative is time-based, so mimic the real frame rate
        print(f"CTE: {err:+6.1f} px  ->  Steering: {steer:+.3f}  |  Speed: {spd:.2f}")
