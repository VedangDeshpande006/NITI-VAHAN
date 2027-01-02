# Niti Vahan - Task 5A lane follower

## Run (on the Raspberry Pi)

    cd ~/task_5a
    python3 main.py outer --no-video     # white dashes on the RIGHT of the car
    python3 main.py inner --no-video     # white dashes on the LEFT of the car

Stop with Ctrl+C. For a slow test add `--speed=0.3`; to only look, motors off, use `--calibrate`.
The car stops by itself after one lap, where it started. In the inner lane it measures the distance to the
start from the yellow and green marks on the floor, so start where a bend or the parking box is in view (K17). The inner lane has its own speed and steering values in `LANE_SETTINGS` in `config.py`.
Both stop if the lane is lost for 15 frames.

## Switching lanes

1. Put the car in the outer lane at K19 and run `outer`.
2. The car stops by itself when the lap is complete.
3. Put the car by hand in the inner lane at K17 and run `inner`.

The car cannot change lanes by itself.

## If it stops working

- Camera tilt: measured from the dashes at every start, so small changes are corrected. If it still
  prints `WARNING: check the camera mount`, fix the mount (height and sideways angle are not measured).
- Drives too far to one side on straights: adjust `SERVO_CENTER_US` in `config.py` (-10 = more right).
- Cuts the inside of bends: raise `TURN_LATER_RIGHT_CM` or `TURN_LATER_LEFT_CM` a little (not above 12). Runs wide: lower it.
- Light: the brightness sets itself at the start and while driving. To look at it by hand, run
  `python3 tune_exposure.py inner`.

## Order for rewriting it yourself

`config.py`, `hardware.py`, `camera.py`, `lane_path.py` (STEP 1 to 7), `vision.py`
(only `get_lane_error`), `controller.py`, `main.py` (only `main`). Test each file before the next.
