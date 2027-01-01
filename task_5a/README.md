# Niti Vahan - Task 5A lane follower

## Run (on the Raspberry Pi)

    cd ~/task_5a
    python3 main.py outer --no-video     # white dashes on the RIGHT of the car
    python3 main.py inner --no-video     # white dashes on the LEFT of the car

Stop with Ctrl+C. For a slow test add `--speed=0.3`; to only look, motors off, use `--calibrate`.
The program does not stop by itself after a lap. It stops if the lane is lost for 15 frames.

## Switching lanes

1. Put the car in the outer lane at K19 and run `outer`.
2. When the lap is complete, press Ctrl+C.
3. Put the car by hand in the inner lane at K17 and run `inner`.

The car cannot change lanes by itself.

## If it stops working

- Camera moved or tilted: re-measure `HORIZON_Y` and `CAMERA_HEIGHT_CM` in `lane_path.py`.
- Light changed a lot: run `python3 tune_exposure.py inner` and set `V4L2_EXPOSURE_ABS` in `camera.py`.

## Order for rewriting it yourself

`config.py`, `hardware.py`, `camera.py`, `lane_path.py` (STEP 1 to 7), `vision.py`
(only `get_lane_error`), `controller.py`, `main.py` (only `main`). Test each file before the next.
