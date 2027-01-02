# camera.py - opens the USB webcam and always hands over the newest picture.
# TO REWRITE IT YOURSELF: start with plain cv2.VideoCapture, measure the frame rate, then add the
# thread and measure again (ours went from about 19 to 30 frames per second).

import math
import shutil
import subprocess
import threading
import time
import cv2
import numpy as np
import config
import lane_path

# Hardware anti-glare exposure settings for USB webcam on glossy vinyl arena.
# Only the starting value: calibrate_brightness() and BrightnessControl adapt it to the room light.
V4L2_EXPOSURE_ABS = 150
LAST_V4L2_STATUS = "default"


# The camera's own auto exposure looks at the whole picture (walls, windows), so we switch it off and
# set the exposure ourselves from the brightness of the dashes. Units are 100 us, so 150 = 15 ms. Longer = brighter but more motion blur.
def configure_v4l2_antiglare(camera_index=0, exposure=None, gain=0):
    """
    Lock USB webcam exposure & disable backlight blowout via v4l2-ctl so window daylight
    on the black vinyl road does not clip to pure white [255, 255, 255].
    Uses V4L2_EXPOSURE_ABS unless an explicit exposure is given (tune_exposure.py does this).
    """
    if exposure is None:
        exposure = V4L2_EXPOSURE_ABS
    if shutil.which("v4l2-ctl") is None:
        return "v4l2-ctl not installed"

    dev = f"/dev/video{camera_index}"
    controls = (
        f"backlight_compensation=0,brightness=0,contrast=34,saturation=85,"
        f"exposure_dynamic_framerate=0,auto_exposure=1,exposure_time_absolute={exposure},gain={gain}"
    )
    res = subprocess.run(
        ["v4l2-ctl", "-d", dev, "-c", controls],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        return f"v4l2_ok ({controls})"
    return f"v4l2_warn ({res.stderr.strip()})"


def open_camera():
    global LAST_V4L2_STATUS
    LAST_V4L2_STATUS = configure_v4l2_antiglare(config.CAMERA_INDEX)

    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Camera not found")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    # Re-apply V4L2 exposure after stream negotiation so driver does not reset to auto
    LAST_V4L2_STATUS = configure_v4l2_antiglare(config.CAMERA_INDEX)
    return LatestFrameReader(cap)


# THREADS: the background thread produces frames, the main loop consumes them.
# The Condition (a lock plus a 'wake up' signal) lets read() sleep until a new frame arrives.
# We keep ONE frame, never a queue: for steering, an old picture is worse than a missed one.
class LatestFrameReader:
    """
    Reads the camera in a background thread and keeps only the newest frame.
    Reading in the main loop made the camera wait while a frame was processed, which
    dropped every second frame (20 fps instead of 30).
    """

    def __init__(self, cap):
        self._cap = cap
        self._ready = threading.Condition()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._ready:
                self._frame = frame
                self._ready.notify()

    def read(self, timeout=0.2):
        """Wait for a frame that was not returned before; None if the camera stops delivering."""
        with self._ready:
            if self._frame is None:
                self._ready.wait(timeout)
            frame, self._frame = self._frame, None
            return frame

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self._cap.release()


# AUTOMATIC BRIGHTNESS, part 1: before driving, try a few exposures and keep the best one.
# AUTOMATIC BRIGHTNESS, part 2: while driving, correct it in small steps. Nothing changes while the
# dashes are inside the target band, so the picture does not flicker.
TRIAL_SETTINGS = ((150, 0), (80, 0), (35, 0), (180, 20), (180, 50))     # (exposure, gain)


def scene_level(frame):
    """
    Stand-in for the dash brightness when no dashes are recognised, e.g. because they are washed
    out. Returns a value only for a clearly overexposed or nearly black road, otherwise None.
    """
    road = frame[lane_path.TOP_Y:lane_path.BOTTOM_Y:4, ::4].max(axis=2)
    if np.mean(road >= 250) > 0.05:
        return 255.0
    brightest = float(np.percentile(road, 99))
    return brightest if brightest < 90.0 else None


def next_setting(level, exposure, gain, max_step=0.12):
    """One correction towards the middle of the brightness band; returns (exposure, gain)."""
    if config.DASH_LEVEL_LOW <= level <= config.DASH_LEVEL_HIGH:
        return exposure, gain
    target = 0.5 * (config.DASH_LEVEL_LOW + config.DASH_LEVEL_HIGH)
    if level > config.DASH_LEVEL_HIGH and gain > 0:
        return exposure, max(0, gain - 10)
    if level < config.DASH_LEVEL_LOW and exposure >= config.EXPOSURE_MAX:
        return exposure, min(config.GAIN_MAX, gain + 10)
    factor = max(1.0 - max_step, min(1.0 + max_step, target / max(level, 1.0)))
    step = exposure * factor
    step = math.ceil(step) if factor > 1.0 else math.floor(step)
    return max(config.EXPOSURE_MIN, min(config.EXPOSURE_MAX, step)), gain


def measure_lane(cap, lane_mode, frames=4):
    """Return (lane_found, dash_level) for the current camera setting, using the real tracker."""
    tracker = lane_path.LaneTracker(lane_mode)
    seen, levels = 0, []
    for _ in range(frames):
        frame = read_frame(cap)
        if frame is None:
            continue
        if tracker.update(frame, config.LOOKAHEAD_CM, 55.0) is not None:
            seen += 1
            if tracker.agreeing > 0:
                levels.append(tracker.dash_level)
    return seen >= frames - 1, (float(np.median(levels)) if levels else None)


def _apply(cap, exposure, gain, settle_frames=7):
    configure_v4l2_antiglare(config.CAMERA_INDEX, exposure, gain)
    for _ in range(settle_frames):           # frames already on their way have the old setting
        read_frame(cap)


def calibrate_brightness(cap, lane_mode):
    """
    Choose exposure and gain for the current light. The car must stand still on the track.
    Returns (exposure, gain, dash_level), or None if the lane is not visible at any setting.
    """
    target = 0.5 * (config.DASH_LEVEL_LOW + config.DASH_LEVEL_HIGH)
    best = None
    for exposure, gain in TRIAL_SETTINGS:
        _apply(cap, exposure, gain)
        found, level = measure_lane(cap, lane_mode)
        if not found:
            continue
        miss = 200.0 if level is None else abs(level - target)
        if best is None or miss < best[0]:
            best = (miss, exposure, gain, level)
        if miss < 25.0:
            break
    if best is None:
        _apply(cap, V4L2_EXPOSURE_ABS, 0)
        return None

    _, exposure, gain, level = best
    for _ in range(4):                       # fine adjustment with bigger steps than while driving
        _apply(cap, exposure, gain)
        found, measured = measure_lane(cap, lane_mode)
        level = measured if measured is not None else level
        if level is None:
            break
        new = next_setting(level, exposure, gain, max_step=0.35)
        if new == (exposure, gain):
            break
        exposure, gain = new
    return exposure, gain, level


def calibrate_tilt(cap, lane_mode, frames=12):
    """Measure the camera tilt from the dash spacing and use it. Returns the horizon row or None."""
    tracker, rows = lane_path.LaneTracker(lane_mode), []
    for _ in range(frames):
        frame = read_frame(cap)
        if frame is not None and tracker.update(frame, config.LOOKAHEAD_CM, 55.0) is not None:
            row = lane_path.measure_horizon(tracker.chain)
            if row is not None:
                rows.append(row)
    if len(rows) < frames // 2:
        return None
    lane_path.set_horizon(np.median(rows))
    return lane_path.HORIZON_Y


def check_tilt(cap, lane_mode, frames=5):
    """Return (lane width in cm, True if the camera angle still fits); (None, True) if unknown."""
    tracker, widths = lane_path.LaneTracker(lane_mode), []
    for _ in range(frames):
        frame = read_frame(cap)
        if frame is not None and tracker.update(frame, config.LOOKAHEAD_CM, 55.0) is not None:
            width = lane_path.lane_width_cm(frame, lane_mode, tracker.chain, tracker.dark)
            if width is not None:
                widths.append(width)
    if not widths:
        return None, True
    width = float(np.median(widths))
    return width, 17.0 <= width <= 23.0


class BrightnessControl:
    """Keeps the dashes in the brightness band while driving, from its own thread."""

    INTERVAL_S = 0.35        # a change needs a few frames before its effect can be measured

    def __init__(self, exposure, gain):
        self.exposure, self.gain = exposure, gain
        self._level = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, level):
        """Called every frame with the dash brightness, or None when it could not be measured."""
        self._level = level

    def _loop(self):
        while not self._stop.wait(self.INTERVAL_S):
            level = self._level
            if level is None:
                continue                     # nothing reliable to measure: keep the setting
            far_off = level < 0.7 * config.DASH_LEVEL_LOW or level > 245.0
            new = next_setting(level, self.exposure, self.gain, 0.25 if far_off else 0.15)
            if new != (self.exposure, self.gain):
                status = configure_v4l2_antiglare(config.CAMERA_INDEX, *new)
                if status.startswith("v4l2_ok"):
                    self.exposure, self.gain = new

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def read_frame(cap):
    return cap.read()


def close_camera(cap):
    if cap is not None:
        cap.release()


if __name__ == "__main__":
    cap = open_camera()
    print("Camera opened:", getattr(cap, "_v4l2_status", "default"))

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                continue

            cv2.imshow("Camera Test", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                cv2.imwrite("track_sample.jpg", frame)
                print("Saved track_sample.jpg!")
            elif key == ord("q"):
                break
    finally:
        close_camera(cap)
        cv2.destroyAllWindows()
        print("Camera cleanly closed.")
