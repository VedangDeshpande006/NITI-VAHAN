# camera.py - opens the USB webcam and always hands over the newest picture.
# TO REWRITE IT YOURSELF: start with plain cv2.VideoCapture, measure the frame rate, then add the
# thread and measure again (ours went from about 19 to 30 frames per second).

import shutil
import subprocess
import threading
import time
import cv2
import config

# Hardware anti-glare exposure settings for USB webcam on glossy vinyl arena.
# Depends on room light: run tune_exposure.py on the track and put its recommendation here.
V4L2_EXPOSURE_ABS = 130
LAST_V4L2_STATUS = "default"


# Exposure is fixed by hand. With auto exposure the picture would change brightness while
# driving. Units are 100 us, so 130 = 13 ms. Longer = brighter but more motion blur.
def configure_v4l2_antiglare(camera_index=0, exposure=None):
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
        f"exposure_dynamic_framerate=0,auto_exposure=1,exposure_time_absolute={exposure}"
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
