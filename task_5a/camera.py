import shutil
import subprocess
import cv2
import config

# Hardware anti-glare exposure settings for USB webcam on glossy vinyl arena.
# Depends on room light: run tune_exposure.py on the track and put its recommendation here.
V4L2_EXPOSURE_ABS = 102
LAST_V4L2_STATUS = "default"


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
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Re-apply V4L2 exposure after stream negotiation so driver does not reset to auto
    LAST_V4L2_STATUS = configure_v4l2_antiglare(config.CAMERA_INDEX)
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    return frame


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
