"""
tune_exposure.py - Find the V4L2 exposure where the lane lines actually segment.

Sweeps exposure_time_absolute on the live camera and runs the real vision pipeline
on each setting, then prints a table: mask pixels, glare, white dashes, and how many
frames had no lane (HOLD). Diagnostic only: main.py sets the brightness by itself.
Saves a frame | yellow mask | white mask JPG per exposure into exposure_sweep/.

Runs headless over ssh. The motors are never touched.
Usage:  python3 tune_exposure.py outer     (or: inner)
"""
import os
import sys
import time

import cv2
import numpy as np

import camera
import config
import vision

# Units are 100 us. Above ~330 the exposure is longer than a 30 fps frame (slower, blurry).
EXPOSURES = [50, 75, 102, 130, 160, 200, 250, 312, 400, 500]
FLUSH_FRAMES = 8
TEST_FRAMES = 10
MAX_GLARE_PCT = 2.0
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exposure_sweep")


def read_frames(cap, count):
    frames = (camera.read_frame(cap) for _ in range(count))
    return [f for f in frames if f is not None]


def analyse(frames, lane_mode):
    """Run the real vision pipeline over several frames at one exposure."""
    vision.reset_vision(lane_mode)
    results = [vision.get_lane_error(f, lane_mode=lane_mode)[1] for f in frames]
    sources = [r["src_near"] for r in results]
    levels = [r["dash_level"] for r in results if r["dash_level"] is not None]

    white, yellow, road, green, y0, y1 = vision._build_masks(frames[-1])
    value = cv2.cvtColor(frames[-1][y0:y1], cv2.COLOR_BGR2HSV)[:, :, 2]
    return {
        "white_px": int(np.count_nonzero(white)),
        "yellow_px": int(np.count_nonzero(yellow)),
        "road_px": int(np.count_nonzero(road)),
        "glare_pct": 100.0 * float(np.mean(value >= 250)),
        "dashes": len(vision._white_candidates(white, road, green, yellow, y0, y1)),
        "level": float(np.median(levels)) if levels else 0.0,
        "hold": sources.count("HOLD"),
        "total": len(sources),
        "masks": (white, yellow),
    }


def save_sample(frame, masks, exposure):
    white, yellow = masks
    h, w = frame.shape[:2]
    y_bgr = np.zeros_like(frame)
    y_bgr[yellow > 0] = (0, 235, 255)
    panel = np.hstack((frame, y_bgr, cv2.cvtColor(white, cv2.COLOR_GRAY2BGR)))
    panel = cv2.resize(panel, (w * 3 // 2, h // 2), interpolation=cv2.INTER_AREA)
    cv2.putText(panel, f"exposure={exposure}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(OUT_DIR, f"exp_{exposure:04d}.jpg"), panel)


def main():
    lane_mode = "inner" if any(a in ("inner", "i", "2") for a in sys.argv[1:]) else "outer"
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Place the vehicle on the track, centred in the {lane_mode.upper()} lane, lines in view.\n")
    print(f"{'expo':>5s} | {'whitePx':>8s} {'yellowPx':>8s} {'roadPx':>8s} | "
          f"{'glare%':>6s} | {'dashes':>6s} {'level':>5s} {'HOLD':>5s}")
    print("-" * 66)

    results = []
    cap = camera.open_camera()
    try:
        for expo in EXPOSURES:
            status = camera.configure_v4l2_antiglare(config.CAMERA_INDEX, expo)
            if not status.startswith("v4l2_ok"):
                print(f"{expo:5d} | not applied: {status}")
                continue
            time.sleep(0.2)
            read_frames(cap, FLUSH_FRAMES)
            frames = read_frames(cap, TEST_FRAMES)
            if not frames:
                print(f"{expo:5d} | no frame")
                continue

            r = analyse(frames, lane_mode)
            save_sample(frames[-1], r["masks"], expo)
            results.append((expo, r))
            print(f"{expo:5d} | {r['white_px']:8d} {r['yellow_px']:8d} {r['road_px']:8d} | "
                  f"{r['glare_pct']:6.2f} | {r['dashes']:6d} {r['level']:5.0f} {r['hold']:5d}")
    finally:
        camera.configure_v4l2_antiglare(config.CAMERA_INDEX)  # restore the configured exposure
        camera.close_camera(cap)

    # Lane found in most frames, low glare, dash brightness closest to the middle of the band
    target = 0.5 * (config.DASH_LEVEL_LOW + config.DASH_LEVEL_HIGH)
    good = [(e, r) for e, r in results
            if r["hold"] <= 0.2 * r["total"] and r["dashes"] >= 3 and r["glare_pct"] < MAX_GLARE_PCT]
    print(f"\nSample images: {OUT_DIR}")
    if good:
        best = min(good, key=lambda er: abs(er[1]["level"] - target))[0]
        print(f"RECOMMENDED: V4L2_EXPOSURE_ABS = {best}")
        print(f"First open exp_{best:04d}.jpg: only trust this if it really shows the lane lines.")
        print(f"Set it in camera.py, then verify with: python3 main.py {lane_mode} --calibrate")
    else:
        print("No exposure found the lane reliably with low glare. Check the sample images:")
        print(" - Lines not in the picture: reposition the vehicle and rerun.")
        print(" - Dashes visible but missing from the white mask: in config.py raise")
        print("   the S limit, e.g. WHITE_UPPER = (180, 110, 255).")
        print(" - Glare patches filling the white mask: raise WHITE_LOWER V, e.g. (0, 0, 160).")
        print(" - Yellow visible but missing from the yellow mask: try YELLOW_LOWER = (15, 55, 70).")


if __name__ == "__main__":
    main()
