# main.py - start the car from here.
#   python3 main.py outer                 outer lane
#   python3 main.py inner                 inner lane
#   python3 main.py inner --speed=0.3     slow test run
#   python3 main.py inner --calibrate     motors off, only show what the car sees
#   python3 main.py inner --no-video      no picture on the screen (fastest)
# Stop with Ctrl+C.
# TO REWRITE IT YOURSELF: write only main() first. RunLogger and the video functions are extras.

import base64
from datetime import datetime
import os
import signal
import sys
import threading
import time
import cv2
import numpy as np

import config
import camera
import vision
import controller
import hardware
import lap


# WHICH LANE?
#   outer: white dashes on the RIGHT of the car, yellow kerb on the left
#   inner: white dashes on the LEFT of the car, yellow kerb on the right
# The mode must match where the car is standing, otherwise it steers off the road.
def select_lane_mode(args):
    """
    Pick 'outer' (Lap 1 at K19: yellow on LEFT, white dashed on RIGHT)
    or   'inner' (Lap 2 at K17: white dashed on LEFT, yellow on RIGHT).
    """
    for arg in args:
        choice = arg.strip().lower()
        if choice in ("1", "outer", "o"):
            return "outer"
        if choice in ("2", "inner", "i"):
            return "inner"

    print("\n--- Niti Vahan Task 5A ---")
    print("1 -> Outer lane (Lap 1, K19: Yellow on LEFT,  White dashed on RIGHT)")
    print("2 -> Inner lane (Lap 2, K17: White dashed on LEFT, Yellow on RIGHT)")

    while True:
        choice = input("Select lane (1/outer or 2/inner): ").strip().lower()
        if choice in ("1", "outer", "o"):
            return "outer"
        if choice in ("2", "inner", "i"):
            return "inner"
        print("Invalid input. Please enter 1 (outer) or 2 (inner).")


def _fmt_dist(cm_val, px_val, is_direct=True):
    """Format signed lateral distance from vehicle centre line clearly with LEFT/RIGHT side."""
    if cm_val is None or px_val is None:
        return "NOT IN VIEW"
    side = "LEFT" if cm_val < 0 else "RIGHT"
    tag = "" if is_direct else "~"
    return f"{tag}{abs(cm_val):4.1f}cm {side:5s} ({px_val:+5.0f}px)"


def _fmt_num(val, fmt=".1f", empty="---"):
    return format(val, fmt) if val is not None else empty


class RunLogger:
    """
    Writes complete per-frame terminal & vision data to run_<lane>.log (plus timestamped archive
    in logs/) so every second of a track run can be inspected and correlated with video!
    """

    def __init__(self, lane_mode, calibrate_only=False):
        self.lane_mode = lane_mode
        self.calibrate_only = calibrate_only
        base_dir = os.path.dirname(os.path.abspath(__file__))
        logs_dir = os.path.join(base_dir, "logs")
        os.makedirs(logs_dir, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.latest_path = os.path.join(base_dir, f"run_{lane_mode}.log")
        self.archive_path = os.path.join(logs_dir, f"run_{lane_mode}_{ts}.log")

        self._f_latest = open(self.latest_path, "w", buffering=1)
        self._f_archive = open(self.archive_path, "w", buffering=1)

        self.start_t = None
        self.prev_t = None
        self.frames = 0
        self.src_counts = {}
        self.cte_cm_list = []
        self.y_cm_list = []
        self.w_cm_list = []
        self.sat_steer_count = 0

    def _write_both(self, text):
        self._f_latest.write(text)
        self._f_archive.write(text)

    def write_header(self, v4l2_status):
        hdr = (
            f"====================================================================================================\n"
            f"NITI VAHAN TASK 5A - FULL RUN TELEMETRY LOG\n"
            f"Timestamp      : {datetime.now().isoformat(timespec='seconds')}\n"
            f"Lane Mode      : {self.lane_mode.upper()} ({'CALIBRATE_STATIC' if self.calibrate_only else 'DRIVING'})\n"
            f"Camera V4L2    : {v4l2_status}\n"
            f"Config Speeds  : BASE_SPEED={config.BASE_SPEED}, TURN_SPEED={config.TURN_SPEED}, KP={config.KP}, KD={config.KD}\n"
            f"Config HSV     : WHITE={config.WHITE_LOWER}..{config.WHITE_UPPER} | YELLOW={config.YELLOW_LOWER}..{config.YELLOW_UPPER}\n"
            f"Vision Geometry: ROI={vision.ROI_Y0_RATIO}..{vision.ROI_Y1_RATIO}, NEAR_Y={vision.NEAR_Y_RATIO}, FAR_Y={vision.FAR_Y_RATIO}, BOT_SHIFT_MM={vision.BOT_CENTER_SHIFT_MM}\n"
            f"====================================================================================================\n"
            f"{'frm':>5s} | {'t_sec':>6s} | {'dt_ms':>5s} | {'srcN':>6s} {'srcF':>6s} | "
            f"{'Y_L':>5s} {'W_M':>5s} {'Y_R':>5s} | {'YF_L':>5s} {'WF_M':>5s} {'YF_R':>5s} | "
            f"{'laneW':>5s} {'px/cm':>5s} {'camN':>5s} {'camF':>5s} | "
            f"{'Y_bot_cm':>8s} {'W_bot_cm':>8s} | {'cteN':>6s} {'cteF':>6s} {'CTE':>6s} {'cte_cm':>6s} | "
            f"{'steer':>6s} {'spd':>4s} | {'y_px':>5s} {'w_px':>5s} {'wIn':>3s} | {'dash':>4s} {'expo':>4s} {'gain':>4s}\n"
            f"----------------------------------------------------------------------------------------------------\n"
        )
        self._write_both(hdr)

    def log_frame(self, cte, steering, speed, dbg):
        now = time.monotonic()
        if self.start_t is None:
            self.start_t = now
            self.prev_t = now
            dt_ms = 0.0
        else:
            dt_ms = (now - self.prev_t) * 1000.0
            self.prev_t = now

        t_sec = now - self.start_t
        self.frames += 1

        m = dbg["metrics"]
        far = dbg["far"]
        src_n = dbg.get("src_near", "?")
        src_f = dbg.get("src_far", "?")
        self.src_counts[src_n] = self.src_counts.get(src_n, 0) + 1

        self.cte_cm_list.append(m["cte_cm"])
        if m["yellow_from_bot_cm"] is not None:
            self.y_cm_list.append(m["yellow_from_bot_cm"])
        if m["white_from_bot_cm"] is not None:
            self.w_cm_list.append(m["white_from_bot_cm"])
        if abs(steering) >= 0.98:
            self.sat_steer_count += 1

        row = (
            f"{self.frames:5d} | {t_sec:6.2f} | {dt_ms:5.1f} | {src_n:>6s} {src_f:>6s} | "
            f"{_fmt_num(dbg['outer_yellow_x'], '5.0f', '  ---')} "
            f"{_fmt_num(dbg['white_x'], '5.0f', '  ---')} "
            f"{_fmt_num(dbg['inner_yellow_x'], '5.0f', '  ---')} | "
            f"{_fmt_num(far['outer_yellow_x'], '5.0f', '  ---')} "
            f"{_fmt_num(far['white_x'], '5.0f', '  ---')} "
            f"{_fmt_num(far['inner_yellow_x'], '5.0f', '  ---')} | "
            f"{dbg['lane_width']:5.1f} {m['px_per_cm']:5.2f} "
            f"{m['cam_ground_near_cm']:5.1f} {m['cam_ground_far_cm']:5.1f} | "
            f"{_fmt_num(m['yellow_from_bot_cm'], '+8.2f', '     ---')} "
            f"{_fmt_num(m['white_from_bot_cm'], '+8.2f', '     ---')} | "
            f"{dbg['cte_near']:+6.1f} {dbg['cte_far']:+6.1f} {cte:+6.1f} {m['cte_cm']:+6.2f} | "
            f"{steering:+6.3f} {speed:4.2f} | "
            f"{dbg.get('yellow_mask_px', 0):5d} {dbg.get('white_mask_px', 0):5d} {dbg.get('white_inliers', 0):3d} | {_fmt_num(dbg.get('dash_level'), '4.0f', ' ---')} {dbg.get('exposure', 0):4d} {dbg.get('gain', 0):4d}\n"
        )
        self._write_both(row)

    def note(self, text):
        self._write_both(f"*** {text}\n")

    def close(self):
        dur = (time.monotonic() - self.start_t) if self.start_t is not None else 0.0
        fps = (self.frames / dur) if dur > 0 else 0.0
        avg_cte = float(np.mean(self.cte_cm_list)) if self.cte_cm_list else 0.0
        max_cte = float(np.max(np.abs(self.cte_cm_list))) if self.cte_cm_list else 0.0
        avg_y = float(np.mean(self.y_cm_list)) if self.y_cm_list else 0.0
        avg_w = float(np.mean(self.w_cm_list)) if self.w_cm_list else 0.0

        summary = (
            f"====================================================================================================\n"
            f"RUN SUMMARY ({self.lane_mode.upper()}):\n"
            f"  Frames: {self.frames} | Duration: {dur:.2f}s | Avg FPS: {fps:.1f} | Full-Lock Frames: {self.sat_steer_count}\n"
            f"  Solver Modes (Near): {self.src_counts}\n"
            f"  Avg Yellow->BotCtr : {avg_y:+.2f} cm | Avg White->BotCtr: {avg_w:+.2f} cm\n"
            f"  Avg CTE            : {avg_cte:+.2f} cm | Max |CTE|        : {max_cte:.2f} cm\n"
            f"====================================================================================================\n"
        )
        try:
            self._write_both(summary)
            self._f_latest.close()
            self._f_archive.close()
        except Exception:
            pass


def annotate_frame(frame, cte, steering, speed, lane_mode, dbg):
    """
    Draw differentiated Outer Yellow (Y_L), Middle White (W_M), Inner Yellow (Y_R),
    Vehicle Centre Line (green), Fixed Lane Centre (red), and live cm distances on the video!
    """
    vis = frame.copy()
    h, w = vis.shape[:2]
    m = dbg["metrics"]

    pts = dbg.get("curve_pts", [])
    for idx in range(len(pts) - 1):
        cv2.line(vis, pts[idx], pts[idx + 1], (255, 0, 255), 2)

    strips = [(dbg["far"], (255, 220, 0), 1), (dbg, (255, 110, 0), 2)]
    for strip, box_color, thickness in strips:
        bot_x = int(round(strip["bot_center_x"]))
        target_x = max(0, min(w - 1, int(round(strip["center_x"]))))
        ym = strip["y_mid"]

        cv2.rectangle(vis, (0, strip["y_start"]), (w, strip["y_end"]), box_color, thickness)
        cv2.line(vis, (bot_x, strip["y_start"] - 10), (bot_x, strip["y_end"] + 10), (0, 255, 0), 2)

        if strip.get("outer_yellow_x") is not None:
            ox = int(round(strip["outer_yellow_x"]))
            cv2.circle(vis, (ox, ym), 7, (0, 255, 255), -1)
            cv2.putText(vis, "Y_L", (max(2, ox - 16), ym - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        if strip.get("inner_yellow_x") is not None:
            ix = int(round(strip["inner_yellow_x"]))
            cv2.circle(vis, (ix, ym), 7, (0, 140, 255), -1)
            cv2.putText(vis, "Y_R", (max(2, min(w - 30, ix - 12)), ym - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 165, 255), 1)

        if strip.get("white_x") is not None:
            wx = int(round(strip["white_x"]))
            cv2.circle(vis, (wx, ym), 7, (255, 255, 0), -1)
            cv2.putText(vis, "W_M", (max(2, wx - 14), ym + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)

        cv2.line(vis, (bot_x, ym), (target_x, ym), (0, 0, 255), 2)
        cv2.circle(vis, (target_x, ym), 8, (0, 0, 255), -1)

    cv2.rectangle(vis, (0, 0), (w, 38), (0, 0, 0), -1)
    top_hud = (
        f"{lane_mode.upper()} | CamDist:{m['cam_ground_near_cm']:.1f}cm "
        f"(Far:{m['cam_ground_far_cm']:.1f}cm) | CTE:{m['cte_cm']:+.1f}cm | Spd:{speed:.2f}"
    )
    cv2.putText(vis, top_hud, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 0), 2)

    y_txt = f"{abs(m['yellow_from_bot_cm']):.1f}cm {'L' if m['yellow_from_bot_cm'] < 0 else 'R'}" if m["yellow_from_bot_cm"] is not None else "---"
    w_txt = f"{abs(m['white_from_bot_cm']):.1f}cm {'L' if m['white_from_bot_cm'] < 0 else 'R'}" if m["white_from_bot_cm"] is not None else "---"
    cv2.rectangle(vis, (0, h - 34), (w, h), (0, 0, 0), -1)
    bot_hud = f"Yellow->BotCtr: {y_txt}  |  White->BotCtr: {w_txt}"
    cv2.putText(vis, bot_hud, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 235, 255), 2)
    return vis


def build_three_panel_view(frame, cte, steering, speed, lane_mode, dbg, panel_w=212, panel_h=160):
    """Combine Regular Video + Yellow Mask + White Mask side-by-side into one live dashboard."""
    h_orig = frame.shape[0]
    near_py = int(dbg["y_mid"] * panel_h / h_orig)
    far_py = int(dbg["far"]["y_mid"] * panel_h / h_orig)

    reg = annotate_frame(frame, cte, steering, speed, lane_mode, dbg)
    reg_small = cv2.resize(reg, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    y_small = cv2.resize(dbg["yellow_mask"], (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    y_bgr = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    y_bgr[y_small > 0] = (0, 235, 255)
    cv2.line(y_bgr, (0, far_py), (panel_w, far_py), (140, 120, 0), 1)
    cv2.line(y_bgr, (0, near_py), (panel_w, near_py), (180, 70, 0), 1)
    cv2.rectangle(y_bgr, (0, 0), (panel_w, 22), (25, 25, 25), -1)
    cv2.putText(y_bgr, "YELLOW MASK", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 235, 255), 1)

    w_small = cv2.resize(dbg["white_mask"], (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
    w_bgr = cv2.cvtColor(w_small, cv2.COLOR_GRAY2BGR)
    cv2.line(w_bgr, (0, far_py), (panel_w, far_py), (140, 120, 0), 1)
    cv2.line(w_bgr, (0, near_py), (panel_w, near_py), (180, 70, 0), 1)
    cv2.rectangle(w_bgr, (0, 0), (panel_w, 22), (25, 25, 25), -1)
    cv2.putText(w_bgr, "WHITE MASK", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

    div = np.full((panel_h, 2, 3), 110, dtype=np.uint8)
    return np.hstack((reg_small, div, y_bgr, div, w_bgr))


def format_calibration_lines(lane_mode, cte, steering, speed, dbg, log_path=""):
    """Build 4 clear live calibration lines showing all camera & centre-line distances for notes."""
    m = dbg["metrics"]
    y_info = _fmt_dist(m["yellow_from_bot_cm"], m["yellow_from_bot_px"], m["yellow_direct"])
    w_info = _fmt_dist(m["white_from_bot_cm"], m["white_from_bot_px"], m["white_direct"])
    oy_info = f"{m['other_y_from_bot_cm']:+.1f}cm" if m["other_y_from_bot_cm"] is not None else "---"

    return [
        f"[1] Lane: {lane_mode.upper():5s} ({dbg.get('src_near','?')}) | Width {m['lane_cm']:.0f}cm={dbg['lane_width']:.0f}px ({m['px_per_cm']:.1f}px/cm) | Steer:{steering:+.2f} | Spd:{speed:.2f}",
        f"[2] Camera Dist -> Near Ground: {m['cam_ground_near_cm']:5.1f} cm (3D Lens Slant: {m['cam_slant_near_cm']:5.1f} cm) | Far Ground: {m['cam_ground_far_cm']:5.1f} cm",
        f"[3] Yellow Line -> Vehicle Centre Line : {y_info:<24s} | Opposite Yellow: {oy_info}",
        f"[4] White Dash  -> Vehicle Centre Line : {w_info:<24s} | Bot Offset (CTE): {m['cte_cm']:+5.2f} cm ({cte:+5.1f} px)",
        f"[LOG] Recording every frame to: {log_path}  (Press Ctrl+C to stop & save summary)",
    ]


def send_kitty_video_frame(dashboard_bgr, cal_lines):
    """Render 3-panel live video + 5-line calibration & log status directly inside Kitty terminal."""
    ok, png_buf = cv2.imencode(".png", dashboard_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        return

    b64 = base64.b64encode(png_buf.tobytes()).decode("ascii")
    chunks = [b64[i : i + 4096] for i in range(0, len(b64), 4096)]

    out = ["\x1b[2;1H"]
    for idx, chunk in enumerate(chunks):
        more = 1 if idx < len(chunks) - 1 else 0
        if idx == 0:
            out.append(f"\x1b_Ga=T,q=2,f=100,i=1,c=92,r=13,C=1,m={more};{chunk}\x1b\\")
        else:
            out.append(f"\x1b_Gm={more};{chunk}\x1b\\")

    for i, line in enumerate(cal_lines):
        out.append(f"\x1b[{16 + i};1H\x1b[2K{line}")
    sys.stdout.write("".join(out))
    sys.stdout.flush()


class TerminalVideoPlayer:
    """Background video & telemetry renderer so motor control runs at full 30 FPS."""

    def __init__(self, enabled=True, log_path=""):
        self.enabled = enabled
        self.log_path = log_path
        self.is_kitty = "kitty" in os.environ.get("TERM", "").lower()
        self.has_gui = bool(os.environ.get("DISPLAY")) and not os.environ.get("SSH_CONNECTION")
        self._lock = threading.Lock()
        self._latest = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if not self.enabled:
            return
        if self.is_kitty:
            sys.stdout.write("\x1b[2J\x1b[H\x1b[?25l")
            sys.stdout.write("Niti Vahan Task 5A - [ Regular Video | Yellow Mask | White Mask ] + Live Telemetry & Logger\n")
            sys.stdout.flush()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, frame, cte, steering, speed, lane_mode, dbg):
        if not self.enabled:
            return
        with self._lock:
            self._latest = (frame, cte, steering, speed, lane_mode, dbg)

    def _loop(self):
        while not self._stop.is_set():
            item = None
            with self._lock:
                if self._latest is not None:
                    item = self._latest
                    self._latest = None

            if item is None:
                time.sleep(0.02)
                continue

            frame, cte, steering, speed, lane_mode, dbg = item
            cal_lines = format_calibration_lines(lane_mode, cte, steering, speed, dbg, self.log_path)

            if self.is_kitty:
                dash = build_three_panel_view(frame, cte, steering, speed, lane_mode, dbg, 212, 160)
                send_kitty_video_frame(dash, cal_lines)
                time.sleep(0.08)
            elif self.has_gui:
                dash = build_three_panel_view(frame, cte, steering, speed, lane_mode, dbg, 320, 240)
                cv2.imshow("Niti Vahan - Video | Yellow Mask | White Mask", dash)
                cv2.waitKey(1)
                sys.stdout.write("\x1b[H" + "\n".join(cal_lines) + "\n")
                sys.stdout.flush()
            else:
                sys.stdout.write("\r" + cal_lines[0])
                sys.stdout.flush()
                time.sleep(0.08)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.6)
        if self.enabled and self.is_kitty:
            sys.stdout.write("\x1b[?25h\x1b[22;1H\n")
            sys.stdout.flush()
        if self.enabled and self.has_gui:
            cv2.destroyAllWindows()


# THE MAIN LOOP, repeated about 30 times per second:
#   camera -> vision (how far off?) -> controller (steering, speed) -> hardware (servo, motors)
# 'try ... finally' makes sure the motors stop on Ctrl+C or any error.
def _stop_signal(signum, frame):
    """Closed terminal or lost SSH: stop like Ctrl+C, otherwise the motors would keep running."""
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGHUP, _stop_signal)
    signal.signal(signal.SIGTERM, _stop_signal)
    args = sys.argv[1:]
    show_video = "--no-video" not in args
    calibrate_only = "--calibrate" in args
    clean_args = [a for a in args if a not in ("--no-video", "--debug", "--calibrate") and not a.startswith("--speed=")]

    cap = None
    player = None
    logger = None
    stop_reason = None
    brightness = None

    try:
        # 1. Choose outer (Lap 1, K19) or inner (Lap 2, K17)
        lane_mode = select_lane_mode(clean_args)
        config.use_lane(lane_mode)
        for a in args:
            if a.startswith("--speed="):        # e.g. --speed=0.3 for a slow test run
                config.BASE_SPEED = max(0.0, min(1.0, float(a.split("=")[1])))

        # 2. Initialize automatic per-frame run log file (run_outer.log / run_inner.log)
        logger = RunLogger(lane_mode, calibrate_only=calibrate_only)
        player = TerminalVideoPlayer(enabled=show_video, log_path=logger.latest_path)

        # 3. Reset vision & PD memory and center wheels while stationary
        vision.reset_vision(lane_mode)
        controller.reset_controller()
        hardware.set_steering(0.0)
        hardware.set_speed(0.0)

        # 4. Open camera (auto-applies V4L2 anti-glare exposure!) and warm up
        cap = camera.open_camera()
        v4l2_status = getattr(camera, "LAST_V4L2_STATUS", "default")
        logger.write_header(v4l2_status)
        print(f"Camera ready. Calibrating brightness, keep the car still. Logging to {logger.latest_path}")

        setting = camera.calibrate_brightness(cap, lane_mode)
        if setting is None:
            stop_reason = f"The {lane_mode} lane is not visible at any brightness, so the car did not start."
            logger.note(stop_reason)
            if not calibrate_only:
                return
            setting = (camera.V4L2_EXPOSURE_ABS, 0, None)
            stop_reason = None
        message = f"Brightness: exposure {setting[0]}, gain {setting[1]}, dashes at {_fmt_num(setting[2], '.0f')} of 255"
        logger.note(message)
        print(message)
        horizon = camera.calibrate_tilt(cap, lane_mode)
        if horizon is None:
            message = "Camera tilt: could not be measured, using the default"
        else:
            message = f"Camera tilt: measured, horizon at row {horizon:.1f}"
        print(message)
        logger.note(message)
        width, tilt_ok = camera.check_tilt(cap, lane_mode)
        if width is not None:
            message = f"Camera angle: lane measures {width:.1f} cm (should be 20)"
            if not tilt_ok:
                message += " - WARNING: check the camera mount"
            logger.note(message)
            print(message)
        brightness = camera.BrightnessControl(setting[0], setting[1])

        for _ in range(20):  # let auto white balance settle and the tracker lock on
            frame = camera.read_frame(cap)
            if frame is not None:
                vision.get_lane_error(frame, lane_mode=lane_mode)

        player.start()
        missed_frames = 0
        lost_frames = 0

        lap_stop = None
        last_time = time.monotonic()

        # 5. Real-time autonomous driving & per-frame logging loop
        while True:
            frame = camera.read_frame(cap)

            if frame is None:
                missed_frames += 1
                if missed_frames >= config.MISSED_FRAMES_BRAKE:
                    hardware.set_speed(0.0)
                if missed_frames >= 10:
                    stop_reason = "CAMERA LOST: no pictures, motors stopped."
                    logger.note(stop_reason)
                    break
                continue

            missed_frames = 0

            cte, dbg = vision.get_lane_error(frame, lane_mode=lane_mode)
            steering, speed = controller.get_control(cte, dbg["bend"], dbg["src_near"] == "HOLD")
            if lap_stop is not None and lap_stop.near_start:
                speed = min(speed, config.FINISH_SPEED)

            if calibrate_only:
                speed = 0.0
                hardware.set_steering(0.0)
                hardware.set_speed(0.0)
            else:
                hardware.set_steering(steering)
                hardware.set_speed(speed)

            brightness.update(dbg["dash_level"] if dbg["dash_level"] is not None else dbg["frame_level"])
            dbg["exposure"], dbg["gain"] = brightness.exposure, brightness.gain
            logger.log_frame(cte, steering, speed, dbg)
            player.update(frame, cte, steering, speed, lane_mode, dbg)

            # One lap done? The first frame, before the car moves, is the picture of the start place
            now = time.monotonic()
            if not calibrate_only:
                if lap_stop is None:
                    lap_stop = lap.LapStop(lane_mode, frame)
                finished = lap_stop.update(frame, speed, now - last_time)
                if finished:
                    hardware.brake()             # stop on the spot instead of rolling on
                    time.sleep(0.4)
                    hardware.set_speed(0.0)
                    logger.note(finished)
                    print(finished)
                    break
            last_time = now

            # Lost-lane safety stop: in HOLD the steering comes from a stale centre estimate
            lost_frames = lost_frames + 1 if dbg["src_near"] == "HOLD" else 0
            if not calibrate_only and lost_frames >= config.LOST_LANE_STOP_FRAMES:
                hardware.set_speed(0.0)
                stop_reason = f"LANE LOST: no lines for {lost_frames} frames, motors stopped."
                logger.note(stop_reason)
                break

    except KeyboardInterrupt:
        pass
    finally:
        # Motors first: everything else can wait, and a second Ctrl+C must not skip this
        hardware.set_speed(0.0)
        if brightness is not None:
            brightness.stop()
        if player is not None:
            player.stop()
        if logger is not None:
            logger.close()
            print(f"Run log saved to: {logger.latest_path}  (archive: {logger.archive_path})")
        camera.close_camera(cap)
        hardware.stop_all()
        if stop_reason:
            print(f"{stop_reason} Check with: python3 main.py <outer|inner> --calibrate")
        print("Vehicle and camera safely stopped.")


if __name__ == "__main__":
    main()
