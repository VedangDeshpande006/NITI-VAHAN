# vision.py - connects the lane tracker (lane_path.py) with main.py, the display and the log.
# TO REWRITE IT YOURSELF: a first version needs only get_lane_error(), about 20 lines.

import math
import cv2
import numpy as np
import config
import camera
import lane_path

# --- Exact Physical Arena & Bot Dimensions (from measured track & vernier caliper photos) ---
# Track structure across the 2-lane road (left-to-right when driving clockwise):
#   [ Outer Yellow Curb ] <--- 20.0 cm ---> [ Middle White Dashed Line ] <--- 18.0 cm ---> [ Inner Yellow Curb ]
#   Radius:   58.0 cm                                 38.0 cm                                    20.0 cm
OUTER_LANE_WIDTH_MM = 200.0   # 20.0 cm
INNER_LANE_WIDTH_MM = 180.0   # 18.0 cm
TOTAL_ROAD_WIDTH_MM = OUTER_LANE_WIDTH_MM + INNER_LANE_WIDTH_MM  # 380.0 mm (38.0 cm)

# Niti Vahan measurements from resources:
# Wheel-to-wheel width = 123.3 mm, Length = 148.4 mm, Camera lens height = 155.3 mm (15.53 cm)
BOT_WIDTH_MM = 123.3
CAMERA_HEIGHT_CM = 15.53
CAMERA_FOCAL_PX = 475.0       # Calibrated horizontal focal length for 640x480 webcam (~68 deg HFOV)

# Calibrated directly on live Pi camera on track (midpoint = 318.4 px)
BOT_CENTER_SHIFT_MM = -1.2

# ROI & dual lookahead scanlines. Lane widths below were measured from ~1100 track frames on
# 1 Jan 2027, after the camera was tilted further down (31 Dec it was 262 / 193 px).
# If the camera tilt changes again, re-measure these: a wrong width makes the solver reject
# the white line and steer off-centre.
ROI_Y0_RATIO = 0.64
ROI_Y1_RATIO = 0.94
NEAR_Y_RATIO = 0.85
WHITE_CONTRAST_WINDOW = 91
WHITE_MIN_CONTRAST = 45
PX_PER_CM = 18.4          # near-row scale, keeps cte in the same pixel units as KP/KD
BEND_PREVIEW_CM = 55.0
DISPLAY_EVERY = 10
YELLOW_HALF_WIDTH_PX = 18.0   # half the painted line at the near row
FAR_Y_RATIO = 0.73

OUTER_NEAR_DEFAULT_W = 368.0
OUTER_FAR_DEFAULT_W = 291.0
INNER_NEAR_DEFAULT_W = 368.0
INNER_FAR_DEFAULT_W = 291.0

# Persistent tracking state
_tracker = None
_last_debug = None
_frame_no = 0
_prev_white_near_x = None
_prev_outer_y_near = None
_prev_outer_y_far = None
_prev_inner_y_near = None
_prev_inner_y_far = None
_prev_center_near = config.FRAME_WIDTH / 2.0
_prev_center_far = config.FRAME_WIDTH / 2.0
_near_width_px = OUTER_NEAR_DEFAULT_W
_far_width_px = OUTER_FAR_DEFAULT_W


def get_lane_width_mm(lane_mode):
    return OUTER_LANE_WIDTH_MM if lane_mode == "outer" else INNER_LANE_WIDTH_MM


def get_default_widths_px(lane_mode):
    if lane_mode == "outer":
        return OUTER_NEAR_DEFAULT_W, OUTER_FAR_DEFAULT_W
    return INNER_NEAR_DEFAULT_W, INNER_FAR_DEFAULT_W


def get_bot_center_x(frame_width, lane_width_px, lane_mode="outer"):
    """Exact pixel X of the 123.3 mm vehicle's physical centre line."""
    px_per_mm = lane_width_px / get_lane_width_mm(lane_mode)
    return (frame_width / 2.0) + (BOT_CENTER_SHIFT_MM * px_per_mm)


def reset_vision(lane_mode="outer"):
    """Reset lane model and width memory before starting a lap."""
    global _tracker, _last_debug, _frame_no, _prev_white_near_x
    global _prev_outer_y_near, _prev_outer_y_far, _prev_inner_y_near, _prev_inner_y_far
    global _prev_center_near, _prev_center_far, _near_width_px, _far_width_px

    near_def, far_def = get_default_widths_px(lane_mode)
    _tracker = None
    _last_debug = None
    _frame_no = 0
    _prev_white_near_x = None
    _prev_outer_y_near = None
    _prev_outer_y_far = None
    _prev_inner_y_near = None
    _prev_inner_y_far = None
    _near_width_px = near_def
    _far_width_px = far_def
    _prev_center_near = get_bot_center_x(config.FRAME_WIDTH, near_def, lane_mode)
    _prev_center_far = get_bot_center_x(config.FRAME_WIDTH, far_def, lane_mode)


reset_vision()


def _runs(values, gap=8):
    """Split sorted X pixel coordinates into separate horizontal runs."""
    values = np.asarray(values, dtype=np.int32)
    if values.size == 0:
        return []
    values = np.unique(values)
    output = []
    start = prev = int(values[0])
    for val in values[1:]:
        val = int(val)
        if val - prev > gap:
            output.append((start, prev, prev - start + 1))
            start = val
        prev = val
    output.append((start, prev, prev - start + 1))
    return output


def _build_masks(frame):
    """Build White, Yellow (from config.py HSV), Green-verge, and Black-road masks."""
    height, width = frame.shape[:2]
    y0 = int(height * ROI_Y0_RATIO)
    y1 = int(height * ROI_Y1_RATIO)

    white_full = np.zeros((height, width), dtype=np.uint8)
    yellow_full = np.zeros((height, width), dtype=np.uint8)
    road_full = np.zeros((height, width), dtype=np.uint8)
    green_full = np.zeros((height, width), dtype=np.uint8)

    roi_bgr = frame[y0:y1, :]
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # White paint must be bright AND much brighter than its surroundings: glare on the vinyl is as
    # bright as the dashes but fades gradually, so the local-contrast test rejects it.
    w_roi = cv2.inRange(hsv, np.array(config.WHITE_LOWER), np.array(config.WHITE_UPPER))
    value = hsv[:, :, 2]
    local_mean = cv2.blur(value, (WHITE_CONTRAST_WINDOW, WHITE_CONTRAST_WINDOW))
    w_roi[cv2.subtract(value, local_mean) < WHITE_MIN_CONTRAST] = 0
    y_roi = cv2.inRange(hsv, np.array(config.YELLOW_LOWER), np.array(config.YELLOW_UPPER))

    road_v_max = max(175, int(config.WHITE_LOWER[2]) - 2)
    r_roi = cv2.inRange(hsv, np.array((0, 0, 10)), np.array((180, 92, road_v_max)))
    # In dim light the black vinyl renders as dark blue with S well above 92, and near-black pixels
    # have meaningless saturation. Without these the road mask is empty and every real line is rejected.
    r_blue = cv2.inRange(hsv, np.array((103, 0, 10)), np.array((150, 255, 120)))
    r_dark = cv2.inRange(hsv, np.array((0, 0, 0)), np.array((180, 255, 24)))
    r_roi = cv2.bitwise_or(r_roi, cv2.bitwise_or(r_blue, r_dark))
    g_roi = cv2.inRange(hsv, np.array((43, 40, 25)), np.array((102, 255, 255)))

    open_k = np.ones((3, 3), np.uint8)
    close_k = np.ones((5, 5), np.uint8)

    w_roi = cv2.morphologyEx(w_roi, cv2.MORPH_OPEN, open_k)
    y_roi = cv2.morphologyEx(y_roi, cv2.MORPH_OPEN, open_k)
    y_roi = cv2.morphologyEx(y_roi, cv2.MORPH_CLOSE, close_k)
    g_roi = cv2.morphologyEx(g_roi, cv2.MORPH_OPEN, open_k)

    non_road = cv2.bitwise_or(cv2.bitwise_or(w_roi, y_roi), g_roi)
    r_roi = cv2.bitwise_and(r_roi, cv2.bitwise_not(non_road))

    white_full[y0:y1, :] = w_roi
    yellow_full[y0:y1, :] = y_roi
    road_full[y0:y1, :] = r_roi
    green_full[y0:y1, :] = g_roi
    return white_full, yellow_full, road_full, green_full, y0, y1


def _classify_two_yellow_lines(y_labels, y_stats, n_labels, road_full, green_full,
                               target_y, y0, y1, white_x, prev_out_y, prev_in_y, lane_w):
    """
    Differentiate the TWO yellow lines on the clockwise track using road/green polarity:
    - OUTER YELLOW LINE (left edge of road): Green verge on its LEFT, Black road on its RIGHT.
    - INNER YELLOW LINE (right edge of road): Black road on its LEFT, Green island / parking on its RIGHT.
    This prevents the bot from ever confusing the outer yellow line with the inner yellow line!
    """
    width = road_full.shape[1]
    raw_runs = []

    for half_band in (8, 18, 30):
        lo = max(y0, int(target_y - half_band))
        hi = min(y1, int(target_y + half_band) + 1)
        found = []

        for label in range(1, n_labels):
            if int(y_stats[label, cv2.CC_STAT_AREA]) < 80:
                continue
            region = y_labels[lo:hi, :] == label
            xs = np.flatnonzero(region.any(axis=0))
            if xs.size == 0:
                continue

            for r_start, r_end, r_w in _runs(xs, gap=8):
                if r_w < 4:
                    continue
                px_cnt = int(region[:, r_start : r_end + 1].sum())
                if px_cnt < 3:
                    continue
                found.append((r_start, r_end, 0.5 * (r_start + r_end), px_cnt))

        if found:
            found.sort(key=lambda it: (it[2], -it[3]))
            for item in found:
                if not raw_runs or abs(item[2] - raw_runs[-1][2]) > 14.0:
                    raw_runs.append(item)
                elif item[3] > raw_runs[-1][3]:
                    raw_runs[-1] = item
            break

    if not raw_runs:
        return None, None

    band_lo = max(y0, int(target_y - 12))
    band_hi = min(y1, int(target_y + 12) + 1)

    outer_cands = []
    inner_cands = []

    for r_start, r_end, xc, _ in raw_runs:
        # Inspect 36-px neighborhood on LEFT vs RIGHT of this yellow line
        lx1, lx2 = max(0, r_start - 40), max(0, r_start - 4)
        rx1, rx2 = min(width, r_end + 4), min(width, r_end + 40)

        l_area = max(1, (band_hi - band_lo) * max(1, lx2 - lx1))
        r_area = max(1, (band_hi - band_lo) * max(1, rx2 - rx1))

        l_road = float(np.count_nonzero(road_full[band_lo:band_hi, lx1:lx2])) / l_area if lx2 > lx1 else 0.0
        r_road = float(np.count_nonzero(road_full[band_lo:band_hi, rx1:rx2])) / r_area if rx2 > rx1 else 0.0
        l_green = float(np.count_nonzero(green_full[band_lo:band_hi, lx1:lx2])) / l_area if lx2 > lx1 else 0.0
        r_green = float(np.count_nonzero(green_full[band_lo:band_hi, rx1:rx2])) / r_area if rx2 > rx1 else 0.0

        # Check Outer Yellow signature (road on RIGHT, green/edge on LEFT, and left of white dashed line)
        if white_x is None or xc < white_x - 24.0:
            is_outer = (
                (r_road >= 0.20 and (r_road > l_road + 0.12 or l_green >= 0.10 or r_start < 22))
                or (r_end > width - 20 and prev_out_y is not None and prev_out_y > width * 0.60)
            )
            if is_outer:
                # Measure from the road-side edge, so joined markings cannot drag the centre away
                outer_cands.append(max(xc, r_end - YELLOW_HALF_WIDTH_PX))

        # Check Inner Yellow signature (road on LEFT, green/parking/edge on RIGHT, and right of white dashed line)
        if white_x is None or xc > white_x + 24.0:
            is_inner = (
                (l_road >= 0.20 and (l_road > r_road + 0.12 or r_green >= 0.10 or r_end > width - 22))
                # Beside the grey parking bay both sides look like road: accept the line if it sits
                # one lane width from the dashes, or where it was in the previous frame
                or (l_road >= 0.20 and white_x is not None and abs(xc - white_x - lane_w) < 0.18 * lane_w)
                or (l_road >= 0.20 and white_x is None and prev_in_y is not None and abs(xc - prev_in_y) < 45.0)
                or (r_start < 20 and prev_in_y is not None and prev_in_y < width * 0.40)
            )
            if is_inner:
                inner_cands.append(min(xc, r_start + YELLOW_HALF_WIDTH_PX))

    # Pick the best Outer Yellow (nearest to white_x on the left, or leftmost/continuous)
    outer_y = None
    if outer_cands:
        if white_x is not None:
            outer_y = max(outer_cands)  # Closest to white dashed line on the left side
        elif prev_out_y is not None:
            near_prev = [x for x in outer_cands if (prev_out_y - 140.0) <= x <= (prev_out_y + 240.0)]
            if near_prev:
                outer_y = min(near_prev, key=lambda x: abs(x - prev_out_y))
        else:
            outer_y = outer_cands[0]

    # Pick the best Inner Yellow (nearest to white_x on the right -> ignores parking bay's back yellow border!)
    inner_y = None
    if inner_cands:
        valid_in = [x for x in inner_cands if (outer_y is None or x > outer_y + 110.0)]
        if valid_in:
            if white_x is not None:
                inner_y = min(valid_in)  # Closest to white dashed line on the right side
            elif prev_in_y is not None:
                near_prev = [x for x in valid_in if (prev_in_y - 240.0) <= x <= (prev_in_y + 140.0)]
                if near_prev:
                    inner_y = min(near_prev, key=lambda x: abs(x - prev_in_y))
            else:
                inner_y = valid_in[0]

    return outer_y, inner_y


def _white_candidates(white_full, road_full, green_full, yellow_full, y0, y1):
    """
    Find middle white dashed line components surrounded purely by black asphalt road.
    Rejects white blobs touching green grass or yellow borders (ArUco, ruler ticks, L1-L5, signs).
    """
    height, width = white_full.shape[:2]
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(white_full, connectivity=8)
    candidates = []

    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if area < 18 or area > 4200:
            continue
        if w <= 0 or h <= 0 or w > 165:
            continue

        ex1 = max(0, x - 14)
        ey1 = max(y0, y - 10)
        ex2 = min(width, x + w + 14)
        ey2 = min(y1, y + h + 10)

        if int(np.count_nonzero(green_full[ey1:ey2, ex1:ex2])) > 10:
            continue
        if int(np.count_nonzero(yellow_full[ey1:ey2, ex1:ex2])) > 18:
            continue

        w_patch = white_full[ey1:ey2, ex1:ex2] > 0
        r_patch = road_full[ey1:ey2, ex1:ex2] > 0
        non_white = int(np.count_nonzero(~w_patch))
        if non_white == 0:
            continue

        road_fraction = float(np.count_nonzero(r_patch & (~w_patch))) / float(non_white)
        if road_fraction < 0.44:
            continue

        aspect = max(float(w) / float(h), float(h) / float(w))
        if aspect > 7.0:
            continue

        candidates.append((float(centroids[label][0]), float(centroids[label][1]), float(area)))

    return candidates


def _solve_fixed_lane_center(outer_y, white_x, inner_y, lane_mode, lane_w, min_w, max_w, prev_cx, is_straight):
    """
    Compute a rock-solid fixed lane centre point from the 3 road landmarks:
      Outer Lane = between outer_y (LEFT)  and white_x (RIGHT) [20.0 cm]
      Inner Lane = between white_x (LEFT)  and inner_y (RIGHT) [18.0 cm]
    When white_x is in a dash gap and BOTH yellow lines are visible, uses the exact 20:18 ratio
    between outer_y and inner_y so the centre point NEVER jumps during white-dash gaps!
    """
    outer_ratio = OUTER_LANE_WIDTH_MM / TOTAL_ROAD_WIDTH_MM  # 20 / 38 = 0.5263

    if lane_mode == "outer":
        if outer_y is not None and white_x is not None:
            gap = white_x - outer_y
            if min_w <= gap <= max_w:
                if is_straight:
                    lane_w = 0.90 * lane_w + 0.10 * gap
                return 0.5 * (outer_y + white_x), lane_w, True, outer_y, white_x, "YW"

        # Both yellow lines visible during a white-dash gap!
        if outer_y is not None and inner_y is not None:
            total_gap = inner_y - outer_y
            if (min_w * 1.55) <= total_gap <= (max_w * 2.15):
                virt_white = outer_y + outer_ratio * total_gap
                if is_straight:
                    lane_w = 0.90 * lane_w + 0.10 * (virt_white - outer_y)
                return 0.5 * (outer_y + virt_white), lane_w, True, outer_y, virt_white, "2Y_GAP"

        if outer_y is not None:
            return outer_y + 0.5 * lane_w, lane_w, True, outer_y, outer_y + lane_w, "Y_ONLY"

        if white_x is not None:
            return white_x - 0.5 * lane_w, lane_w, True, white_x - lane_w, white_x, "W_ONLY"

        return prev_cx, lane_w, False, None, None, "HOLD"

    else:
        # INNER LANE: white_x on LEFT, inner_y on RIGHT
        if white_x is not None and inner_y is not None:
            gap = inner_y - white_x
            if min_w <= gap <= max_w:
                if is_straight:
                    lane_w = 0.90 * lane_w + 0.10 * gap
                return 0.5 * (white_x + inner_y), lane_w, True, inner_y, white_x, "YW"

        # Both yellow lines visible during a white-dash gap!
        if outer_y is not None and inner_y is not None:
            total_gap = inner_y - outer_y
            if (min_w * 1.55) <= total_gap <= (max_w * 2.15):
                virt_white = outer_y + outer_ratio * total_gap
                if is_straight:
                    lane_w = 0.90 * lane_w + 0.10 * (inner_y - virt_white)
                return 0.5 * (virt_white + inner_y), lane_w, True, inner_y, virt_white, "2Y_GAP"

        if inner_y is not None:
            return inner_y - 0.5 * lane_w, lane_w, True, inner_y, inner_y - lane_w, "Y_ONLY"

        if white_x is not None:
            return white_x + 0.5 * lane_w, lane_w, True, white_x + lane_w, white_x, "W_ONLY"

        return prev_cx, lane_w, False, None, None, "HOLD"


def _chain_x(chain, row):
    """Image x of the dash curve at an image row, or None if the curve does not reach it."""
    vs, us = [d[1] for d in chain], [d[0] for d in chain]
    order = np.argsort(vs)
    vs, us = np.take(vs, order), np.take(us, order)
    if not vs[0] - 5 <= row <= vs[-1] + 30:
        return None
    return float(np.interp(row, vs, us))


# THE FUNCTION THAT MATTERS: main.py calls this once per frame.
# The steering comes from lane_path.LaneTracker. Everything above and below this function only
# produces numbers for the screen and the log, so skip it on your first rewrite.
def get_lane_error(frame, lane_mode="outer"):
    """
    Steer from the lane lines followed on the ground (lane_path.LaneTracker).
    The two-row solver below only supplies the display and log data, every few frames.

    Returns (cte, debug): cte is the lane-centre offset at LOOKAHEAD_CM, in near-row pixels.
    debug["src_near"] is W / Y / WY for the lines used, or HOLD when none can be trusted.
    """
    global _tracker, _last_debug, _frame_no

    if _tracker is None or _tracker.lane_mode != lane_mode:
        _tracker = lane_path.LaneTracker(lane_mode)
    result = _tracker.update(frame, config.LOOKAHEAD_CM, BEND_PREVIEW_CM)
    chain = _tracker.chain

    if _last_debug is None or _frame_no % DISPLAY_EVERY == 0:
        _last_debug = _solve_rows(frame, lane_mode, chain)[1]
    _frame_no += 1
    debug = dict(_last_debug)
    debug["metrics"] = dict(debug["metrics"])
    debug["curve_pts"] = [(int(d[0]), int(d[1])) for d in chain]
    debug["white_inliers"] = len(chain)
    # Brightness of the dashes, only when they were really seen in this frame
    debug["dash_level"] = _tracker.dash_level if result is not None and _tracker.agreeing > 0 else None
    # Without dashes the yellow line tells how bright the picture is
    debug["frame_level"] = None
    if debug["dash_level"] is None:
        debug["frame_level"] = camera.scene_level(frame)
        if debug["frame_level"] is None and result is not None and _tracker.kerb_level:
            debug["frame_level"] = min(245.0, config.KERB_TO_DASH * _tracker.kerb_level)

    if result is not None:
        offset, debug["bend"], debug["src_near"] = result
    else:
        # Keep turning the way the road was going; main.py stops if this lasts
        offset, debug["bend"], debug["src_near"] = _tracker.offset or 0.0, 0.0, "HOLD"
    offset -= BOT_CENTER_SHIFT_MM / 10.0
    offset += config.AIM_RIGHT_CM.get(lane_mode, 0.0)
    debug["metrics"]["cte_cm"] = offset
    return offset * PX_PER_CM, debug


def _solve_rows(frame, lane_mode, chain):
    """
    Differentiate Outer Yellow (left), Middle White Dashed, and Inner Yellow (right),
    lock onto the exact lane midpoint, and compute live camera & line distances in cm and px.
    """
    global _prev_white_near_x
    global _prev_outer_y_near, _prev_outer_y_far, _prev_inner_y_near, _prev_inner_y_far
    global _prev_center_near, _prev_center_far, _near_width_px, _far_width_px

    height, width = frame.shape[:2]
    near_y = int(round(height * NEAR_Y_RATIO))
    far_y = int(round(height * FAR_Y_RATIO))
    near_def_w, far_def_w = get_default_widths_px(lane_mode)

    # 1. Build masks
    white_full, yellow_full, road_full, green_full, y0, y1 = _build_masks(frame)
    n_y, y_labels, y_stats, _ = cv2.connectedComponentsWithStats(yellow_full, connectivity=8)

    # 2. Detect middle white dashed line candidates on black road
    w_candidates = _white_candidates(white_full, road_full, green_full, yellow_full, y0, y1)
    white_near_x = None
    white_far_x = None
    is_straight_white = True

    if chain:
        white_near_x = _chain_x(chain, near_y)
        white_far_x = _chain_x(chain, far_y)
        if white_near_x is not None:
            _prev_white_near_x = white_near_x
        if white_near_x is not None and white_far_x is not None:
            is_straight_white = abs(white_far_x - white_near_x) < 60.0
    elif w_candidates:
        near_dashes = [
            p for p in w_candidates
            if abs(p[1] - near_y) < 62 and (_prev_white_near_x is None or abs(p[0] - _prev_white_near_x) < 145)
        ]
        if near_dashes:
            best_n = max(near_dashes, key=lambda p: p[2])
            white_near_x = best_n[0]
            _prev_white_near_x = best_n[0]

        far_dashes = [p for p in w_candidates if abs(p[1] - far_y) < 62]
        if far_dashes:
            best_f = max(far_dashes, key=lambda p: p[2])
            if white_near_x is None or abs(best_f[0] - white_near_x) < 195:
                white_far_x = best_f[0]

    # 3. Classify & separate Outer Yellow (left) vs Inner Yellow (right) at Near & Far rows
    out_y_near, in_y_near = _classify_two_yellow_lines(
        y_labels, y_stats, n_y, road_full, green_full,
        near_y, y0, y1, white_near_x, _prev_outer_y_near, _prev_inner_y_near, _near_width_px
    )
    out_y_far, in_y_far = _classify_two_yellow_lines(
        y_labels, y_stats, n_y, road_full, green_full,
        far_y, y0, y1, white_far_x, _prev_outer_y_far, _prev_inner_y_far, _far_width_px
    )

    if out_y_near is not None:
        _prev_outer_y_near = out_y_near
    if in_y_near is not None:
        _prev_inner_y_near = in_y_near
    if out_y_far is not None:
        _prev_outer_y_far = out_y_far
    if in_y_far is not None:
        _prev_inner_y_far = in_y_far

    # 4. Solve fixed lane center at Near and Far scanlines
    raw_near, _near_width_px, det_near, eff_y_near, eff_w_near, src_near = _solve_fixed_lane_center(
        out_y_near, white_near_x, in_y_near, lane_mode, _near_width_px,
        near_def_w * 0.68, near_def_w * 1.35, _prev_center_near, is_straight_white
    )
    raw_far, _far_width_px, det_far, eff_y_far, eff_w_far, src_far = _solve_fixed_lane_center(
        out_y_far, white_far_x, in_y_far, lane_mode, _far_width_px,
        far_def_w * 0.65, far_def_w * 1.40, _prev_center_far, is_straight_white
    )

    # Strong jitter-free smoothing on small changes; instant response on sharp S-curve reversals
    jump_near = abs(raw_near - _prev_center_near)
    alpha_near = 1.0 if jump_near > 95.0 else (0.85 if jump_near >= 28.0 else 0.62)
    center_near = alpha_near * raw_near + (1.0 - alpha_near) * _prev_center_near

    jump_far = abs(raw_far - _prev_center_far)
    alpha_far = 1.0 if jump_far > 95.0 else (0.85 if jump_far >= 28.0 else 0.62)
    center_far = alpha_far * raw_far + (1.0 - alpha_far) * _prev_center_far

    _prev_center_near = center_near
    _prev_center_far = center_far

    bot_near_x = get_bot_center_x(width, _near_width_px, lane_mode)
    bot_far_x = get_bot_center_x(width, _far_width_px, lane_mode)

    cte_near = center_near - bot_near_x
    cte_far_scaled = (center_far - bot_far_x) * (_near_width_px / max(1.0, _far_width_px))

    # Clear yellow memory once back on straight if a line was off-screen during a corner
    if out_y_near is None and abs(cte_near) < 45.0:
        _prev_outer_y_near = None
    if in_y_near is None and abs(cte_near) < 45.0:
        _prev_inner_y_near = None
    if out_y_far is None and abs(cte_far_scaled) < 45.0:
        _prev_outer_y_far = None
    if in_y_far is None and abs(cte_far_scaled) < 45.0:
        _prev_inner_y_far = None

    # 5. Blend Near centering + Far curve preview
    if det_near and det_far:
        curve_bend = cte_far_scaled - cte_near
        if abs(cte_far_scaled) > 44.0:
            cte = (0.35 * cte_near + 0.65 * cte_far_scaled) + (0.34 * curve_bend)
        else:
            cte = 0.70 * cte_near + 0.30 * cte_far_scaled
    elif det_near:
        cte = cte_near
    elif det_far:
        cte = cte_far_scaled
    else:
        cte = 0.5 * cte_near + 0.5 * cte_far_scaled

    # 6. Compute Live Physical Calibration Distances (in cm and px) for screen & notes!
    lane_cm = get_lane_width_mm(lane_mode) / 10.0  # 20.0 cm (outer) or 18.0 cm (inner)
    px_per_cm_near = _near_width_px / lane_cm
    px_per_cm_far = _far_width_px / lane_cm

    # Distance from camera lens (15.53 cm high) to Near and Far lookahead road points
    cam_slant_near_cm = CAMERA_FOCAL_PX / max(1.0, px_per_cm_near)
    cam_ground_near_cm = math.sqrt(max(0.0, cam_slant_near_cm ** 2 - CAMERA_HEIGHT_CM ** 2))

    cam_slant_far_cm = CAMERA_FOCAL_PX / max(1.0, px_per_cm_far)
    cam_ground_far_cm = math.sqrt(max(0.0, cam_slant_far_cm ** 2 - CAMERA_HEIGHT_CM ** 2))

    active_y_near = out_y_near if lane_mode == "outer" else in_y_near
    other_y_near = in_y_near if lane_mode == "outer" else out_y_near
    active_y_far = out_y_far if lane_mode == "outer" else in_y_far

    # Signed & absolute distances from Vehicle Centre Line (bot_near_x) to Yellow line and White dashed line
    y_ref_x = active_y_near if active_y_near is not None else eff_y_near
    w_ref_x = white_near_x if white_near_x is not None else eff_w_near

    yellow_from_bot_px = (y_ref_x - bot_near_x) if y_ref_x is not None else None
    yellow_from_bot_cm = (yellow_from_bot_px / px_per_cm_near) if yellow_from_bot_px is not None else None

    white_from_bot_px = (w_ref_x - bot_near_x) if w_ref_x is not None else None
    white_from_bot_cm = (white_from_bot_px / px_per_cm_near) if white_from_bot_px is not None else None

    other_y_from_bot_cm = ((other_y_near - bot_near_x) / px_per_cm_near) if other_y_near is not None else None
    cte_near_cm = cte_near / px_per_cm_near

    debug = {
        "y0": y0,
        "y1": y1,
        "y_start": near_y - 16,
        "y_end": near_y + 16,
        "y_mid": near_y,
        "yellow_x": active_y_near,
        "other_yellow_x": other_y_near,
        "outer_yellow_x": out_y_near,
        "inner_yellow_x": in_y_near,
        "white_x": white_near_x,
        "eff_yellow_x": y_ref_x,
        "eff_white_x": w_ref_x,
        "center_x": center_near,
        "bot_center_x": bot_near_x,
        "lane_width": _near_width_px,
        "far": {
            "y_start": far_y - 14,
            "y_end": far_y + 14,
            "y_mid": far_y,
            "yellow_x": active_y_far,
            "outer_yellow_x": out_y_far,
            "inner_yellow_x": in_y_far,
            "white_x": white_far_x,
            "center_x": center_far,
            "bot_center_x": bot_far_x,
            "lane_width": _far_width_px,
        },
        "metrics": {
            "lane_cm": lane_cm,
            "px_per_cm": px_per_cm_near,
            "cam_ground_near_cm": cam_ground_near_cm,
            "cam_slant_near_cm": cam_slant_near_cm,
            "cam_ground_far_cm": cam_ground_far_cm,
            "yellow_from_bot_px": yellow_from_bot_px,
            "yellow_from_bot_cm": yellow_from_bot_cm,
            "yellow_direct": active_y_near is not None,
            "white_from_bot_px": white_from_bot_px,
            "white_from_bot_cm": white_from_bot_cm,
            "white_direct": white_near_x is not None,
            "other_y_from_bot_cm": other_y_from_bot_cm,
            "cte_cm": cte_near_cm,
        },
        "curve_pts": [],
        "src_near": src_near,
        "src_far": src_far,
        "white_inliers": len(w_candidates),
        "yellow_mask_px": int(np.count_nonzero(yellow_full)),
        "white_mask_px": int(np.count_nonzero(white_full)),
        "cte_near": cte_near,
        "cte_far": cte_far_scaled,
        "white_mask": white_full,
        "yellow_mask": yellow_full,
    }
    return cte, debug


if __name__ == "__main__":
    import sys
    import camera

    mode = "inner" if ("inner" in sys.argv or "2" in sys.argv) else "outer"
    reset_vision(mode)
    cap = camera.open_camera()
    print(f"2-Yellow + Middle-White Vision Test ({mode} lane)! Press 'q' to quit.")

    try:
        while True:
            frame = camera.read_frame(cap)
            if frame is None:
                continue

            cte, dbg = get_lane_error(frame, lane_mode=mode)
            cv2.imshow("Regular Frame", frame)
            cv2.imshow("Yellow Mask", dbg["yellow_mask"])
            cv2.imshow("White Mask", dbg["white_mask"])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.close_camera(cap)
        cv2.destroyAllWindows()
