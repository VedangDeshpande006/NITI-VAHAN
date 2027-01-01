import math
import cv2
import numpy as np
import config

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

# ROI & dual lookahead scanlines matched to live camera tilt (horizon is at y = 0.50*H):
# Near row (0.85*H = y 408) is ~29 cm from lens (~16 cm ahead of front wheels) -> 20cm lane = 264 px
# Far  row (0.73*H = y 350) is ~40 cm from lens (~27 cm ahead of front wheels) -> 20cm lane = 193 px
ROI_Y0_RATIO = 0.64
ROI_Y1_RATIO = 0.94
NEAR_Y_RATIO = 0.85
FAR_Y_RATIO = 0.73

OUTER_NEAR_DEFAULT_W = 264.0
OUTER_FAR_DEFAULT_W = 193.0
INNER_NEAR_DEFAULT_W = 238.0
INNER_FAR_DEFAULT_W = 174.0

# Persistent tracking state
_prev_white_model = None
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
    global _prev_white_model, _prev_white_near_x
    global _prev_outer_y_near, _prev_outer_y_far, _prev_inner_y_near, _prev_inner_y_far
    global _prev_center_near, _prev_center_far, _near_width_px, _far_width_px

    near_def, far_def = get_default_widths_px(lane_mode)
    _prev_white_model = None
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

    w_roi = cv2.inRange(hsv, np.array(config.WHITE_LOWER), np.array(config.WHITE_UPPER))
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
                               target_y, y0, y1, white_x, prev_out_y, prev_in_y):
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
                outer_cands.append(xc)

        # Check Inner Yellow signature (road on LEFT, green/parking/edge on RIGHT, and right of white dashed line)
        if white_x is None or xc > white_x + 24.0:
            is_inner = (
                (l_road >= 0.20 and (l_road > r_road + 0.12 or r_green >= 0.10 or r_end > width - 22))
                or (r_start < 20 and prev_in_y is not None and prev_in_y < width * 0.40)
            )
            if is_inner:
                inner_cands.append(xc)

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


def _fit_white_model(points, height, width):
    if len(points) < 2:
        return None
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)

    scale = max(height * 0.35, 1.0)
    t = (ys - height * 0.71) / scale
    x_norm = xs / float(width)
    degree = 2 if len(points) >= 3 else 1

    try:
        coeff = np.polyfit(t, x_norm, degree)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None
    return coeff if np.all(np.isfinite(coeff)) else None


def _white_model_x(coeff, y, height, width):
    if coeff is None:
        return None
    t = (float(y) - height * 0.71) / max(height * 0.35, 1.0)
    x = float(np.polyval(coeff, t) * width)
    return x if np.isfinite(x) else None


def _select_white_model(candidates, prev_model, prev_x, height, width):
    """Fit smooth curve x(y) through the middle white dashed line."""
    count = len(candidates)
    if count < 2:
        return None, []

    hypotheses = []
    for i in range(count):
        for j in range(i + 1, count):
            hypotheses.append((i, j))

    if count <= 10:
        for i in range(count):
            for j in range(i + 1, count):
                for k in range(j + 1, count):
                    hypotheses.append((i, j, k))
    else:
        ordered = sorted(range(count), key=lambda i: candidates[i][1])
        for k in range(max(0, len(ordered) - 2)):
            hypotheses.append((ordered[k], ordered[k + 1], ordered[k + 2]))

    best = None
    near_y = height * NEAR_Y_RATIO

    for base_idx in hypotheses:
        base = [candidates[i] for i in base_idx]
        if len(base) == 2:
            dy = base[1][1] - base[0][1]
            dx = base[1][0] - base[0][0]
            if abs(dy) < 6.0 or abs(dx / (abs(dy) + 1.0)) > 5.5:
                continue

        coeff = _fit_white_model(base, height, width)
        if coeff is None:
            continue

        predicted = np.asarray([_white_model_x(coeff, p[1], height, width) for p in candidates], dtype=np.float64)
        actual_x = np.asarray([p[0] for p in candidates], dtype=np.float64)
        inlier_idx = np.where(np.abs(predicted - actual_x) <= 16.0)[0]
        if len(inlier_idx) < 2:
            continue

        span_y = max(candidates[i][1] for i in inlier_idx) - min(candidates[i][1] for i in inlier_idx)
        span_x = max(candidates[i][0] for i in inlier_idx) - min(candidates[i][0] for i in inlier_idx)
        if span_y < 18.0 and (span_y < 8.0 or span_x < 35.0):
            continue

        inlier_pts = [candidates[i] for i in inlier_idx]
        refined = _fit_white_model(inlier_pts, height, width)
        if refined is None:
            refined = coeff

        target_x = _white_model_x(refined, near_y, height, width)
        if target_x is None or target_x < -160.0 or target_x > width + 160.0:
            continue

        score = 12.0 * len(inlier_idx) + 0.07 * (span_y + 0.4 * span_x)
        score += 0.7 * sum(np.log1p(max(candidates[i][2], 1.0)) for i in inlier_idx)

        if prev_x is not None:
            score -= 0.02 * min(abs(target_x - prev_x), 240.0)
        if prev_model is not None:
            cont = np.median([abs(_white_model_x(prev_model, p[1], height, width) - p[0]) for p in inlier_pts])
            score -= 0.05 * min(float(cont), 140.0)

        if best is None or score > best[0]:
            best = (score, refined, inlier_pts)

    if best is None:
        return None, []
    return best[1], best[2]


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


def get_lane_error(frame, lane_mode="outer"):
    """
    Differentiate Outer Yellow (left), Middle White Dashed, and Inner Yellow (right),
    lock onto the exact lane midpoint, and compute live camera & line distances in cm and px.
    """
    global _prev_white_model, _prev_white_near_x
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
    white_model, white_inliers = _select_white_model(
        w_candidates, _prev_white_model, _prev_white_near_x, height, width
    )

    white_near_x = None
    white_far_x = None
    is_straight_white = True

    if white_model is not None:
        wx_n = _white_model_x(white_model, near_y, height, width)
        wx_f = _white_model_x(white_model, far_y, height, width)
        if wx_n is not None and -60.0 <= wx_n <= width + 60.0:
            white_near_x = wx_n
        if wx_f is not None and -60.0 <= wx_f <= width + 60.0:
            white_far_x = wx_f
        if wx_n is not None and wx_f is not None:
            is_straight_white = abs(wx_f - wx_n) < 40.0
        if len(white_inliers) >= 2:
            _prev_white_model = white_model
            if white_near_x is not None:
                _prev_white_near_x = white_near_x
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
        near_y, y0, y1, white_near_x, _prev_outer_y_near, _prev_inner_y_near
    )
    out_y_far, in_y_far = _classify_two_yellow_lines(
        y_labels, y_stats, n_y, road_full, green_full,
        far_y, y0, y1, white_far_x, _prev_outer_y_far, _prev_inner_y_far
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

    curve_pts = []
    if white_model is not None:
        for sy in range(y0, y1, 12):
            sx = _white_model_x(white_model, sy, height, width)
            if sx is not None and 0 <= sx < width:
                curve_pts.append((int(sx), int(sy)))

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
        "curve_pts": curve_pts,
        "src_near": src_near,
        "src_far": src_far,
        "white_inliers": len(white_inliers) if white_model is not None else len(w_candidates),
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
