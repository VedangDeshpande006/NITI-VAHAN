'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 1C of Niti Vahan (NV) Theme.
*
*  Filename:         lane_detection.py
*  Created:          2026
*  Last Modified:
*  Author:           e-Yantra Team
*
*  You are ONLY allowed to write your code inside the block marked
*  "ADD YOUR IMPLEMENTATION HERE". Do not change anything outside it - the
*  evaluation script relies on the rest of this file staying as it is.
*
*****************************************************************************************
'''

# Team ID:          6049
# Author List:      Atharva, Yash, Vedang, Himanshu
# Filename:         lane_detection.py
# Functions:        detect_lane
# Global variables: _prev_white_x, _prev_center_x, _prev_lane


####################### IMPORT MODULES #######################
import argparse
import json
import os

import cv2
import numpy as np
##############################################################

# The only three values "lane" is allowed to take.
LANE_LEFT = "left"
LANE_RIGHT = "right"
LANE_UNKNOWN = "unknown"
VALID_LANES = (LANE_LEFT, LANE_RIGHT, LANE_UNKNOWN)

##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################
# Global tracking variables across frames
_prev_white_x = None
_prev_center_x = -1
_prev_lane = LANE_UNKNOWN

# Robust temporal tracking state.  Everything is kept inside this allowed block.
_prev_signature = None
_prev_white_model = None          # polynomial x(y) for the dashed lane divider
_prev_yellow_x = None             # current-side yellow road-edge x at target_y
_half_lane_history = []
_HALF_LANE_HISTORY_MAX = 45
_DEFAULT_HALF_LANE_RATIO = 155.0 / 640.0


def _frame_signature(frame):
    """Small colour fingerprint used only as a weak scene-boundary hint."""
    small = cv2.resize(frame, (16, 12), interpolation=cv2.INTER_AREA)
    return small.reshape(-1, 3).mean(axis=0)


def _reset_tracking_state():
    global _prev_white_x, _prev_center_x, _prev_lane
    global _prev_signature, _prev_white_model, _prev_yellow_x
    global _half_lane_history

    _prev_white_x = None
    _prev_center_x = -1
    _prev_lane = LANE_UNKNOWN
    _prev_signature = None
    _prev_white_model = None
    _prev_yellow_x = None
    _half_lane_history = []


def _white_candidates(frame):
    """
    Detect only bright pixels that look like lane paint on the dark road.

    The important improvement over the old Hough approach is the road-context
    test: white building/car pixels are bright too, but they are not surrounded
    by the dark road.  The dashed lane marking is.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Strict white: low saturation + high value.  This rejects most coloured
    # scenery while retaining the anti-aliased road paint.
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 185], dtype=np.uint8),
        np.array([180, 75, 255], dtype=np.uint8),
    )

    # Top contains distant scenery; bottom contains the ego vehicle.
    y0 = int(height * 0.47)
    y1 = int(height * 0.86)
    roi = np.zeros_like(mask)
    roi[y0:y1, :] = mask[y0:y1, :]

    # Remove isolated compression specks without joining separate dashes.
    kernel = np.ones((3, 3), np.uint8)
    roi[y0:y1, :] = cv2.morphologyEx(
        roi[y0:y1, :], cv2.MORPH_OPEN, kernel
    )

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        roi, connectivity=8
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []

    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]

        # Lane dashes in these clips are small/medium components.  This
        # removes the large ego-car/body regions and large scenery blobs.
        if area < 18 or area > 3500:
            continue

        if w <= 0 or h <= 0:
            continue

        # A lane dash must have dark road immediately around it.  This is the
        # key protection against white buildings and roadside objects.
        ex1 = max(0, x - 6)
        ey1 = max(y0, y - 6)
        ex2 = min(width, x + w + 6)
        ey2 = min(y1, y + h + 6)

        patch = gray[ey1:ey2, ex1:ex2]
        patch_mask = roi[ey1:ey2, ex1:ex2] > 0
        surrounding = patch[~patch_mask]

        if surrounding.size == 0:
            continue

        dark_fraction = float(np.mean(surrounding < 70))
        mean_surrounding = float(np.mean(surrounding))

        if dark_fraction < 0.72 or mean_surrounding > 90.0:
            continue

        aspect = max(float(w) / float(h), float(h) / float(w))
        if aspect > 5.5:
            continue

        candidates.append(
            (
                float(centroids[label][0]),
                float(centroids[label][1]),
                float(area),
            )
        )

    return candidates


def _fit_white_model(points, height, width):
    """
    Fit x as a low-order function of y.

    y is centred/scaled first, which keeps the polynomial numerically stable.
    A quadratic is used when at least three lane dashes are visible; otherwise
    a straight line is used.
    """
    if len(points) < 2:
        return None

    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)

    scale = max(height * 0.40, 1.0)
    t = (ys - height * 0.675) / scale
    x_norm = xs / float(width)

    degree = 2 if len(points) >= 3 else 1

    try:
        coeff = np.polyfit(t, x_norm, degree)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None

    if not np.all(np.isfinite(coeff)):
        return None

    return coeff


def _white_model_x(coeff, y, height, width):
    if coeff is None:
        return None
    t = (float(y) - height * 0.675) / max(height * 0.40, 1.0)
    x = float(np.polyval(coeff, t) * width)
    if not np.isfinite(x):
        return None
    return x


def _select_white_model(candidates, previous_model, previous_x, height, width):
    """
    Robustly choose the dashed divider from the clean white components.

    Several 2-/3-point hypotheses are tested.  A good lane-divider hypothesis
    has multiple inliers over a meaningful vertical span and a physically
    reasonable slope.  Previous-frame position is only a soft preference, so
    a real lane change can still win immediately.
    """
    count = len(candidates)
    if count < 2:
        return None, [], 0.0

    hypotheses = []
    indexes = range(count)

    # A 640x480 frame normally gives only a handful of road-white components,
    # so exhaustive 2/3-point hypotheses are cheap and robust.
    # Plain Python loops are used here instead of itertools so the implementation
    # has no dependency on that helper library. The ordering matches
    # itertools.combinations(...), so the detection behaviour is unchanged.
    for i in indexes:
        for j in range(i + 1, count):
            hypotheses.append((i, j))

    if count <= 10:
        for i in indexes:
            for j in range(i + 1, count):
                for k in range(j + 1, count):
                    hypotheses.append((i, j, k))
    else:
        ordered = sorted(indexes, key=lambda i: candidates[i][1])
        for k in range(max(0, len(ordered) - 2)):
            hypotheses.append((
                ordered[k], ordered[k + 1], ordered[k + 2]
            ))

    best = None

    for base_idx in hypotheses:
        base = [candidates[i] for i in base_idx]

        if len(base) == 2:
            dy = base[1][1] - base[0][1]
            dx = base[1][0] - base[0][0]
            if abs(dx / (dy + 1e-6)) > 2.2:
                continue

        coeff = _fit_white_model(base, height, width)
        if coeff is None:
            continue

        predicted = np.asarray(
            [
                _white_model_x(coeff, p[1], height, width)
                for p in candidates
            ],
            dtype=np.float64,
        )
        actual_x = np.asarray([p[0] for p in candidates], dtype=np.float64)
        residual = np.abs(predicted - actual_x)

        # Tight enough to reject nearby scenery components, tolerant enough
        # for the anti-aliased/thick lane-dash centroids.
        inlier_idx = np.where(residual <= 10.0)[0]
        if len(inlier_idx) < 2:
            continue

        span = (
            max(candidates[i][1] for i in inlier_idx)
            - min(candidates[i][1] for i in inlier_idx)
        )
        if span < 25.0:
            continue

        # Reject impossible curves/slopes.
        sample_y = np.asarray(
            [height * 0.50, height * 0.65, height * 0.84],
            dtype=np.float64,
        )
        t = (sample_y - height * 0.675) / max(height * 0.40, 1.0)
        deriv = np.polyder(coeff)
        slopes = np.polyval(deriv, t) * width / max(height * 0.40, 1.0)
        if not np.all(np.isfinite(slopes)) or np.max(np.abs(slopes)) > 2.5:
            continue

        inlier_points = [candidates[i] for i in inlier_idx]

        # Refine the hypothesis using all its inliers.
        refined = _fit_white_model(inlier_points, height, width)
        if refined is None:
            refined = coeff

        target_x = _white_model_x(
            refined, height * 0.675, height, width
        )
        if target_x is None:
            continue

        # It is okay for the fitted line to be near an image edge, but a huge
        # extrapolation outside the image is not trustworthy.
        if target_x < -80.0 or target_x > width + 80.0:
            continue

        # Prefer hypotheses with more real dashes and broader vertical support.
        score = 12.0 * len(inlier_idx) + 0.065 * span

        area_score = sum(
            np.log1p(max(candidates[i][2], 1.0))
            for i in inlier_idx
        )
        score += 0.75 * area_score

        # Prefer evidence on both sides of target_y when available.
        ys = [candidates[i][1] for i in inlier_idx]
        below_target = any(y < height * 0.675 - 10.0 for y in ys)
        above_target = any(y > height * 0.675 + 10.0 for y in ys)
        if below_target and above_target:
            score += 3.0

        # Temporal continuity is deliberately a soft term.  This prevents
        # random jumps but never blocks an actual lane change.
        if previous_x is not None:
            delta = abs(target_x - previous_x)
            score -= 0.025 * min(delta, 220.0)

        if previous_model is not None:
            continuity = np.median(
                [
                    abs(
                        _white_model_x(
                            previous_model, p[1], height, width
                        ) - p[0]
                    )
                    for p in inlier_points
                ]
            )
            score -= 0.06 * min(float(continuity), 120.0)

        if best is None or score > best[0]:
            best = (score, refined, inlier_points)

    if best is None:
        return None, [], 0.0

    return best[1], best[2], best[0]


def _yellow_target_x(frame, white_x, lane, target_y):
    """
    Find the solid yellow road-edge belonging to the current lane.

    Multiple yellow components can exist because both road edges are visible.
    Only the one on the same side of the white divider as the vehicle is used.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # The videos use a very saturated yellow (about H=29), while the green
    # verge is around H=65.  Narrowing hue is therefore much safer than the
    # original 12..45 interval.
    yellow = cv2.inRange(
        hsv,
        np.array([18, 140, 100], dtype=np.uint8),
        np.array([40, 255, 255], dtype=np.uint8),
    )

    y0 = int(height * 0.43)
    y1 = int(height * 0.94)
    mask = np.zeros_like(yellow)
    mask[y0:y1, :] = yellow[y0:y1, :]

    kernel = np.ones((3, 3), np.uint8)
    mask[y0:y1, :] = cv2.morphologyEx(
        mask[y0:y1, :], cv2.MORPH_OPEN, kernel
    )
    mask[y0:y1, :] = cv2.morphologyEx(
        mask[y0:y1, :], cv2.MORPH_CLOSE, kernel
    )

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    # Search with progressively wider bands so a tiny target-y gap cannot
    # destroy an otherwise obvious solid yellow line.
    for half_band in (22, 35, 55, 80):
        lo = max(y0, int(target_y - half_band))
        hi = min(y1, int(target_y + half_band) + 1)
        found = []

        for label in range(1, n_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < 120:
                continue

            component_region = (labels[lo:hi, :] == label)
            xs = np.flatnonzero(component_region.any(axis=0))
            if xs.size == 0:
                continue

            # Convert separated x runs into individual boundary candidates.
            for run_start, run_end, _ in _runs(xs, gap=8):
                run_width = run_end - run_start + 1
                if run_width < 4:
                    continue

                run_mask = component_region[:, run_start:run_end + 1]
                pixel_count = int(run_mask.sum())
                if pixel_count < 3:
                    continue

                found.append(
                    (
                        float(run_start + run_end) * 0.5,
                        pixel_count,
                        area,
                    )
                )

        if found:
            # Merge duplicate antialias components that sit on the same paint
            # stripe, keeping the strongest measurement.
            found.sort(key=lambda item: (item[0], -item[1]))
            merged = []
            for item in found:
                if not merged or abs(item[0] - merged[-1][0]) > 10.0:
                    merged.append(item)
                elif item[1] > merged[-1][1]:
                    merged[-1] = item

            if lane == LANE_LEFT:
                same_side = [v for v in merged if v[0] < white_x - 3.0]
            elif lane == LANE_RIGHT:
                same_side = [v for v in merged if v[0] > white_x + 3.0]
            else:
                same_side = []

            if same_side:
                # The current-lane edge is the yellow line nearest to the white
                # divider, not the far edge of the opposite lane.
                return min(
                    (v[0] for v in same_side),
                    key=lambda x: abs(x - white_x),
                )

    return None


def _runs(values, gap=3):
    """Return contiguous [start, end, length] runs in sorted integer x values."""
    values = np.asarray(values, dtype=np.int32)
    if values.size == 0:
        return []

    values = np.unique(values)
    output = []
    start = prev = int(values[0])

    for value in values[1:]:
        value = int(value)
        if value - prev > gap:
            output.append((start, prev, prev - start + 1))
            start = value
        prev = value

    output.append((start, prev, prev - start + 1))
    return output


def detect_lane(frame):
    global _prev_white_x, _prev_center_x, _prev_lane
    global _prev_signature, _prev_white_model, _prev_yellow_x
    global _half_lane_history

    height, width = frame.shape[:2]
    target_y = int(round(height * 0.675))

    # Weak scene-cut hint.  The actual lane model below does not depend on this
    # value, so similar-looking consecutive clips are safe.
    signature = _frame_signature(frame)
    if _prev_signature is None:
        _reset_tracking_state()
        _prev_signature = signature
    elif float(np.abs(signature - _prev_signature).sum()) > 18.0:
        _reset_tracking_state()
        _prev_signature = signature
    else:
        _prev_signature = signature

    # ---------------------------------------------------------------
    # 1. WHITE DASHED LANE DIVIDER
    # ---------------------------------------------------------------
    candidates = _white_candidates(frame)
    white_model, white_inliers, _ = _select_white_model(
        candidates,
        _prev_white_model,
        _prev_white_x,
        height,
        width,
    )

    white_x = None
    if white_model is not None:
        white_x = _white_model_x(
            white_model, target_y, height, width
        )

    # When a frame has a temporary paint gap, keep the last reliable model.
    if white_x is None and _prev_white_model is not None:
        white_model = _prev_white_model
        white_x = _white_model_x(
            white_model, target_y, height, width
        )

    if white_x is None and _prev_white_x is not None:
        white_x = float(_prev_white_x)

    if white_x is None:
        white_x = float(width * 0.5)

    white_x = float(max(-80.0, min(width + 80.0, white_x)))

    # Save only a trustworthy model.
    if white_model is not None and len(white_inliers) >= 2:
        _prev_white_model = white_model
    _prev_white_x = white_x

    # ---------------------------------------------------------------
    # 2. LANE SIDE
    # ---------------------------------------------------------------
    # The camera/vehicle is at the frame centre in these clips.  The white
    # divider being to the right means the vehicle is in the left lane; being
    # to the left means it is in the right lane.
    centre_of_frame = width * 0.5
    side_margin = max(12.0, width * 0.022)

    if white_x > centre_of_frame + side_margin:
        lane = LANE_LEFT
    elif white_x < centre_of_frame - side_margin:
        lane = LANE_RIGHT
    elif _prev_lane in (LANE_LEFT, LANE_RIGHT):
        lane = _prev_lane
    else:
        lane = LANE_UNKNOWN

    # If a very strong new measurement appears on the opposite side, accept it
    # immediately.  This is what allows the lane-change clips to switch sides
    # without the old 3-frame hysteresis lag.
    if (
        _prev_lane in (LANE_LEFT, LANE_RIGHT)
        and lane in (LANE_LEFT, LANE_RIGHT)
        and lane != _prev_lane
        and abs(white_x - centre_of_frame) > width * 0.09
    ):
        _prev_lane = lane
    else:
        _prev_lane = lane

    # ---------------------------------------------------------------
    # 3. SOLID YELLOW EDGE OF THE CURRENT LANE
    # ---------------------------------------------------------------
    yellow_x = _yellow_target_x(
        frame, white_x, lane, target_y
    )

    # Last-frame yellow is useful only when it remains geometrically valid for
    # the current lane.  Never carry it across the white divider.
    if yellow_x is None and _prev_yellow_x is not None:
        if lane == LANE_LEFT and _prev_yellow_x < white_x - 5.0:
            yellow_x = float(_prev_yellow_x)
        elif lane == LANE_RIGHT and _prev_yellow_x > white_x + 5.0:
            yellow_x = float(_prev_yellow_x)

    # ---------------------------------------------------------------
    # 4. GEOMETRIC LANE CENTRE
    # ---------------------------------------------------------------
    raw_center = None

    if yellow_x is not None:
        gap = abs(white_x - yellow_x)

        # Ignore clearly impossible pairings, but keep a generous range because
        # the curves make the projected lane width change significantly.
        if 70.0 <= gap <= width * 0.85:
            raw_center = 0.5 * (white_x + yellow_x)
            _prev_yellow_x = float(yellow_x)

            _half_lane_history.append(float(gap))
            if len(_half_lane_history) > _HALF_LANE_HISTORY_MAX:
                _half_lane_history.pop(0)

    if raw_center is None:
        if _half_lane_history:
            half_lane = float(np.median(_half_lane_history))
        else:
            half_lane = _DEFAULT_HALF_LANE_RATIO * width

        if lane == LANE_LEFT:
            raw_center = white_x - half_lane
        elif lane == LANE_RIGHT:
            raw_center = white_x + half_lane
        else:
            raw_center = float(width * 0.5)

    # Small temporal smoothing suppresses one-pixel mask noise but does not
    # smear a genuine lane change.
    if _prev_center_x != -1:
        jump = abs(raw_center - _prev_center_x)
        if jump <= 90.0:
            alpha = 0.72 if jump < 22.0 else 0.88
            center_x = int(round(
                alpha * raw_center + (1.0 - alpha) * _prev_center_x
            ))
        else:
            center_x = int(round(raw_center))
    else:
        center_x = int(round(raw_center))

    center_x = max(0, min(width - 1, center_x))
    _prev_center_x = center_x

    # The evaluator permits only these three lane strings.
    if lane not in VALID_LANES:
        lane = LANE_UNKNOWN

    return {
        "center_x": int(center_x),
        "lane": lane
    }
##############################################################
################ END OF YOUR IMPLEMENTATION ##################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################

def validate_result(result, frame_index):
    '''
    Purpose:
    ---
    Check that detect_lane() returned the expected structure and normalise it,
    so that a malformed return is reported here instead of silently scoring
    zero during evaluation.

    Input Arguments:
    ---
    `result` :          [ object ]      whatever detect_lane() returned
    `frame_index` :     [ int ]         index of the frame, used in error messages

    Returns:
    ---
    `clean` :           [ dict ]        {"center_x": int, "lane": str}
    '''
    where = "detect_lane() on frame {}".format(frame_index)

    if not isinstance(result, dict):
        raise TypeError("{} must return a dict, got {}".format(where, type(result).__name__))

    missing = {"center_x", "lane"} - set(result.keys())
    if missing:
        raise ValueError("{} is missing the key(s): {}".format(where, ", ".join(sorted(missing))))

    center_x = result["center_x"]
    if isinstance(center_x, bool) or not isinstance(center_x, (int, float, np.integer, np.floating)):
        raise TypeError("{} returned center_x of type {}, expected a number".format(
            where, type(center_x).__name__))
    center_x = int(round(float(center_x)))

    lane = result["lane"]
    if not isinstance(lane, str):
        raise TypeError("{} returned lane of type {}, expected a string".format(
            where, type(lane).__name__))
    lane = lane.strip().lower()
    if lane not in VALID_LANES:
        raise ValueError("{} returned lane = '{}', expected one of {}".format(
            where, result["lane"], ", ".join(VALID_LANES)))

    return {"center_x": center_x, "lane": lane}


def draw_overlay(frame, result):
    '''
    Purpose:
    ---
    Draw the detected lane centre and lane label on a copy of the frame.
    This is where display code belongs - never inside detect_lane().

    Input Arguments:
    ---
    `frame` :   [ numpy.ndarray ]   the frame that was passed to detect_lane()
    `result` :  [ dict ]            the validated result for that frame

    Returns:
    ---
    `canvas` :  [ numpy.ndarray ]   a copy of the frame with the overlay drawn
    '''
    canvas = frame.copy()
    height, width = canvas.shape[:2]

    # frame centre, for reference - roughly where the vehicle is pointing
    cv2.line(canvas, (width // 2, height), (width // 2, height - 40), (128, 128, 128), 1)

    center_x = result["center_x"]
    if 0 <= center_x < width:
        cv2.line(canvas, (center_x, height), (center_x, height // 2), (0, 0, 255), 2)
        cv2.circle(canvas, (center_x, height - 10), 5, (0, 0, 255), -1)

    label = "lane: {}   center_x: {}".format(result["lane"], center_x)
    cv2.putText(canvas, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return canvas


def process_video(video_path, show=False):
    '''
    Purpose:
    ---
    Read a video frame by frame, hand each frame to detect_lane() and collect
    the results.

    Input Arguments:
    ---
    `video_path` :  [ str ]     path to the video file
    `show` :        [ bool ]    if True, display the overlay while processing

    Returns:
    ---
    `results` :     [ list ]    one dict per frame:
                                {"frame": int, "center_x": int, "lane": str}
    '''
    if not os.path.isfile(video_path):
        raise FileNotFoundError("no such video file: {}".format(video_path))

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise IOError("OpenCV could not open the video: {}".format(video_path))

    window = "Task 1C - {}".format(os.path.basename(video_path))
    results = []
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            # A copy is passed in, so anything drawn inside detect_lane() cannot
            # corrupt the frame used for display.
            result = validate_result(detect_lane(frame.copy()), frame_index)
            results.append({"frame": frame_index, **result})

            if show:
                cv2.imshow(window, draw_overlay(frame, result))
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break

            frame_index += 1
    finally:
        capture.release()
        if show:
            cv2.destroyAllWindows()

    if not results:
        raise IOError("no frames could be read from: {}".format(video_path))

    return results


def summarise(video_path, results):
    '''
    Purpose:
    ---
    Print a one-line-per-video summary, so you can see at a glance whether the
    detector is returning anything sensible.

    Input Arguments:
    ---
    `video_path` :  [ str ]     path to the video that was processed
    `results` :     [ list ]    output of process_video()

    Returns:
    ---
    None
    '''
    total = len(results)
    counts = {lane: 0 for lane in VALID_LANES}
    for entry in results:
        counts[entry["lane"]] += 1
    not_found = sum(1 for entry in results if entry["center_x"] < 0)

    print("{:<28} {:>5} frames | left {:>5} | right {:>5} | unknown {:>5} | no centre {:>5}".format(
        os.path.basename(video_path), total,
        counts[LANE_LEFT], counts[LANE_RIGHT], counts[LANE_UNKNOWN], not_found))


def expand_videos(paths):
    '''
    Purpose:
    ---
    Turn the command-line arguments into a list of video files, accepting a
    FOLDER as well as individual files.

    A folder is the portable way to say "all the clips": Windows shells do not
    expand `public/*.mp4` the way bash does - cmd and PowerShell hand the
    pattern through verbatim and the script would look for a file literally
    named "*.mp4". `python lane_detection.py public` behaves the same on every
    platform.

    Input Arguments:
    ---
    `paths` :   [ list ]    the raw command-line arguments

    Returns:
    ---
    `videos` :  [ list ]    paths to individual video files, folders expanded
    '''
    videos = []
    for raw in paths:
        if os.path.isdir(raw):
            found = sorted(f for f in os.listdir(raw) if f.lower().endswith(".mp4"))
            if not found:
                raise FileNotFoundError("no .mp4 files in the folder: {}".format(raw))
            videos.extend(os.path.join(raw, f) for f in found)
        else:
            videos.append(raw)
    return videos


def main():
    parser = argparse.ArgumentParser(
        description="Task 1C - run your lane detector over one or more videos.")
    parser.add_argument("videos", nargs="+",
                        help="video file(s), or a folder holding them "
                             "(e.g. 'public')")
    parser.add_argument("--show", action="store_true",
                        help="display the detection overlay while processing (press q to stop)")
    parser.add_argument("--out", metavar="FILE",
                        help="write the per-frame results to this JSON file")
    args = parser.parse_args()

    all_results = {}
    for video_path in expand_videos(args.videos):
        results = process_video(video_path, show=args.show)
        summarise(video_path, results)
        all_results[os.path.basename(video_path)] = results

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(all_results, handle, indent=2)
        print("\nresults written to {}".format(args.out))


if __name__ == "__main__":
    main()
