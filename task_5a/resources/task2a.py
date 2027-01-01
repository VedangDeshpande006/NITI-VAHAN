'''
*****************************************************************************************
*
*  ===============================================
*     Niti Vahan (NV) Theme of eYRC 2026-27
*  ===============================================
*
*  This script is intended for implementation of Task 2A of Niti Vahan (NV) Theme.
*
*  Filename:         task2a.py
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
# Author List:      Himanshu Bendale, Atharva Inamdar, Yash Chavan, Vedang Deshpande
# Filename:         task2a.py
# Functions:        detect_lane, compute_control
# Global variables: _prev_white_x, _prev_center_x, _prev_lane, _prev_signature, _prev_white_model, _prev_yellow_x, _half_lane_history, _prev_steering


####################### IMPORT MODULES #######################
import sys
import time

import cv2
import numpy as np

# pyrefly: ignore [missing-import]
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


##############################################################
##################### SCENE CONSTANTS ########################
# Paths into the CoppeliaSim scene hierarchy, read off Task_2A.ttt.
VISION_SENSOR = '/Niti_Vahan/Camera_joint/Cuboid/visionSensor'
STEER_LEFT    = '/steeringLeft'
STEER_RIGHT   = '/steeringRight'
MOTOR_LEFT    = '/motorLeft'
MOTOR_RIGHT   = '/motorRight'

# The integer signal the evaluation raises when the vehicle must stop.
STOP_SIGNAL = 'NV_stop'
##############################################################


##############################################################
############### ADD YOUR IMPLEMENTATION HERE #################
##############################################################

import math

LANE_LEFT = "left"
LANE_RIGHT = "right"
LANE_UNKNOWN = "unknown"
VALID_LANES = (LANE_LEFT, LANE_RIGHT, LANE_UNKNOWN)

# Keep track of previous frames to smooth things out
_prev_white_x = None             
_prev_center_x = -1              
_prev_lane = LANE_UNKNOWN        
_prev_signature = None           
_prev_white_model = None         
_prev_yellow_x = None            
_half_lane_history = []          
_HALF_LANE_HISTORY_MAX = 45      
_DEFAULT_HALF_LANE_RATIO = 155.0 / 640.0 

_prev_cte_pixels = 0.0
_integral_cte = 0.0

# Get a color signature to check if the simulation restarted
def _frame_signature(frame):
    small = cv2.resize(frame, (16, 12), interpolation=cv2.INTER_AREA)
    return small.reshape(-1, 3).mean(axis=0)

# Reset variables when simulation restarts
def _reset_tracking_state():
    global _prev_white_x, _prev_center_x, _prev_lane
    global _prev_signature, _prev_white_model, _prev_yellow_x
    global _half_lane_history, _prev_cte_pixels, _integral_cte
    _prev_white_x = None
    _prev_center_x = -1
    _prev_lane = LANE_UNKNOWN
    _prev_signature = None
    _prev_white_model = None
    _prev_yellow_x = None
    _half_lane_history = []
    _prev_cte_pixels = 0.0
    _integral_cte = 0.0

# Find points for the white line
def _white_candidates(frame):
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 185], dtype=np.uint8),
        np.array([180, 75, 255], dtype=np.uint8),
    )
    y0 = int(height * 0.47)
    y1 = int(height * 0.86)
    roi = np.zeros_like(mask)
    roi[y0:y1, :] = mask[y0:y1, :]
    kernel = np.ones((3, 3), np.uint8)
    roi[y0:y1, :] = cv2.morphologyEx(roi[y0:y1, :], cv2.MORPH_OPEN, kernel)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi, connectivity=8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = []
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if area < 18 or area > 3500: continue
        if w <= 0 or h <= 0: continue
        ex1 = max(0, x - 6)
        ey1 = max(y0, y - 6)
        ex2 = min(width, x + w + 6)
        ey2 = min(y1, y + h + 6)
        patch = gray[ey1:ey2, ex1:ex2]
        patch_mask = roi[ey1:ey2, ex1:ex2] > 0
        surrounding = patch[~patch_mask]
        if surrounding.size == 0: continue
        dark_fraction = float(np.mean(surrounding < 70))
        mean_surrounding = float(np.mean(surrounding))
        if dark_fraction < 0.72 or mean_surrounding > 90.0: continue
        aspect = max(float(w) / float(h), float(h) / float(w))
        if aspect > 5.5: continue
        candidates.append((float(centroids[label][0]), float(centroids[label][1]), float(area)))
    return candidates

# Fit curve to white points
def _fit_white_model(points, height, width):
    if len(points) < 2: return None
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
    if not np.all(np.isfinite(coeff)): return None
    return coeff

def _white_model_x(coeff, y, height, width):
    if coeff is None: return None
    t = (float(y) - height * 0.675) / max(height * 0.40, 1.0)
    x = float(np.polyval(coeff, t) * width)
    if not np.isfinite(x): return None
    return x

# Pick the best curve model
def _select_white_model(candidates, previous_model, previous_x, height, width):
    count = len(candidates)
    if count < 2: return None, [], 0.0
    hypotheses = []
    indexes = range(count)
    for i in indexes:
        for j in range(i + 1, count): hypotheses.append((i, j))
    if count <= 10:
        for i in indexes:
            for j in range(i + 1, count):
                for k in range(j + 1, count): hypotheses.append((i, j, k))
    else:
        ordered = sorted(indexes, key=lambda i: candidates[i][1])
        for k in range(max(0, len(ordered) - 2)):
            hypotheses.append((ordered[k], ordered[k + 1], ordered[k + 2]))
    best = None
    for base_idx in hypotheses:
        base = [candidates[i] for i in base_idx]
        if len(base) == 2:
            dy = base[1][1] - base[0][1]
            dx = base[1][0] - base[0][0]
            if abs(dx / (dy + 1e-6)) > 2.2: continue
        coeff = _fit_white_model(base, height, width)
        if coeff is None: continue
        predicted = np.asarray([_white_model_x(coeff, p[1], height, width) for p in candidates], dtype=np.float64)
        actual_x = np.asarray([p[0] for p in candidates], dtype=np.float64)
        residual = np.abs(predicted - actual_x)
        inlier_idx = np.where(residual <= 10.0)[0]
        if len(inlier_idx) < 2: continue
        span = max(candidates[i][1] for i in inlier_idx) - min(candidates[i][1] for i in inlier_idx)
        if span < 25.0: continue
        sample_y = np.asarray([height * 0.50, height * 0.65, height * 0.84], dtype=np.float64)
        t = (sample_y - height * 0.675) / max(height * 0.40, 1.0)
        deriv = np.polyder(coeff)
        slopes = np.polyval(deriv, t) * width / max(height * 0.40, 1.0)
        if not np.all(np.isfinite(slopes)) or np.max(np.abs(slopes)) > 2.5: continue
        inlier_points = [candidates[i] for i in inlier_idx]
        refined = _fit_white_model(inlier_points, height, width)
        if refined is None: refined = coeff
        target_x = _white_model_x(refined, height * 0.675, height, width)
        if target_x is None: continue
        if target_x < -80.0 or target_x > width + 80.0: continue
        score = 12.0 * len(inlier_idx) + 0.065 * span
        area_score = sum(np.log1p(max(candidates[i][2], 1.0)) for i in inlier_idx)
        score += 0.75 * area_score
        ys = [candidates[i][1] for i in inlier_idx]
        below_target = any(y < height * 0.675 - 10.0 for y in ys)
        above_target = any(y > height * 0.675 + 10.0 for y in ys)
        if below_target and above_target: score += 3.0
        if previous_x is not None:
            delta = abs(target_x - previous_x)
            score -= 0.025 * min(delta, 220.0)
        if previous_model is not None:
            continuity = np.median([abs(_white_model_x(previous_model, p[1], height, width) - p[0]) for p in inlier_points])
            score -= 0.06 * min(float(continuity), 120.0)
        if best is None or score > best[0]:
            best = (score, refined, inlier_points)
    if best is None: return None, [], 0.0
    return best[1], best[2], best[0]

# Detect yellow line position
def _yellow_target_x(frame, white_x, lane, target_y):
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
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
    mask[y0:y1, :] = cv2.morphologyEx(mask[y0:y1, :], cv2.MORPH_OPEN, kernel)
    mask[y0:y1, :] = cv2.morphologyEx(mask[y0:y1, :], cv2.MORPH_CLOSE, kernel)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for half_band in (22, 35, 55, 80):
        lo = max(y0, int(target_y - half_band))
        hi = min(y1, int(target_y + half_band) + 1)
        found = []
        for label in range(1, n_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < 120: continue
            component_region = (labels[lo:hi, :] == label)
            xs = np.flatnonzero(component_region.any(axis=0))
            if xs.size == 0: continue
            for run_start, run_end, _ in _runs(xs, gap=8):
                run_width = run_end - run_start + 1
                if run_width < 4: continue
                run_mask = component_region[:, run_start:run_end + 1]
                pixel_count = int(run_mask.sum())
                if pixel_count < 3: continue
                found.append((float(run_start + run_end) * 0.5, pixel_count, area))
        if found:
            found.sort(key=lambda item: (item[0], -item[1]))
            merged = []
            for item in found:
                if not merged or abs(item[0] - merged[-1][0]) > 10.0:
                    merged.append(item)
                elif item[1] > merged[-1][1]:
                    merged[-1] = item
            if lane == LANE_LEFT: same_side = [v for v in merged if v[0] < white_x - 3.0]
            elif lane == LANE_RIGHT: same_side = [v for v in merged if v[0] > white_x + 3.0]
            else: same_side = []
            if same_side: return min((v[0] for v in same_side), key=lambda x: abs(x - white_x))
    return None

def _runs(values, gap=3):
    values = np.asarray(values, dtype=np.int32)
    if values.size == 0: return []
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

# Bot measurements
WHEELBASE = 0.120           
TRACK_WIDTH = 0.110         
WHEEL_OFFSET = 0.0275       

# Calculate ackermann steering angles
def ackermann_wheel_angles(delta):
    if abs(delta) < 1e-6:
        return 0.0, 0.0
    effective_half_track = (TRACK_WIDTH / 2.0) - WHEEL_OFFSET
    turn_radius = WHEELBASE / math.tan(delta)
    x_left = turn_radius - effective_half_track
    x_right = turn_radius + effective_half_track
    left_angle = math.atan(WHEELBASE / x_left)
    right_angle = math.atan(WHEELBASE / x_right)
    return left_angle, right_angle

_prev_steering = 0.0

# Process camera frame to get error
def detect_lane(frame):
    global _prev_white_x, _prev_center_x, _prev_lane
    global _prev_signature, _prev_white_model, _prev_yellow_x
    global _half_lane_history

    height, width = frame.shape[:2]
    target_y = int(round(height * 0.675))

    signature = _frame_signature(frame)
    if _prev_signature is None:
        _reset_tracking_state()
        _prev_signature = signature
    elif float(np.abs(signature - _prev_signature).sum()) > 18.0:
        _reset_tracking_state()
        _prev_signature = signature
    else:
        _prev_signature = signature

    candidates = _white_candidates(frame)
    white_model, white_inliers, _ = _select_white_model(
        candidates, _prev_white_model, _prev_white_x, height, width
    )

    white_x = None
    if white_model is not None:
        white_x = _white_model_x(white_model, target_y, height, width)

    if white_x is None and _prev_white_model is not None:
        white_model = _prev_white_model
        white_x = _white_model_x(white_model, target_y, height, width)

    if white_x is None and _prev_white_x is not None:
        white_x = float(_prev_white_x)
    if white_x is None:
        white_x = float(width * 0.5)
    white_x = float(max(-80.0, min(width + 80.0, white_x)))

    if white_model is not None and len(white_inliers) >= 2:
        _prev_white_model = white_model
    _prev_white_x = white_x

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

    if (_prev_lane in (LANE_LEFT, LANE_RIGHT) and lane in (LANE_LEFT, LANE_RIGHT)
        and lane != _prev_lane and abs(white_x - centre_of_frame) > width * 0.09):
        _prev_lane = lane
    else:
        _prev_lane = lane

    yellow_x = _yellow_target_x(frame, white_x, lane, target_y)
    if yellow_x is None and _prev_yellow_x is not None:
        if lane == LANE_LEFT and _prev_yellow_x < white_x - 5.0:
            yellow_x = float(_prev_yellow_x)
        elif lane == LANE_RIGHT and _prev_yellow_x > white_x + 5.0:
            yellow_x = float(_prev_yellow_x)

    raw_center = None
    if yellow_x is not None:
        gap = abs(white_x - yellow_x)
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

    if _prev_center_x != -1:
        jump = abs(raw_center - _prev_center_x)
        if jump <= 90.0:
            alpha = 0.72 if jump < 22.0 else 0.88
            center_x = int(round(alpha * raw_center + (1.0 - alpha) * _prev_center_x))
        else:
            center_x = int(round(raw_center))
    else:
        center_x = int(round(raw_center))

    center_x = max(0, min(width - 1, center_x))
    _prev_center_x = center_x

    heading_error_rad = 0.0
    if white_model is not None:
        deriv_coeff = np.polyder(white_model)
        scale = max(height * 0.40, 1.0)
        t_ref = (float(target_y) - height * 0.675) / scale
        slope_norm = float(np.polyval(deriv_coeff, t_ref))
        slope_px_per_px = max(-2.0, min(2.0, slope_norm * width / scale))
        heading_error_rad = math.atan(slope_px_per_px)

    cross_track_error_pixels = float(centre_of_frame - center_x)

    return {
        "cross_track_error": cross_track_error_pixels,
        "heading_error": heading_error_rad,
    }

# Control steering and speed
def compute_control(detection, stop_requested):
    global _prev_steering, _prev_cte_pixels, _integral_cte
    
    if detection is not None:
        cte_pixels = detection["cross_track_error"]
        
        d_cte = cte_pixels - _prev_cte_pixels
        _prev_cte_pixels = cte_pixels
        
        # PD Controller
        # Kp is lowered to allow steady-state error (drifting outside) which
        # mathematically cancels out the corner-cutting from the lookahead point.
        Kp = 0.0045
        Kd = 0.035
        
        steering = Kp * cte_pixels + Kd * d_cte
        
        MAX_STEER = math.radians(30.0)
        steering = max(-MAX_STEER, min(MAX_STEER, steering))
        
        _prev_steering = steering
    else:
        steering = _prev_steering
        
    left_angle, right_angle = ackermann_wheel_angles(steering)
    
    if stop_requested:
        return left_angle, right_angle, 0.0
        
    # Smooth, consistent speed to guarantee perfect lane tracking
    return left_angle, right_angle, 1.2


##############################################################
############## END OF YOUR IMPLEMENTATION ####################
##############################################################


#################### DO NOT EDIT BELOW THIS LINE ####################
#
# Connecting to the simulator, reading the camera and writing to the joints.
# None of it involves a decision you are being marked on - it is here so that
# every team reads the same picture and drives the same vehicle.
#
#####################################################################

def connect_and_locate():
    '''Open the remote API connection and look up every scene handle once.

    Each getObject() is a network round trip, which is why they all happen
    here rather than inside the loop.
    '''
    try:
        sim = RemoteAPIClient().getObject('sim')
        sim.getSimulationTime()
    except Exception as err:
        raise ConnectionError(
            f'Could not reach CoppeliaSim on the ZMQ Remote API port.\n'
            f'  Is CoppeliaSim running with Task_2A.ttt open?\n'
            f'  Simulator said: {err}')

    handles = {}
    for name, path in (('vision_sensor', VISION_SENSOR),
                       ('steer_left', STEER_LEFT),
                       ('steer_right', STEER_RIGHT),
                       ('motor_left', MOTOR_LEFT),
                       ('motor_right', MOTOR_RIGHT)):
        try:
            handles[name] = sim.getObject(path)
        except Exception as err:
            raise RuntimeError(
                f'No object at "{path}" in the open scene.\n'
                f'  Open Task_2A.ttt from the repository.\n'
                f'  Simulator said: {err}')
    return sim, handles


def read_frame(sim, handles):
    '''Grab one frame from the vehicle's camera as a BGR image.

    The vision sensor hands back a raw byte buffer and a resolution, not an
    image, and three corrections are needed to turn one into the other. None
    of these problems announces itself - each produces a detector that looks
    like it is working on a frame that is wrong:

      * handleVisionSensor() - this scene's sensor renders only when asked.
        Without it every read returns the SAME frame for the whole lap.
      * cv2.flip(frame, 0) - the buffer's first row is the BOTTOM of the
        image, so the road comes out vertically mirrored.
      * RGB2BGR - the buffer is RGB and OpenCV assumes BGR. Without the swap
        every HSV threshold you tuned in Task 1C selects the wrong colour.

    Note `res[1], res[0]` in the reshape too: the resolution comes back as
    (width, height) while NumPy wants rows first.

    Returns None if no frame is ready yet, which happens on the first few
    iterations after the simulation starts.
    '''
    sim.handleVisionSensor(handles['vision_sensor'])
    img, res = sim.getVisionSensorImg(handles['vision_sensor'], 0)
    if len(img) == 0:
        return None
    frame = np.frombuffer(img, dtype=np.uint8).reshape((res[1], res[0], 3))
    frame = cv2.flip(frame, 0)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def drive(sim, handles, left_angle, right_angle, speed):
    '''Write the two steering angles and the drive speed to the joints.'''
    sim.setJointTargetPosition(handles['steer_left'], float(left_angle))
    sim.setJointTargetPosition(handles['steer_right'], float(right_angle))
    sim.setJointTargetVelocity(handles['motor_left'], float(speed))
    sim.setJointTargetVelocity(handles['motor_right'], float(speed))


def main():
    sim, handles = connect_and_locate()

    # While you are developing you press Play yourself. Under evaluation the
    # harness resets the scene, places the vehicle in the lane being tested
    # and starts the simulation - so wait for that rather than starting your
    # own, which would race the harness into position.
    #
    # Your script must never call startSimulation(), stopSimulation() or move
    # the vehicle. Reading the camera and driving the joints is all it does.
    deadline = time.monotonic() + 120.0
    while sim.getSimulationState() != sim.simulation_advancing_running:
        if time.monotonic() > deadline:
            print('The simulation never started. Press Play in CoppeliaSim, '
                  'then run this script again.')
            return 1
        time.sleep(0.05)
    print('Simulation running - driving.')

    frames = 0
    try:
        # The harness stops the simulation when the lap is over, which is the
        # cue to exit - hence testing the state rather than looping forever.
        while sim.getSimulationState() == sim.simulation_advancing_running:
            frame = read_frame(sim, handles)
            if frame is None:
                continue
            frames += 1

            # getInt32Signal() returns None until the signal is first set, so
            # "not set" reads as "not stopping" and the first frames behave.
            stop_requested = bool(sim.getInt32Signal(STOP_SIGNAL))

            detection = detect_lane(frame)
            left_angle, right_angle, speed = compute_control(detection,
                                                             stop_requested)
            drive(sim, handles, left_angle, right_angle, speed)
    except KeyboardInterrupt:
        print('\nInterrupted.')
    except Exception as err:
        # A call raising because the simulation stopped mid-frame is normal at
        # the end of a run; anything else is a bug worth seeing.
        print(f'Loop ended: {type(err).__name__}: {err}')
    finally:
        # Without this, whatever speed was last commanded is still being
        # applied and the vehicle drives on unsteered.
        try:
            sim.setJointTargetVelocity(handles['motor_left'], 0.0)
            sim.setJointTargetVelocity(handles['motor_right'], 0.0)
        except Exception:
            pass

    print(f'{frames} frames processed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
