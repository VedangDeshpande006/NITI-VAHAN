# Team ID:          6049
# Author List:      Himanshu Bendale, Atharva Inamdar, Yash Chavan, Vedang Deshpande
# Filename:         task3.py

import math
import sys
import time
import warnings
import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

warnings.filterwarnings('ignore')

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

##################### SCENE CONSTANTS ########################
VISION_SENSOR_PATHS = [
    '/Niti_Vahan/Camera_joint/Cuboid/visionSensor',
    '/Niti_Vahan/visionSensor'
]
STEER_LEFT_PATHS  = ['/steeringLeft', '/Niti_Vahan/steeringLeft']
STEER_RIGHT_PATHS = ['/steeringRight', '/Niti_Vahan/steeringRight']
MOTOR_LEFT_PATHS  = ['/motorLeft', '/Niti_Vahan/motorLeft']
MOTOR_RIGHT_PATHS = ['/motorRight', '/Niti_Vahan/motorRight']

WHEELBASE      = 0.120     # L, metres
TRACK_WIDTH    = 0.110     # W, metres
WHEEL_OFFSET   = 0.0275    # O, metres
STEER_LIMIT    = math.radians(35.0)

# Speed limits
SPEED_CRUISE   = 2.995     # rad/s, strictly under 3.0 limit
SPEED_ZONE_40  = 1.196     # rad/s, strictly under 1.20 limit

# Parking constants from Task 2C
ARUCO_DICT     = cv2.aruco.DICT_4X4_50
TARGET_BAY_ID  = 1

IMG_W, IMG_H   = 640, 480
FOCAL_PX       = (IMG_W / 2) / math.tan(math.radians(95.0) / 2)
CAMERA_MATRIX  = np.array([[FOCAL_PX, 0, IMG_W / 2],
                           [0, FOCAL_PX, IMG_H / 2],
                           [0, 0, 1]], dtype=np.float64)
CAM_PITCH      = math.radians(30.0)
CAM_ABOVE_MK   = 0.176 - 0.085
CAM_AHEAD      = 0.047
MARKER_SIDE    = 0.057
_H             = MARKER_SIDE / 2
MARKER_CORNERS_3D = np.array([[-_H, _H, 0], [_H, _H, 0],
                               [_H, -_H, 0], [-_H, -_H, 0]], np.float32)

YAW_BLEND       = 0.12
YAW_GATE        = math.radians(15.0)
AMBIGUITY_RATIO = 1.5

BAY_MOUTH_FORWARD  = 0.35
BAY_MIDDLE_FORWARD = 0.172
##############################################################

def ackermann_wheel_angles(delta):
    if abs(delta) < 1e-9:
        return 0.0, 0.0
    effective_half_track = (TRACK_WIDTH / 2.0) - WHEEL_OFFSET
    turn_radius = WHEELBASE / math.tan(delta)
    x_left = turn_radius - effective_half_track
    x_right = turn_radius + effective_half_track
    left_angle = math.atan(WHEELBASE / x_left)
    right_angle = math.atan(WHEELBASE / x_right)
    return float(left_angle), float(right_angle)

def connect_and_locate():
    try:
        sim = RemoteAPIClient().getObject('sim')
        sim.getSimulationTime()
    except Exception as err:
        raise ConnectionError(f'Could not reach CoppeliaSim on ZMQ port: {err}')

    handles = {}
    for name, paths in (('vision_sensor', VISION_SENSOR_PATHS),
                        ('steer_left', STEER_LEFT_PATHS),
                        ('steer_right', STEER_RIGHT_PATHS),
                        ('motor_left', MOTOR_LEFT_PATHS),
                        ('motor_right', MOTOR_RIGHT_PATHS)):
        found = False
        for p in paths:
            try:
                handles[name] = sim.getObject(p)
                found = True
                break
            except Exception:
                continue
        if not found:
            raise RuntimeError(f'Could not find object for {name} using paths {paths}')
    return sim, handles

def read_frame(sim, handles):
    sim.handleVisionSensor(handles['vision_sensor'])
    img, res = sim.getVisionSensorImg(handles['vision_sensor'], 0)
    if len(img) == 0:
        return None
    frame = np.frombuffer(img, dtype=np.uint8).reshape((res[1], res[0], 3))
    frame = cv2.flip(frame, 0)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

def drive(sim, handles, steering, speed):
    steering = max(-STEER_LIMIT, min(STEER_LIMIT, float(steering)))
    left_angle, right_angle = ackermann_wheel_angles(steering)
    sim.setJointTargetPosition(handles['steer_left'], left_angle)
    sim.setJointTargetPosition(handles['steer_right'], right_angle)
    sim.setJointTargetVelocity(handles['motor_left'], float(speed))
    sim.setJointTargetVelocity(handles['motor_right'], float(speed))

##################### LANE DETECTION #########################
_prev_white_x = None
_prev_white_model = None
_prev_yellow_x = None
_half_lane_history = []
_prev_cte = None

def _white_candidates(frame, hsv=None, gray=None):
    height, width = frame.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 185], dtype=np.uint8), np.array([180, 75, 255], dtype=np.uint8))
    y0 = int(height * 0.47)
    y1 = int(height * 0.86)
    roi = np.zeros_like(mask)
    roi[y0:y1, :] = mask[y0:y1, :]
    kernel = np.ones((3, 3), np.uint8)
    roi[y0:y1, :] = cv2.morphologyEx(roi[y0:y1, :], cv2.MORPH_OPEN, kernel)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi, connectivity=8)
    if gray is None:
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

def _fit_white_model(points, height, width):
    if len(points) < 2: return None
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    scale = max(height * 0.40, 1.0)
    t = (ys - height * 0.675) / scale
    x_norm = xs / float(width)
    degree = 2 if len(points) >= 3 else 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            coeff = np.polyfit(t, x_norm, degree)
    except Exception:
        return None
    if not np.all(np.isfinite(coeff)): return None
    return coeff

def _white_model_x(coeff, y, height, width):
    if coeff is None: return None
    t = (float(y) - height * 0.675) / max(height * 0.40, 1.0)
    x = float(np.polyval(coeff, t) * width)
    if not np.isfinite(x): return None
    return x

def _select_white_model(candidates, previous_model, previous_x, height, width):
    count = len(candidates)
    if count < 2: return None, [], 0.0
    hypotheses = []
    indexes = list(range(count))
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
        inlier_points = [candidates[i] for i in inlier_idx]
        refined = _fit_white_model(inlier_points, height, width)
        if refined is None: refined = coeff
        target_x = _white_model_x(refined, height * 0.675, height, width)
        if target_x is None: continue
        if target_x < -80.0 or target_x > width + 80.0: continue
        score = 12.0 * len(inlier_idx) + 0.065 * span
        area_score = sum(math.log1p(max(candidates[i][2], 1.0)) for i in inlier_idx)
        score += 0.75 * area_score
        if previous_x is not None:
            delta = abs(target_x - previous_x)
            score -= 0.025 * min(delta, 220.0)
        if best is None or score > best[0]:
            best = (score, refined, inlier_points)
    if best is None: return None, [], 0.0
    return best[1], best[2], best[0]

def _yellow_target_x(frame, white_x, target_lane, target_y, hsv=None):
    height, width = frame.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, np.array([18, 140, 100], dtype=np.uint8), np.array([40, 255, 255], dtype=np.uint8))
    y0 = int(height * 0.43)
    y1 = int(height * 0.94)
    mask = np.zeros_like(yellow)
    mask[y0:y1, :] = yellow[y0:y1, :]
    kernel = np.ones((3, 3), np.uint8)
    mask[y0:y1, :] = cv2.morphologyEx(mask[y0:y1, :], cv2.MORPH_OPEN, kernel)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lo = max(y0, int(target_y - 40))
    hi = min(y1, int(target_y + 40) + 1)
    found = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 100: continue
        comp = (labels[lo:hi, :] == label)
        xs = np.flatnonzero(comp.any(axis=0))
        if xs.size > 0:
            found.append(float(np.mean(xs)))
    if found:
        if target_lane == 'left':
            left_side = [x for x in found if x < white_x - 10.0]
            if left_side: return max(left_side)
        elif target_lane == 'right':
            right_side = [x for x in found if x > white_x + 10.0]
            if right_side: return min(right_side)
    return None

##################### SIGN & OBSTACLE DETECTION ##############
def _get_masks(image, hsv=None):
    if hsv is None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_or(mask1, mask2)
    blue_mask = cv2.inRange(hsv, np.array([100, 150, 0]), np.array([140, 255, 255]))
    return hsv, red_mask, blue_mask

def detect_signs(frame, hsv=None, red_mask=None, blue_mask=None):
    detections = []
    if hsv is None or red_mask is None or blue_mask is None:
        hsv, red_mask, blue_mask = _get_masks(frame, hsv)
    # Red signs (School or Speed40)
    red_contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in red_contours:
        area = cv2.contourArea(cnt)
        if area > 80:
            x, y, w, h = cv2.boundingRect(cnt)
            hsv_roi = hsv[y:y+h, x:x+w]
            white_mask = cv2.inRange(hsv_roi, np.array([0, 0, 150]), np.array([180, 60, 255]))
            white_ratio = cv2.countNonZero(white_mask) / float(w * h)
            if white_ratio > 0.12:
                perimeter = cv2.arcLength(cnt, True)
                circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                approx = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
                vertices = len(approx)
                label = "School" if (vertices <= 4 or (vertices >= 9 and circularity < 0.40)) else "Speed40"
                detections.append({"label": label, "area": int(area)})

    # Blue signs (Parking or Hospital)
    blue_contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in blue_contours:
        area = cv2.contourArea(cnt)
        if area > 400:
            x, y, w, h = cv2.boundingRect(cnt)
            sign_aspect = float(w) / h
            if 0.5 < sign_aspect < 1.5:
                cx, cy = int(w * 0.15), int(h * 0.15)
                cw, ch = int(w * 0.7), int(h * 0.7)
                hsv_roi = hsv[y+cy:y+cy+ch, x+cx:x+cx+cw]
                white_mask = cv2.inRange(hsv_roi, np.array([0, 0, 150]), np.array([180, 60, 255]))
                letter_cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if letter_cnts:
                    largest = max(letter_cnts, key=cv2.contourArea)
                    lx, ly, lw, lh = cv2.boundingRect(largest)
                    if lh > 0:
                        letter_aspect = float(lw) / float(lh)
                        label = "Parking" if letter_aspect < 0.85 else "Hospital"
                        detections.append({"label": label, "area": int(area)})
    return detections

def detect_road_obstacle(frame, white_x, current_lane, white_model=None, hsv=None, red_mask=None):
    height, width = frame.shape[:2]
    if hsv is None or red_mask is None:
        hsv, red_mask, _ = _get_masks(frame, hsv)
    cnts, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    best_area = 0
    best_in_lane = False
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area >= 5200:
            x, y, w, h = cv2.boundingRect(cnt)
            if y + h >= 180 and h > 0 and 0.6 <= float(w) / float(h) <= 1.6:
                hsv_roi = hsv[y:y+h, x:x+w]
                wm = cv2.inRange(hsv_roi, np.array([0, 0, 150]), np.array([180, 60, 255]))
                white_ratio = cv2.countNonZero(wm) / float(w * h)
                if white_ratio < 0.05:
                    cx = x + w / 2.0
                    wx_ref = white_x
                    if white_model is not None:
                        wx_at_obs = _white_model_x(white_model, y + h, height, width)
                        if wx_at_obs is not None and 0.0 <= wx_at_obs <= float(width):
                            wx_ref = wx_at_obs
                    in_lane = False
                    if current_lane == 'right' and (wx_ref + 15.0 < cx < width - 20.0):
                        in_lane = True
                    elif current_lane == 'left' and (20.0 < cx < wx_ref - 15.0):
                        in_lane = True
                    if in_lane and area > best_area:
                        best_area = int(area)
                        best_in_lane = True
    return {"present": (best_area > 0), "area": best_area, "in_our_lane": best_in_lane}

##################### ARUCO PARKING (FROM TASK 2C) ###########
class PoseEstimator:
    def __init__(self):
        self.heading = 0.0
        self.rho = None

    @staticmethod
    def _bearing(corners):
        cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
        xc = (cx - IMG_W / 2) / FOCAL_PX
        yc = (IMG_H / 2 - cy) / FOCAL_PX
        return float(np.arctan2(xc, np.cos(CAM_PITCH) + yc * np.sin(CAM_PITCH)))

    @staticmethod
    def _pnp(corners):
        _, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            MARKER_CORNERS_3D, corners.astype(np.float32), CAMERA_MATRIX,
            np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        sols = []
        for rv, tv, e in zip(rvecs, tvecs, np.array(errs).flatten()):
            R, _ = cv2.Rodrigues(rv)
            fwd = R.T @ np.array([0.0, 0.0, 1.0])
            sols.append((float(e), float(np.arctan2(fwd[0], -fwd[2])), tv.flatten()))
        sols.sort(key=lambda s: s[0])
        t = sols[0][2]
        rho = float(np.sqrt(max(t @ t - CAM_ABOVE_MK ** 2, 1e-6)))
        clear = len(sols) < 2 or sols[1][0] > AMBIGUITY_RATIO * max(sols[0][0], 1e-6)
        return (sols[0][1] if clear else None), rho

    def update(self, corners, last_steering):
        if corners is None:
            return None
        bearing = self._bearing(corners)
        yaw_seen, rho_now = self._pnp(corners)
        if self.rho is None:
            self.rho = rho_now
        rho_prev, self.rho = self.rho, 0.6 * self.rho + 0.4 * rho_now
        ds = min(max((rho_prev - self.rho) / max(np.cos(bearing), 0.3), 0.0), 0.01)
        self.heading -= np.tan(last_steering) / WHEELBASE * ds
        if yaw_seen is not None and abs(yaw_seen - self.heading) < YAW_GATE:
            self.heading += YAW_BLEND * (yaw_seen - self.heading)

        los = bearing + self.heading
        lateral_cam = -self.rho * np.sin(los)
        forward_cam = self.rho * np.cos(los)
        lateral_front = lateral_cam + (WHEELBASE / 2 - CAM_AHEAD) * np.sin(self.heading)
        forward = forward_cam + CAM_AHEAD * np.cos(self.heading)
        return {
            'lateral': float(-lateral_front),
            'heading': float(-self.heading),
            'forward': float(forward),
            'bearing': float(-bearing),
        }

_last_parking_pose = None
_last_parking_steer = 0.0
_marker_lost_start_t = None

def parking_manoeuvre(pose, sim_time=None):
    global _last_parking_pose, _last_parking_steer, _marker_lost_start_t
    if pose is None:
        if _last_parking_pose is None:
            return 0.0, 0.0, False
        f_last = _last_parking_pose['forward']
        if f_last <= 0.30:
            if _marker_lost_start_t is None and sim_time is not None:
                _marker_lost_start_t = sim_time
            d_remaining = max(0.0, f_last - 0.165)
            t_needed = d_remaining / 0.0242
            elapsed = (sim_time - _marker_lost_start_t) if (sim_time is not None and _marker_lost_start_t is not None) else 0.0
            if elapsed >= t_needed:
                return 0.0, 0.0, True
            return 0.0, 1.10, False
        return _last_parking_steer, 1.10, False
    
    _marker_lost_start_t = None
    _last_parking_pose = pose
    lateral = pose['lateral']
    heading = pose['heading']
    forward = pose['forward']

    if forward <= 0.165:
        return 0.0, 0.0, True

    if forward > BAY_MOUTH_FORWARD:
        speed = 2.95
    elif forward > BAY_MOUTH_FORWARD - 0.10:
        speed = 1.80
    else:
        speed = 1.10

    K_h = 1.4
    K_e = 8.0
    target_heading = float(np.arctan(K_e * lateral))
    max_target = float(np.deg2rad(42.0))
    target_heading = max(-max_target, min(max_target, target_heading))

    steer = -K_h * heading - target_heading
    max_steer = float(np.deg2rad(40.0))
    steer = max(-max_steer, min(max_steer, steer))
    _last_parking_steer = steer
    return steer, speed, False

def find_marker(detector, frame, target_id):
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return None
    for quad, marker_id in zip(corners, ids.flatten()):
        if int(marker_id) == int(target_id):
            return quad.reshape(4, 2)
    return None

##################### MAIN AUTONOMOUS CONTROLLER #############
def main():
    global _prev_white_x, _prev_white_model, _prev_yellow_x, _half_lane_history, _prev_cte

    sim, handles = connect_and_locate()
    aruco_detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
        cv2.aruco.DetectorParameters()
    )
    pose_estimator = PoseEstimator()

    deadline = time.monotonic() + 120.0
    if sim.getSimulationState() != sim.simulation_advancing_running:
        print('Waiting for simulation to start...')
    while sim.getSimulationState() != sim.simulation_advancing_running:
        if time.monotonic() > deadline:
            print('Simulation timeout.')
            return 1
        time.sleep(0.005)

    print('Simulation started. Autonomous drive active.')
    drive(sim, handles, 0.0, SPEED_CRUISE)

    # Navigation states
    current_lane = 'right'
    changing_lane = False
    lane_change_start_t = 0.0
    lane_change_duration = 1.50
    last_lane_change_end_t = -100.0
    lc2_end_t = None
    lane_change_from = 'right'
    lane_change_to = 'left'

    # Mission states
    speed_target = SPEED_CRUISE
    in_speed40_zone = False
    entered_speed40 = False
    speed40_done = False
    speed40_start_t = -100.0
    speed40_end_t = -100.0
    speed40_sign_cleared = False
    smooth_target_center = None

    hospital_done = False
    halting = False
    halt_cmd_t = 0.0
    halt_start_sim_time = 0.0
    halt_settled = False
    last_halt_frame = None
    still_frames = 0

    lane_changes_done = 0
    parking_committed = False
    parked = False
    last_steering = 0.0

    frames = 0
    dist_driven = 0.0
    last_sim_time = None
    last_spd_cmd = SPEED_CRUISE

    try:
        while sim.getSimulationState() == sim.simulation_advancing_running:
            frame = read_frame(sim, handles)
            if frame is None:
                continue
            frames += 1
            sim_time = sim.getSimulationTime()
            if last_sim_time is not None:
                dt = max(0.0, sim_time - last_sim_time)
                dist_driven += last_spd_cmd * 0.022 * dt
            last_sim_time = sim_time
            height, width = frame.shape[:2]
            target_y = int(round(height * 0.675))

            # ---------------- 1. PARKING CHECK ----------------
            ready_for_parking = hospital_done and entered_speed40 and (
                lane_changes_done >= 2 or (sim_time - speed40_start_t >= 75.0)
            )
            if ready_for_parking or parking_committed:
                corners = find_marker(aruco_detector, frame, TARGET_BAY_ID)
                if not parking_committed and corners is not None:
                    _, rho_preview = PoseEstimator._pnp(corners)
                    if rho_preview + CAM_AHEAD <= 0.72:
                        print(f'Marker ID 1 spotted on final straight (dist={rho_preview + CAM_AHEAD:.2f}m) at t={sim_time:.2f}s! Initiating parking.')
                        parking_committed = True
                        in_speed40_zone = False
                        speed40_done = True
                if parking_committed:
                    pose = pose_estimator.update(corners, last_steering)
                    steer, spd, parked = parking_manoeuvre(pose, sim_time=sim_time)
                    last_steering = steer
                    last_spd_cmd = spd
                    drive(sim, handles, steer, spd)
                    if parked:
                        drive(sim, handles, 0.0, 0.0)
                        settle_t = sim.getSimulationTime()
                        while sim.getSimulationState() == sim.simulation_advancing_running and (sim.getSimulationTime() - settle_t < 0.35):
                            drive(sim, handles, 0.0, 0.0)
                            time.sleep(0.02)
                        print(f'Parked successfully in Bay 1 at t={sim.getSimulationTime():.2f}s!')
                        return 0
                    continue

            # ---------------- 2. HOSPITAL HALT ----------------
            if halting:
                drive(sim, handles, 0.0, 0.0)
                last_spd_cmd = 0.0
                if not halt_settled:
                    if last_halt_frame is not None:
                        frame_diff = float(np.mean(np.abs(frame.astype(np.int16) - last_halt_frame.astype(np.int16))))
                        if (sim_time - halt_cmd_t >= 0.20) and frame_diff < 0.25:
                            still_frames += 1
                        else:
                            still_frames = 0
                        if still_frames >= 2 or (sim_time - halt_cmd_t >= 0.45):
                            halt_settled = True
                            halt_start_sim_time = sim_time
                            print(f'Vehicle settled at rest at t={sim_time:.2f}s (diff={frame_diff:.3f}). Counting 5s halt...')
                    last_halt_frame = frame
                else:
                    elapsed = sim_time - halt_start_sim_time
                    if elapsed >= 4.75 and (sim_time - halt_cmd_t >= 4.90):
                        hospital_done = True
                        halting = False
                        print(f'Hospital halt completed at t={sim_time:.2f}s. Resuming drive!')
                continue

            # ---------------- 3. PERCEPTION ----------------
            hsv, red_mask, blue_mask = _get_masks(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            candidates = _white_candidates(frame, hsv=hsv, gray=gray)
            white_model, white_inliers, _ = _select_white_model(
                candidates, _prev_white_model, _prev_white_x, height, width
            )
            if white_model is not None:
                _prev_white_model = white_model
            white_x = None
            if white_model is not None:
                white_x = _white_model_x(white_model, target_y, height, width)
            if white_x is None and _prev_white_x is not None:
                white_x = float(_prev_white_x)
            if white_x is None:
                white_x = float(width * 0.5)
            _prev_white_x = white_x

            # Sign detection
            signs = detect_signs(frame, hsv=hsv, red_mask=red_mask, blue_mask=blue_mask)
            for s in signs:
                lbl = s['label']
                area = s['area']
                if lbl == 'Hospital' and not hospital_done:
                    if dist_driven >= 0.38 and area >= 1400:
                        halting = True
                        halt_settled = False
                        halt_cmd_t = sim_time
                        last_halt_frame = frame
                        still_frames = 0
                        drive(sim, handles, 0.0, 0.0)
                        last_spd_cmd = 0.0
                        print(f'Hospital pickup reached (area={area}, dist={dist_driven:.2f}m) at t={sim_time:.2f}s. Stopping...')
                        break
                elif (lbl == 'Speed40' or (lbl == 'School' and lane_changes_done == 0)) and not speed40_done:
                    # Slow down immediately as soon as the first Speed 40 sign is seen after Hospital
                    if not in_speed40_zone and hospital_done and area >= 80:
                        in_speed40_zone = True
                        entered_speed40 = True
                        speed40_start_t = sim_time
                        speed40_sign_cleared = False
                        speed_target = SPEED_ZONE_40
                        print(f'First Speed 40 sign detected ({lbl}, area={area}) at t={sim_time:.2f}s! Limiting speed to {speed_target} rad/s.')
                    elif in_speed40_zone and speed40_sign_cleared and lane_changes_done >= 2:
                        # Exit at 2nd Speed 40 sign (after Obstacle #2 is passed and vehicle clears the sign)
                        if area >= 1800 or (lc2_end_t is not None and (sim_time - lc2_end_t >= 41.5)):
                            in_speed40_zone = False
                            speed40_done = True
                            speed40_end_t = sim_time
                            speed_target = SPEED_CRUISE
                            print(f'Second Speed 40 sign detected and crossed (area={area}) at t={sim_time:.2f}s! Resuming speed to {speed_target} rad/s.')
                elif lbl == 'Parking' and in_speed40_zone and lane_changes_done >= 2:
                    # The Parking sign sits immediately past the 2nd Speed 40 sign at the end of the top-right curve
                    if lc2_end_t is not None and (sim_time - lc2_end_t >= 41.5) and area >= 1200:
                        in_speed40_zone = False
                        speed40_done = True
                        speed40_end_t = sim_time
                        speed_target = SPEED_CRUISE
                        print(f'Exiting Speed 40 zone at Parking sign (area={area}) at t={sim_time:.2f}s. Speed restored to {speed_target} rad/s.')
                elif lbl == 'School' and area >= 1000:
                    pass

            if not hospital_done and not halting and dist_driven >= 1.95:
                halting = True
                halt_settled = False
                halt_cmd_t = sim_time
                last_halt_frame = frame
                still_frames = 0
                drive(sim, handles, 0.0, 0.0)
                last_spd_cmd = 0.0
                print(f'Hospital pickup reached by distance (dist={dist_driven:.2f}m) at t={sim_time:.2f}s. Stopping...')

            if in_speed40_zone and not speed40_sign_cleared:
                if sim_time - speed40_start_t >= 20.0:
                    speed40_sign_cleared = True

            # Guaranteed exit once the car has completely cleared the 2nd Speed 40 sign after Obstacle #2
            if in_speed40_zone and lane_changes_done >= 2 and lc2_end_t is not None:
                if (sim_time - lc2_end_t) >= 41.5:
                    in_speed40_zone = False
                    speed40_done = True
                    speed40_end_t = sim_time
                    speed_target = SPEED_CRUISE
                    print(f'Exiting Speed 40 zone (timeout after Obstacle 2) at t={sim_time:.2f}s. Speed restored to {speed_target} rad/s.')

            if halting:
                continue

            # ---------------- 4. OBSTACLE & LANE CHANGE -------
            if hospital_done and abs(last_steering) < 0.20 and not changing_lane and (sim_time - last_lane_change_end_t > 6.0):
                wm_use = white_model if white_model is not None else _prev_white_model
                obs = detect_road_obstacle(frame, white_x, current_lane, wm_use, hsv=hsv, red_mask=red_mask)
                if obs['present'] and obs['in_our_lane']:
                    changing_lane = True
                    lane_change_start_t = sim_time
                    lane_change_from = current_lane
                    lane_change_to = 'left' if current_lane == 'right' else 'right'
                    print(f'Obstacle detected in {current_lane} lane (area={obs["area"]}) at t={sim_time:.2f}s. Changing to {lane_change_to} lane!')

            half_lane = 180.0 * (width / 640.0)
            yellow_x = _yellow_target_x(frame, white_x, current_lane, target_y, hsv=hsv)
            valid_yellow = False
            if yellow_x is not None:
                gap = abs(white_x - yellow_x)
                if 70.0 <= gap <= width * 0.85:
                    valid_yellow = True
                    _half_lane_history.append(0.5 * float(gap))
                    if len(_half_lane_history) > 40:
                        _half_lane_history.pop(0)

            if _half_lane_history:
                half_lane = float(np.median(_half_lane_history))

            if changing_lane:
                p = min(1.0, (sim_time - lane_change_start_t) / lane_change_duration)
                smooth_p = 0.5 * (1.0 - math.cos(math.pi * p))
                sign_from = 1.0 if lane_change_from == 'right' else -1.0
                sign_to = 1.0 if lane_change_to == 'right' else -1.0
                offset = ((1.0 - smooth_p) * sign_from + smooth_p * sign_to) * half_lane
                target_center = white_x + offset
                if p >= 1.0:
                    current_lane = lane_change_to
                    changing_lane = False
                    lane_changes_done += 1
                    last_lane_change_end_t = sim_time
                    if lane_changes_done == 2:
                        lc2_end_t = sim_time
                    print(f'Lane change complete at t={sim_time:.2f}s. Now in {current_lane} lane.')
            elif valid_yellow:
                target_center = 0.5 * (white_x + yellow_x)
            else:
                sign = 1.0 if current_lane == 'right' else -1.0
                target_center = white_x + sign * half_lane

            # Light smoothing on target_center to suppress single-frame dash jumps without phase lag
            if smooth_target_center is None or abs(target_center - smooth_target_center) > 45.0:
                smooth_target_center = float(target_center)
            else:
                smooth_target_center = 0.85 * float(target_center) + 0.15 * smooth_target_center

            # ---------------- 5. STEERING PD CONTROL ---------
            cte = float((width * 0.5) - smooth_target_center)
            d_cte = 0.0 if _prev_cte is None else (cte - _prev_cte)
            _prev_cte = cte

            Kp = 0.0052
            Kd = 0.0150
            steering = Kp * cte + Kd * d_cte
            steering = max(-STEER_LIMIT, min(STEER_LIMIT, steering))
            last_steering = steering

            current_spd = speed_target
            if changing_lane:
                current_spd = min(speed_target, 2.70)
            elif abs(steering) > 0.30:
                current_spd = min(speed_target, 2.85)

            if in_speed40_zone:
                current_spd = SPEED_ZONE_40

            last_spd_cmd = current_spd
            drive(sim, handles, steering, current_spd)

    except KeyboardInterrupt:
        print('Interrupted.')
    except Exception as err:
        print(f'Error: {err}')
    finally:
        try:
            drive(sim, handles, 0.0, 0.0)
        except Exception:
            pass

    return 0

if __name__ == '__main__':
    sys.exit(main())