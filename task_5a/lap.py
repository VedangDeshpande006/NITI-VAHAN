# lap.py - stops the car after one lap, where it started.
# It remembers the picture at the start. When about one lap has been driven, it compares every new
# picture with that one. The match grows while the car comes closer and falls again once it has
# passed the place; that turning point is where we stop.
# TO REWRITE IT YOURSELF: first the distance (speed * time), then the picture comparison.

import cv2
import numpy as np

import config
import lane_path


def _signature(frame):
    """Small picture that keeps edges and shapes but not the brightness."""
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    grey = np.log(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) + 8.0)
    grey -= cv2.GaussianBlur(grey, (0, 0), 6)
    return grey / (np.sqrt(cv2.GaussianBlur(grey * grey, (0, 0), 10)) + 0.06)


def _similarity(start, now):
    """1.0 = same view. The view may be shifted a little, because the car is never exactly in line."""
    return float(cv2.matchTemplate(now, start[4:-4, 16:-16], cv2.TM_CCOEFF_NORMED).max())


GROUND_TOP = 200            # picture rows above this show no floor


class GroundMatch:
    """
    Says how many cm the start place is ahead. The floor is redrawn as seen from above; the yellow
    and green marks seen at the start are then searched for in the new picture. The white dashes are
    left out on purpose: they look the same every 6 cm.
    """
    NEAR, FAR, SIDE = 20, 145, 45               # part of the floor that is used, in cm
    T_NEAR, T_FAR, T_SIDE = 30, 100, 24         # piece of the start view that is searched for
    MAX_AHEAD = 42
    ANGLES = (-10.0, -5.0, 0.0, 5.0, 10.0)
    MIN_SCORE = 0.72         # recorded lap: 0.80 to 0.89 near the start, below 0.65 elsewhere
    MAX_ELSEWHERE = 0.93     # match 8 cm away from the right place; higher = nothing to recognise

    def __init__(self, frame):
        x, y = np.meshgrid(np.arange(-self.SIDE, self.SIDE + 1.0), np.arange(self.NEAR, self.FAR + 1.0))
        self.maps = [self._pixels(x, y, np.radians(a)) for a in self.ANGLES]
        start = self._view(self._marks(frame), self.maps[len(self.ANGLES) // 2])
        self.piece = start[self.T_NEAR - self.NEAR:self.T_FAR - self.NEAR,
                           self.SIDE - self.T_SIDE:self.SIDE + self.T_SIDE + 1]
        # On a long straight every place looks the same. Then this method cannot be used.
        self.usable = False
        if float(self.piece.std()) > 0.05:
            result = cv2.matchTemplate(start, self.piece, cv2.TM_CCOEFF_NORMED).max(axis=1)
            row0 = self.T_NEAR - self.NEAR
            self.usable = max(result[row0 - 8], result[row0 + 8]) < self.MAX_ELSEWHERE

    @staticmethod
    def _pixels(x, y, angle):
        """Picture position of floor points, for a car turned by this angle."""
        fx, fy = x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)
        ahead = fy - lane_path.LENS_TO_REAR_AXLE_CM
        depth = ahead * np.cos(lane_path.PITCH) + lane_path.CAMERA_HEIGHT_CM * np.sin(lane_path.PITCH)
        u = lane_path.CENTER_X + lane_path.FOCAL_PX * fx / depth
        v = lane_path.HORIZON_Y + lane_path.CAMERA_HEIGHT_CM * lane_path.FOCAL_PX / (np.cos(lane_path.PITCH) * depth)
        return u.astype(np.float32), v.astype(np.float32)

    @staticmethod
    def _marks(frame):
        """
        Yellow and green of the lower part of the picture, as two soft layers (half size). Colours are
        compared with the rest of the same picture, because shine and white balance change on the way.
        """
        ground = cv2.resize(frame[GROUND_TOP:], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        blue, green, red = cv2.split(cv2.log(ground.astype(np.float32) + 1.0))
        yellow = cv2.min(green, red) - blue
        grass = green - red
        yellow = np.clip((yellow - np.median(yellow[::4, ::4]) - 0.12) * 4.0, 0.0, 1.0)
        grass = np.clip((grass - np.percentile(grass[::4, ::4], 35) - 0.10) * 5.0, 0.0, 1.0)
        return cv2.blur(cv2.merge((yellow, grass)), (3, 3))

    @staticmethod
    def _view(marks, pixels):
        floor = cv2.remap(marks, pixels[0] * 0.5 - 0.25, (pixels[1] - GROUND_TOP) * 0.5 - 0.25, cv2.INTER_LINEAR, borderValue=(0, 0))
        return cv2.GaussianBlur(floor, (0, 0), 1.2)

    def ahead(self, frame):
        """(cm to the start place, score from 0 to 1)"""
        marks = self._marks(frame)
        row0, best = self.T_NEAR - self.NEAR, (0.0, -1.0)
        for pixels in self.maps:
            view = self._view(marks, pixels)[:row0 + self.MAX_AHEAD + len(self.piece)]
            result = cv2.matchTemplate(view, self.piece, cv2.TM_CCOEFF_NORMED)
            _, score, _, place = cv2.minMaxLoc(result)
            if score > best[1]:
                best = (float(place[1] - row0), float(score))
        return best


class LapStop:
    MIN_MATCH = 0.45         # measured: 0.54 to 0.93 at the start place
    FALL = 0.08              # the match must fall this much below its best value (0.05 stopped too early)
    SLOW_MATCH = 0.40        # the start comes into view: drive slowly from here, to stop on the spot
    SEARCH_FROM, SEARCH_TO = 0.80, 1.20      # part of a lap; the distance is only an estimate

    FLOOR_FROM, FLOOR_TO = 0.88, 1.18          # the same for the floor marks

    def __init__(self, lane_mode, frame):
        self.lap_cm = config.LAP_CM.get(lane_mode)       # None = no automatic stop in this lane
        self.start = _signature(frame)
        self.distance = 0.0
        self.best = 0.0
        self.recent = []
        self.near_start = False  # main.py drives at FINISH_SPEED while this is True
        self.ground = GroundMatch(frame) if lane_mode in config.FINISH_ON_FLOOR else None
        if self.ground is not None and not self.ground.usable:
            self.ground = None   # no marks in view at the start: compare whole pictures instead
        self.frames = 0
        self.goals = []          # where the start place is, on the distance counter

    def update(self, frame, speed, dt):
        """Call once per frame. Returns the reason to stop, or None to keep driving."""
        if self.lap_cm is None:
            return None
        if speed > 0.0:
            self.distance += (speed + config.SPEED_OFFSET) * config.CM_PER_S * min(dt, 0.25)
        if self.distance < self.SEARCH_FROM * self.lap_cm:
            return None

        if self.ground is not None:
            if self.distance < self.FLOOR_FROM * self.lap_cm:
                return None
            self.frames += 1
            ahead, score = self.ground.ahead(frame) if self.frames % 2 else (0.0, 0.0)   # saves time
            if score >= GroundMatch.MIN_SCORE and ahead < GroundMatch.MAX_AHEAD - 1:
                self.goals = (self.goals + [(self.distance + ahead, score)])[-9:]
            places = [g for g, _ in self.goals]
            if len(places) >= 5 and max(places) - min(places) < 12.0:        # they must agree
                left = float(np.median(places)) - self.distance
                self.near_start = left < config.FINISH_SLOW_CM
                if left <= config.FINISH_ROLL_CM:
                    return (f"LAP COMPLETE: back at the start (floor marks match "
                            f"{max(s for _, s in self.goals):.2f}, about {self.distance:.0f} cm).")
            if self.distance > self.FLOOR_TO * self.lap_cm:
                return "LAP COMPLETE by distance: start not recognised."
            return None

        self.recent = (self.recent + [_similarity(self.start, _signature(frame))])[-3:]
        match = sum(self.recent) / len(self.recent)
        self.best = max(self.best, match)
        self.near_start = self.best >= self.SLOW_MATCH
        if self.best >= self.MIN_MATCH and match < self.best - self.FALL:
            return f"LAP COMPLETE: back at the start (match {self.best:.2f}, about {self.distance:.0f} cm)."
        if self.distance > self.SEARCH_TO * self.lap_cm:
            return f"LAP COMPLETE by distance: start not recognised (best match {self.best:.2f})."
        return None
