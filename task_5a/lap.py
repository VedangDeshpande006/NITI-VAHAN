# lap.py - stops the car after one lap, where it started.
# It remembers the picture at the start. When about one lap has been driven, it compares every new
# picture with that one. The match grows while the car comes closer and falls again once it has
# passed the place; that turning point is where we stop.
# TO REWRITE IT YOURSELF: first the distance (speed * time), then the picture comparison.

import cv2
import numpy as np

import config


def _signature(frame):
    """Small picture that keeps edges and shapes but not the brightness."""
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    grey = np.log(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) + 8.0)
    grey -= cv2.GaussianBlur(grey, (0, 0), 6)
    return grey / (np.sqrt(cv2.GaussianBlur(grey * grey, (0, 0), 10)) + 0.06)


def _similarity(start, now):
    """1.0 = same view. The view may be shifted a little, because the car is never exactly in line."""
    return float(cv2.matchTemplate(now, start[4:-4, 16:-16], cv2.TM_CCOEFF_NORMED).max())


class LapStop:
    MIN_MATCH = 0.45         # measured: 0.54 to 0.93 at the start place
    FALL = 0.08              # the match must fall this much below its best value (0.05 stopped too early)
    SLOW_MATCH = 0.40        # the start comes into view: drive slowly from here, to stop on the spot
    SEARCH_FROM, SEARCH_TO = 0.80, 1.20      # part of a lap; the distance is only an estimate

    def __init__(self, lane_mode, frame):
        self.lap_cm = config.LAP_CM.get(lane_mode)       # None = no automatic stop in this lane
        self.start = _signature(frame)
        self.distance = 0.0
        self.best = 0.0
        self.recent = []
        self.near_start = False  # main.py drives at FINISH_SPEED while this is True

    def update(self, frame, speed, dt):
        """Call once per frame. Returns the reason to stop, or None to keep driving."""
        if self.lap_cm is None:
            return None
        if speed > 0.0:
            self.distance += (speed + config.SPEED_OFFSET) * config.CM_PER_S * min(dt, 0.25)
        if self.distance < self.SEARCH_FROM * self.lap_cm:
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
