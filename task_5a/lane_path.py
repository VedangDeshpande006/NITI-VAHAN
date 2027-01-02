# ======================= HOW THE CAR SEES THE LANE =======================
# TO REWRITE IT YOURSELF: follow STEP 1 to STEP 7 in the comments below. After each step draw the
# result on a saved photo (cv2.circle / cv2.line) and look at it before you go on.

"""
lane_path.py - Follow the lane lines as curves on the ground (in cm).

The white dashes and this lane's yellow line are each projected onto the road and followed as
a curve; the lane centre is that curve shifted half a lane sideways. Unlike a fixed pixel
offset this stays correct in bends. Both lines are needed: in some bends one of them is
outside the camera's view. LaneTracker combines them and rejects sudden jumps.

Ground frame: x = cm to the right of the vehicle centre, y = cm ahead of the rear axle.
"""
import math
import cv2
import numpy as np

# Camera geometry, measured on the track on 1 Jan 2027. Re-measure if the camera is moved:
# HORIZON_Y is where the two edges of a straight lane would meet in the image.
FOCAL_PX = 475.0
HORIZON_Y = 192.0               # depends on the camera tilt: only a default, measured at every start
DASH_PITCH_CM = 5.9            # distance from one dash to the next, used to measure the tilt
CAMERA_HEIGHT_CM = 16.0        # effective height that makes the lane measure 20 cm
LENS_TO_REAR_AXLE_CM = 12.2   # fitted: the car keeps to the lane centre in bends with this value
CENTER_X = 320.0
CAMERA_YAW = math.radians(2.8)  # the camera looks this far to the LEFT of the driving direction
PITCH = math.atan((240.0 - HORIZON_Y) / FOCAL_PX)

HALF_LANE_CM = 10.0
FAR_KERB_CM = 30.0             # outer yellow line to the middle of the inner lane
TOP_Y, BOTTOM_Y = 235, 472     # image rows searched for dashes
LINK_MIN_CM, LINK_MAX_CM = 2.0, 12.0
MAX_BEND_PER_LINK = math.radians(40)
MIN_DASHES = 3
BRIDGE_CM = 40.0                # longest gap to bridge when the dashes leave the picture and return
MAX_START_CM = 60.0             # a chain that starts further away says nothing about the next metre
# Road this much darker than the dashes has no reliable colour (auto white balance tints it)
DARK_FRACTION = 0.20


# STEP 1 - PIXELS TO CENTIMETRES
# In a photo, far things look small, so 100 px near the car is much less road than 100 px far away.
# Because the road is flat and we know the camera height and tilt, each pixel has one place on
# the road:   depth = height * focal / (cos(tilt) * (v - horizon))      x = (u - 320) * depth / focal
# The closer a row is to the horizon, the further away it is.
def to_ground(u, v):
    depth = CAMERA_HEIGHT_CM * FOCAL_PX / (math.cos(PITCH) * (np.asarray(v, float) - HORIZON_Y))
    x = (np.asarray(u, float) - CENTER_X) * depth / FOCAL_PX
    y = (depth - CAMERA_HEIGHT_CM * math.sin(PITCH)) / math.cos(PITCH) + LENS_TO_REAR_AXLE_CM
    return x, y


# The camera mount moves a little between runs. The dashes are painted DASH_PITCH_CM apart, so the
# right horizon is the one that makes them come out at that distance.
def measure_horizon(chain):
    """Horizon row that fits the dash spacing, or None if too few dashes are visible."""
    if len(chain) < 6:
        return None
    u, v = (np.array([d[k] for d in chain[:9]]) for k in (0, 1))
    best = None
    for horizon in np.arange(160.0, 225.0, 0.5):
        pitch = math.atan((240.0 - horizon) / FOCAL_PX)
        depth = CAMERA_HEIGHT_CM * FOCAL_PX / (math.cos(pitch) * (v - horizon))
        x, y = (u - CENTER_X) * depth / FOCAL_PX, depth / math.cos(pitch)
        miss = abs(float(np.median(np.hypot(np.diff(x), np.diff(y)))) - DASH_PITCH_CM)
        if best is None or miss < best[0]:
            best = (miss, float(horizon))
    return best[1] if best[0] < 0.2 else None


def set_horizon(horizon):
    """Use a newly measured camera tilt for everything in this file."""
    global HORIZON_Y, PITCH, _GROUND_X, _GROUND_Y
    HORIZON_Y = float(horizon)
    PITCH = math.atan((240.0 - HORIZON_Y) / FOCAL_PX)
    _GROUND_X, _GROUND_Y = (a.astype(np.float32) for a in to_ground(_cols[::2, ::2], _rows[::2, ::2]))


# STEP 2 - COLOURS
# OpenCV stores pixels as B, G, R. White = all three high. Yellow = R and G high, B low.
# Green = G clearly above R. We compare channels with each other instead of using fixed numbers,
# so it works in the dark corner and in the glare near K19.
def yellow_mask(bgr, dark=0.0):
    """Yellow = red and green both clearly above blue; pixels darker than `dark` never count."""
    b, g, red = cv2.split(bgr)
    low = cv2.min(g, red)
    needed = cv2.addWeighted(low, 0.15, low, 0.0, 5.0)        # low enough for the kerb in the dim corners
    mask = cv2.compare(cv2.subtract(low, b), needed, cv2.CMP_GT)
    mask[low < dark] = 0
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def green_mask(bgr, dark=0.0):
    """
    Green = green clearly above red and above the average of red and blue. The second test keeps
    the dark blue road out, which looks slightly green while the white balance is adapting.
    """
    b, g, red = cv2.split(bgr)
    mask = cv2.compare(g, cv2.addWeighted(red, 1.15, red, 0.0, 3.0), cv2.CMP_GT)
    average = cv2.addWeighted(b, 0.5, red, 0.5, 0.0)
    mask &= cv2.compare(cv2.addWeighted(g, 0.94, g, 0.0, -1.5), average, cv2.CMP_GT)
    mask[g < dark] = 0
    return mask


def masks_from_kerb(bgr, dark=0.0):
    """
    Yellow and green masks for strongly coloured light. Towards the bright window the camera makes the
    floor dark and orange, so that grass and road look yellow. The line itself is then the reference:
    it is by far the brightest in red, and grass is always much greener than the line.
    """
    yellow = yellow_mask(bgr, 0.5 * dark)
    _, g, red = cv2.split(bgr)
    values = red[yellow > 0]
    if len(values) < 30:
        return yellow, green_mask(bgr, dark)
    yellow[red < 0.6 * np.percentile(values, 98)] = 0
    line = yellow > 0
    ratio = float(np.median(red[line] / np.maximum(g[line], 1.0)))       # red / green of the line
    grass = (red < 0.7 * ratio * g) & (g > 12) & ~line
    return yellow, grass.astype(np.uint8) * 255


# STEP 3 - FIND THE DASHES
#  a) take the weakest channel of each pixel (only white is bright in all three)
#  b) keep pixels clearly brighter than the average around them
#  c) connectedComponents groups touching pixels into blobs
#  d) throw away blobs of the wrong real size, next to green/yellow, or cut by the image edge
def find_dashes(frame, dark=0.0, min_contrast=14.0):
    """
    Return [(u, v, x_cm, y_cm)] for every blob that looks like a centre-line dash.

    White is bright in all three colour channels; yellow and green are not. Comparing the
    weakest channel with its surroundings works in dark corners, in glare and with a colour cast.
    """
    roi = frame[TOP_Y:BOTTOM_Y]
    weakest = cv2.min(cv2.min(roi[:, :, 0], roi[:, :, 1]), roi[:, :, 2])
    needed = cv2.addWeighted(cv2.blur(weakest, (91, 61)), 1.4, weakest, 0.0, float(min_contrast))
    mask = cv2.compare(weakest, needed, cv2.CMP_GT)
    count, _, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    coloured = cv2.bitwise_or(yellow_mask(roi, dark), green_mask(roi, dark))
    height, width = mask.shape

    dashes = []
    for i in range(1, count):
        bx, by, bw, bh, area = stats[i]
        if area < 12 or by + bh >= height and bh < 6:
            continue
        u, v = cent[i][0], cent[i][1] + TOP_Y
        x, y = to_ground(u, v)
        # Painted dash is about 1.3 x 2.2 cm: compare the blob's real ground area with that
        scale = (v - HORIZON_Y) * math.cos(PITCH) / CAMERA_HEIGHT_CM         # px per cm sideways
        area_cm2 = area / (scale * scale * max(0.15, CAMERA_HEIGHT_CM / (y - LENS_TO_REAR_AXLE_CM + 1e-6)))
        if not 0.5 <= area_cm2 <= 9.0:
            continue
        # Dashes lie on black road; parking outlines and signs touch green or yellow
        pad = max(3, int(scale * 0.8))
        patch = coloured[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad]
        if cv2.countNonZero(patch) > 0.12 * patch.size:
            continue
        if bx <= 0 or bx + bw >= width:
            continue                                # cut off by the image edge: centre is wrong
        # The road around a dash is much darker than the dash (arena ruler ticks are not)
        around = weakest[max(0, by - pad):by + bh + pad, max(0, bx - pad):bx + bw + pad]
        quarter = around.size // 4
        if np.partition(around, quarter, axis=None)[quarter] > 0.55 * weakest[by:by + bh, bx:bx + bw].max():
            continue
        dashes.append((float(u), float(v), float(x), float(y)))
    return dashes


# STEP 4 - JOIN THE DOTS
# Start at a near dash and keep stepping to the closest next one that does not need a sharp turn.
# Try several starting dashes and keep the longest chain, preferring the line we followed in the
# last frame. That is how the dotted parking outlines are ignored.
def link_dashes(dashes, previous=None):
    """Chain dashes near-to-far along the smoothest line; return the most plausible chain."""
    if len(dashes) < 2:
        return []
    pts = np.array([(d[2], d[3]) for d in dashes])
    columns = np.array([d[0] for d in dashes])
    order = np.argsort(np.hypot(pts[:, 0], pts[:, 1]))
    best, best_score = [], 0.0
    for start in order[:4]:
        if np.hypot(*pts[start]) > MAX_START_CM:
            break
        chain, heading = [int(start)], None
        while True:
            cur = pts[chain[-1]]
            step = pts - cur
            dist = np.hypot(step[:, 0], step[:, 1])
            ang = np.arctan2(step[:, 0], step[:, 1])        # 0 = straight ahead, + = right
            ref = 0.0 if heading is None else heading
            turn = np.abs((ang - ref + math.pi) % (2 * math.pi) - math.pi)
            limit = math.radians(85) if heading is None else MAX_BEND_PER_LINK
            ok = (dist > LINK_MIN_CM) & (dist < LINK_MAX_CM) & (turn < limit)
            ok[chain] = False
            if not ok.any() and 2 <= len(chain) <= 4 and columns[chain[-1]] < 130:
                # In the tight left bend the line leaves the picture on the left and comes back
                # there further on (in right bends the kerb takes over instead)
                ok = (columns < 130) & (dist > LINK_MIN_CM) & (dist < BRIDGE_CM) & (turn < math.radians(60))
                ok &= np.hypot(pts[:, 0], pts[:, 1]) > np.hypot(*cur)
                ok[chain] = False
            if not ok.any():
                break
            cost = np.where(ok, dist * (1.0 + turn), np.inf)
            nxt = int(np.argmin(cost))
            heading = float(ang[nxt])
            chain.append(nxt)
        score = float(len(chain))
        enough = len(chain) >= MIN_DASHES
        if previous is not None and len(chain) >= 2:
            p = pts[chain]
            gap = np.min(np.hypot(p[:, None, 0] - previous[None, :, 0], p[:, None, 1] - previous[None, :, 1]), axis=1)
            score -= 0.5 * min(float(np.median(gap)), 12.0)
            # In the middle of the tight left bend only two dashes are visible. They are enough if
            # they lie on the line of the previous frame and lead out of the picture on the left.
            enough = enough or (gap.max() < 4.0 and columns[chain[-1]] < 130)
        if enough and score > best_score:
            best, best_score = chain, score
    return [dashes[i] for i in best]


# STEP 6 - WHERE TO AIM (pure pursuit)
# Pick the point of the lane centre that is LOOKAHEAD_CM from the rear axle and return how far it is to
# the side. Shorter lookahead = reacts harder but swings. Longer = smoother but cuts bends.
def target_offset(centre, lookahead_cm):
    """
    Sideways offset (cm) of the lane centre at the lookahead distance from the rear axle.
    Extends the curve along its end directions when the lookahead is outside it.
    """
    first, last = centre[1] - centre[0], centre[-1] - centre[-2]
    pts = np.vstack((centre[0] - first * 20.0 / max(np.hypot(*first), 1e-6), centre,
                     centre[-1] + last * 40.0 / max(np.hypot(*last), 1e-6)))
    steps = np.arange(0, len(pts) - 1, 1 / 12.0)
    fine = np.column_stack([np.interp(steps, np.arange(len(pts)), pts[:, k]) for k in (0, 1)])
    err = np.abs(np.hypot(fine[:, 0], fine[:, 1]) - lookahead_cm)
    err[fine[:, 1] < 0] = np.inf
    return float(fine[int(np.argmin(err)), 0])


def bend_ahead(centre, heading, horizon_cm):
    """
    How much the road turns (radians) between here and horizon_cm ahead; used to slow down.
    Compares the direction of the near half of the curve with that of the far half, so one
    badly placed far dash cannot fake a bend.
    """
    dist = np.hypot(centre[:, 0], centre[:, 1])
    near = centre[dist <= horizon_cm]
    if len(near) < 4:
        return float(abs(heading[0]))
    half = len(near) // 2
    first, second = near[half] - near[0], near[-1] - near[half]
    start, end = math.atan2(first[0], first[1]), math.atan2(second[0], second[1])
    turn = (end - start + math.pi) % (2 * math.pi) - math.pi
    return float(max(abs(start), 1.5 * abs(turn)))


_rows, _cols = np.mgrid[TOP_Y:BOTTOM_Y, 0:640]
_GROUND_X, _GROUND_Y = (a.astype(np.float32) for a in to_ground(_cols[::2, ::2], _rows[::2, ::2]))


# BACKUP - follow the yellow kerb like a finger on a line: step 3 cm ahead, re-centre on the yellow
# pixels found there, repeat.
def _walk(points, start, direction, step=3.0, radius=2.6, max_steps=18):
    """Follow a painted line by repeatedly stepping ahead and re-centring on its pixels."""
    path, pos, d = [], start, direction
    for _ in range(max_steps):
        ahead = pos + d * step
        near = points[np.hypot(points[:, 0] - ahead[0], points[:, 1] - ahead[1]) < radius]
        if len(near) < 3:
            break
        new = near.mean(axis=0)
        move = new - pos
        length = float(np.hypot(*move))
        if length < 1.0 or float(np.dot(move, d)) < 0.5 * length:
            break
        pos, d = new, move / length
        path.append(pos)
    return path


def yellow_curves(frame, lane_mode, dark=0.0, masks=None):
    """
    Curves for yellow lines that can border this lane, ordered in the driving direction.
    The verge is green on the left of the outer line and on the right of the inner line.
    """
    roi = np.ascontiguousarray(frame[TOP_Y:BOTTOM_Y:2, ::2])      # half resolution is plenty and 4x faster
    yellow, green = masks or (yellow_mask(roi, dark), green_mask(roi, dark))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(yellow, connectivity=8)
    green_side = -1.0 if lane_mode == "outer" else 1.0        # left / right of travel
    curves = []
    for i in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:3] + 1 if count > 1 else []:
        x0, y0, bw, bh, area = stats[i]
        if area < 60:
            continue
        sel = labels[y0:y0 + bh, x0:x0 + bw] == i
        pts = np.column_stack((_GROUND_X[y0:y0 + bh, x0:x0 + bw][sel], _GROUND_Y[y0:y0 + bh, x0:x0 + bw][sel]))
        pts = pts[pts[:, 1] < 75.0]
        pts = pts[::max(1, len(pts) // 400)]
        if len(pts) < 30:
            continue
        seed = pts[int(np.argmin(np.hypot(pts[:, 0], pts[:, 1])))]
        local = pts[np.hypot(*(pts - seed).T) < 4.0]
        centre = local.mean(axis=0)
        _, _, axes = np.linalg.svd(local - centre, full_matrices=False)
        d = axes[0] / np.hypot(*axes[0])
        if d[1] < 0:
            d = -d
        line = np.array(_walk(pts, centre, -d)[::-1] + [centre] + _walk(pts, centre, d))
        if len(line) < 3:
            continue
        # Which side is green? Sample 2.5 cm to the left and right of the line
        t = np.gradient(line, axis=0)
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
        n = np.column_stack((t[:, 1], -t[:, 0]))
        right, left = (_sample(green, line + k * n) for k in (2.5, -2.5))
        if abs(right - left) >= 0.3:
            if (right - left) * green_side < 0:
                line = line[::-1]                # drawn against the driving direction
        curves.append(line)
    return curves


def _half_pixels(ground_points, shape):
    """(rows, columns) of ground points in the half-resolution picture, only those inside it."""
    depth = ((ground_points[:, 1] - LENS_TO_REAR_AXLE_CM) * math.cos(PITCH) + CAMERA_HEIGHT_CM * math.sin(PITCH))
    depth = np.maximum(depth, 1.0)
    u = (ground_points[:, 0] * FOCAL_PX / depth + CENTER_X) / 2.0       # half-resolution mask
    v = (HORIZON_Y + CAMERA_HEIGHT_CM * FOCAL_PX / (math.cos(PITCH) * depth) - TOP_Y) / 2.0
    ok = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    return v[ok].astype(int), u[ok].astype(int)


def _sample(mask, ground_points):
    """Fraction of ground points whose image pixel is set in the mask."""
    rows, cols = _half_pixels(ground_points, mask.shape)
    return float(np.mean(mask[rows, cols] > 0)) if len(rows) >= 2 else 0.0


# STEP 5 - FROM THE DASHES TO THE LANE CENTRE
# The lane centre is 10 cm beside the dashes: to the right for INNER, to the left for OUTER.
# We move each point along the normal (at 90 degrees to the line). Moving it straight sideways
# would be wrong in bends; that bug made the old version steer off the road.
# Tangent (tx, ty)  ->  right-hand normal (ty, -tx).
def shift(line, distance_cm):
    """Shift a curve sideways (+ = right of travel); returns the curve and its headings."""
    p = line
    if len(p) >= 5:                                  # light smoothing of measurement noise
        p = p.copy()
        p[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
    normal = np.column_stack((t[:, 1], -t[:, 0]))
    return p + distance_cm * normal, np.unwrap(np.arctan2(t[:, 0], t[:, 1]))


def lane_width_cm(frame, lane_mode, chain, dark=0.0):
    """
    Measured distance between the dashes and the kerb of this lane, or None if it cannot be seen.
    It must be about 20 cm; anything else means the camera was tilted and HORIZON_Y is wrong.
    """
    if len(chain) < 4:
        return None
    dashes = np.array([(d[2], d[3]) for d in chain[:6]])
    widths = []
    for line in yellow_curves(frame, lane_mode, dark):
        fine = np.vstack([np.linspace(a, b, 8) for a, b in zip(line[:-1], line[1:])])
        for dash in dashes:
            gap = np.hypot(fine[:, 0] - dash[0], fine[:, 1] - dash[1])
            at = int(np.argmin(gap))
            if 3 < at < len(fine) - 4:       # beside the line, not beyond its end
                widths.append((float(gap[at]), dash[0] > fine[at, 0]))
    dashes_on_right = lane_mode == "outer"
    widths = [w for w, right in widths if right == dashes_on_right and w < 32.0]
    return float(np.median(widths)) if len(widths) >= 2 else None


# STEP 7 - PUT IT TOGETHER
# For every frame: dashes -> chain -> lane centre -> target. If the dashes leave the picture, use the
# yellow kerb until they have agreed with it for a few frames. If the answer suddenly jumps, do not
# believe it (return None = HOLD).
class LaneTracker:
    """
    Lane-centre offset from the white dashes or the yellow kerb.

    While both lines are visible and agree, it aims for the middle of the black road between their
    inner edges. With one line it keeps half a lane away from that line. A new position must be
    close to the last one, so ruler ticks or the far kerb cannot take over.
    """

    MAX_JUMP_CM = 7.0        # the centre cannot move further than this between frames
    SURE_JUMP_CM = 12.0      # allowed for a long dash chain, which is rarely wrong
    SURE_DASHES = 5
    REACQUIRE_FRAMES = 8     # after this many rejected frames, accept a new position
    SWITCH_FRAMES = 4        # dashes must agree this long before we go back from the kerb to them
    BLEND_FRAMES = 6         # move over slowly for this many frames after changing line
    MAX_DISAGREE_CM = 3.0    # with a bigger difference one line is wrong: trust the one we follow
    BLACK_MIDDLE_CM = 0.17   # the yellow line is wider, so the middle is this much nearer the dashes
    MAX_YELLOW_HEADING = math.radians(80)   # steeper means it is the far kerb, seen sideways

    def __init__(self, lane_mode):
        self.lane_mode = lane_mode
        self.offset = None
        self.source = None       # line we follow now: "W" dashes or "Y" kerb
        self.agreeing = 0        # frames in a row that the dashes agreed while on the kerb
        self.blend = 0
        self.both = False        # both lines were used in the last frame
        self.rejected = 0
        self.chain = []
        self.dark = 0.0
        self.dash_level = 0.0    # brightness of the dashes in the last frames
        self.kerb_level = None   # brightness of the yellow line in this frame
        self.last_white = None   # dash curve of the last frame, in cm

    def update(self, frame, lookahead_cm, preview_cm):
        """Return (offset_cm, bend_rad, source) or None when no trustworthy line is visible."""
        side = -1.0 if self.lane_mode == "outer" else 1.0
        self.dark = DARK_FRACTION * self.dash_level
        previous = self.last_white if self.rejected < 3 else None
        self.chain = link_dashes(find_dashes(frame, self.dark), previous)
        white = None
        if self.chain:
            curve = np.array([(d[2], d[3]) for d in self.chain])
            if self._verge_between(frame, curve[0], self.dark):
                self.chain = []          # ruler ticks or parking outline beyond the kerb
            else:
                found = self._candidates("W", [curve], side, math.radians(100), lookahead_cm, preview_cm)
                white = found[0] if found else None

        searching = self.offset is None or self.rejected >= self.REACQUIRE_FRAMES
        white_ok = white is not None and (searching or self._is_near(
            white[1], self.SURE_JUMP_CM if len(self.chain) >= self.SURE_DASHES else self.MAX_JUMP_CM))
        if white_ok:
            self._remember_dashes(frame, curve)
        self.agreeing = self.agreeing + 1 if white_ok else 0
        curves = yellow_curves(frame, self.lane_mode, self.dark)
        self.kerb_level = self._kerb_brightness(frame, curves)
        kerbs = self._candidates("Y", curves, -side,
                                 self.MAX_YELLOW_HEADING, lookahead_cm, preview_cm)
        follow_white = white_ok and (searching or self.source == "W" or self.agreeing >= self.SWITCH_FRAMES)
        if white_ok and kerbs:
            kerb = min(kerbs, key=lambda o: abs(o[1] - white[1]))
            if abs(kerb[1] - white[1]) <= self.MAX_DISAGREE_CM:
                middle = 0.5 * (white[1] + kerb[1]) - side * self.BLACK_MIDDLE_CM
                return self._accept(("W" if follow_white else "Y", middle, 0.5 * (white[2] + kerb[2])), True)
        if follow_white:
            return self._accept(white)
        if kerbs:
            kerb = min(kerbs, key=lambda o: abs(o[1] - (0.0 if searching else self.offset)))
            if searching or self._is_near(kerb[1], self.MAX_JUMP_CM):
                return self._accept(kerb)
        if white_ok:
            return self._accept(white)
        if self.lane_mode == "inner":
            # In the tight right bends of the inner lane the dashes and the inner yellow line are both
            # outside the picture. The outer yellow line, across the other lane, is still visible.
            far = self._candidates("F", self._far_kerbs(frame), 1.0, math.radians(100), lookahead_cm,
                                   preview_cm, FAR_KERB_CM)
            if far:
                kerb = min(far, key=lambda o: abs(o[1] - (0.0 if searching else self.offset)))
                if searching or self._is_near(kerb[1], self.MAX_JUMP_CM):
                    return self._accept(kerb)
        self.rejected += 1
        return None

    @staticmethod
    def _kerb_brightness(frame, curves):
        if not curves:
            return None
        small = frame[TOP_Y:BOTTOM_Y:2, ::2]
        rows, cols = _half_pixels(curves[0], small.shape)
        return float(np.median(small[rows, cols].max(axis=1))) if len(rows) >= 3 else None

    def _remember_dashes(self, frame, curve):
        level = float(np.median([frame[int(d[1]), int(d[0])].max() for d in self.chain[:6]]))
        self.dash_level = level if self.dash_level == 0 else 0.5 * (level + self.dash_level)
        self.last_white = curve

    @staticmethod
    def _verge_between(frame, first, dark):
        """True if kerb or grass lies between the vehicle and the first dash."""
        start = np.array([0.0, float(to_ground(CENTER_X, BOTTOM_Y)[1])])     # nearest road in the picture
        t = np.linspace(0.0, 0.9, 24)[:, None]
        roi = np.ascontiguousarray(frame[TOP_Y:BOTTOM_Y:2, ::2])
        blocked = cv2.bitwise_or(yellow_mask(roi, dark), green_mask(roi, dark))
        return _sample(blocked, start + t * (first - start)) > 0.15

    def _far_kerbs(self, frame):
        """Yellow lines with grass clearly on their left: the outer border of the road."""
        roi = np.ascontiguousarray(frame[TOP_Y:BOTTOM_Y:2, ::2])
        masks = masks_from_kerb(roi, self.dark)
        green = masks[1]
        found = []
        for line in yellow_curves(frame, "outer", masks=masks):
            t = np.gradient(line, axis=0)
            t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
            normal = np.column_stack((t[:, 1], -t[:, 0]))
            if _sample(green, line - 2.5 * normal) - _sample(green, line + 2.5 * normal) >= 0.3:
                found.append(line)
        return found

    def _candidates(self, name, lines, side, max_heading, lookahead_cm, preview_cm, distance_cm=HALF_LANE_CM):
        out = []
        c, s = math.cos(CAMERA_YAW), math.sin(CAMERA_YAW)
        for line in lines:
            line = np.column_stack((c * line[:, 0] - s * line[:, 1], s * line[:, 0] + c * line[:, 1]))
            centre, heading = shift(line, side * distance_cm)
            dist = np.hypot(centre[:, 0], centre[:, 1])
            at = int(np.argmin(np.abs(dist - lookahead_cm)))
            if abs(dist[at] - lookahead_cm) <= 12.0 and abs(heading[at]) <= max_heading:
                out.append((name, target_offset(centre, lookahead_cm), bend_ahead(centre, heading, preview_cm)))
        return out

    def _is_near(self, offset, limit):
        return abs(offset - self.offset) <= limit + 3.0 * min(self.rejected, self.REACQUIRE_FRAMES)

    def _accept(self, option, both=False):
        name, offset, bend = option
        if self.offset is not None and self.rejected < self.REACQUIRE_FRAMES:
            if both != self.both or (name != self.source and not both):
                self.blend = self.BLEND_FRAMES
            weight = 0.35 if self.blend > 0 else 0.7
            offset = weight * offset + (1.0 - weight) * self.offset
        self.blend = max(0, self.blend - 1)
        self.offset, self.source, self.rejected, self.both = offset, name, 0, both
        return offset, bend, name
