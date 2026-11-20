"""
Rule-based hand gesture classification from the 21 MediaPipe hand landmarks.

This module is pure Python (no dependencies), so it can be tested on a laptop
without a camera or the robot.

MediaPipe Hands landmark indices:
    0  wrist
    1-4   thumb  (CMC, MCP, IP, TIP)
    5-8   index  (MCP, PIP, DIP, TIP)
    9-12  middle (MCP, PIP, DIP, TIP)
    13-16 ring   (MCP, PIP, DIP, TIP)
    17-20 pinky  (MCP, PIP, DIP, TIP)

Finger state (straight / curled) is computed from the *world landmarks*
(3D, in meters) so it is robust to hand rotation and distance from the camera.
Pointing and thumb direction are computed from the *image landmarks*
(2D image coordinates) because what we need is the direction as seen by the
robot's camera.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, Optional, Sequence, Tuple

Point = Tuple[float, float, float]

# ---------------------------------------------------------------------------
# Tunable parameters (angles in degrees)
# ---------------------------------------------------------------------------
# A finger counts as straight when (wrist->tip distance) / (wrist->PIP distance)
# is large enough. Measured on test data: straight ~1.33-1.40, curled ~0.66-0.87.
FINGER_EXTEND_RATIO = 1.15
FINGER_PIP_STRAIGHT_DEG = 130.0   # extra check: the PIP joint is not sharply bent
THUMB_IP_STRAIGHT_DEG = 145.0     # minimum angle of the thumb's IP joint
THUMB_AWAY_RATIO = 0.55           # thumb tip to index knuckle distance / palm size

WRIST = 0
THUMB = (1, 2, 3, 4)
FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# Landmark pairs used to draw the hand skeleton
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class Gesture(str, Enum):
    NONE = "none"            # no hand
    UNKNOWN = "unknown"      # a hand, but not a known gesture
    OPEN_PALM = "open_palm"
    FIST = "fist"
    THUMB_UP = "thumb_up"
    THUMB_DOWN = "thumb_down"
    VICTORY = "victory"
    ROCK = "rock"            # 🤘 index + pinky up, middle + ring down (thumb either way)
    POINT_UP = "point_up"
    POINT_DOWN = "point_down"
    POINT_LEFT = "point_left"
    POINT_RIGHT = "point_right"


@dataclass
class Classification:
    gesture: Gesture
    fingers: Dict[str, bool] = field(default_factory=dict)
    direction_deg: Optional[float] = None   # pointing/thumb direction, 0=right, 90=up


# ---------------------------------------------------------------------------
# Basic geometry
# ---------------------------------------------------------------------------
def _sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v: Point) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _dist(a: Point, b: Point) -> float:
    return _norm(_sub(a, b))


def joint_angle(a: Point, b: Point, c: Point) -> float:
    """Angle at point b (degrees) formed by a-b-c. 180 = straight."""
    v1, v2 = _sub(a, b), _sub(c, b)
    n1, n2 = _norm(v1), _norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def image_direction_deg(start: Point, end: Point, aspect: float = 1.0) -> float:
    """
    Direction of the vector start->end in the image plane, in degrees [0, 360).
    0 = image right, 90 = up, 180 = left, 270 = down.
    `aspect` = frame width / height, because MediaPipe normalizes each axis
    separately.
    """
    dx = (end[0] - start[0]) * aspect
    dy = -(end[1] - start[1])  # image y axis points down
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _direction_bucket(deg: float) -> str:
    if 45 <= deg < 135:
        return "up"
    if 135 <= deg < 225:
        return "left"
    if 225 <= deg < 315:
        return "down"
    return "right"


# ---------------------------------------------------------------------------
# Finger states
# ---------------------------------------------------------------------------
def finger_states(world: Sequence[Point]) -> Dict[str, bool]:
    """Returns {thumb, index, middle, ring, pinky: is straight?}."""
    states: Dict[str, bool] = {}
    wrist = world[WRIST]

    for name, (mcp, pip, dip, tip) in FINGERS.items():
        pip_ang = joint_angle(world[mcp], world[pip], world[dip])
        ratio = _dist(wrist, world[tip]) / (_dist(wrist, world[pip]) or 1e-6)
        states[name] = ratio > FINGER_EXTEND_RATIO and pip_ang > FINGER_PIP_STRAIGHT_DEG

    _, t_mcp, t_ip, t_tip = THUMB
    palm = _dist(wrist, world[9]) or 1e-6
    ip_ang = joint_angle(world[t_mcp], world[t_ip], world[t_tip])
    away = _dist(world[t_tip], world[5]) / palm
    # A thumb folded across the palm has its tip closer to the pinky knuckle
    # than its IP joint is
    outward = _dist(world[t_tip], world[17]) > _dist(world[t_ip], world[17])
    states["thumb"] = ip_ang > THUMB_IP_STRAIGHT_DEG and away > THUMB_AWAY_RATIO and outward
    return states


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def classify(
    image_lm: Sequence[Point],
    world_lm: Optional[Sequence[Point]] = None,
    aspect: float = 4 / 3,
) -> Classification:
    """
    image_lm : 21 normalized (x, y, z) points from the image.
    world_lm : 21 3D points (meters). If None, image_lm is used.
    aspect   : camera frame width / height.
    """
    if not image_lm or len(image_lm) != 21:
        return Classification(Gesture.NONE)

    world = world_lm if world_lm and len(world_lm) == 21 else image_lm
    f = finger_states(world)
    four = [f["index"], f["middle"], f["ring"], f["pinky"]]
    n_four = sum(four)

    if n_four == 4:
        return Classification(Gesture.OPEN_PALM, f)

    if f["index"] and not (f["middle"] or f["ring"] or f["pinky"]):
        deg = image_direction_deg(image_lm[5], image_lm[8], aspect)
        bucket = _direction_bucket(deg)
        g = {
            "up": Gesture.POINT_UP,
            "down": Gesture.POINT_DOWN,
            "left": Gesture.POINT_LEFT,
            "right": Gesture.POINT_RIGHT,
        }[bucket]
        return Classification(g, f, deg)

    if f["index"] and f["middle"] and not (f["ring"] or f["pinky"]):
        return Classification(Gesture.VICTORY, f)

    if f["index"] and f["pinky"] and not (f["middle"] or f["ring"]):
        return Classification(Gesture.ROCK, f)    # also matches 🤟 (thumb out)

    if n_four == 0:
        if f["thumb"]:
            deg = image_direction_deg(image_lm[2], image_lm[4], aspect)
            if 50 <= deg <= 130:
                return Classification(Gesture.THUMB_UP, f, deg)
            if 230 <= deg <= 310:
                return Classification(Gesture.THUMB_DOWN, f, deg)
            return Classification(Gesture.UNKNOWN, f, deg)
        return Classification(Gesture.FIST, f)

    return Classification(Gesture.UNKNOWN, f)


# ---------------------------------------------------------------------------
# Stabilizer (anti-flicker)
# ---------------------------------------------------------------------------
class GestureStabilizer:
    """
    A new gesture is accepted only when it appears at least `min_count` times
    in the last `window` frames. Until then the previous result is kept
    (hysteresis), so one or two misdetected frames never move the robot.
    """

    def __init__(self, window: int = 6, min_count: int = 4):
        if min_count > window:
            raise ValueError("min_count must not be larger than window")
        self.window: Deque[Gesture] = deque(maxlen=window)
        self.min_count = min_count
        self.stable = Gesture.NONE

    def update(self, g: Gesture) -> Gesture:
        self.window.append(g)
        top, count = Counter(self.window).most_common(1)[0]
        if count >= self.min_count:
            self.stable = top
        return self.stable

    def reset(self) -> None:
        self.window.clear()
        self.stable = Gesture.NONE
