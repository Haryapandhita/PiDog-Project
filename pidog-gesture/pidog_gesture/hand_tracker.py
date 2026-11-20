"""
Wrapper around the MediaPipe Hand Landmarker (Tasks API, VIDEO mode).
The `hand_landmarker.task` model is downloaded automatically on first run.
"""

from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task")

Point = Tuple[float, float, float]


@dataclass
class HandResult:
    image_landmarks: List[Point]   # normalized 0..1 relative to the frame
    world_landmarks: List[Point]   # meters, 3D
    handedness: str
    score: float


def ensure_model(path: str = DEFAULT_MODEL_PATH) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[INFO] Downloading the hand landmarker model to {path} ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    return path


class HandTracker:
    def __init__(self, model_path: Optional[str] = None, min_confidence: float = 0.6):
        model_path = ensure_model(model_path or DEFAULT_MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray) -> Optional[HandResult]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts:          # timestamps must always increase
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self.landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None

        img_lm = [(p.x, p.y, p.z) for p in result.hand_landmarks[0]]
        world_lm = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[0]] \
            if result.hand_world_landmarks else img_lm
        cat = result.handedness[0][0] if result.handedness and result.handedness[0] else None
        return HandResult(
            image_landmarks=img_lm,
            world_landmarks=world_lm,
            handedness=cat.category_name if cat else "?",
            score=float(cat.score) if cat else 0.0,
        )

    def close(self) -> None:
        self.landmarker.close()
