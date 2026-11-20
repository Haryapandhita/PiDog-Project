"""
Image source: the Raspberry Pi camera (Picamera2) or a regular webcam (OpenCV).
Every frame is returned in BGR format (OpenCV's standard format).
"""

from __future__ import annotations

import cv2
import numpy as np


class Camera:
    def read(self) -> np.ndarray: ...
    def close(self) -> None: ...


class PiCamera(Camera):
    def __init__(self, width: int = 640, height: int = 480, hflip: bool = False, vflip: bool = False):
        from picamera2 import Picamera2
        from libcamera import Transform

        self.cam = Picamera2()
        config = self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},  # RGB888 = BGR byte order
            transform=Transform(hflip=hflip, vflip=vflip),
        )
        self.cam.configure(config)
        self.cam.start()

    def read(self) -> np.ndarray:
        return self.cam.capture_array("main")

    def close(self) -> None:
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


class WebCamera(Camera):
    def __init__(self, index: int = 0, width: int = 640, height: int = 480,
                 hflip: bool = False, vflip: bool = False):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.flip_code = None
        if hflip and vflip:
            self.flip_code = -1
        elif hflip:
            self.flip_code = 1
        elif vflip:
            self.flip_code = 0

    def read(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Failed to read a frame from the webcam")
        if self.flip_code is not None:
            frame = cv2.flip(frame, self.flip_code)
        return frame

    def close(self) -> None:
        self.cap.release()


def open_camera(kind: str, width: int, height: int, hflip: bool, vflip: bool) -> Camera:
    if kind == "pi":
        return PiCamera(width, height, hflip, vflip)
    if kind.startswith("webcam"):
        idx = int(kind.split(":", 1)[1]) if ":" in kind else 0
        return WebCamera(idx, width, height, hflip, vflip)
    raise ValueError(f"Unknown camera type: {kind}")
