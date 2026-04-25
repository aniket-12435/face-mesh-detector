# ============================================================
# utils.py — Utility functions for the Face Mesh project
# ============================================================
"""
Helper functions: FPS counter, screenshots, landmark export, etc.
"""

import os
import csv
import time
from datetime import datetime

import cv2
import numpy as np

import config as cfg


class FPSCounter:
    """Simple rolling FPS calculator."""

    def __init__(self):
        self._prev_time = time.time()
        self._fps = 0.0

    def update(self) -> float:
        current_time = time.time()
        elapsed = current_time - self._prev_time
        self._fps = 1.0 / elapsed if elapsed > 0 else 0.0
        self._prev_time = current_time
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """Overlay FPS text on the frame."""
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        cfg.FPS_POSITION,
        cv2.FONT_HERSHEY_SIMPLEX,
        cfg.FPS_FONT_SCALE,
        cfg.FPS_COLOR,
        cfg.FPS_THICKNESS,
    )
    return frame


def draw_face_count(frame: np.ndarray, count: int) -> np.ndarray:
    """Overlay the number of detected faces on the frame."""
    cv2.putText(
        frame,
        f"Faces: {count}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        cfg.FPS_FONT_SCALE,
        (0, 255, 0),
        cfg.FPS_THICKNESS,
    )
    return frame


def draw_instructions(frame: np.ndarray) -> np.ndarray:
    """Overlay keyboard shortcut instructions on the frame."""
    instructions = [
        "Q / ESC - Quit",
        "S - Screenshot",
        "T - Toggle Tesselation",
        "C - Toggle Contours",
        "I - Toggle Irises",
    ]
    h = frame.shape[0]
    for i, text in enumerate(instructions):
        cv2.putText(
            frame,
            text,
            (10, h - 20 - i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
        )
    return frame


def save_screenshot(frame: np.ndarray) -> str:
    """Save the current frame as a PNG screenshot. Returns the file path."""
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{cfg.SCREENSHOT_PREFIX}{timestamp}.png"
    filepath = os.path.join(cfg.OUTPUT_DIR, filename)
    cv2.imwrite(filepath, frame)
    print(f"[OK] Screenshot saved -> {filepath}")
    return filepath


def save_landmarks_csv(all_faces: list, frame_number: int) -> None:
    """
    Append landmark data to a CSV file.
    Each row: frame_number, face_id, landmark_id, x, y, z
    """
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    filepath = os.path.join(cfg.OUTPUT_DIR, cfg.LANDMARK_CSV_FILE)

    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["frame", "face_id", "landmark_id", "x", "y", "z"])
        for face_id, face in enumerate(all_faces):
            for lm_id, x, y, z in face:
                writer.writerow([frame_number, face_id, lm_id, x, y, round(z, 6)])


def resize_frame(frame: np.ndarray, width: int = None, height: int = None) -> np.ndarray:
    """Resize a frame while maintaining aspect ratio if only one dimension is given."""
    h, w = frame.shape[:2]
    if width and not height:
        ratio = width / w
        height = int(h * ratio)
    elif height and not width:
        ratio = height / h
        width = int(w * ratio)
    elif not width and not height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
