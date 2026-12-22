"""Render bounding boxes + name labels on a BGR frame."""
from __future__ import annotations
import cv2
import numpy as np

from .config import settings
from .recognizer import Recognition, UNKNOWN_LABEL


def annotate(bgr_frame: np.ndarray, recognitions: list[Recognition]) -> np.ndarray:
    for r in recognitions:
        top, right, bottom, left = r.bbox
        color = settings.unknown_color if r.name == UNKNOWN_LABEL else settings.box_color

        cv2.rectangle(bgr_frame, (left, top), (right, bottom), color, 2)

        label = r.name if r.name == UNKNOWN_LABEL else f"{r.name} ({r.distance:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(bgr_frame, (left, bottom - th - 10), (left + tw + 10, bottom), color, -1)
        cv2.putText(
            bgr_frame, label, (left + 5, bottom - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return bgr_frame
