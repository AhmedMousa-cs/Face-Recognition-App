"""Face detection wrapper around `face_recognition`."""
from __future__ import annotations
import numpy as np
import face_recognition

from .config import settings

# (top, right, bottom, left)
BBox = tuple[int, int, int, int]


class FaceDetector:
    def __init__(self, model: str | None = None, upsample: int | None = None):
        self.model = model or settings.model
        self.upsample = upsample if upsample is not None else settings.upsample

    def detect(self, rgb_frame: np.ndarray) -> list[BBox]:
        return face_recognition.face_locations(
            rgb_frame, number_of_times_to_upsample=self.upsample, model=self.model
        )
