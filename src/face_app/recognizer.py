"""Embedding extraction and nearest-neighbor matching."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import face_recognition

from .config import settings
from .database import PersonDB
from .detector import BBox

UNKNOWN_LABEL = "Unknown"


@dataclass
class Recognition:
    name: str
    bbox: BBox          # (top, right, bottom, left)
    distance: float


class FaceRecognizer:
    def __init__(self, db: PersonDB, tolerance: float | None = None):
        self.db = db
        self.tolerance = tolerance if tolerance is not None else settings.tolerance

    def encode(self, rgb_frame: np.ndarray, locations: list[BBox]) -> list[np.ndarray]:
        if not locations:
            return []
        return face_recognition.face_encodings(rgb_frame, known_face_locations=locations)

    def match(self, encoding: np.ndarray) -> tuple[str, float]:
        embeddings = self.db.embeddings
        if embeddings.shape[0] == 0:
            return UNKNOWN_LABEL, float("inf")
        distances = np.linalg.norm(embeddings - encoding, axis=1)
        idx = int(np.argmin(distances))
        best = float(distances[idx])
        if best <= self.tolerance:
            return self.db.names[idx], best
        return UNKNOWN_LABEL, best

    def recognize(self, rgb_frame: np.ndarray, locations: list[BBox]) -> list[Recognition]:
        encodings = self.encode(rgb_frame, locations)
        results: list[Recognition] = []
        for bbox, enc in zip(locations, encodings):
            name, dist = self.match(enc)
            results.append(Recognition(name=name, bbox=bbox, distance=dist))
        return results
