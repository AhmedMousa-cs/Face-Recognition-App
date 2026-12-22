"""End-to-end pipeline: a single BGR frame in → annotated BGR frame out."""
from __future__ import annotations
import cv2
import numpy as np

from .database import PersonDB
from .detector import FaceDetector
from .recognizer import FaceRecognizer, Recognition
from .drawing import annotate


class FacePipeline:
    def __init__(self, db: PersonDB):
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer(db)

    def process(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, list[Recognition]]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        locations = self.detector.detect(rgb)
        recognitions = self.recognizer.recognize(rgb, locations)
        annotated = annotate(bgr_frame, recognitions)
        return annotated, recognitions
