"""Desktop OpenCV window — useful for local development without Streamlit."""
from __future__ import annotations
import cv2

from face_app.config import settings
from face_app.database import JsonPersonDB
from face_app.pipeline import FacePipeline


def main(camera_index: int = 0) -> None:
    db = JsonPersonDB(settings.db_path)
    pipeline = FacePipeline(db)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_index}")

    print("Press 'q' to quit.")
    frame_idx = 0
    last_annotated = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % settings.frame_skip == 0:
                last_annotated, _ = pipeline.process(frame)
            cv2.imshow("Face Recognition (q to quit)", last_annotated if last_annotated is not None else frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
