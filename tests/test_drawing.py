import numpy as np
from face_app.drawing import annotate
from face_app.recognizer import Recognition


def test_annotate_does_not_crash():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    recs = [
        Recognition(name="Alice", bbox=(10, 100, 100, 10), distance=0.3),
        Recognition(name="Unknown", bbox=(110, 190, 190, 110), distance=0.9),
    ]
    out = annotate(frame, recs)
    assert out.shape == frame.shape
    assert out.sum() > 0  # something was drawn
