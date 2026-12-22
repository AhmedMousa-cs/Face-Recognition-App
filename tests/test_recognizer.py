import numpy as np
from face_app.database import JsonPersonDB, Person
from face_app.recognizer import FaceRecognizer, UNKNOWN_LABEL


def make_db(tmp_path):
    db = JsonPersonDB(tmp_path / "db.json")
    db.add(Person("Alice", [0.0] * 128))
    db.add(Person("Bob", [1.0] * 128))
    return db


def test_match_known(tmp_path):
    db = make_db(tmp_path)
    rec = FaceRecognizer(db, tolerance=0.6)
    name, dist = rec.match(np.zeros(128))
    assert name == "Alice"
    assert dist == 0.0


def test_match_unknown(tmp_path):
    db = make_db(tmp_path)
    rec = FaceRecognizer(db, tolerance=0.1)
    name, _ = rec.match(np.full(128, 0.5))
    assert name == UNKNOWN_LABEL


def test_empty_db(tmp_path):
    db = JsonPersonDB(tmp_path / "db.json")
    rec = FaceRecognizer(db)
    name, dist = rec.match(np.zeros(128))
    assert name == UNKNOWN_LABEL
    assert dist == float("inf")
