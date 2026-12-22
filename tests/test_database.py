from pathlib import Path
import numpy as np
from face_app.database import JsonPersonDB, Person


def test_add_save_load(tmp_path: Path):
    db_path = tmp_path / "db.json"
    db = JsonPersonDB(db_path)
    db.add(Person(name="Alice", embedding=[0.1] * 128))
    db.save()

    db2 = JsonPersonDB(db_path)
    assert db2.names == ["Alice"]
    assert db2.embeddings.shape == (1, 128)


def test_replace_existing(tmp_path: Path):
    db = JsonPersonDB(tmp_path / "db.json")
    db.add(Person("A", [0.0] * 128))
    db.add(Person("A", [1.0] * 128))
    assert len(db.all()) == 1
    assert np.allclose(db.embeddings[0], 1.0)


def test_remove(tmp_path: Path):
    db = JsonPersonDB(tmp_path / "db.json")
    db.add(Person("A", [0.0] * 128))
    assert db.remove("A") is True
    assert db.remove("Ghost") is False
