"""Enroll new persons into the database from images.

Usage (CLI):
    python -m face_app.enrollment --images-dir data/known
Folder layout expected:
    data/known/Alice/*.jpg
    data/known/Bob/*.png
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import face_recognition

from .config import settings
from .database import JsonPersonDB, Person


def encode_image(image_path: Path) -> np.ndarray | None:
    image = face_recognition.load_image_file(str(image_path))
    encodings = face_recognition.face_encodings(image)
    if not encodings:
        return None
    return encodings[0]  # take the first detected face


def enroll_from_directory(images_dir: Path, db: JsonPersonDB) -> int:
    """Each subfolder name = person name. Returns count enrolled."""
    count = 0
    for person_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        embeddings: list[np.ndarray] = []
        for img in person_dir.iterdir():
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            enc = encode_image(img)
            if enc is not None:
                embeddings.append(enc)
        if not embeddings:
            print(f"[skip] No face found for {person_dir.name}")
            continue
        mean_emb = np.mean(np.vstack(embeddings), axis=0)
        db.add(Person(name=person_dir.name, embedding=mean_emb.tolist()))
        count += 1
        print(f"[ok]   Enrolled {person_dir.name} ({len(embeddings)} images)")
    db.save()
    return count


def enroll_single(name: str, image_paths: Iterable[Path], db: JsonPersonDB) -> bool:
    embs = [e for e in (encode_image(p) for p in image_paths) if e is not None]
    if not embs:
        return False
    db.add(Person(name=name, embedding=np.mean(np.vstack(embs), axis=0).tolist()))
    db.save()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll persons into the face DB.")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args()

    db = JsonPersonDB(args.db)
    n = enroll_from_directory(args.images_dir, db)
    print(f"Done. Enrolled {n} person(s) → {args.db}")


if __name__ == "__main__":
    main()
