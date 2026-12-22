"""Centralized configuration loaded from env vars with sensible defaults."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Recognition
    tolerance: float = float(os.getenv("FACE_TOLERANCE", "0.6"))
    model: str = os.getenv("FACE_MODEL", "hog")  # "hog" (CPU) or "cnn" (GPU)
    upsample: int = int(os.getenv("FACE_UPSAMPLE", "1"))

    # Storage
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    db_path: Path = Path(os.getenv("DB_PATH", "data/embeddings.json"))

    # UI
    frame_skip: int = int(os.getenv("FRAME_SKIP", "2"))
    box_color: tuple[int, int, int] = (0, 200, 83)      # BGR — green
    unknown_color: tuple[int, int, int] = (0, 0, 220)   # BGR — red


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
