"""Abstract person database with a JSON implementation."""
from __future__ import annotations
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class Person:
    name: str
    embedding: list[float]

    def vector(self) -> np.ndarray:
        return np.asarray(self.embedding, dtype=np.float64)


class PersonDB(ABC):
    @abstractmethod
    def all(self) -> list[Person]: ...
    @abstractmethod
    def add(self, person: Person) -> None: ...
    @abstractmethod
    def remove(self, name: str) -> bool: ...
    @abstractmethod
    def save(self) -> None: ...

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.all()]

    @property
    def embeddings(self) -> np.ndarray:
        people = self.all()
        if not people:
            return np.empty((0, 128), dtype=np.float64)
        return np.vstack([p.vector() for p in people])


class JsonPersonDB(PersonDB):
    """Stores embeddings in a single JSON file. Simple and portable."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._people: list[Person] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._people = []
            return
        raw = json.loads(self.path.read_text())
        self._people = [Person(**p) for p in raw.get("people", [])]

    def all(self) -> list[Person]:
        return list(self._people)

    def add(self, person: Person) -> None:
        # Replace if name already exists
        self._people = [p for p in self._people if p.name != person.name]
        self._people.append(person)

    def add_many(self, people: Iterable[Person]) -> None:
        for p in people:
            self.add(p)

    def remove(self, name: str) -> bool:
        before = len(self._people)
        self._people = [p for p in self._people if p.name != name]
        return len(self._people) < before

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"people": [asdict(p) for p in self._people]}
        self.path.write_text(json.dumps(payload, indent=2))
