from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from src.models.schemas import Chunk


@dataclass(frozen=True)
class RankedChunks:
    chunks: list[tuple[float, Chunk]]
    weight: float


class BaseIndex(ABC):

    @staticmethod
    def _path_hint(file_path: str | Path) -> str:
        path = Path(file_path)
        if path.parent.name and path.parent.name not in (".", "/"):
            return f"{path.parent.name}/{path.name}\n"
        return f"{path.name}\n"

    @property
    @abstractmethod
    def chunks(self) -> dict[int, Chunk]:
        pass

    @abstractmethod
    def build(self, chunks: dict[int, Chunk]) -> None:
        pass

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[tuple[float, Chunk]]:
        pass

    @abstractmethod
    def add_documents(self, chunks: dict[int, Chunk]) -> None:
        pass

    @abstractmethod
    def remove_documents(self, chunks: dict[int, Chunk]) -> None:
        pass

    @abstractmethod
    def load(self) -> bool:
        pass

    @abstractmethod
    def save(self) -> None:
        pass
