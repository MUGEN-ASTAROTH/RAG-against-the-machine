from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RankedChunks:
    chunks: list
    weight: float


class BaseIndex(ABC):

    @staticmethod
    def _path_hint(file_path: str) -> str:
        path = Path(file_path)
        if path.parent.name and path.parent.name not in (".", "/"):
            return f"{path.parent.name}/{path.name}\n"
        return f"{path.name}\n"

    @abstractmethod
    def chunks(self):
        pass

    @abstractmethod
    def build(self, chunks):
        pass

    @abstractmethod
    def search(self, query, top_k):
        pass

    @abstractmethod
    def add_documents(self, chunks):
        pass

    @abstractmethod
    def remove_documents(self, chunks):
        pass

    @abstractmethod
    def load(self):
        pass

    @abstractmethod
    def save(self):
        pass
