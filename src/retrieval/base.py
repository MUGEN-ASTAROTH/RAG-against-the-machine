from abc import ABC, abstractmethod

from src.models.schemas import Chunk


class BaseRetriever(ABC):

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[Chunk]:
        pass
