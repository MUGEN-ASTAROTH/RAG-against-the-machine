from abc import ABC, abstractmethod


class BaseIndex(ABC):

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
