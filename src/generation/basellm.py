from abc import ABC


class BaseLLM(ABC):
    def __init__(self, llm):
        self._model = llm
