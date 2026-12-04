from abc import ABC


class BaseLLM(ABC):
    def __init__(self, llm, tokenizer):
        self._model = llm
        self._tokenizer = tokenizer
