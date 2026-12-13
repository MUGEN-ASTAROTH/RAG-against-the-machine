from abc import ABC, abstractmethod
from typing import Any


class BaseLLM(ABC):
    """Abstract base class defining the interface for local LLM wrappers."""

    def __init__(self, llm: Any, tokenizer: Any) -> None:
        """Initialize the LLM wrapper with a loaded model and tokenizer.

        Args:
            llm: Loaded language model instance.
            tokenizer: Matching tokenizer instance.
        """
        self._model = llm
        self._tokenizer = tokenizer

    @abstractmethod
    def answer(
        self,
        messages: list[dict[str, str]],
        enable_thinking: bool = False,
    ) -> str:
        """Generate an answer string from formatted chat messages.

        Args:
            messages: Chat-formatted sequence of role/content mappings.
            enable_thinking: Whether to enable model reasoning tokens.

        Returns:
            Generated response text.
        """
        raise NotImplementedError

    @abstractmethod
    def tokenize(self, text: str) -> list[int]:
        """Encode text into a list of token IDs.

        Args:
            text: Input text to tokenize.

        Returns:
            Sequence of integer token IDs.
        """
        raise NotImplementedError
