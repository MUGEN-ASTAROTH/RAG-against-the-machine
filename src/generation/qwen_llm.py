from src.generation.basellm import BaseLLM
from src.utils.exceptions import GenerationError

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


class QwenLLM(BaseLLM):
    """Local causal language model wrapper using Qwen/Qwen3-0.6B."""

    def __init__(self) -> None:
        """Load the Qwen3-0.6B model and tokenizer."""
        model_name = "Qwen/Qwen3-0.6B"
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            llm = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map="auto"
            )
        except Exception as exc:
            raise GenerationError(
                f"Failed to load LLM {model_name}: {exc}"
            ) from exc
        super().__init__(llm, tokenizer)

    def answer(
        self,
        messages: list[dict[str, str]],
        enable_thinking: bool = False,
    ) -> str:
        """Generate a deterministic answer from chat messages.

        Args:
            messages: Chat-formatted system and user prompts.
            enable_thinking: Whether to enable Qwen thinking mode.

        Returns:
            Stripped generated answer string.
        """
        try:
            text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking
            )

            model_inputs = self._tokenizer.encode(
                text,
                return_tensors="pt",
                add_special_tokens=False
            ).to(self._model.device)

            with torch.no_grad():
                generated_tokens = self._model.generate(
                    inputs=model_inputs,
                    max_new_tokens=512,
                    do_sample=False,
                )

            answer_tokens = generated_tokens[0][len(model_inputs[0]):].tolist()

            answer = str(self._tokenizer.decode(
                answer_tokens,
                skip_special_tokens=True
            ))
        except Exception as exc:
            raise GenerationError(f"LLM generation failed: {exc}") from exc

        return answer.strip()

    def tokenize(self, text: str) -> list[int]:
        """Encode input text into Qwen tokenizer token IDs.

        Args:
            text: Input text string to tokenize.

        Returns:
            List of integer token IDs.
        """
        return [int(tok) for tok in self._tokenizer.encode(text)]
