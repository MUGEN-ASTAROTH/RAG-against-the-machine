from src.generation.basellm import BaseLLM

from llm_sdk import Small_LLM_Model
import numpy as np


class QwenLLM(BaseLLM):
    def __init__(self, llm):
        super().__init__(Small_LLM_Model())

    def answer(self, messages):
        prompt = self._apply_chat_template(messages, tokenize=True)

        stop_tokens = {
            tuple(self._model.tokenize('<|im_end|>')),
            tuple(self._model.tokenize('<|endoftext|>'))
        }

        last_token = tuple()
        generated_tokens = []

        while last_token not in stop_tokens:
            logits = np.array(self._model.get_logits_from_input_ids(
                prompt + generated_tokens
            ))

            top_token = np.argmax(logits)

            generated_tokens.append(top_token)

            last_token = tuple(top_token)

        return self._model.decode(generated_tokens)

    def tokenize(self, text):
        return self._model.encode(text).numpy().ravel().tolist()

    def apply_chat_template(self, messages, tokenize: bool = False, enable_thinking: bool = False):
        template = ''

        for message in messages:
            template += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"

        if enable_thinking:
            template += '<think>\n<|im_start|>assistant\n'
        else:
            template += '<think>\n\n</think>\n<|im_start|>assistant\n'

        return template if not tokenize else self.tokenize(template)
