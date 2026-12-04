from src.generation.basellm import BaseLLM

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class QwenLLM(BaseLLM):
    def __init__(self):
        model_name = "Qwen/Qwen3-0.6B"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        llm = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        super().__init__(llm, tokenizer)

    def answer(self, messages, enable_thinking=False):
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

        answer = self._tokenizer.decode(
            answer_tokens,
            skip_special_tokens=True
        )

        return answer.strip()

    def tokenize(self, text):
        return self._tokenizer.encode(text)
