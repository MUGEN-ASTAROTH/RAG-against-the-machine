from src.generation.basellm import BaseLLM

from llm_sdk import Small_LLM_Model

class QwenLLM(BaseLLM):
    def __init__(self, llm):
        super().__init__(Small_LLM_Model())
