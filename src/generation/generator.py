

class AnswerGenerator:
    def __init__(self, llm, retriever):
        self._llm = llm
        self._retriever = retriever
    
    def 