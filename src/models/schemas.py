from pydantic import BaseModel, Field
from typing import List
import uuid


class MinimalSource(BaseModel):
    """Character span identifying a source slice in a corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Input question without ground-truth answers or sources."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Benchmark question paired with reference sources and answer."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Container holding a collection of dataset questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Retrieval output for a single query with top-k source spans."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieval output extended with a generated natural-language answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Serialized retrieval output across an evaluation dataset."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Serialized retrieval and answer output across a dataset."""

    search_results: List[MinimalAnswer]
    k: int


class Chunk(MinimalSource):
    """A MinimalSource that includes the actual text content."""
    content: str
    chunk_id: int
