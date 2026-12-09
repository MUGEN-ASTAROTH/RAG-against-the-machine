class RAGError(Exception):
    """Base exception for all RAG pipeline errors."""


class ChunkingError(RAGError):
    """Raised when file chunking fails or receives invalid input."""


class IndexingError(RAGError):
    """Raised when corpus ingestion or index building/loading fails."""


class RetrievalError(RAGError):
    """Raised when retrieval or search dataset processing fails."""


class GenerationError(RAGError):
    """Raised when answer generation fails or receives invalid input."""


class EvaluationError(RAGError):
    """Raised when recall evaluation inputs or computations fail."""


class CacheError(RAGError):
    """Raised when query/answer cache initialization or I/O fails."""
