# UML Code Design & Architecture: RAG Against the Machine

This document outlines the software design and architecture for the **RAG against the machine** project using standard Unified Modeling Language (UML) specifications. It specifies both the **Mandatory Core Pipeline** and the **Bonus Extensions** (Semantic Embeddings, Hybrid Retrieval, Incremental Indexing, Caching, and Local HTTP API).

---

## 1. High-Level System Architecture

```mermaid
graph TD

    subgraph Presentation["Presentation Interfaces"]
        CLI["CLI (Python Fire)<br/>Mandatory"]
        API["Local HTTP REST API (FastAPI)<br/>[Bonus 5]"]
    end

    subgraph CachingLayer["Caching Subsystem [Bonus 4]"]
        QC["QueryCache<br/>(LRU Memory + Persistent Disk)"]
    end

    subgraph DataTransfer["src.models (Pydantic DTOs)"]
        Models["Data Models<br/>MinimalSource, Chunk, StudentSearchResults, etc."]
    end

    subgraph Chunking["Chunking Subsystem"]
        CF["ChunkerFactory"]
        PC["PythonCodeChunker (AST + Slicer)"]
        MC["MarkdownChunker (Headers + Slicer)"]
    end

    subgraph IndexingSubsystem["Indexing Subsystem"]
        IM["IndexManager (Corpus Scanner)"]
        IIM["IncrementalIndexManager [Bonus 3]<br/>(SHA-256 Manifest Tracker)"]
        BM25["BM25Index (Lexical Okapi BM25)<br/>Mandatory"]
        VI["VectorIndex (all-MiniLM-L6-v2)<br/>[Bonus 1]"]
    end

    subgraph RetrievalSubsystem["Retrieval Subsystem"]
        BR["BaseRetriever"]
        LR["LexicalRetriever (BM25)<br/>Mandatory"]
        HR["HybridRetriever (RRF Fusion)<br/>[Bonus 2]"]
    end

    subgraph AugmentGen["Generation Subsystem"]
        Augmenter["ContextAugmenter"]
        AnsGen["AnswerGenerator"]
        LLMWrapper["Small_LLM_Model (Qwen3-0.6B)"]
    end

    subgraph Eval["Evaluation Subsystem"]
        Evaluator["RecallEvaluator (IoU >= 0.05)"]
    end

    %% CLI and API Connections
    CLI --> IM
    CLI --> QC
    CLI --> HR
    CLI --> AnsGen
    CLI --> Evaluator

    API --> QC
    API --> HR
    API --> AnsGen
    API --> IIM

    QC --> HR
    QC --> AnsGen

    %% Chunking & Indexing Connections
    IM --> CF
    IIM --> CF
    CF --> PC
    CF --> MC
    IM --> BM25
    IM --> VI
    IIM --> BM25
    IIM --> VI

    %% Retrieval Connections
    LR --> BM25
    HR --> BM25
    HR --> VI

    %% Generation Connections
    AnsGen --> Augmenter
    AnsGen --> LLMWrapper
    AnsGen --> HR

    %% DTO Dependency
    HR -.-> Models
    AnsGen -.-> Models
    Evaluator -.-> Models
```

---

## 2. Detailed UML Class Diagram

```mermaid
classDiagram
    direction TB

    %% =======================
    %% DATA MODELS (Pydantic)
    %% =======================
    class MinimalSource {
        +str file_path
        +int first_character_index
        +int last_character_index
    }

    class Chunk {
        +str content
    }
    MinimalSource <|-- Chunk

    class UnansweredQuestion {
        +str question_id
        +str question
    }

    class AnsweredQuestion {
        +List~MinimalSource~ sources
        +str answer
    }
    UnansweredQuestion <|-- AnsweredQuestion

    class RagDataset {
        +List~Union[AnsweredQuestion, UnansweredQuestion]~ rag_questions
    }

    class MinimalSearchResults {
        +str question_id
        +str question
        +List~MinimalSource~ retrieved_sources
    }

    class MinimalAnswer {
        +str answer
    }
    MinimalSearchResults <|-- MinimalAnswer

    class StudentSearchResults {
        +List~MinimalSearchResults~ search_results
        +int k
    }

    class StudentSearchResultsAndAnswer {
        +List~MinimalAnswer~ search_results
        +int k
    }

    %% =======================
    %% CHUNKING SUBSYSTEM
    %% =======================
    class BaseChunker {
        <<abstract>>
        +int max_chunk_size
        +chunk(file_path: Path, content: str)* List~Chunk~
    }

    class PythonCodeChunker {
        +chunk(file_path: Path, content: str) List~Chunk~
        -compute_line_starts(content: str) List~int~
        -get_offsets(node: AST, line_starts: List~int~) Tuple~int, int~
        -emit_or_slice(start: int, end: int, content: str) List~Chunk~
        -split_class_nodes(class_node: ClassDef, content: str) List~Chunk~
        -fallback_sliding_window(content: str) List~Chunk~
    }

    class MarkdownChunker {
        +chunk(file_path: Path, content: str) List~Chunk~
        -split_by_headers(content: str) List~Chunk~
        -fallback_sliding_window(content: str) List~Chunk~
    }

    class ChunkerFactory {
        +get_chunker(file_path: Path, max_chunk_size: int) Optional~BaseChunker~
    }

    BaseChunker <|-- PythonCodeChunker
    BaseChunker <|-- MarkdownChunker
    ChunkerFactory ..> BaseChunker : instantiates

    %% =======================
    %% INDEXING SUBSYSTEM
    %% =======================
    class BaseIndex {
        <<interface>>
        +build(chunks: List~Chunk~) void
        +search(query: str, k: int) List~Tuple[Chunk, float]~
        +save(directory: Path) void
        +load(directory: Path) void
        +add_documents(chunks: List~Chunk~) void
        +remove_documents(file_path: str) void
    }

    class BM25Index {
        -List~Chunk~ corpus_chunks
        -Dict~str, Dict[int, int]~ inverted_index
        -Dict~str, float~ idf
        -List~int~ doc_lengths
        -float avgdl
        -float k1
        -float b
        +build(chunks: List~Chunk~) void
        +search(query: str, k: int) List~Tuple[Chunk, float]~
        +save(directory: Path) void
        +load(directory: Path) void
        +add_documents(chunks: List~Chunk~) void
        +remove_documents(file_path: str) void
        -tokenize(text: str) List~str~
    }

    class VectorIndex {
        <<Bonus 1>>
        -List~Chunk~ corpus_chunks
        -ndarray embeddings
        -Any encoder_model
        +build(chunks: List~Chunk~) void
        +search(query: str, k: int) List~Tuple[Chunk, float]~
        +save(directory: Path) void
        +load(directory: Path) void
        +add_documents(chunks: List~Chunk~) void
        +remove_documents(file_path: str) void
        -encode(texts: List~str~) ndarray
    }

    class IndexManager {
        -Path raw_dir
        -Path processed_dir
        -int max_chunk_size
        -BaseIndex index
        +index_corpus(raw_dir: Path, max_chunk_size: int) void
        +get_index() BaseIndex
        -discover_files(raw_dir: Path) List~Path~
    }

    class IndexManifest {
        <<Bonus 3>>
        -Dict~str, Dict[str, Any]~ file_records
        +detect_changes(raw_dir: Path) Tuple~List[Path], List[Path], List[str]~
        +update_record(file_path: Path, sha256_hash: str, chunk_count: int) void
        +remove_record(file_path: str) void
        +save(path: Path) void
        +load(path: Path) void
    }

    class IncrementalIndexManager {
        <<Bonus 3>>
        -IndexManifest manifest
        -BaseIndex lexical_index
        -VectorIndex vector_index
        +update_index(raw_dir: Path) void
    }

    BaseIndex <|.. BM25Index
    BaseIndex <|.. VectorIndex
    IndexManager o-- BaseIndex
    IndexManager ..> ChunkerFactory : uses
    IncrementalIndexManager o-- IndexManifest
    IncrementalIndexManager o-- BaseIndex

    %% =======================
    %% RETRIEVAL SUBSYSTEM
    %% =======================
    class BaseRetriever {
        <<abstract>>
        +retrieve(query: str, k: int)* List~MinimalSource~
        +retrieve_batch(questions: List~UnansweredQuestion~, k: int) StudentSearchResults
    }

    class LexicalRetriever {
        -BM25Index index
        +retrieve(query: str, k: int) List~MinimalSource~
    }

    class HybridRetriever {
        <<Bonus 2>>
        -BM25Index lexical_index
        -VectorIndex vector_index
        -float rrf_k
        -float alpha
        +retrieve(query: str, k: int) List~MinimalSource~
        -reciprocal_rank_fusion(lex_ranked, vec_ranked, k) List~MinimalSource~
    }

    BaseRetriever <|-- LexicalRetriever
    BaseRetriever <|-- HybridRetriever

    %% =======================
    %% CACHING SUBSYSTEM (Bonus 4)
    %% =======================
    class QueryCache {
        <<Bonus 4>>
        -Dict~str, Any~ memory_lru
        -Path cache_dir
        +get_query(query: str, k: int, mode: str) Optional~List[MinimalSource]~
        +set_query(query: str, k: int, mode: str, results: List~MinimalSource~) void
        +get_answer(query: str, k: int) Optional~str~
        +set_answer(query: str, k: int, answer: str) void
        +clear() void
    }

    %% =======================
    %% GENERATION SUBSYSTEM
    %% =======================
    class ContextAugmenter {
        +int max_tokens
        +format_context(sources: List~Chunk~) str
        +build_prompt(query: str, context: str) str
    }

    class AnswerGenerator {
        -Small_LLM_Model llm
        -BaseRetriever retriever
        -ContextAugmenter augmenter
        +generate_answer(query: str, k: int) MinimalAnswer
        +generate_dataset_answers(search_results_path: Path, save_dir: Path) StudentSearchResultsAndAnswer
        -call_model(prompt: str) str
    }

    AnswerGenerator o-- ContextAugmenter
    AnswerGenerator o-- BaseRetriever

    %% =======================
    %% EVALUATION SUBSYSTEM
    %% =======================
    class RecallEvaluator {
        +compute_iou(src1: MinimalSource, src2: MinimalSource) float
        +evaluate_query(retrieved: List~MinimalSource~, ground_truth: List~MinimalSource~, k: int) float
        +evaluate_dataset(student_results_path: Path, dataset_path: Path) Dict~str, float~
    }

    %% =======================
    %% PRESENTATION CONTROLLERS
    %% =======================
    class RAGCLI {
        -IndexManager index_manager
        -IncrementalIndexManager inc_manager
        -BaseRetriever retriever
        -AnswerGenerator generator
        -RecallEvaluator evaluator
        -QueryCache cache
        +index(max_chunk_size: int = 2000, incremental: bool = False) void
        +search(query: str, k: int = 10, mode: str = "bm25") void
        +search_dataset(dataset_path: str, k: int = 10, save_directory: str = "...") void
        +answer(query: str, k: int = 10, mode: str = "bm25") void
        +answer_dataset(student_search_results_path: str, save_directory: str = "...") void
        +evaluate(student_search_results_path: str, dataset_path: str) void
        +serve(host: str = "127.0.0.1", port: int = 8000) void
    }

    class RAGFastAPIApp {
        <<Bonus 5>>
        +search_endpoint(request: SearchRequest) StudentSearchResults
        +answer_endpoint(request: AnswerRequest) MinimalAnswer
        +index_endpoint(request: IndexRequest) StatusResponse
        +health_endpoint() HealthStatus
    }

    RAGCLI o-- IndexManager
    RAGCLI o-- BaseRetriever
    RAGCLI o-- AnswerGenerator
    RAGCLI o-- RecallEvaluator
    RAGCLI o-- QueryCache
    RAGFastAPIApp o-- BaseRetriever
    RAGFastAPIApp o-- AnswerGenerator
    RAGFastAPIApp o-- QueryCache
```

---

## 3. Sequence Diagrams

### 3.1 Pipeline 1: Corpus Indexing & Incremental Update (`index`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as RAGCLI
    participant IIM as IncrementalIndexManager [Bonus 3]
    participant Manifest as IndexManifest
    participant CF as ChunkerFactory
    participant BM25 as BM25Index
    participant Vec as VectorIndex [Bonus 1]
    participant FS as File System (data/processed)

    User->>CLI: index(max_chunk_size=2000, incremental=True)
    CLI->>IIM: update_index(raw_dir)
    IIM->>Manifest: detect_changes(raw_dir)
    Manifest-->>IIM: (added_files, modified_files, deleted_files)

    alt Deleted or Modified Files Exist
        loop For each deleted/modified file
            IIM->>BM25: remove_documents(file_path)
            IIM->>Vec: remove_documents(file_path)
            IIM->>Manifest: remove_record(file_path)
        end
    end

    loop For each added or modified file
        IIM->>CF: get_chunker(file_path, max_chunk_size)
        CF-->>IIM: Chunker instance (Python/Markdown)
        IIM->>IIM: chunk(file_path, content)
        IIM->>BM25: add_documents(new_chunks)
        IIM->>Vec: add_documents(new_chunks)
        IIM->>Manifest: update_record(file_path, sha256, len(new_chunks))
    end

    IIM->>BM25: save(data/processed/)
    IIM->>Vec: save(data/processed/)
    IIM->>Manifest: save(data/processed/manifest.json)
    IIM-->>CLI: Incremental update complete (added, modified, deleted)
    CLI-->>User: "Index synchronized in 0.4s!"
```

---

### 3.2 Pipeline 2: Hybrid Retrieval with Multi-Tier Caching (`search`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as RAGCLI / API
    participant Cache as QueryCache [Bonus 4]
    participant Hybrid as HybridRetriever [Bonus 2]
    participant BM25 as BM25Index
    participant Vec as VectorIndex [Bonus 1]

    User->>CLI: search(query="What is FP8_MIN?", k=10)
    CLI->>Cache: get_query(query, k=10, mode="hybrid")
    
    alt Cache Hit (Sub-millisecond)
        Cache-->>CLI: cached_results
        CLI-->>User: Return top-k sources (0.2 ms)
    else Cache Miss
        CLI->>Hybrid: retrieve(query, k=10)
        
        par Query Lexical Index
            Hybrid->>BM25: search(query, k=20)
            BM25-->>Hybrid: lex_ranked_chunks
        and Query Semantic Index
            Hybrid->>Vec: search(query, k=20)
            Vec-->>Hybrid: vec_ranked_chunks
        end

        Hybrid->>Hybrid: reciprocal_rank_fusion(lex_ranked, vec_ranked, k=10)
        Note over Hybrid: Score(d) = 1/(60 + rank_bm25) + 1/(60 + rank_vec)
        Hybrid-->>CLI: top_10_fused_sources
        
        CLI->>Cache: set_query(query, k=10, mode="hybrid", top_10_fused_sources)
        CLI-->>User: Return top-10 fused sources
    end
```

---

### 3.3 Pipeline 3: Local HTTP REST API Lifecycle [Bonus 5]

```mermaid
sequenceDiagram
    autonumber
    actor Client as HTTP Client (curl / Web)
    participant FastAPI as FastAPI Router (/v1/answer)
    participant Cache as QueryCache [Bonus 4]
    participant Retriever as HybridRetriever
    participant Gen as AnswerGenerator
    participant LLM as Small_LLM_Model

    Client->>FastAPI: POST /v1/answer {"query": "...", "k": 5}
    FastAPI->>Cache: get_answer(query, k=5)
    
    alt Answer Cached
        Cache-->>FastAPI: cached_answer_string
        FastAPI-->>Client: 200 OK {"answer": "...", "retrieved_sources": [...]}
    else Uncached
        FastAPI->>Retriever: retrieve(query, k=5)
        Retriever-->>FastAPI: top_5_sources
        FastAPI->>Gen: generate_answer(query, top_5_sources)
        Gen->>LLM: encode prompt & generate answer
        LLM-->>Gen: grounded answer
        Gen-->>FastAPI: MinimalAnswer object
        FastAPI->>Cache: set_answer(query, k=5, answer)
        FastAPI-->>Client: 200 OK MinimalAnswer JSON
    end
```

---

## 4. Architectural Justification for the 5 Bonuses

| Bonus | Component | Architectural Rationale & Strategy |
| :--- | :--- | :--- |
| **Bonus 1: Semantic Embeddings** | `VectorIndex` | Implements `BaseIndex`. Uses `sentence-transformers/all-MiniLM-L6-v2` to compute dense sentence embeddings on CPU. Complements keyword matching by capturing semantic meaning and synonyms. |
| **Bonus 2: Hybrid Retrieval** | `HybridRetriever` | Employs **Reciprocal Rank Fusion (RRF)**: $RRF(d) = \sum_{m} \frac{1}{60 + r_m(d)}$. Combines lexical precision for exact variable names (`FP8_MIN`) with semantic understanding for conceptual natural-language questions. |
| **Bonus 3: Incremental Indexing** | `IncrementalIndexManager` & `IndexManifest` | Computes SHA-256 hashes per file stored in `manifest.json`. When a file is modified, only its specific chunks are re-parsed and updated in the inverted index, reducing re-indexing time from seconds to milliseconds. |
| **Bonus 4: Multi-Tier Caching** | `QueryCache` | Two-tier cache (In-memory LRU via `functools.lru_cache` / dictionary + persistent disk cache in `data/processed/cache/`). Guarantees sub-millisecond responses for repeated queries and cold starts. |
| **Bonus 5: Local HTTP API** | `src/api` (`FastAPI`) | Exposes standard OpenAPI/REST endpoints (`/v1/search`, `/v1/answer`, `/v1/health`). Injects the existing `Retriever` and `AnswerGenerator` services via Dependency Injection, sharing 100% of domain logic with the CLI. |

---

## 5. Design Patterns Applied

1. **Strategy Pattern**: `BaseChunker` (`PythonCodeChunker`, `MarkdownChunker`) and `BaseIndex` (`BM25Index`, `VectorIndex`).
2. **Factory Pattern**: `ChunkerFactory` routes files by extension (`.py`, `.md`, `.txt`) and filters unsupported binary/config files.
3. **Composite & Fusion Pattern**: `HybridRetriever` unifies multiple underlying `BaseIndex` implementations through Reciprocal Rank Fusion.
4. **Cache-Aside Pattern**: `QueryCache` intercepts queries before touching retrieval indices or model inference.
5. **Dependency Injection**: `AnswerGenerator` and `FastAPI` routes receive `BaseRetriever` and `Small_LLM_Model` instances, decoupling testing from implementation details.
6. **Data Transfer Object (DTO)**: Strongly-typed Pydantic schemas enforce end-to-end data validation between CLI, API, Retriever, and Evaluator.
