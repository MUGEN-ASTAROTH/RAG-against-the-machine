# UML Code Design & Architecture: RAG Against the Machine

This document outlines the software design and architecture for the **RAG against the machine** project using Unified Modeling Language (UML) specifications. It aligns directly with the implemented subsystems across both the **Mandatory Core Pipeline** and the **Bonus Extensions** (Semantic Embeddings, Hybrid Retrieval, Incremental Indexing, Caching, and Local HTTP API).

---

## 1. High-Level System Architecture

```mermaid
graph TD

    subgraph Presentation["Presentation Interfaces"]
        CLI["RAGCLI (Python Fire)<br/>Mandatory"]
        API["Local HTTP REST API (FastAPI)<br/>[Bonus 5]"]
    end

    subgraph CachingLayer["Caching Subsystem [Bonus 4]"]
        QC["QueryCache<br/>(LRU Memory + Persistent Disk)"]
    end

    subgraph DataTransfer["src.models (Pydantic DTOs)"]
        Models["Data Models<br/>MinimalSource, Chunk, StudentSearchResults, etc."]
    end

    subgraph Chunking["Chunking Subsystem"]
        CM["ChunkManager + ChunkDiff<br/>(SHA-256 Diff Tracker + Router)"]
        PC["PythonCodeChunker (AST + Slicer)"]
        DC["DocumentChunker (Markdown/Text Splitter)"]
    end

    subgraph IndexingSubsystem["Indexing Subsystem"]
        IM["IndexManager (ThreadPoolExecutor Facade)<br/>[Mandatory + Bonus 3 Incremental]"]
        BM25["BM25Index (Custom Inverted Index)<br/>Mandatory"]
        VI["VectorIndex (all-MiniLM-L6-v2 + NumPy)<br/>[Bonus 1]"]
    end

    subgraph RetrievalSubsystem["Retrieval Subsystem"]
        BR["BaseRetriever"]
        HR["HybridRetriever (RRF Fusion + Max-Heap)<br/>[Bonus 2]"]
    end

    subgraph AugmentGen["Generation Subsystem"]
        Augmenter["ContextAugmenter"]
        AnsGen["AnswerGenerator"]
        BaseL["BaseLLM (Abstract Interface)"]
        Qwen["QwenLLM (Qwen/Qwen3-0.6B via transformers)"]
    end

    subgraph Eval["Evaluation Subsystem"]
        Evaluator["RecallEvaluator (Char-IoU >= 0.05)"]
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
    API --> IM

    QC --> HR
    QC --> AnsGen

    %% Chunking & Indexing Connections
    IM --> CM
    CM --> PC
    CM --> DC
    IM --> BM25
    IM --> VI

    %% Retrieval Connections
    HR --> IM

    %% Generation Connections
    AnsGen --> Augmenter
    AnsGen --> BaseL
    BaseL --> Qwen
    AnsGen --> HR

    %% DTO Dependency
    CM -.-> Models
    IM -.-> Models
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
        +int chunk_id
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
        -_counter: int
        #_max_chunk_size: int
        +get_id()$ int
        +chunk(file_path: Path)* List~Chunk~
    }

    class PythonCodeChunker {
        -_cur_code: str
        -_cur_file: str
        -_line_starts: List~int~
        +chunk(file_path: Path) List~Chunk~
        -_parse_ast() List~stmt~
        -_compute_starts() List~int~
        -_get_offsets(node: AST) Tuple~int, int~
        -_split_by_functions_classes(node: AST) List~Chunk~
        -_fallback_sliding_window(start: int, end: int) List~Chunk~
    }

    class DocumentChunker {
        -_md_splitter: MarkdownSplitter
        -_txt_splitter: TextSplitter
        +chunk(file_path: Path) List~Chunk~
        -_set_splitter(file_path: Path) void
    }

    class ChunkDiff {
        +set~Path~ added_files
        +set~Path~ changed_files
        +set~Path~ removed_files
        +any_changes() bool
    }

    class ChunkManager {
        <<Bonus 3>>
        -Path _raw_dir
        -Path _processed_dir
        -int _max_chunk_size
        -Dict~str, BaseChunker~ _supported_files
        -Dict~Path, List[Chunk]~ _chunks
        -Dict~Path, str~ _cur_processed
        +all_chunks() Dict~int, Chunk~
        +run() ChunkDiff
        +save_processed_state() void
        -_discover_data_files() void
        -_track_diff() ChunkDiff
        -_chunk_files(chunkdiff: ChunkDiff) void
        -_hash_file(path: Path) str
    }

    BaseChunker <|-- PythonCodeChunker
    BaseChunker <|-- DocumentChunker
    ChunkManager o-- BaseChunker
    ChunkManager ..> ChunkDiff : produces

    %% =======================
    %% INDEXING SUBSYSTEM
    %% =======================
    class BaseIndex {
        <<interface>>
        +chunks()* Dict~int, Chunk~
        +build(chunks: Dict~int, Chunk~)* void
        +search(query: str, top_k: int)* List~Tuple[float, Chunk]~
        +save()* void
        +load()* bool
        +add_documents(chunks: Dict~int, Chunk~)* void
        +remove_documents(chunks: Dict~int, Chunk~)* void
    }

    class BM25Index {
        -float _k1
        -float _b
        -Dict~int, Chunk~ _chunks
        -Dict~str, Dict[int, int]~ _inverted_index
        -Dict~int, int~ _doc_lengths
        -float _avgdl
        -Dict~str, float~ _idf
        -int _total_tokens_len
        +chunks() Dict~int, Chunk~
        +build(chunks: Dict~int, Chunk~) void
        +search(query: str, top_k: int) List~Tuple[float, Chunk]~
        +save() void
        +load() bool
        +add_documents(chunks: Dict~int, Chunk~) void
        +remove_documents(chunks: Dict~int, Chunk~) void
        -_tokenize(text: str) List~str~
        -_calc_idf() void
    }

    class VectorIndex {
        <<Bonus 1>>
        -SentenceTransformer _model
        -ndarray _embeddings
        -Dict~int, Chunk~ _chunks
        -List~int~ _chunk_ids
        +chunks() Dict~int, Chunk~
        +build(chunks: Dict~int, Chunk~) void
        +search(query: str, top_k: int) List~Tuple[float, Chunk]~
        +save() void
        +load() bool
        +add_documents(chunks: Dict~int, Chunk~) void
        +remove_documents(chunks: Dict~int, Chunk~) void
    }

    class IndexManager {
        <<Facade + Bonus 3>>
        -Path _raw_dir
        -Path _processed_dir
        -int _max_chunk_size
        -ChunkManager _chunker
        -List~BaseIndex~ _indexers
        -bool _loaded
        +add_indexer(indexer: BaseIndex) void
        +index_corpus() void
        +search(query: str, top_k: int) List~List[Tuple[float, Chunk]]~
        -_apply_diff(indexer: BaseIndex, diff: ChunkDiff) void
    }

    BaseIndex <|.. BM25Index
    BaseIndex <|.. VectorIndex
    IndexManager o-- BaseIndex
    IndexManager o-- ChunkManager

    %% =======================
    %% RETRIEVAL SUBSYSTEM
    %% =======================
    class BaseRetriever {
        <<abstract>>
        +retrieve(query: str, k: int)* List~Chunk~
    }

    class HybridRetriever {
        <<Bonus 2>>
        -IndexManager _indexmanager
        -int _rrf_k
        -float _weight
        +retrieve(query: str, k: int) List~Chunk~
        -_format_chunks_for_rrf(retrieved) Dict$
    }

    BaseRetriever <|-- HybridRetriever
    HybridRetriever o-- IndexManager

    %% =======================
    %% CACHING SUBSYSTEM (Bonus 4)
    %% =======================
    class QueryCache {
        <<Bonus 4>>
        -Dict~str, Any~ memory_lru
        -Path cache_dir
        +get_query(query: str, k: int) Optional~List[MinimalSource]~
        +set_query(query: str, k: int, results: List~MinimalSource~) void
        +get_answer(query: str, k: int) Optional~str~
        +set_answer(query: str, k: int, answer: str) void
        +clear() void
    }

    %% =======================
    %% GENERATION SUBSYSTEM
    %% =======================
    class BaseLLM {
        <<abstract>>
        #_model
        #_tokenizer
        +generate(messages, enable_thinking: bool)* str
        +tokenize(text: str)* List~int~
    }

    class QwenLLM {
        +generate(messages, enable_thinking: bool) str
        +tokenize(text: str) List~int~
    }

    class ContextAugmenter {
        -int _max_tokens
        +format_context(sources: List~Chunk~, tokenizer) str
        +build_messages(query: str, context: str) List~Dict[str, str]~
    }

    class AnswerGenerator {
        -BaseLLM _llm
        -Optional~BaseRetriever~ _retriever
        -ContextAugmenter _augmenter
        -Dict~Path, str~ _seen_files
        +generate_answer(query: Union~str, UnansweredQuestion, MinimalSearchResults~, k: int) MinimalAnswer
        +generate_dataset_answers(search_results_path: Path, save_dir: Path) void
        -_build_chunks(minimal_sources: List~MinimalSource~) List~Chunk~
    }

    BaseLLM <|-- QwenLLM
    AnswerGenerator o-- ContextAugmenter
    AnswerGenerator o-- BaseLLM
    AnswerGenerator o-- BaseRetriever

    %% =======================
    %% EVALUATION SUBSYSTEM
    %% =======================
    class RecallEvaluator {
        +compute_iou(src1: MinimalSource, src2: MinimalSource) float
        +evaluate_query(retrieved: List~MinimalSource~, ground_truth: List~MinimalSource~, k: int, iou_threshold: float) float
        +evaluate_dataset(student_results_path: Path, dataset_path: Path) Dict~str, float~
    }

    %% =======================
    %% PRESENTATION CONTROLLERS
    %% =======================
    class RAGCLI {
        -Optional~IndexManager~ _index_manager
        -Optional~BaseRetriever~ _retriever
        -Optional~AnswerGenerator~ _generator
        -RecallEvaluator _evaluator
        -QueryCache _cache
        +index(max_chunk_size: int = 2000, raw_dir: str = "data/raw") void
        +search(query: str, k: int = 10) void
        +search_dataset(dataset_path: str, k: int = 10, save_directory: str = "data/output/search_results") void
        +answer(query: str, k: int = 5) void
        +answer_dataset(student_search_results_path: str, save_directory: str = "data/output/search_results_and_answer") void
        +evaluate(student_search_results_path: str, dataset_path: str) void
        +serve(host: str = "127.0.0.1", port: int = 8000) void
        -_get_index_manager(raw_dir: Path, max_chunk_size: int) IndexManager
        -_get_retriever() BaseRetriever
        -_get_generator(with_retriever: bool) AnswerGenerator
    }

    class RAGFastAPIApp {
        <<Bonus 5>>
        +search_endpoint(request: SearchRequest) StudentSearchResults
        +answer_endpoint(request: AnswerRequest) MinimalAnswer
        +index_endpoint(request: IndexRequest) StatusResponse
        +health_endpoint() HealthStatus
    }

    RAGCLI o-- IndexManager : lazy-loads
    RAGCLI o-- BaseRetriever : lazy-loads
    RAGCLI o-- AnswerGenerator : lazy-loads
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
    participant IM as IndexManager
    participant CM as ChunkManager [Bonus 3]
    participant BM25 as BM25Index
    participant Vec as VectorIndex [Bonus 1]

    User->>CLI: index(max_chunk_size=2000)
    CLI->>IM: index_corpus()
    IM->>CM: run()
    CM-->>IM: ChunkDiff (added_files, changed_files, removed_files)

    par Update Each Indexer in ThreadPoolExecutor
        IM->>BM25: load()
        alt Existing Index Loaded & Diff Has Changes
            IM->>BM25: remove_documents(old_chunks)
            IM->>BM25: add_documents(new_chunks)
            IM->>BM25: save()
        else No Saved Index Yet
            IM->>BM25: build(all_chunks)
            IM->>BM25: save()
        end
    and
        IM->>Vec: load()
        alt Existing Index Loaded & Diff Has Changes
            IM->>Vec: remove_documents(old_chunks)
            IM->>Vec: add_documents(new_chunks)
            IM->>Vec: save()
        else No Saved Index Yet
            IM->>Vec: build(all_chunks)
            IM->>Vec: save()
        end
    end

    IM->>CM: save_processed_state()
    IM-->>CLI: Indices synchronized under data/processed/
    CLI-->>User: "Ingestion complete!"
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
    participant IM as IndexManager
    participant BM25 as BM25Index
    participant Vec as VectorIndex [Bonus 1]

    User->>CLI: search(query="What is FP8_MIN?", k=10)
    CLI->>Cache: get_query(query, k=10)
    
    alt Cache Hit (Sub-millisecond)
        Cache-->>CLI: cached_results
        CLI-->>User: Return top-k sources
    else Cache Miss
        CLI->>Hybrid: retrieve(query, k=10)
        Hybrid->>IM: search(query, top_k=30)

        par Query Indices in ThreadPoolExecutor
            IM->>BM25: search(query, top_k=30)
            BM25-->>IM: bm25_ranked_chunks
        and
            IM->>Vec: search(query, top_k=30)
            Vec-->>IM: vec_ranked_chunks
        end

        IM-->>Hybrid: [bm25_ranked_chunks, vec_ranked_chunks]
        Hybrid->>Hybrid: RRF fusion + max-heap top-k
        Note over Hybrid: Score(d) = sum(weight / (rrf_k + pos))
        Hybrid-->>CLI: top_10_chunks
        
        CLI->>Cache: set_query(query, k=10, top_10_sources)
        CLI-->>User: Return top-10 sources
    end
```

---

### 3.3 Pipeline 3: Generation (`answer` / `answer_dataset`) & Local HTTP API [Bonus 5]

```mermaid
sequenceDiagram
    autonumber
    actor Client as CLI / FastAPI Client
    participant Cache as QueryCache [Bonus 4]
    participant Gen as AnswerGenerator
    participant Ret as HybridRetriever
    participant Aug as ContextAugmenter
    participant LLM as QwenLLM (Qwen/Qwen3-0.6B)

    Client->>Cache: get_answer(query, k=5)
    
    alt Answer Cached
        Cache-->>Client: cached_answer
    else Uncached
        Client->>Gen: generate_answer(query_or_search_result, k=5)
        alt Input is str / UnansweredQuestion
            Gen->>Ret: retrieve(query.question, k=5)
            Ret-->>Gen: retrieved_chunks
        else Input is MinimalSearchResults (answer_dataset)
            Gen->>Gen: _build_chunks(retrieved_sources)
        end

        Gen->>Aug: format_context(retrieved_chunks, llm.tokenize)
        Aug-->>Gen: merged_context_within_max_tokens
        Gen->>Aug: build_messages(question, context)
        Aug-->>Gen: chat_messages
        Gen->>LLM: generate(chat_messages, enable_thinking=False)
        LLM-->>Gen: grounded_answer
        Gen-->>Client: MinimalAnswer
        Client->>Cache: set_answer(query, k=5, answer)
    end
```

---

## 4. Architectural Justification for the 5 Bonuses

| Bonus | Component | Architectural Rationale & Strategy |
| :--- | :--- | :--- |
| **Bonus 1: Semantic Embeddings** | `VectorIndex` | Implements `BaseIndex`. Uses `sentence-transformers/all-MiniLM-L6-v2` with batched encoding and normalized NumPy dot products (`embeddings @ query`). Captures semantic meaning and synonyms. |
| **Bonus 2: Hybrid Retrieval** | `HybridRetriever` | Uses **Reciprocal Rank Fusion (RRF)** via `IndexManager.search()` over a wider candidate pool (`max(k * 3, 20)`). Combines exact lexical matches with semantic similarity. |
| **Bonus 3: Incremental Indexing** | `ChunkManager` + `IndexManager` | `ChunkManager` computes SHA-256 hashes (`hashed_files.pkl`) to emit `ChunkDiff`. `IndexManager._apply_diff` removes deleted/modified old chunks from each loaded indexer and appends only new/modified chunks without full rebuilds. |
| **Bonus 4: Multi-Tier Caching** | `QueryCache` | Two-tier cache (in-memory LRU + persistent disk cache in `data/processed/cache/`). Avoids repeating retrieval and slow local LLM generation on repeated queries. |
| **Bonus 5: Local HTTP API** | `src/api` (`FastAPI`) | Exposes OpenAPI/REST endpoints (`/v1/search`, `/v1/answer`, `/v1/index`, `/v1/health`), injecting the same `HybridRetriever`, `AnswerGenerator`, and `QueryCache` services used by `RAGCLI`. |

---

## 5. Design Patterns Applied

1. **Strategy Pattern**: `BaseChunker` (`PythonCodeChunker`, `DocumentChunker`), `BaseIndex` (`BM25Index`, `VectorIndex`), `BaseRetriever` (`HybridRetriever`), and `BaseLLM` (`QwenLLM`).
2. **Facade Pattern**: `IndexManager` hides `ChunkManager` diffing, `.pkl` persistence, and `ThreadPoolExecutor` multi-index querying behind `index_corpus()` and `search()`.
3. **Composite & Fusion Pattern**: `HybridRetriever` merges ranked lists from any number of `BaseIndex` engines through Reciprocal Rank Fusion.
4. **Lazy Initialization**: `RAGCLI` instantiates heavy components (`VectorIndex`, `QwenLLM`) only for the specific command invoked, preventing wasted RAM/VRAM.
5. **Dependency Injection**: `AnswerGenerator` receives `BaseLLM` and `Optional[BaseRetriever]`, allowing `answer_dataset` to generate answers directly from `MinimalSearchResults` without loading search indices.
6. **Data Transfer Object (DTO)**: Strongly-typed Pydantic v2 schemas enforce validation between datasets, CLI, API, and the moulinette evaluator.
