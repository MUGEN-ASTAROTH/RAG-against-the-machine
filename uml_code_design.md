# UML Code Design & Architecture: RAG Against the Machine

This document outlines the software design and architecture for the **RAG against the machine** project using standard Unified Modeling Language (UML) specifications.

---

## 1. High-Level Architecture & Package Structure

The system is organized around decoupled packages with clear separation of data transfer objects (Pydantic models), domain logic (chunking, indexing, retrieval, generation, evaluation), and presentation/CLI interfaces (Python Fire).

```mermaid
graph TD

    subgraph Presentation["src.cli"]
        CLI["CLI (Python Fire)"]
    end

    subgraph DataTransfer["src.models"]
        Models["Pydantic Data Models<br/>MinimalSource, StudentSearchResults, etc."]
    end

    subgraph Chunking["src.chunking"]
        CF["ChunkerFactory"]
        PC["PythonCodeChunker"]
        MC["MarkdownChunker"]
    end

    subgraph IndexingRetrieval["src.indexing and src.retrieval"]
        IM["IndexManager"]
        BM25["BM25Index / TFIDFIndex"]
        Retriever["Retriever"]
    end

    subgraph AugmentGen["src.generation"]
        Augmenter["ContextAugmenter"]
        AnsGen["AnswerGenerator"]
        LLMWrapper["Small_LLM_Model (llm_sdk)"]
    end

    subgraph Eval["src.evaluation"]
        Evaluator["RecallEvaluator (IoU >= 0.05)"]
    end

    CLI --> IM
    CLI --> Retriever
    CLI --> AnsGen
    CLI --> Evaluator

    IM --> CF
    CF --> PC
    CF --> MC
    IM --> BM25

    Retriever --> BM25

    AnsGen --> Augmenter
    AnsGen --> LLMWrapper

    Retriever -.-> Models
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
        +str chunk_id
        +str file_path
        +str content
        +int first_character_index
        +int last_character_index
        +str chunk_type
        +to_minimal_source() MinimalSource
    }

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

    MinimalSource --* MinimalSearchResults : aggregates
    MinimalSource --* AnsweredQuestion : aggregates
    MinimalSearchResults --* StudentSearchResults : contains
    MinimalAnswer --* StudentSearchResultsAndAnswer : contains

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
        -parse_ast(content: str) List~ASTNode~
        -split_by_functions_classes(content: str) List~Chunk~
        -fallback_sliding_window(content: str) List~Chunk~
    }

    class MarkdownChunker {
        +chunk(file_path: Path, content: str) List~Chunk~
        -split_by_headers(content: str) List~Chunk~
        -split_code_blocks(content: str) List~Chunk~
    }

    class ChunkerFactory {
        +get_chunker(file_path: Path, max_chunk_size: int) BaseChunker
    }

    BaseChunker <|-- PythonCodeChunker
    BaseChunker <|-- MarkdownChunker
    ChunkerFactory ..> BaseChunker : creates

    %% =======================
    %% INDEXING & RETRIEVAL
    %% =======================
    class BaseIndex {
        <<interface>>
        +build(chunks: List~Chunk~) void
        +search(query: str, k: int) List~Tuple[Chunk, float]~
        +save(directory: Path) void
        +load(directory: Path) void
    }

    class BM25Index {
        -List~Chunk~ corpus_chunks
        -Dict~int, List[str]~ tokenized_corpus
        -Dict~str, float~ idf
        -float k1
        -float b
        -float avgdl
        +build(chunks: List~Chunk~) void
        +search(query: str, k: int) List~Tuple[Chunk, float]~
        +save(directory: Path) void
        +load(directory: Path) void
        -tokenize(text: str) List~str~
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

    class Retriever {
        -BaseIndex index
        +retrieve(query: str, k: int) List~MinimalSource~
        +retrieve_batch(questions: List~UnansweredQuestion~, k: int) StudentSearchResults
    }

    BaseIndex <|.. BM25Index
    IndexManager o-- BaseIndex
    IndexManager ..> ChunkerFactory : uses
    Retriever o-- BaseIndex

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
        -Retriever retriever
        -ContextAugmenter augmenter
        +generate_answer(query: str, k: int) MinimalAnswer
        +generate_dataset_answers(search_results_path: Path, save_dir: Path) StudentSearchResultsAndAnswer
        -call_model(prompt: str) str
    }

    AnswerGenerator o-- ContextAugmenter
    AnswerGenerator o-- Retriever

    %% =======================
    %% EVALUATION SUBSYSTEM
    %% =======================
    class RecallEvaluator {
        +compute_iou(src1: MinimalSource, src2: MinimalSource) float
        +evaluate_query(retrieved: List~MinimalSource~, ground_truth: List~MinimalSource~, k: int) float
        +evaluate_dataset(student_results_path: Path, dataset_path: Path) Dict~str, float~
    }

    %% =======================
    %% CLI CONTROLLER
    %% =======================
    class RAGCLI {
        -IndexManager index_manager
        -Retriever retriever
        -AnswerGenerator generator
        -RecallEvaluator evaluator
        +index(max_chunk_size: int = 2000) void
        +search(query: str, k: int = 10) void
        +search_dataset(dataset_path: str, k: int = 10, save_directory: str = "...") void
        +answer(query: str, k: int = 10) void
        +answer_dataset(student_search_results_path: str, save_directory: str = "...") void
        +evaluate(student_search_results_path: str, dataset_path: str) void
    }

    RAGCLI o-- IndexManager
    RAGCLI o-- Retriever
    RAGCLI o-- AnswerGenerator
    RAGCLI o-- RecallEvaluator
```

---

## 3. Sequence Diagrams

### 3.1 Pipeline 1: Corpus Indexing (`index`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as RAGCLI
    participant IM as IndexManager
    participant CF as ChunkerFactory
    participant Chunker as BaseChunker (Py/Md)
    participant Index as BM25Index
    participant FS as File System (data/processed)

    User->>CLI: index(max_chunk_size=2000)
    CLI->>IM: index_corpus(raw_dir, max_chunk_size)
    IM->>IM: discover_files("data/raw/vllm-0.10.1")
    
    loop For each file in raw corpus
        IM->>CF: get_chunker(file_path, max_chunk_size)
        CF-->>IM: return PythonCodeChunker or MarkdownChunker
        IM->>Chunker: chunk(file_path, file_content)
        Chunker-->>IM: List[Chunk] (each <= 2000 chars)
    end

    IM->>Index: build(all_chunks)
    Note over Index: Compute token frequencies, IDF, and document lengths
    Index->>FS: save(directory="data/processed")
    FS-->>IM: Persistence complete
    IM-->>CLI: Done (total chunks, elapsed time)
    CLI-->>User: "Ingestion complete! Indices saved under data/processed/"
```

---

### 3.2 Pipeline 2: Search & Retrieval (`search_dataset`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as RAGCLI
    participant Retriever as Retriever
    participant Index as BM25Index
    participant DTO as StudentSearchResults
    participant FS as File System

    User->>CLI: search_dataset(dataset_path, k=10, save_directory)
    CLI->>FS: read JSON (RagDataset)
    FS-->>CLI: raw question dataset
    CLI->>Retriever: retrieve_batch(questions, k=10)
    
    Retriever->>Index: load("data/processed") (if not in memory)
    
    loop For each question in dataset (with tqdm)
        Retriever->>Index: search(question.text, k=10)
        Index-->>Retriever: top_k_ranked_chunks
        Retriever->>Retriever: convert to List[MinimalSource]
        Note over Retriever: enforce max_length <= 2000 & verbatim relative paths
    end

    Retriever->>DTO: build StudentSearchResults(search_results, k=10)
    DTO-->>CLI: validated model
    CLI->>FS: write JSON to save_directory/dataset_name.json
    CLI-->>User: "Saved student_search_results to <save_directory>/<file>.json"
```

---

### 3.3 Pipeline 3: Answer Generation (`answer_dataset`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as RAGCLI
    participant Gen as AnswerGenerator
    participant Aug as ContextAugmenter
    participant LLM as Small_LLM_Model
    participant FS as File System

    User->>CLI: answer_dataset(student_search_results_path, save_directory)
    CLI->>FS: read StudentSearchResults JSON
    FS-->>CLI: parsed search results
    CLI->>Gen: generate_dataset_answers(search_results, save_dir)
    
    Gen->>LLM: initialize model ("Qwen/Qwen3-0.6B")
    
    loop For each search result (with tqdm)
        Gen->>Aug: format_context(retrieved_sources)
        Aug-->>Gen: context_str
        Gen->>Aug: build_prompt(question, context_str)
        Aug-->>Gen: final_prompt
        Gen->>LLM: encode(final_prompt) & generate tokens
        LLM-->>Gen: generated_text
        Gen->>Gen: extract & clean answer string
    end

    Gen->>FS: write StudentSearchResultsAndAnswer JSON
    Gen-->>CLI: processing complete
    CLI-->>User: "Saved student_search_results_and_answer to ..."
```

---

### 3.4 Pipeline 4: Self-Evaluation (`evaluate`)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CLI as RAGCLI
    participant Eval as RecallEvaluator
    participant FS as File System

    User->>CLI: evaluate(student_search_results_path, dataset_path)
    CLI->>FS: read student results and ground truth datasets
    FS-->>CLI: parsed JSONs
    CLI->>Eval: evaluate_dataset(student_results, ground_truth)
    
    loop For each question
        loop For each ground truth source
            Eval->>Eval: check matching file_path
            Eval->>Eval: compute IoU(first_char..last_char, gt_first..gt_last)
            Note over Eval: Intersection / Union >= 0.05 => Match found
        end
        Eval->>Eval: compute hit at k=1, 3, 5, 10
    end
    
    Eval-->>CLI: Dict[k, recall_score]
    CLI-->>User: Display Recall@1, Recall@3, Recall@5, Recall@10
```

---

## 4. Key Design Patterns & Engineering Highlights

| Pattern / Principle | Component | Rationale |
| :--- | :--- | :--- |
| **Strategy Pattern** | `BaseChunker` (`PythonCodeChunker`, `MarkdownChunker`) | Code and documentation require fundamentally different parsing mechanics (AST/structure vs. headers). |
| **Factory Pattern** | `ChunkerFactory` | Dynamically selects the appropriate chunker based on file extension (`.py`, `.md`, `.txt`). |
| **Data Transfer Object (DTO)** | `src.models` (`pydantic.BaseModel`) | Enforces schema validation, JSON serialization/deserialization, and prevents type divergence. |
| **Dependency Injection** | `AnswerGenerator`, `Retriever` | Decouples components for isolated unit testing with mocks. |
| **Repository / Inverted Index** | `BM25Index` | Persists token inverted indices and chunk metadata under `data/processed/` for sub-millisecond retrieval latency. |
| **Fail-Safe Robustness** | Error Handling across CLI | Degenerate cases (empty queries, missing paths, $k=0$, malformed JSON) return safe defaults without unhandled tracebacks. |
