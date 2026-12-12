*This project has been created as part of the 42 curriculum by yoelboud.*

# RAG against the machine

> **Will you answer my questions?** — An end-to-end Retrieval-Augmented Generation (RAG) system built in Python to index, retrieve, and answer technical questions over source code and documentation.

---

## Description

**RAG against the machine** solves the problem of searching and answering questions over any technical codebase or document collection (evaluated here on the `vllm-0.10.1` example corpus) that mixes Markdown/plain-text documentation and Python source code. Rather than relying on plain keyword matching or LLM memorization alone, the system:

1. **Chunks and indexes** `.py`, `.md`, `.markdown`, and `.txt` files from the configured source directory (default: `data/raw/`) while preserving exact relative paths and UTF-8 character spans (`first_character_index`, `last_character_index`).
2. **Retrieves** the top-$k$ most relevant sources using a hybrid ranker that fuses a custom lexical **BM25** engine with **dense semantic embeddings** (`BAAI/bge-small-en-v1.5`) via **Weighted Reciprocal Rank Fusion (RRF)**.
3. **Generates grounded answers** locally using **`Qwen/Qwen3-0.6B`** inside a token-budgeted context window, exchanging validated Pydantic JSON schemas across all pipeline stages.

Beyond the mandatory requirements, the project implements semantic vector search, hybrid fusion, incremental file-diff re-indexing, and a two-tier memory + disk `QueryCache` with automatic corpus fingerprinting.

---

## Instructions

### Prerequisites

- **Python:** `>= 3.13`
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Disk Space:** Several gigabytes of free space for the Python ML stack (`torch`, `transformers`, `sentence-transformers`) and downloaded Hugging Face weights (`BAAI/bge-small-en-v1.5`, `Qwen/Qwen3-0.6B`).

### Installation

Install all locked dependencies from [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock):

```bash
uv sync
# or via Makefile:
make install
```

### Makefile Rules

The root [`Makefile`](Makefile) provides the required rules:

| Target | Purpose |
| :--- | :--- |
| `make install` | Install project dependencies with `uv sync` |
| `make run` | Run the CLI entry point (`uv run python -m src`) |
| `make debug` | Launch the CLI under Python's built-in debugger (`pdb`) |
| `make clean` | Remove `__pycache__`, `.mypy_cache`, `.pytest_cache`, and `*.pyc` artifacts |
| `make lint` | Run `uv run flake8 .` and strict `uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs` |

### Repository Structure

```text
.
├── .flake8
├── .gitignore
├── Makefile
├── pyproject.toml
├── uv.lock
├── README.md
└── src/                        # CLI & RAG pipeline (python -m src <command>)
    ├── __main__.py             # Entry point with RAGError guard
    ├── cli.py                  # Python Fire CLI commands
    ├── caching/                # Two-tier QueryCache & corpus fingerprinting
    ├── chunking/               # AST Python & Markdown/text chunkers + ChunkManager
    ├── evaluation/             # Local RecallEvaluator (Character-IoU)
    ├── generation/             # ContextAugmenter & QwenLLM answer generation
    ├── indexing/               # BM25Index, VectorIndex & IndexManager
    ├── models/                 # Pydantic data schemas
    ├── retrieval/              # BaseRetriever & HybridRetriever (Weighted RRF)
    └── utils/                  # Typed RAGError exception hierarchy
```

---

## System Architecture

[`RAGCLI`](src/cli.py) exposes the Python Fire CLI and defers importing heavy ML dependencies (`torch`, `transformers`, `sentence_transformers`) until actually needed. Execution enters through [`src/__main__.py`](src/__main__.py), which catches typed pipeline exceptions inheriting from [`RAGError`](src/utils/exceptions.py) so invalid inputs or missing files fail cleanly without unhandled tracebacks.

### Pipeline Interaction Flow

```text
CLI (uv run python -m src <command>)
  │
  ▼
RAGCLI (Python Fire + lazy ML imports + _resolve_max_chunk_size)
  │
  ├──► QueryCache [Bonus 4]
  │      ├─ Tier 1: In-memory OrderedDict LRU
  │      ├─ Tier 2: Disk entries (data/processed/cache/*.cache)
  │      └─ Auto-invalidated via SHA-256 of data/processed/hashed_files.state
  │
  ├──► HybridRetriever [Bonus 2] (Weighted RRF, rrf_k=60)
  │      └─ IndexManager [Bonus 3] (ThreadPoolExecutor + ChunkDiff)
  │            ├── ChunkManager
  │            │      ├── PythonCodeChunker (.py via AST + line window)
  │            │      └── DocumentChunker (.md / .markdown / .txt)
  │            ├── BM25Index (k1=1.2, b=0.75 -> data/processed/bm25_index.bm25)
  │            └── VectorIndex [Bonus 1] (BAAI/bge-small-en-v1.5 -> vector_index.vec)
  │
  ├──► AnswerGenerator
  │      ├── ContextAugmenter (4000-token budget, merges adjacent same-file spans)
  │      └── QwenLLM (Qwen/Qwen3-0.6B, greedy deterministic decoding)
  │
  └──► RecallEvaluator (Character-IoU >= 0.05 across Recall@1/3/5/10)
```

### UML Class Diagram

```mermaid
classDiagram
    direction TB

    %% =======================
    %% PYDANTIC DATA MODELS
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
        +List~AnsweredQuestion | UnansweredQuestion~ rag_questions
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
    %% EXCEPTIONS
    %% =======================
    class RAGError
    class ChunkingError
    class IndexingError
    class RetrievalError
    class GenerationError
    class EvaluationError
    class CacheError
    RAGError <|-- ChunkingError
    RAGError <|-- IndexingError
    RAGError <|-- RetrievalError
    RAGError <|-- GenerationError
    RAGError <|-- EvaluationError
    RAGError <|-- CacheError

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
        -_split_by_functions_classes(node: AST) List~Chunk~
        -_fallback_sliding_window(start: int, end: int) List~Chunk~
        -_try_merge(nodes: List~stmt~, chunks: List~Chunk~) int
    }
    class DocumentChunker {
        -_md_splitter: MarkdownSplitter
        -_txt_splitter: TextSplitter
        -_active_splitter: MarkdownSplitter | TextSplitter
        +chunk(file_path: Path) List~Chunk~
        -_set_splitter(file_path: Path) None
    }
    class ProcessedState {
        +dict~Path, Optional[str]~ file_hashes
        +int max_chunk_size
    }
    class ChunkDiff {
        +set~Path~ added_files
        +set~Path~ changed_files
        +set~Path~ removed_files
        +any_changes: bool
    }
    class ChunkManager {
        -Path _raw_dir
        -Path _processed_dir
        -int _max_chunk_size
        -dict~str, BaseChunker~ _supported_files
        -dict~Path, list[Chunk]~ _chunks
        -ProcessedState _cur_processed
        -ProcessedState _prev_processed
        +all_chunks: dict~int, Chunk~
        +run() ChunkDiff
        +save_processed_state() None
    }
    BaseChunker <|-- PythonCodeChunker
    BaseChunker <|-- DocumentChunker
    ChunkManager o-- BaseChunker
    ChunkManager ..> ProcessedState
    ChunkManager ..> ChunkDiff

    %% =======================
    %% INDEXING & RETRIEVAL
    %% =======================
    class RankedChunks {
        +list~tuple[float, Chunk]~ chunks
        +float weight
    }
    class BaseIndex {
        <<abstract>>
        #_path_hint(file_path: str | Path)$ str
        +chunks* dict~int, Chunk~
        +build(chunks)* None
        +search(query, top_k)* list~tuple[float, Chunk]~
        +add_documents(chunks)* None
        +remove_documents(chunks)* None
        +load()* bool
        +save()* None
    }
    class BM25Index {
        -float _k1
        -float _b
        -dict~int, Chunk~ _chunks
        -defaultdict _inverted_index
        -dict~int, int~ _doc_lengths
        -float _avgdl
        -int _total_tokens_len
        +search(query: str, top_k: int) list~tuple[float, Chunk]~
        -_tokenize(text: str, skip_stopwords: bool) list~str~
        -_tokenize_chunk(chunk: Chunk) list~str~
        -_idf(word: str) float
    }
    class VectorIndex {
        -str _model_name
        -Any _model
        -Lock _model_lock
        -Any _embeddings
        -dict~int, Chunk~ _chunks
        -list~int~ _chunk_ids
        -_get_model() Any
        +search(query: str, top_k: int) list~tuple[float, Chunk]~
    }
    class WeightedIndexer {
        +BaseIndex indexer
        +float weight
    }
    class IndexManager {
        -Path _raw_dir
        -Path _processed_dir
        -int _max_chunk_size
        -ChunkManager _chunker
        -list~WeightedIndexer~ _indexers
        -bool _loaded
        +index_corpus() None
        +search(query: str, top_k: int) list~RankedChunks~
        -_apply_diff(indexer: BaseIndex, diff: ChunkDiff) None
    }
    class BaseRetriever {
        <<abstract>>
        +retrieve(query: str, k: int)* list~Chunk~
    }
    class HybridRetriever {
        -IndexManager _indexmanager
        -int _rrf_k
        -float _weight
        +retrieve(query: str, k: int) list~Chunk~
        -_mapped_chunks(ranked_chunks)$ dict~int, Chunk~
    }
    BaseIndex <|-- BM25Index
    BaseIndex <|-- VectorIndex
    WeightedIndexer o-- BaseIndex
    IndexManager o-- WeightedIndexer
    IndexManager o-- ChunkManager
    IndexManager ..> RankedChunks
    BaseRetriever <|-- HybridRetriever
    HybridRetriever o-- IndexManager

    %% =======================
    %% CACHING, GENERATION, EVAL, CLI
    %% =======================
    class QueryCacheState {
        <<enumeration>>
        READY
        OUTOFDATE
    }
    class QueryCache {
        -OrderedDict _memory_lru
        -Path _cache_dir
        -int _max_size
        -Path _processed_state_file
        -QueryCacheState _state
        +get_query(query: str, k: int) Optional~list[Chunk]~
        +set_query(query: str, k: int, results: list[Chunk]) None
        +get_answer(query: str, k: int) Optional~str~
        +set_answer(query: str, k: int, answer: str) None
        +clear() None
        -_check_fingerprint() None
        -_make_key(namespace: str, query: str, k: int) str
    }
    class BaseLLM {
        <<abstract>>
        #_model
        #_tokenizer
        +answer(messages, enable_thinking: bool)* str
        +tokenize(text: str)* list~int~
    }
    class QwenLLM {
        +answer(messages, enable_thinking: bool) str
        +tokenize(text: str) list~int~
    }
    class ContextAugmenter {
        -int _max_tokens
        +format_context(sources, tokenizer) str
        +build_messages(query: str, context: str) list~dict[str, str]~
    }
    class AnswerGenerator {
        -BaseLLM _llm
        -Optional~BaseRetriever~ _retriever
        -ContextAugmenter _augmenter
        -dict~Path, str~ _seen_files
        +generate_answer(query, k: int) MinimalAnswer
        -_build_chunks(minimal_sources) list~Chunk~
    }
    class RecallEvaluator {
        +compute_iou(src1, src2) float
        +evaluate_query(retrieved, ground_truth, k: int, iou_threshold: float) float
        +evaluate_dataset(student_results_path: Path, dataset_path: Path) dict~str, float~
    }
    class RAGCLI {
        -Optional~IndexManager~ _index_manager
        -Optional~BaseRetriever~ _retriever
        -Optional~BaseLLM~ _llm
        -Optional~AnswerGenerator~ _generator
        -Optional~RecallEvaluator~ _evaluator
        -Optional~QueryCache~ _cashe
        -Optional~int~ _max_chunk_size
        +index(max_chunk_size: int = 2000, raw_dir: str = "data/raw") None
        +search(query: str, k: int = 10) None
        +search_dataset(dataset_path: str, k: int = 10, save_directory: str) None
        +answer(query: str, k: int = 5) None
        +answer_dataset(student_search_results_path: str, save_directory: str) None
        +evaluate(student_search_results_path: str, dataset_path: str) None
    }

    QueryCache --> QueryCacheState
    BaseLLM <|-- QwenLLM
    AnswerGenerator o-- BaseLLM
    AnswerGenerator o-- ContextAugmenter
    AnswerGenerator o-- BaseRetriever
    RAGCLI o-- IndexManager
    RAGCLI o-- BaseRetriever
    RAGCLI o-- AnswerGenerator
    RAGCLI o-- RecallEvaluator
    RAGCLI o-- QueryCache
```

---

## Chunking Strategy

[`ChunkManager`](src/chunking/manager.py) discovers supported files in the target raw directory (`.py`, `.md`, `.markdown`, `.txt`; default `data/raw/`) — raising [`ChunkingError`](src/utils/exceptions.py) if the directory is missing, empty, or produces zero chunks — and enforces `1 <= max_chunk_size <= 2000` (default `2000`, matching `moulinette`'s `max_context_length = 2000` limit). Every chunk records exact UTF-8 character indices (`first_character_index`, `last_character_index`) and its verbatim `file_path`.

1. **AST-Aware Python Chunking — [`PythonCodeChunker`](src/chunking/python_chunker.py):**
   - Parses each module with `ast.parse()` and maps exact line-start offsets (`_compute_starts`).
   - Merges small consecutive top-level statements (imports, constants, docstrings) while they fit inside `max_chunk_size` (`_try_merge`).
   - Keeps functions, `async def` functions, and classes intact when `<= max_chunk_size`; splits oversized classes at method boundaries (`_split_by_functions_classes`), and falls back to a line-aligned sliding window (`_fallback_sliding_window`, overlap `max_chunk_size // 9`) for oversized functions or files with syntax errors.
2. **Structure-Aware Document Chunking — [`DocumentChunker`](src/chunking/document_chunker.py):**
   - Uses `semantic_text_splitter.MarkdownSplitter` for `.md` / `.markdown` files (splitting cleanly along headings, lists, and code fences) and `TextSplitter` for `.txt` files.
   - Configured with `low = max(1, max_chunk_size // 8)`, `capacity = (low, max(low, max_chunk_size))`, and `overlap = min(max_chunk_size // 9, low - 1)` (i.e., `(250, 2000)` with `222` overlap at the `2000` default).
3. **Incremental Change Tracking (`ProcessedState` & `ChunkDiff`):**
   - Persists `ProcessedState(file_hashes, max_chunk_size)` to `data/processed/hashed_files.state` and chunks to `data/processed/corpus.chunks`.
   - `_track_diff()` compares `max_chunk_size` first (triggering re-chunking if `--max_chunk_size` changed) and then checks per-file SHA-256 digests so only added, modified, or removed files are re-processed.

### Effect of Chunk Size and Lower Capacity Bounds
- **Very small `--max_chunk_size` (e.g., `10`):** Multiplies total chunks across the corpus, strips surrounding context, slows indexing drastically, and collapses Character-IoU against ground-truth spans.
- **Smaller vs. Default `--max_chunk_size` (`1000` vs `2000`):** Splits mid-sized Python functions and increases chunk counts, whereas `2000` keeps complete AST definitions intact while obeying the `2000`-character evaluator ceiling.
- **Document capacity range `(// 8, 2000)` vs single-int `2000`:** Passing a single `int` `2000` packs unrelated `##` sections together up to `~2000` characters (`0.830` Docs R@5), whereas `(250, 2000)` lets sections stop cleanly at natural boundaries once `>= 250` characters (`0.890` Docs R@5).

---

## Retrieval Method

Retrieval runs through [`IndexManager`](src/indexing/manager.py) and [`HybridRetriever`](src/retrieval/hybrid.py), followed by answer synthesis in [`AnswerGenerator`](src/generation/generator.py):

### 1. Non-Invasive Path Hints (`BaseIndex._path_hint`)
`Chunk.file_path` remains untouched for exact grader matching, while both `BM25Index` and `VectorIndex` prepend `parent_dir/filename\n` to the indexed/embedded text so topic names encoded in file paths boost relevance.

### 2. Custom Lexical Index — [`BM25Index`](src/indexing/bm25.py)
- **Code-Friendly Tokenization (`_tokenize`):** Splits `CamelCase` (`PagedAttention -> paged attention`) and indexes both full `snake_case` tokens and their split sub-parts (`kv_cache -> kv_cache, kv, cache`).
- **Extension-Aware Stopwords (`_tokenize_chunk`):** Removes English stopwords from queries and `.py` chunks while preserving stopwords in prose documentation.
- **Okapi BM25 Ranking:** Tuned to **`k1 = 1.2`**, **`b = 0.75`**, using Lucene's `+ 1` IDF floor and dynamic `_idf(word)` calculation so incremental `add_documents()` / `remove_documents()` updates never leave stale IDF values (`data/processed/bm25_index.bm25`).

### 3. Semantic Vector Index — [`VectorIndex`](src/indexing/vector.py) *(Bonus 1)*
- Lazy-loads **`BAAI/bge-small-en-v1.5`** (`384`-dim embeddings, `512`-token context window) under a thread lock only when building or querying on a cache miss.
- L2-normalizes embeddings in batches of `128` for fast cosine similarity (`self._embeddings @ query_emb`) and prepends the BGE retrieval instruction `"Represent this sentence for searching relevant passages: "` to queries (`data/processed/vector_index.vec`).

### 4. Weighted Reciprocal Rank Fusion — [`HybridRetriever`](src/retrieval/hybrid.py) *(Bonus 2)*
`IndexManager.search()` queries `BM25Index` and `VectorIndex` concurrently (`ThreadPoolExecutor`) with a candidate pool of `max(k * 10, 50)`. `HybridRetriever.retrieve()` merges both ranked lists via Weighted RRF (`rrf_k = 60`, `weight_bm25 = 1.0`, `weight_vector = 0.30`):

$$\text{RRF}(d) = \sum_{i \in \{\text{BM25}, \text{Vector}\}} \frac{w_i}{60 + \text{rank}_i(d)}$$

### 5. Context Augmentation & Answer Generation
[`ContextAugmenter`](src/generation/prompt.py) assembles top chunks up to a `4000`-token budget and merges overlapping/adjacent spans from the same source file. [`QwenLLM`](src/generation/qwen_llm.py) runs **`Qwen/Qwen3-0.6B`** with deterministic decoding (`do_sample=False`, `enable_thinking=False`, `max_new_tokens=512`), returning validated `StudentSearchResultsAndAnswer` JSON grounded strictly in the retrieved context.

---

## Performance Analysis

### Recall@k on Public Datasets

Measured with `moulinette-ubuntu` (`--k 10 --max_context_length 2000`, Character-IoU `>= 0.05`) using the current configuration (`max_chunk_size = 2000`, `capacity = (// 8, 2000)`, `k1 = 1.2`, `b = 0.75`, RRF `1.0 / 0.30`):

| Dataset | Questions | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Subject Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Public Docs** | 100 | `0.650` (65.0%) | `0.820` (82.0%) | **`0.890` (89.0%)** | `0.920` (92.0%) | **PASS** (`>= 80%`) |
| **Public Code** | 99 | `0.545` (54.5%) | `0.778` (77.8%) | **`0.838` (83.8%)** | `0.859` (85.9%) | **PASS** (`>= 50%`) |

### Document Splitter Capacity Ablation (`max_chunk_size = 2000`)

| `DocumentChunker` `capacity` | Public Docs `R@1 / R@3 / R@5 / R@10` | Public Code `R@1 / R@3 / R@5 / R@10` | Vector Batches |
| :--- | :---: | :---: | :---: |
| `2000` (single `int`) | `0.640 / 0.800 / 0.830 / 0.900` | `0.556 / 0.798 / 0.848 / 0.869` | `194` |
| `(// 3, 2000)` (`666..2000`) | `0.620 / 0.790 / 0.870 / 0.900` | **`0.556 / 0.798 / 0.848 / 0.869`** | `197` |
| `(// 4, 2000)` (`500..2000`) | `0.650 / 0.820 / 0.880 / 0.910` | `0.556 / 0.788 / 0.838 / 0.869` | `198` |
| **`(// 8, 2000)` (`250..2000`)** | **`0.650 / 0.820 / 0.890 / 0.920`** | `0.545 / 0.778 / 0.838 / 0.859` | `209` |

### System Throughput & Bonus Results

- **Indexing & Query Speed:** Cold indexing on the full corpus finishes in **`1m36.2s`** (well within the **5-minute** limit), and batch retrieval runs in ~`7–8s` per ~100 queries (well within the **90-second** limit for 200 queries).
- **Bonus 1 (Semantic Embeddings):** Upgrading from `all-MiniLM-L6-v2` (256-token truncation; `59.0%` Docs / `39.4%` Code R@5) to `BAAI/bge-small-en-v1.5` (512-token window + query prefix + `_path_hint`) raised standalone semantic R@5 to **`71.0%` Docs** and **`68.7%` Code**.
- **Bonus 2 (Hybrid Retrieval):** Moving from equal `(1.0, 1.0)` RRF (`76.0%` Docs / `63.6%` Code on initial baseline) to lexical-heavy **`(1.0, 0.30)`** combined with BM25 tuning lifted Public Docs R@5 to **`89.0%`** and Public Code R@5 to **`83.8%`**.
- **Bonus 3 (Incremental Indexing):** `ChunkManager` + `IndexManager` apply only `ChunkDiff` updates (`remove_documents` / `add_documents`) when source files change.
- **Bonus 4 (Caching):** Persisted indices + `QueryCache` (`OrderedDict` LRU + `data/processed/cache/*.cache`, invalidated via `fingerprint.state`) combined with lazy ML imports cut repeated CLI latency from **`10.635s` -> `0.213s`** (`search`), **`13.644s` -> `0.195s`** (`search_dataset`, 100 Docs queries), and **`13.205s` -> `0.153s`** (`answer`).
- **Bonus 5 (Local HTTP API):** Not implemented.

---

## Design Decisions

1. **Lexical-Dominant RRF (`1.0` BM25 vs `0.30` Vector):** Source-code questions frequently quote exact flags, classes, and `snake_case` APIs where BM25 excels. Giving vectors a `0.30` weight rescues paraphrased doc questions without allowing weak cosine similarities to crowd out exact identifier hits.
2. **BM25 Saturation `k1 = 1.2`:** Lowering `k1` from `1.5` to `1.2` saturates term frequency sooner so files repeating one keyword excessively do not outrank chunks matching multiple distinct query terms.
3. **`DocumentChunker` Range `(max_chunk_size // 8, max_chunk_size)`:** Letting `MarkdownSplitter` stop at heading/paragraph breaks once a chunk reaches `250` chars prevents unrelated `##` sections from being packed together into `~2000`-char chunks (`+6.0` points Public Docs R@5 over single-int `2000`).
4. **Content-Hashed Cache Fingerprinting:** Hashing the bytes of `hashed_files.state` (`SHA-256` -> `fingerprint.state`) instead of file modification time avoids invalidating cached queries when `index_corpus()` runs with no changes.
5. **Lazy Imports & Typed `RAGError` Guard:** Deferring ML package imports keeps warm cache hits sub-second (~`0.15–0.21s`), while wrapping pipeline errors in `RAGError` subclasses prevents raw tracebacks on CLI error paths.

---

## Challenges Faced

- **Lexical vs. Semantic Mismatch:** Dense embeddings alone missed verbatim identifiers in Python code, while raw keyword search missed paraphrased documentation questions. Resolved via `CamelCase`/`snake_case` splitting in `BM25Index`, `_path_hint`, and weighted RRF `(1.0, 0.30)`.
- **Embedding Context Truncation:** `all-MiniLM-L6-v2` truncated chunks beyond 256 tokens, dropping the bottom half of `2000`-character Python functions. Switching to `BAAI/bge-small-en-v1.5` (`512` tokens) restored full-chunk visibility while remaining fast on CPU.
- **Stale IDF Weights on Incremental Removal:** Storing static `_idf` values caused drift when files were edited or deleted via `remove_documents()`. Pruning empty postings and computing `_idf(word)` dynamically from live `len(self._chunks)` kept incremental updates exact.
- **Small `--max_chunk_size` Splitter Crash & CLI Sync:** `semantic_text_splitter` raises `ValueError` whenever `overlap >= capacity[0]` (e.g., `max_chunk_size <= 18` with `// 8` and `// 9`). Clamping `low = max(1, max_chunk_size // 8)` and `overlap = min(max_chunk_size // 9, low - 1)` prevents crashes at any chunk size, while `_resolve_max_chunk_size()` keeps `search` aligned with the indexed `ProcessedState.max_chunk_size`.
- **Empty / Missing Corpus & Degenerate Inputs:** Added explicit guards in [`RAGCLI.index`](src/cli.py) and [`ChunkManager`](src/chunking/manager.py) to raise `IndexingError`/`ChunkingError` when no data exists, plus guards in CLI/cache for empty queries, `k=0`, missing JSON files, and empty results.

---

## Example Usage

### 1. Index the Corpus
```bash
uv run python -m src index --max_chunk_size 2000
```

### 2. Search a Single Query
```bash
uv run python -m src search "How to configure OpenAI server?" --k 10
```

### 3. Batch Search a Dataset
Always scope `--save_directory` by dataset (`UnansweredQuestions` or `AnsweredQuestions`) so public files with identical names do not overwrite one another:

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions
```

Sample `StudentSearchResults` output (`MinimalSource` format):
```json
{
  "search_results": [
    {
      "question_id": "q1",
      "question": "How to configure OpenAI server?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md",
          "first_character_index": 9867,
          "last_character_index": 10100
        }
      ]
    }
  ],
  "k": 10
}
```

### 4. Evaluate Recall@k
Using the official `moulinette` binary:
```bash
./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000
```

Using the local evaluator command:
```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### 5. Generate Grounded Answers
```bash
# Single question
uv run python -m src answer "How to configure OpenAI server?" --k 10

# Full dataset from saved search results
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

---

## Resources

### Technical References
- **BM25 Ranking:** Robertson, S., & Zaragoza, H. (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in Information Retrieval.
- **Reciprocal Rank Fusion:** Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR.
- **Embedding Model:** [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (Hugging Face / Sentence-Transformers).
- **LLM Generator:** [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) (Hugging Face Transformers).
- **Libraries:** Python [`ast`](https://docs.python.org/3/library/ast.html), [`semantic-text-splitter`](https://pypi.org/project/semantic-text-splitter/), [`pydantic`](https://docs.pydantic.dev/), and [`fire`](https://github.com/google/python-fire) (benchmarked using the [`vLLM`](https://docs.vllm.ai/) example corpus).

### AI Usage Disclosure
In accordance with the 42 AI policy, an AI assistant was used as a learning and engineering support tool for:
- **Concept explanations:** Clarifying Okapi BM25 mathematics (`tf` saturation, `idf`, `k1`, `b`), vector embeddings, and LLM tokenization/decoding behavior.
- **Code review & refactoring assistance:** Reviewing incremental indexing diffs (`ChunkManager` / `IndexManager`), custom `RAGError` exception handling, UTF-8 encoding compatibility, strict `mypy` typing, and `flake8` formatting.
- **Debugging & documentation:** Analyzing latency bottlenecks (lazy imports, `QueryCache` fingerprinting), inspecting splitter edge cases, and helping structure this `README.md`.
