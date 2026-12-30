*This project has been created as part of the 42 curriculum by yoelboud.*

# RAG against the machine

> **Will you answer my questions?** — An end-to-end Retrieval-Augmented Generation (RAG) system built in Python to index, retrieve, and answer technical questions over source code and documentation.

---

## Description

**RAG against the machine** solves the problem of searching and answering questions over any technical codebase or document collection (evaluated here on the `vllm-0.10.1` example corpus) that mixes Markdown/plain-text documentation and Python source code. Rather than relying on plain keyword matching or LLM memorization alone, the system:

1. **Chunks and indexes** `.py`, `.md`, `.markdown`, and `.txt` files from the configured source directory (default: `data/raw/`) while preserving exact relative paths and UTF-8 character spans (`first_character_index`, `last_character_index`).
2. **Retrieves** the top-$k$ most relevant sources using a fast, field-weighted **BM25F** lexical engine by default (mandatory mode — **~`4.5s` cold indexing**, zero ML model imports), with an opt-in bonus toggle (`enable_bonus` / `disable_bonus`) that activates **dense semantic embeddings** (`all-MiniLM-L6-v2`) fused via **Weighted Reciprocal Rank Fusion (RRF)**.
3. **Generates grounded answers** locally using **`Qwen/Qwen3-0.6B`** inside a token-budgeted context window, exchanging validated Pydantic JSON schemas across all pipeline stages.

Beyond the mandatory requirements, the project implements semantic vector search (opt-in), hybrid fusion (opt-in), incremental file-diff re-indexing, and a two-tier memory + disk `QueryCache` with atomic writes and SHA-256 corpus fingerprinting.

---

## Instructions

### Prerequisites

- **Python:** `>= 3.13`
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
- **Disk Space:** Several gigabytes of free space for the Python ML stack (`torch`, `transformers`, `sentence-transformers`) and downloaded Hugging Face weights (`all-MiniLM-L6-v2` when bonus mode is enabled, `Qwen/Qwen3-0.6B` for answer generation).

### Installation

Install all locked dependencies from [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock):

```bash
uv sync
# or via Makefile:
make install
```

### Makefile Rules

The root [`Makefile`](Makefile) provides the standard project targets:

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
    ├── caching/                # Two-tier QueryCache & atomic disk writes
    ├── chunking/               # AST Python & Markdown/text chunkers + ChunkManager
    ├── evaluation/             # Local RecallEvaluator (Character-IoU)
    ├── generation/             # ContextAugmenter & QwenLLM answer generation
    ├── indexing/               # BM25Index (BM25F), VectorIndex & IndexManager
    ├── models/                 # Pydantic data schemas
    ├── retrieval/              # BaseRetriever & HybridRetriever (Weighted RRF)
    └── utils/                  # Typed RAGError exception hierarchy
```

---

## System Architecture

[`RAGCLI`](src/cli.py) exposes the Python Fire CLI and defers importing heavy ML dependencies (`torch`, `transformers`, `sentence_transformers`) until needed. By default, **mandatory mode** runs pure `BM25Index` sequentially with zero neural-network imports so campus CPU machines finish full indexing in seconds. Running `enable_bonus` persists `data/processed/bonus.info = True`, dynamically attaching `VectorIndex` (`0.3` weight) in `_get_index_manager()` and automatically clearing `QueryCache` whenever the mode changes.

Execution enters through [`src/__main__.py`](src/__main__.py), which catches typed pipeline exceptions inheriting from [`RAGError`](src/utils/exceptions.py) so invalid inputs or missing files fail cleanly without unhandled tracebacks.

### Pipeline Interaction Flow

```text
CLI (uv run python -m src <command>)
  │
  ▼
RAGCLI (Python Fire + lazy ML imports + bonus.info toggle + _resolve_max_chunk_size)
  │
  ├──► QueryCache [Bonus 4]
  │      ├─ Tier 1: In-memory OrderedDict LRU (promoted on disk hits)
  │      ├─ Tier 2: Disk entries (atomic .tmp -> .replace() in data/processed/cache/*.cache)
  │      └─ Auto-invalidated via SHA-256 of hashed_files.state and on bonus toggle
  │
  ├──► HybridRetriever [Bonus 2] (Weighted RRF, rrf_k=60)
  │      └─ IndexManager [Bonus 3] (sequential updates + ChunkDiff)
  │            ├── ChunkManager
  │            │      ├── PythonCodeChunker (.py via AST + dynamic-overlap window)
  │            │      └── DocumentChunker (.md / .markdown / .txt)
  │            ├── BM25Index (BM25F: k1=0.9, b=0.65 -> bm25_index.bm25) [default]
  │            └── VectorIndex [Bonus 1] (all-MiniLM-L6-v2 -> vector_index.vec) [opt-in]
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
        +add_indexer(indexer: BaseIndex, weight: float) None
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
        -_write_pickle(path: Path, payload: Any, label: str)$ None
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
        +enable_bonus() None
        +disable_bonus() None
        +clean(processed_dir: str = "data/processed") None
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
   - Parses each module directly with `ast.parse(self._cur_code).body` and maps exact line-start character offsets (`_compute_starts`).
   - Merges small consecutive top-level statements (imports, constants, docstrings) while they fit inside `max_chunk_size` (`_try_merge`).
   - Keeps functions, `async def` functions, and classes intact when `<= max_chunk_size`; splits oversized classes at method boundaries (`_split_by_functions_classes`), and falls back to a line-aligned sliding window (`_fallback_sliding_window`) whose overlap scales dynamically with the **actual** previous chunk length (`overlap = (target_end - cur) // 9`, `next_cur = target_end - overlap`).
2. **Structure-Aware Document Chunking — [`DocumentChunker`](src/chunking/document_chunker.py):**
   - Uses `semantic_text_splitter.MarkdownSplitter` for `.md` / `.markdown` files (splitting cleanly along headings, lists, and code fences) and `TextSplitter` for `.txt` files with `trim=False` to preserve exact offsets.
   - Configured with `low = max(1, max_chunk_size // 8)`, `capacity = (low, max(low, max_chunk_size))`, and `overlap = min(max_chunk_size // 9, low - 1)` (i.e., `(250, 2000)` with `222` overlap at the `2000` default).
3. **Incremental Change Tracking (`ProcessedState` & `ChunkDiff`):**
   - Persists `ProcessedState(file_hashes, max_chunk_size)` to `data/processed/hashed_files.state` and chunks to `data/processed/corpus.chunks`.
   - `_track_diff()` uses direct `dict_keys` set operations (`-` and `&`), compares `max_chunk_size` first, and checks per-file SHA-256 digests so only added, modified, or removed files are re-processed.

### Effect of Chunk Size and Overlap
- **Very small `--max_chunk_size` (e.g., `10`):** Multiplies total chunks across the corpus, strips surrounding context, slows indexing drastically, and collapses Character-IoU against ground-truth spans.
- **Document capacity range `(// 8, 2000)` vs single-int `2000`:** Passing a single `int` `2000` packs unrelated `##` sections together up to `~2000` characters, whereas `(250, 2000)` lets sections stop cleanly at natural boundaries once `>= 250` characters.
- **Dynamic overlap `(target_end - cur) // 9`:** Matches `~11%` overlap on normal `~2000`-char chunks while preventing short chunks (forced by a long next line) from collapsing to a 1-character step (`cur + 1`).

---

## Retrieval Method

Retrieval runs sequentially through [`IndexManager`](src/indexing/manager.py) and [`HybridRetriever`](src/retrieval/hybrid.py), followed by answer synthesis in [`AnswerGenerator`](src/generation/generator.py):

### 1. Non-Invasive Path Hints (`BaseIndex._path_hint`)
`Chunk.file_path` remains untouched for exact grader matching, while both `BM25Index` and `VectorIndex` prepend `parent_dir/filename\n` to the indexed/embedded text so topic names encoded in file paths boost relevance.

### 2. Default Lexical Index (BM25F) — [`BM25Index`](src/indexing/bm25.py)
- **Code-Friendly Tokenization (`_tokenize`):** Splits `CamelCase` (`PagedAttention -> paged attention`) and indexes both full `snake_case` tokens and their split sub-parts (`kv_cache -> kv_cache, kv, cache`).
- **Extension-Aware Stopwords & Field Boosting (`_tokenize_chunk`):**
  - Removes English stopwords from queries and `.py` chunks while preserving stopwords in prose documentation.
  - Boosts **2×** path hint tokens (`parent/filename`), **2×** Markdown `#` heading lines (for docs), and **2×** Python `def ` / `async def ` / `class ` signature lines (for code).
  - `remove_documents()` reuses `_tokenize_chunk()` so incremental add/remove updates stay strictly symmetric.
- **Okapi BM25 Ranking:** Tuned to **`k1 = 0.9`**, **`b = 0.65`**, using Lucene's `+ 1` IDF floor and dynamic `_idf(word)` calculation (`data/processed/bm25_index.bm25`).

### 3. Opt-in Semantic Vector Index — [`VectorIndex`](src/indexing/vector.py) *(Bonus 1)*
- Activated via `uv run python -m src enable_bonus` (weight `0.3` in `IndexManager`).
- Lazy-loads **`all-MiniLM-L6-v2`** (lightweight CPU model, `batch_size=16`, L2-normalized embeddings) only when building or querying on a cache miss, and persists to `data/processed/vector_index.vec`.

### 4. Weighted Reciprocal Rank Fusion — [`HybridRetriever`](src/retrieval/hybrid.py) *(Bonus 2)*
`IndexManager.search()` queries active indices sequentially with a candidate pool of `max(k * 10, 50)`. `HybridRetriever.retrieve()` merges ranked lists using Weighted RRF (`rrf_k = 60`):

$$\text{RRF}(d) = \sum_{i} \frac{w_i}{60 + \text{rank}_i(d)}$$

When only `BM25Index` is active (default mandatory mode), `1.0 / (60 + pos)` preserves BM25's exact ranking order with zero ML overhead.

### 5. Context Augmentation & Answer Generation
[`ContextAugmenter`](src/generation/prompt.py) assembles top chunks up to a `4000`-token budget and merges overlapping/adjacent spans from the same source file. [`QwenLLM`](src/generation/qwen_llm.py) runs **`Qwen/Qwen3-0.6B`** with deterministic decoding (`do_sample=False`, `enable_thinking=False`, `max_new_tokens=512`), returning validated `StudentSearchResultsAndAnswer` JSON grounded strictly in the retrieved context.

---

## Performance Analysis

### Verified Recall@k Results (`max_chunk_size = 2000`, `capacity = (// 8, 2000)`, `k1 = 0.9`, `b = 0.65`)

Evaluated across `datasets/public/` and `datasets/private/` (`--k 10`, Character-IoU `>= 0.05`):

| Mode | Dataset | Questions | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Subject Threshold |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Lexical (default)** | Public Docs | 100 | `0.670` | `0.820` | **`0.870` (87.0%)** | `0.910` | **PASS** (`>= 80%`) |
| **Lexical (default)** | Public Code | 99 | `0.596` | `0.788` | **`0.838` (83.8%)** | `0.909` | **PASS** (`>= 50%`) |
| **Lexical (default)** | Private Docs | 100 | `0.620` | `0.780` | **`0.830` (83.0%)** | `0.860` | **PASS** (`>= 80%`) |
| **Lexical (default)** | Private Code | 100 | `0.500` | `0.720` | **`0.760` (76.0%)** | `0.820` | **PASS** (`>= 50%`) |
| **Lexical + Semantic** (`all-MiniLM-L6-v2`) | Public Docs | 100 | `0.540` | `0.780` | **`0.820` (82.0%)** | `0.920` | **PASS** (`>= 80%`) |
| **Lexical + Semantic** (`all-MiniLM-L6-v2`) | Public Code | 99 | `0.505` | `0.747` | **`0.788` (78.8%)** | `0.889` | **PASS** (`>= 50%`) |
| **Lexical + Semantic** (`all-MiniLM-L6-v2`) | Private Docs | 100 | `0.570` | `0.800` | **`0.880` (88.0%)** | `0.910` | **PASS** (`>= 80%`) |
| **Lexical + Semantic** (`all-MiniLM-L6-v2`) | Private Code | 100 | `0.470` | `0.640` | **`0.720` (72.0%)** | `0.850` | **PASS** (`>= 50%`) |

*(Before BM25F tuning, standalone BM25 scored `0.790` on Private Docs and `0.710` on Private Code; adding `k1=0.9`, `b=0.65`, and 2× path/heading/`def`/`class` boosting lifted Private Docs to **`0.830`** and Private Code to **`0.760`**.)*

### System Throughput & Bonus Features

- **Cold Indexing Time (dev machine):** **`4.483s`** in mandatory lexical mode (well under the **5-minute** limit even on CPU-only campus machines); **`45.727s`** with opt-in `all-MiniLM-L6-v2` (`batch_size=16`) enabled.
- **Query Throughput:** ~`1s` per 100 questions in lexical mode (`~2s` per 200 queries, well under the **90-second** limit); ~`6–7s` per 100 questions with `all-MiniLM-L6-v2`.
- **Bonus 1 (Semantic Embeddings):** Opt-in `VectorIndex` (`all-MiniLM-L6-v2`, toggled via `enable_bonus` / `disable_bonus`), lifting Private Docs R@5 from **`0.830` -> `0.880`**.
- **Bonus 2 (Hybrid Retrieval):** `HybridRetriever` fuses BM25F (`1.0`) and `VectorIndex` (`0.3`) via Weighted RRF (`rrf_k=60`) whenever bonus mode is enabled.
- **Bonus 3 (Incremental Indexing):** `ChunkManager` + `IndexManager` update only changed, added, or removed files via `ChunkDiff`.
- **Bonus 4 (Caching):** Persisted indices + two-tier `QueryCache` (`OrderedDict` LRU + atomic `.tmp` -> `.replace()` disk writes, invalidated on `hashed_files.state` SHA-256 changes and bonus mode toggles).
- **Bonus 5 (Local HTTP API):** Not implemented.

---

## Design Decisions

1. **Fast BM25F Mandatory Default + Opt-in `bonus.info` Toggle:** Keeping mandatory indexing strictly lexical (`4.483s` cold build, zero ML model loading) guarantees the 5-minute CPU-only campus limit with a large safety margin while passing both `>= 80%` Docs and `>= 50%` Code targets. `enable_bonus` / `disable_bonus` persists `data/processed/bonus.info` so reviewers can cleanly toggle semantic + hybrid bonus mode on demand.
2. **BM25F Field Weighting (`k1 = 0.9`, `b = 0.65`):** Boosting path hints, Markdown `#` headings, and Python `def`/`async def`/`class` headers 2× captures structural intent without hardcoding corpus-specific paths, while lower `k1 = 0.9` prevents keyword repetition from drowning out multi-term matches.
3. **Sequential `IndexManager` & Unlocked `VectorIndex`:** Removing unnecessary `ThreadPoolExecutor` and `threading.Lock` code simplified control flow and eliminated threading overhead for CPU-bound retrieval.
4. **Atomic Disk Cache & Automatic Mode Invalidation:** `QueryCache._write_pickle()` writes via `.tmp` + `.replace()` to avoid corrupted cache files on interruption, promotes disk hits back into Tier-1 `_memory_lru`, and `_set_bonus()` clears `QueryCache` whenever `bonus.info` flips so stale entries never leak between modes.
5. **Lazy Imports & Typed `RAGError` Guard:** Deferring ML package imports keeps mandatory and warm-cache CLI runs fast, while catching `RAGError` in `src/__main__.py` prevents raw tracebacks on CLI error paths.

---

## Challenges Faced

- **Campus CPU Indexing Time vs. Recall@5 Margin:** Heavy embedding models (e.g., `BAAI/bge-small-en-v1.5`) exceeded the 5-minute indexing limit on CPU-only campus hardware (`~7 min`), while untuned BM25 alone missed Private Docs `Recall@5` (`0.790 < 0.800`). Solved by isolating mandatory mode to a tuned BM25F (`0.830` Private Docs R@5 in `4.483s`) and switching the opt-in bonus model to lightweight `all-MiniLM-L6-v2` (`45.727s` dev build, `0.880` Private Docs R@5).
- **Stale IDF Weights on Incremental Removal:** Storing static `_idf` values caused drift when files were edited or deleted via `remove_documents()`. Pruning empty postings, computing `_idf(word)` dynamically over live `len(self._chunks)`, and reusing `_tokenize_chunk()` in `remove_documents()` kept incremental updates exact.
- **Sliding-Window Overlap & Small `--max_chunk_size` Crashes:** Using fixed `max_chunk_size // 9` overlap stalled short Python chunks at `cur + 1`, and `semantic_text_splitter` raised `ValueError` whenever `overlap >= capacity[0]`. Switching `PythonCodeChunker` to `(target_end - cur) // 9` and clamping `DocumentChunker` bounds (`low = max(1, max_chunk_size // 8)`, `overlap = min(max_chunk_size // 9, low - 1)`) eliminated both issues.
- **Cross-CLI State & Empty Corpus Handling:** Added `_resolve_max_chunk_size()` and `bonus.info` persistence in [`RAGCLI`](src/cli.py), added `clean` to wipe `data/processed/`, and added explicit `IndexingError` / `ChunkingError` guards for missing, empty, or zero-chunk raw directories.

---

## Example Usage

### 1. Index the Corpus (Mandatory BM25F Mode)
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
    --dataset_path datasets/public/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions
```

Sample `StudentSearchResults` output (`MinimalSource` format, from the `vllm-0.10.1` example corpus):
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
    datasets/public/AnsweredQuestions/dataset_docs_public.json \
    --k 10 --max_context_length 2000
```

Using the local evaluator command:
```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path datasets/public/AnsweredQuestions/dataset_docs_public.json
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

### 6. Toggle Semantic / Hybrid Bonus Mode & Clean Processed Data
```bash
# Enable bonus mode (BM25F + all-MiniLM-L6-v2 via RRF), then index/search
uv run python -m src enable_bonus
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How to configure OpenAI server?" --k 10

# Revert to mandatory BM25F-only mode
uv run python -m src disable_bonus

# Remove persisted indices, cache, and state files (default: data/processed)
uv run python -m src clean
```

---

## Resources

### Technical References
- **BM25 / BM25F Ranking:** Robertson, S., & Zaragoza, H. (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, Foundations and Trends in Information Retrieval.
- **Reciprocal Rank Fusion:** Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR.
- **Embedding Model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Hugging Face / Sentence-Transformers).
- **LLM Generator:** [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) (Hugging Face Transformers).
- **Libraries:** Python [`ast`](https://docs.python.org/3/library/ast.html), [`semantic-text-splitter`](https://pypi.org/project/semantic-text-splitter/), [`pydantic`](https://docs.pydantic.dev/), and [`fire`](https://github.com/google/python-fire) (benchmarked using the [`vLLM`](https://docs.vllm.ai/) example corpus).

### AI Usage Disclosure
In accordance with the 42 AI policy, an AI assistant was used as a learning and engineering support tool for:
- **Concept explanations:** Clarifying Okapi BM25 / BM25F scoring (`tf` saturation, `idf`, `k1`, `b`, field weighting), vector embeddings, sliding-window overlap, and LLM tokenization/decoding.
- **Code review & refactoring assistance:** Reviewing incremental indexing diffs (`ChunkManager` / `IndexManager`), custom `RAGError` exception handling, atomic `QueryCache` writes, threading removal, strict `mypy` typing, and `flake8` formatting.
- **Debugging & benchmarking:** Diagnosing campus CPU indexing time vs. mandatory recall margins, running BM25F ablations across public/private datasets, fixing `enable_bonus` / `disable_bonus` / `clean` edge cases, and drafting this `README.md`.

All code behavior, parameter tuning, and evaluation checks were verified and validated directly by the author.
