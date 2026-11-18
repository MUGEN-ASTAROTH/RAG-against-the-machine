# Chunking Progress & Next Goals

This document tracks the technical discoveries, architectural decisions, and current progress made on the **Chunking Subsystem** of the RAG pipeline, as well as the immediate roadmap.

---

## 1. What We Have Done

### A. Analysis of Project Requirements & Datasets
- **Ground-Truth Inspection**: Analyzed `data/datasets/AnsweredQuestions/dataset_code_public.json` and `dataset_docs_public.json`.
  - Code questions require searching `.py` files with exact character spans corresponding to AST functions, methods, and class constants.
  - Documentation questions target `.md` (97%) and `.txt` (3%) files structured around headers and sections.
- **Constraints & Edge Cases**:
  - Hard limit of `--max_chunk_size` (default 2000 chars); any chunk $> 2000$ characters causes the official moulinette to fail the entire run.
  - Evaluator checks character overlap using **IoU $\ge 0.05$** against the raw files, meaning character offsets must be 100% accurate without drift.
  - The entire corpus must be indexed in under **5 minutes**.

### B. Architectural & Library Decisions
- **Why Built-in `ast` over LangChain**:
  - LangChain splitters only return text slices without original character offsets; recovering offsets using `find()` causes fatal collisions with common keywords.
  - LangChain's Python splitter is a naive regex that strips decorators and cuts code arbitrarily.
  - Python's standard library `ast` is dependency-free, parses the entire vLLM repo in ~2 seconds, and gives exact AST node coordinates.
- **Why Built-in `ast` over Tree-sitter**:
  - Tree-sitter operates on byte offsets (which can diverge from character indices in the presence of non-ASCII characters).
  - Standard `ast` avoids native C-extension compilation hurdles in evaluation environments.

### C. Offset Calculation & Handling Decorators
- **$O(1)$ Offset Mapping**: Implemented precomputed `line_starts` lookup from `content.splitlines(keepends=True)` to convert any `(lineno, col_offset)` to an absolute character index in $O(1)$ time without scanning loops.
- **Decorator Preservation**: Accounted for Python AST's behavior where `node.lineno` starts at `def`/`class` rather than decorators. Implemented detection via `getattr(node, "decorator_list", None)` to capture leading decorators (e.g., `@property`, `@torch.inference_mode()`) starting from the `@` character.

### D. Class & Attribute Chunking Strategy
- **Universal `_emit_or_slice` Pattern**: Any block (function, method, class header) $\le \text{max\_size}$ is emitted as 1 chunk. If $> \text{max\_size}$, it is routed to the sliding-window slicer.
- **Preserving Class Attributes**: Classes $> 2000$ characters are broken down into:
  1. A unified **Class Header & Attributes chunk** (containing the class declaration, docstring, and all class variables for full semantic context and keyword retrieval).
  2. Individual **Method chunks** for each method in `class_node.body`.

### E. Code Base Updates
- Configured `.flake8` to exclude `.venv/`, `data/`, and `tester/`.
- Updated [src/chunking/base.py](src/chunking/base.py) with chunk size attributes.
- Implemented core offset calculation and AST parsing foundations in [src/chunking/python_chunker.py](src/chunking/python_chunker.py).

---

## 2. Immediate Next Goals

### Goal 1: Finalize `PythonCodeChunker`
- [ ] Connect `_split_by_functions_classes` to handle `ast.ClassDef`, `ast.FunctionDef`, `ast.AsyncFunctionDef`, and top-level module constants (`ast.Assign`, `ast.AnnAssign`).
- [ ] Implement `_sliding_window_slice` (line-aware or token-aware sliding window with 200-char overlap) for blocks exceeding `max_chunk_size`.
- [ ] Implement fallback for files with syntax errors (e.g. template files).

### Goal 2: Implement `MarkdownChunker`
- [ ] Build header-aware chunker (`#`, `##`, `###`) in [src/chunking/markdown_chunker.py](src/chunking/markdown_chunker.py).
- [ ] Preserve exact character offsets for markdown sections.
- [ ] Implement paragraph-based fallback slicing for sections $> 2000$ characters.

### Goal 3: Complete Factory & Unit Tests
- [ ] Verify [src/chunking/factory.py](src/chunking/factory.py) skips unsupported binaries and correctly routes `.py`, `.md`, and `.txt` files.
- [ ] Add unit tests in `tests/test_chunking.py` verifying that:
  - All chunk sizes are $\le \text{max\_chunk\_size}$.
  - Character offsets match `content[first:last]`.
  - IoU matches expected ground-truth snippets.

### Goal 4: Move to Stage 2 (BM25 Indexing & Retrieval)
- [ ] Implement `BM25Index` in `src/indexing/bm25.py` with persistence to `data/processed/`.
- [ ] Benchmark indexing time on `data/raw/vllm-0.10.1` to confirm $< 5$ minutes execution.
