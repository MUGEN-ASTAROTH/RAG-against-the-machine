## Project Directory Structure

```text
RAG-against-the-machine/
├── data/
│   ├── raw/                               # Raw codebase to index (e.g. vllm-0.10.1)
│   ├── processed/                         # Persisted inverted index, vectors, and metadata
│   │   ├── bm25_index.pkl                 # Persisted lexical index
│   │   ├── vector_index.npy               # [Bonus 1] Persisted dense vectors & embeddings
│   │   ├── manifest.json                  # [Bonus 3] Incremental file hashes & metadata
│   │   └── cache/                         # [Bonus 4] Persistent disk query cache
│   ├── datasets/
│   │   ├── AnsweredQuestions/             # Ground-truth evaluation datasets
│   │   │   ├── dataset_code_public.json
│   │   │   └── dataset_docs_public.json
│   │   └── UnansweredQuestions/           # Input queries for batch processing
│   │       ├── dataset_code_public.json
│   │       └── dataset_docs_public.json
│   └── output/                            # Execution outputs
│       ├── search_results/                # Outputs from search_dataset
│       └── search_results_and_answer/     # Outputs from answer_dataset
├── llm_sdk/                               # Provided local Hugging Face LLM wrapper
│   ├── __init__.py                        # Small_LLM_Model class
│   └── pyproject.toml
├── src/                                   # Core application package
│   ├── __init__.py
│   ├── __main__.py                        # Entrypoint for `uv run python -m src`
│   ├── cli.py                             # Python Fire CLI definition
│   ├── models/                            # Pydantic data transfer objects
│   │   ├── __init__.py
│   │   └── schemas.py                     # MinimalSource, StudentSearchResults, etc.
│   ├── chunking/                          # File parsing & document segmentation
│   │   ├── __init__.py
│   │   ├── base.py                        # BaseChunker abstract base class
│   │   ├── python_chunker.py              # AST & function-level code chunking
│   │   ├── markdown_chunker.py            # Header-aware markdown chunking
│   │   └── factory.py                     # ChunkerFactory
│   ├── indexing/                          # Lexical & Semantic indexing
│   │   ├── __init__.py
│   │   ├── base.py                        # BaseIndex interface
│   │   ├── bm25.py                        # [Mandatory] BM25Okapi implementation
│   │   ├── vector.py                      # [Bonus 1] Dense embedding index (all-MiniLM-L6-v2)
│   │   ├── manager.py                     # Corpus scanner & persistence
│   │   └── incremental.py                 # [Bonus 3] Change detector & incremental indexer
│   ├── retrieval/                         # Top-k query matching & ranking
│   │   ├── __init__.py
│   │   ├── base.py                        # BaseRetriever abstract interface
│   │   ├── retriever.py                   # [Mandatory] BM25 Lexical retriever
│   │   └── hybrid.py                      # [Bonus 2] Reciprocal Rank Fusion (RRF) retriever
│   ├── generation/                        # Prompt augmentation & LLM answering
│   │   ├── __init__.py
│   │   ├── prompt.py                      # Prompt engineering templates
│   │   └── generator.py                   # AnswerGenerator utilizing llm_sdk
│   ├── caching/                           # [Bonus 4] Query & Index caching subsystem
│   │   ├── __init__.py
│   │   └── cache.py                       # LRU in-memory + persistent disk cache
│   ├── api/                               # [Bonus 5] Local HTTP REST API
│   │   ├── __init__.py
│   │   ├── app.py                         # FastAPI application factory
│   │   └── routes.py                      # Endpoints: /v1/search, /v1/answer, /v1/health
│   └── evaluation/                        # Evaluation metrics
│       ├── __init__.py
│       └── evaluator.py                   # IoU character overlap & Recall@k calculation
├── tests/                                 # Unit and integration test suite
│   ├── test_chunking.py
│   ├── test_indexing.py
│   ├── test_retrieval.py
│   ├── test_models.py
│   ├── test_hybrid.py                     # [Bonus 1 & 2] Tests for dense & hybrid retrieval
│   ├── test_incremental.py                # [Bonus 3] Tests for incremental indexing
│   ├── test_caching.py                    # [Bonus 4] Tests for query caching
│   └── test_api.py                        # [Bonus 5] Tests for FastAPI endpoints
├── tester/                                # Official moulinette verification binaries
│   ├── README.md
│   └── moulinette/
│       ├── moulinette-fedora
│       └── moulinette-ubuntu
├── Makefile                               # Standard automation targets
├── pyproject.toml                         # Project configuration and dependencies
├── uv.lock                                # Locked dependency versions
└── README.md                              # Project documentation
```
