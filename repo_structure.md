## Project Directory Structure

```text
RAG-against-the-machine/
├── data/
│   ├── raw/                               # Raw codebase to index (e.g. vllm-0.10.1)
│   ├── processed/                         # Persisted inverted index and chunk metadata
│   ├── datasets/
│   │   ├── AnsweredQuestions/             # Ground-truth evaluation datasets
│   │   │   ├── dataset_code_public.json
│   │   └── dataset_docs_public.json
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
│   ├── indexing/                          # Lexical indexing & persistence
│   │   ├── __init__.py
│   │   ├── base.py                        # BaseIndex interface
│   │   ├── bm25.py                        # BM25Okapi implementation
│   │   └── manager.py                     # IndexManager (corpus scanner & persistence)
│   ├── retrieval/                         # Top-k query matching & ranking
│   │   ├── __init__.py
│   │   └── retriever.py                   # Single & batch retriever
│   ├── generation/                        # Prompt augmentation & LLM answering
│   │   ├── __init__.py
│   │   ├── prompt.py                      # Prompt engineering templates
│   │   └── generator.py                   # AnswerGenerator utilizing llm_sdk
│   └── evaluation/                        # Evaluation metrics
│       ├── __init__.py
│       └── evaluator.py                   # IoU character overlap & Recall@k calculation
├── tests/                                 # Unit and integration test suite
│   ├── test_chunking.py
│   ├── test_indexing.py
│   ├── test_retrieval.py
│   └── test_models.py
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