# End-to-End Pipeline Performance & Latency Report

Measured across all six layers of the RAG system on the full **vLLM v0.10.1** corpus (**1,965 files**, **38 MB**, **25,122 chunks**) and **Qwen/Qwen3-0.6B** on CUDA (`cuda:0`). All timings below were measured directly with `time.perf_counter()`.

---

## Executive Summary (Subject Limits Check)

| Pipeline Stage | Subject Requirement | Measured Result | Margin |
| :--- | :--- | :--- | :--- |
| **Full Corpus Chunking + Indexing** | $\le 300\text{s}$ (5 min) | **~29s** (`2.09s` chunk + `1.41s` BM25 + `~25s` Vector GPU) | **10× faster** ✅ |
| **Incremental Re-Index (1 modified `.py`)** | Bonus 3 | **~0.09s–0.35s** (Chunk diff `12ms`, BM25 `~27ms`, Vector `~84ms`) | **Instant** ✅ |
| **Batch Retrieval (`search_dataset`, 200 Qs)** | $\le 90\text{s}$ | **~4.8s** (`~24 ms/query` Hybrid RRF) | **18× faster** ✅ |
| **Evaluation (`RecallEvaluator`, 100 Qs)** | — | **9.29 ms** (Docs) / **5.27 ms** (Code) | Sub-10ms ✅ |
| **Answer Generation (`Qwen3-0.6B`, `thinking=False`)** | — | **1.05s – 2.09s / query** (`~3.5 min` est. for 100 Qs) | **7.3× faster** than `thinking=True` ✅ |

---

## 1. Layer 1: Chunking & SHA-256 Diff Tracking (`ChunkManager`)

Corpus: `data/raw/vllm-0.10.1` (`1,965` supported files $\rightarrow$ `25,122` total chunks: `23,878` Python AST chunks + `1,244` Markdown/Text chunks).

### 1.1 Full vs. Warm vs. Incremental
| Scenario | Runtime | Notes |
| :--- | :---: | :--- |
| **Cold Full Chunk (`max_chunk_size=2000`)** | **2.087s** | Discovers 1,965 files, AST-parses `.py`, splits `.md`/`.txt`, writes `chunks.pkl` |
| **Warm Check (`0` changed files)** | **0.339s** | SHA-256 verification of all 1,965 files; `any_changes=False` skips re-chunking & disk writes |
| **Incremental (`1` modified `.py` in 200-file slice)** | **0.012s** | Detects exact `changed=1` and re-chunks only that single file |

### 1.2 `max_chunk_size` Variation (200-File Sample)
| `max_chunk_size` | Runtime | Chunks Extracted |
| :---: | :---: | :---: |
| `1000` chars | 0.133s | 2,744 chunks |
| `1500` chars | 0.129s | 2,202 chunks |
| `2000` chars *(default)* | **0.127s** | **1,972 chunks** |

---

## 2. Layer 2: Lexical Inverted Index (`BM25Index`)

State size on disk: **`28.3 MB`** (`data/processed/bm25_index.pkl`), `25,122` chunks, `50,823` unique vocabulary tokens.

### 2.1 Lifecycle & Incremental Updates
| Operation | Runtime | Notes |
| :--- | :---: | :--- |
| `build()` (`25,122` chunks) | **1.413s** | Code-aware regex tokenization + inverted postings + IDF calculation |
| `load()` (`28.3 MB` `.pkl`) | **0.388s** | Cold unpickle into RAM |
| Pickle serialize (`bm25_index.pkl`) | **0.170s** | Binary dump |
| Incremental `1` chunk (`remove` + `add`) | `14.30 ms` + `12.44 ms` | Recomputes IDF across vocab in $O(V)$ |
| Incremental `10` chunks (`remove` + `add`) | `12.17 ms` + `11.06 ms` | Constant IDF recomputation dominates (`~11–15 ms`) |
| Incremental `100` chunks (`remove` + `add`) | `15.52 ms` + `15.46 ms` | **~90× faster** than full `build()` |

### 2.2 Query Latency (`20` iterations each, `top_k=10`)
| Query Type | Avg Latency | p95 Latency | Hits Returned |
| :--- | :---: | :---: | :---: |
| Short (2 words: `"LoRA adapter"`) | **0.62 ms** | 0.66 ms | 10 |
| Medium (11 words: natural question) | **8.94 ms** | 9.19 ms | 10 |
| Nonsensical miss (`"zxqvbnm_nonexistent_token_999"`) | **0.97 ms** | 1.00 ms | 10 *(subword `_` / fallback matches)* |
| Empty query (`""`) | **0.00 ms** | 0.00 ms | 0 |
| `k=0` (`"LoRA adapter"`, `top_k=0`) | **0.62 ms** | 0.66 ms | 0 *(scores before slicing `[:0]`)* |

---

## 3. Layer 3: Semantic Vector Index (`VectorIndex`)

Model: `all-MiniLM-L6-v2` (384-D). State size on disk: **`57.5 MB`** (`data/processed/vector_index.pkl`), embedding matrix shape **`(25122, 384)`**.

### 3.1 Lifecycle & Batch Size Scaling (GPU, 1,000 Chunks)
| Operation / Batch Size | Runtime | Throughput / Notes |
| :--- | :---: | :--- |
| `VectorIndex.__init__()` (load model) | **1.358s** | Loads `all-MiniLM-L6-v2` weights |
| `load()` (`57.5 MB` `.pkl`) | **0.108s** | Loads `(25122, 384)` NumPy matrix + chunks |
| Encode 1,000 chunks (`batch_size=32`) | 2.110s | `474 chunks/s` |
| Encode 1,000 chunks (`batch_size=64`) | 0.969s | `1,032 chunks/s` (**2.18× faster**) |
| Encode 1,000 chunks (`batch_size=128`) *(current)* | **0.953s** | **`1,049 chunks/s`** (Sweet spot!) |
| Encode 1,000 chunks (`batch_size=256`) | 0.984s | Saturated GPU batch benefit |

### 3.2 Incremental Matrix Updates & Search Latency
| Operation | Runtime | Notes |
| :--- | :---: | :--- |
| Incremental `1` chunk (`remove` + `add`) | `27.00 ms` + `57.31 ms` | NumPy row slice + `np.vstack` + single-batch encode |
| Incremental `10` chunks (`remove` + `add`) | `18.38 ms` + `21.64 ms` | Matrix slice + batched encode |
| Incremental `100` chunks (`remove` + `add`) | `22.20 ms` + `144.38 ms` | **~150× faster** than full `25s` rebuild |
| Query (`short`, `top_k=10`) | **7.95 ms** *(p95: 8.79 ms)* | Query `.encode()` (~6 ms) + `@` dot product (<1 ms) |
| Query (`medium`, `top_k=10`) | **6.28 ms** *(p95: 7.76 ms)* | Consistent latency regardless of prompt words |
| Empty query (`""`) | **0.00 ms** | Early exit |
| `k=0` | **6.87 ms** | Encodes & multiplies before `[:0]` slice |

---

## 4. Layer 4: Hybrid Retrieval & Evaluation (`HybridRetriever` + `RecallEvaluator`)

* **`HybridRetriever.__init__` (warm `IndexManager.index_corpus` check):** **`1.529s`** (includes loading `SentenceTransformer` + SHA-256 check + loading both `.pkl` files).

### 4.1 `k` Variation (`50` Docs Queries)
| `k` (Fuses `max(k * 3, 20)` candidates) | Total (50 Qs) | Avg / Query | p95 | Max | Projected 200 Qs |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `k = 1` *(pool=20)* | 1.298s | **25.95 ms** | 50.43 ms | 66.64 ms | ~5.19s |
| `k = 5` *(pool=20)* | 1.179s | **23.57 ms** | 36.62 ms | 59.51 ms | ~4.71s |
| `k = 10` *(pool=30)* | 1.199s | **23.97 ms** | 33.54 ms | 68.34 ms | ~4.79s |
| `k = 20` *(pool=60)* | 1.244s | **24.87 ms** | 39.66 ms | 58.89 ms | ~4.97s |

*Latency stays completely flat at **~24 ms/query** across `k=1..20`.*

### 4.2 Edge Cases & Evaluator Speed
| Test | Runtime | Result |
| :--- | :---: | :--- |
| `HybridRetriever.retrieve("", 5)` | **0.40 ms** | `0` hits (safe) |
| `HybridRetriever.retrieve("zxqvbnm_12345_qq", 5)` | **22.00 ms** | `5` hits (semantic nearest neighbors, no crash) |
| `HybridRetriever.retrieve("LoRA", 0)` | **10.87 ms** | `0` hits (safe; adding early `if k <= 0: return []` drops to `0.00 ms`) |
| `RecallEvaluator.evaluate_dataset` (Docs, 100 Qs) | **9.29 ms** | `R@1: 0.490 \| R@3: 0.700 \| R@5: 0.760 \| R@10: 0.810` |
| `RecallEvaluator.evaluate_dataset` (Code, 99 Qs) | **5.27 ms** | `R@1: 0.303 \| R@3: 0.515 \| R@5: 0.636 \| R@10: 0.727` |

---

## 5. Layer 5: Context Augmentation & LLM Generation (`Qwen/Qwen3-0.6B`)

* **`QwenLLM()` Cold Load:** **`2.502s`** | **VRAM Allocated:** **`1,137.4 MB`** (`bfloat16`/`float16` on `cuda:0`).

### 5.1 `ContextAugmenter.format_context` (`k=10` retrieved chunks)
| `max_tokens` Budget | Runtime | Context Chars | Actual Context Tokens *(inc. headers)* |
| :---: | :---: | :---: | :---: |
| `1500` | 4.50 ms | 6,415 | 1,667 *(~167 tokens from `[i] path` headers)* |
| `3000` | 3.08 ms | 9,640 | 2,428 *(all 10 chunks fit)* |
| `4000` *(default)* | **2.71 ms** | 9,640 | 2,428 *(all 10 chunks fit)* |

### 5.2 Generation Variations (`AnswerGenerator` + `QwenLLM`, `do_sample=False`)
| Configuration | Runtime | Output Tokens | Answer Preview / Notes |
| :--- | :---: | :---: | :--- |
| `k = 3`, `enable_thinking=False` | 1.667s | 24 | ``"The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`."`` |
| `k = 5`, `enable_thinking=False` | 1.187s | 24 | Identical exact grounded answer |
| `k = 10`, `enable_thinking=False` | **1.053s** | 24 | Identical exact grounded answer |
| `k = 5`, **`enable_thinking=True`** | **8.650s** | **231** | **7.3× slower** (`1,039` chars; burns ~200+ tokens on internal thinking) |
| `answer_dataset` (`5` Qs, `k=10`, `retriever=None`) | **10.447s** (`2.089s/Q`) | — | Cached `42` files in `_seen_files`; **est. `~209s` (`~3.5 min`) for 100 Qs** |

---

## 6. Key Findings & Small Optimization Opportunities

1. **`enable_thinking=False` is mandatory for `answer_dataset` throughput:** Saves **~7.5s per question** (`1.19s` vs `8.65s`), cutting a 100-question run from ~14.4 minutes down to **~3.5 minutes**.
2. **`batch_size=128` in `VectorIndex` is optimal on GPU:** Doubles encoding throughput compared to `batch_size=32` (`1,049 chunks/s` vs `474 chunks/s`).
3. **Incremental Indexing (`Bonus 3`) delivers 90×–150× speedups:** Re-indexing `10` modified chunks takes **~23 ms** (BM25) and **~40 ms** (Vector) compared to rebuilding all `25,122` chunks.
4. **Minor cleanups spotted during testing:**
   * Guard `if top_k <= 0: return []` at the top of `BM25Index.search()`, `VectorIndex.search()`, and `HybridRetriever.retrieve()` so `k=0` skips scoring/thread-pool overhead (`10.87 ms` $\rightarrow$ `0.00 ms`).
   * In `HybridRetriever.retrieve()`, check `if not query:` before spawning `ThreadPoolExecutor`.
   * During `answer_dataset`, keeping `retriever=None` avoids loading `VectorIndex` + `all-MiniLM-L6-v2` into VRAM alongside `Qwen3-0.6B` (`1,137.4 MB`).
