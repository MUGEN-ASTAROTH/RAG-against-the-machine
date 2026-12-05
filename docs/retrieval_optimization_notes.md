# Retrieval Optimization & Benchmark Notes

This document records the measured Recall@k ablation experiments run against the public `AnsweredQuestions` datasets (**100 Docs** questions and **99 Code** questions, evaluated with strict **Character-IoU $\ge 0.05$**) and explains the three upgrades that pushed Hybrid Retrieval from **76.0% $\rightarrow$ 86.0%** on Docs and **63.6% $\rightarrow$ 82.8%** on Code.

---

## 1. Baseline Diagnosis (Why Initial Hybrid Scored 76.0% on Docs)

Initial baseline (`BM25Index` content-only + `VectorIndex` `all-MiniLM-L6-v2` content-only + equal `1.0 / 1.0` RRF weights) produced:

| Engine | Docs R@1 | Docs R@3 | **Docs R@5** *(Req $\ge 80\%$)* | Docs R@10 | Code R@5 *(Req $\ge 50\%$)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25Index` (content only) | 55.0% | 73.0% | 78.0% | 86.0% | 65.7% |
| `VectorIndex` (`all-MiniLM-L6-v2`) | 36.0% | 46.0% | 59.0% | 64.0% | 39.4% |
| **Hybrid RRF (1.0 / 1.0)** | 49.0% | 70.0% | **76.0%** ❌ | 81.0% | **63.6%** ✅ |

### Root Causes Identified:
1. **Missing `file_path` context:** Of the 22 missed Docs questions at R@5, **14 out of 22 (64%)** already matched the right file in Top-5 or Top-10, and many queries referenced topic names sitting in the file path (`docs/usage/metrics.md`, `docs/models/pooling_models.md`) rather than repeated inside every sub-chunk.
2. **Stopword dilution:** Common query words (`what`, `does`, `how`, `is`, `the`, `in`, `for`, `to`) added noisy score ties in shorter chunks.
3. **256-token truncation in `all-MiniLM-L6-v2`:** Our chunkers produce chunks up to **2,000 characters** (~500–650 tokens), whereas `all-MiniLM-L6-v2` truncates after **256 wordpiece tokens** (~950 chars)—silently dropping the second half of long chunks!
4. **Unweighted RRF (`1.0 / 1.0`):** Because `VectorIndex` (`59.0%`) lagged behind `BM25Index` (`78.0%`), equal voting let weaker vector ranks displace strong Rank #4/#5 BM25 hits.

---

## 2. The 3 Upgrades & Why Each Works

### Upgrade 1: Clean `file_path` + Stopword Filtering in `BM25Index`
* **Clean relative path:** Strip the static corpus prefix (`data/raw/vllm-0.10.1/`) before prepending `file_path` to indexed text:
  ```python
  parts = file_path.split("vllm-0.10.1/", 1)
  clean_path = parts[1] if len(parts) == 2 else file_path
  ```
  *Why strip the prefix?* Otherwise `"data"`, `"raw"`, `"vllm"`, `"0"`, `"10"`, `"1"` appear in 100% of chunks and waste tokens/lengths.
* **English stopword removal** in `_tokenize` (`a, an, and, are, as, at, be, by, can, do, does, for, from, how, in, is, it, of, on, or, that, the, this, to, what, when, where, which, who, why, with`): prevents high-frequency natural-language glue words from nudging noisy chunks upward.
* **Measured impact on BM25 alone:**
  * Docs R@1: `55.0%` $\rightarrow$ **`62.0%`** (+7.0%), Docs R@5: `78.0%` $\rightarrow$ **`82.0%`** (+4.0%), Docs R@10: **`88.0%`**
  * Code R@1: `39.4%` $\rightarrow$ **`48.5%`** (+9.1%), Code R@5: `65.7%` $\rightarrow$ **`77.8%`** (+12.1%), Code R@10: **`85.9%`**

### Upgrade 2: Upgrade `VectorIndex` to `BAAI/bge-small-en-v1.5` + Clean `file_path`
* **512-token context window (vs 256):** Reads full `2,000`-char chunks without truncating the second half (keeps the same `384`-dimensional output size and small footprint at 33M params / 133 MB).
* **Prepend clean `file_path`** to each chunk's text before encoding, and prefix queries with BGE's retrieval prompt:
  `"Represent this sentence for searching relevant passages: {query}"`
* **Measured impact on Vector alone:**
  * Docs R@5: `59.0%` $\rightarrow$ **`71.0%`** (**+12.0%**)
  * Code R@5: `39.4%` $\rightarrow$ **`68.7%`** (**+29.3%**, passing the 50% bar by itself!)
* **Encode time (`25,122` chunks on GPU):** **97.46s** including model download (~86s encode, well inside the 5-minute indexing budget).

### Upgrade 3: Weighted Reciprocal Rank Fusion (`weights = [1.0, 0.3]`) in `HybridRetriever`
* Instead of equal `1.0 / 1.0` voting, give per-indexer weights (`BM25 = 1.0`, `Vector = 0.3`):
  $$\text{RRF}(d) = \frac{1.0}{60 + \text{rank}_{\text{bm25}}(d)} + \frac{0.3}{60 + \text{rank}_{\text{vec}}(d)}$$
* **Why `0.3` works so well:** Exact lexical matches stay at the top, while chunks found by **both** engines get a decisive tie-breaking boost, and strong semantic matches (`Rank #1–#3` in BGE) can still elevate paraphrased docs hits!

---

## 3. Full Ablation Comparison Table

### Docs Dataset (`100` Questions — Pass Threshold: **R@5 $\ge 80.0\%$**)

| Configuration | R@1 | R@3 | **R@5** | R@10 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline `BM25` | 55.0% | 73.0% | 78.0% | 86.0% |
| Baseline `Vector (all-MiniLM-L6-v2)` | 36.0% | 46.0% | 59.0% | 64.0% |
| Baseline `Hybrid (1.0, 1.0)` *(moulinette)* | 49.0% | 70.0% | 76.0% | 81.0% |
| `BM25 (+clean fp)` | 57.0% | 77.0% | 80.0% | 85.0% |
| `BM25 (+clean fp + stopwords)` | 62.0% | 76.0% | **82.0%** | 88.0% |
| `Hybrid BM25+MiniLM (1.0, 0.2)` | 58.0% | 72.0% | **81.0%** | 86.0% |
| `BGE-small (+clean fp)` alone | 49.0% | 66.0% | 71.0% | 76.0% |
| `Hybrid BGE+BM25 (1.0, 0.5)` | 63.0% | **79.0%** | 83.0% | **89.0%** |
| `Hybrid BGE+BM25 (1.0, 0.4)` | **64.0%** | 78.0% | 84.0% | **89.0%** |
| **`Hybrid BGE+BM25 (1.0, 0.3)`** | **64.0%** | 77.0% | **86.0%** | **89.0%** |

### Code Dataset (`99` Questions — Pass Threshold: **R@5 $\ge 50.0\%$**)

| Configuration | R@1 | R@3 | **R@5** | R@10 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline `BM25` | 39.4% | 56.6% | 65.7% | 70.7% |
| Baseline `Vector (all-MiniLM-L6-v2)` | 23.2% | 35.4% | 39.4% | 50.5% |
| Baseline `Hybrid (1.0, 1.0)` *(moulinette)* | 30.3% | 51.5% | 63.6% | 72.7% |
| `BM25 (+clean fp)` | 45.5% | 70.7% | 77.8% | 81.8% |
| `BM25 (+clean fp + stopwords)` | 48.5% | 70.7% | 77.8% | **85.9%** |
| `Hybrid BM25+MiniLM (1.0, 0.2)` | 39.4% | 64.6% | 74.7% | 84.8% |
| `BGE-small (+clean fp)` alone | 38.4% | 60.6% | 68.7% | 78.8% |
| `Hybrid BGE+BM25 (1.0, 0.5)` | 53.5% | 72.7% | 81.8% | 84.8% |
| `Hybrid BGE+BM25 (1.0, 0.4)` | **55.6%** | **73.7%** | 81.8% | 84.8% |
| **`Hybrid BGE+BM25 (1.0, 0.3)`** | **55.6%** | 72.7% | **82.8%** | 84.8% |

---

## 4. Full RRF Weight Sweep (`BM25 + BGE-small`, `rrf_k = 60`)

### 4.1 Lexical Heavy (`w_bm25 = 1.0`, sweeping `w_vec`)

| `w_vec` | Docs `R@1 / R@3 / R@5 / R@10` | Code `R@1 / R@3 / R@5 / R@10` | Combined Avg `R@5` |
| :---: | :---: | :---: | :---: |
| `0.05` | 60.0% / 78.0% / 83.0% / 88.0% | 52.5% / 75.8% / 79.8% / 85.9% | 81.40% |
| `0.10` | 63.0% / 77.0% / 86.0% / 88.0% | 52.5% / 74.7% / 80.8% / 84.8% | 83.40% |
| `0.15` | 62.0% / 77.0% / **87.0%** / **89.0%** | 54.5% / 74.7% / 81.8% / **85.9%** | 84.41% |
| `0.20` | 62.0% / 76.0% / 85.0% / **89.0%** | 54.5% / 74.7% / 82.8% / **85.9%** | 83.91% |
| **`0.25`** | 63.0% / 76.0% / 85.0% / **89.0%** | 54.5% / 73.7% / **83.8%** / 84.8% | **84.42%** |
| **`0.30`** | **64.0%** / 77.0% / **86.0%** / **89.0%** | **55.6%** / 72.7% / 82.8% / 84.8% | **84.41%** |
| `0.35` | **64.0%** / 77.0% / 84.0% / **89.0%** | **55.6%** / 72.7% / 82.8% / 84.8% | 83.41% |
| `0.40` | **64.0%** / 78.0% / 84.0% / **89.0%** | **55.6%** / 73.7% / 81.8% / 84.8% | 82.91% |
| `0.50` | 63.0% / 79.0% / 83.0% / **89.0%** | 53.5% / 72.7% / 81.8% / 84.8% | 82.41% |
| `0.60` | 61.0% / 79.0% / 82.0% / **89.0%** | **55.6%** / 73.7% / 81.8% / 84.8% | 81.91% |
| `0.80` | 61.0% / **80.0%** / 82.0% / **89.0%** | **55.6%** / 73.7% / 81.8% / 84.8% | 81.91% |
| `1.00` | 60.0% / 79.0% / 82.0% / 88.0% | 54.5% / 73.7% / 81.8% / **85.9%** | 81.91% |

### 4.2 Reverse Check: Semantic Heavy (`w_vec = 1.0`, sweeping `w_bm25`)

| `w_bm` | Docs `R@1 / R@3 / R@5 / R@10` | Code `R@1 / R@3 / R@5 / R@10` | Combined Avg `R@5` |
| :---: | :---: | :---: | :---: |
| `1.00` | 60.0% / 79.0% / 82.0% / 88.0% | 54.5% / 73.7% / 81.8% / 85.9% | 81.91% |
| `0.80` | 59.0% / 79.0% / 80.0% / 84.0% | 50.5% / 72.7% / 81.8% / 84.8% | 80.91% |
| `0.50` | 56.0% / 78.0% / 80.0% / 84.0% | 48.5% / 70.7% / 80.8% / 84.8% | 80.40% |
| `0.30` | 53.0% / 76.0% / 78.0% / 83.0% | 47.5% / 68.7% / 79.8% / 84.8% | 78.90% |
| `0.20` | 51.0% / 74.0% / 77.0% / 81.0% | 47.5% / 68.7% / 79.8% / 83.8% | 78.40% |
| `0.10` | 50.0% / 71.0% / 76.0% / 78.0% | 43.4% / 68.7% / 73.7% / 83.8% | 74.87% |

---

## 5. Key Engineering Takeaways
* **Why Lexical (`BM25`) leads on Code & Technical Docs:** Code queries ask about exact symbols (`mm_kwargs`, `_call_hf_processor`, `LLMEngine`), which BM25 matches verbatim while semantic embeddings blur rare subwords. In the reverse sweep, shifting weight toward semantic (`w_bm` `1.00 -> 0.10`) steadily lowers both Docs (`82.0% -> 76.0%`) and Code (`81.8% -> 73.7%`).
* **Sweet spot (`w_bm25 = 1.0`, `w_vec = 0.25–0.30`):** At **`(1.0, 0.30)`**, `Hybrid BGE+BM25` hits **86.0% Docs R@5** (R@1: 64.0%) and **82.8% Code R@5** (R@1: 55.6%), outperforming both standalone BM25 (`82.0%` / `77.8%`) and standalone BGE (`71.0%` / `68.7%`). At **`(1.0, 0.25)`**, Code R@5 peaks at **83.8%** with **85.0%** Docs R@5.
* **Remember when applying:** Always keep `Chunk.file_path` untouched (`data/raw/vllm-0.10.1/...`) on the stored `Chunk` object so `MinimalSource` exports match the moulinette verbatim; only strip `vllm-0.10.1/` when constructing the **search/embedding text**!
