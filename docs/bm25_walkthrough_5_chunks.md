# `BM25Index` Step-by-Step Walkthrough (5-Chunk Example)

This guide traces the exact indexing and search steps executed by [`BM25Index`](../src/indexing/bm25.py) (`k1 = 1.5`, `b = 0.75`) using a 5-chunk example corpus.

---

## 1. Input: 5 Example Chunks (`N = 5`)

| `chunk_id` | File Path | Content |
| :---: | :--- | :--- |
| **1** | `data/raw/vllm-0.10.1/docs/design/paged_attention.md` | `PagedAttention splits kv_cache into blocks for memory efficiency.` |
| **2** | `data/raw/vllm-0.10.1/vllm/attention/paged_attn.py` | `def allocate_kv_cache(): return paged_blocks` |
| **3** | `data/raw/vllm-0.10.1/docs/features/lora.md` | `LoRA adapters reuse memory across multiple requests.` |
| **4** | `data/raw/vllm-0.10.1/vllm/engine/metrics.py` | `def record_kv_cache_usage(): pass` |
| **5** | `data/raw/vllm-0.10.1/docs/design/kv_cache.md` | `kv_cache stores key value tensors; kv_cache avoids recompute.` |

---

## 2. Phase 1 — Indexing (`BM25Index.build(chunks)`)

When `build(chunks)` runs ([bm25.py:60-78](../src/indexing/bm25.py#L60-L78)), it processes each chunk in 5 steps:

### Step 1: Prepend `_path_hint` ([base.py](../src/indexing/base.py#L18-L22))
`BM25Index._tokenize_chunk()` prepends `parent_dir/filename\n` to `chunk.content`:
- Chunk 1 -> `"design/paged_attention.md\nPagedAttention splits kv_cache..."`
- Chunk 2 -> `"attention/paged_attn.py\ndef allocate_kv_cache(): ..."`

### Step 2: Tokenize with CamelCase + `snake_case` + File-Type Stopwords (`_tokenize`)
1. **CamelCase split:** `PagedAttention` -> `Paged Attention`, `LoRA` -> `Lo RA`
2. **Lowercase regex (`[a-z0-9_]+`):** strips punctuation (`:`, `.`, `/`, `()`), keeping words and underscores.
3. **`snake_case` expansion:** keeps both the full token *and* its parts (`kv_cache` -> `kv_cache`, `kv`, `cache`; `allocate_kv_cache` -> `allocate_kv_cache`, `allocate`, `kv`, `cache`).
4. **Stopword rule:** `.py` files drop stopwords (`skip_stopwords=True`), while non-`.py` files like `.md` keep them (`skip_stopwords=False`, so `"for"` stays in Chunk 1).

Resulting token lists and `_doc_lengths`:
- **Chunk 1 (`len = 16`):** `['design', 'paged_attention', 'paged', 'attention', 'md', 'paged', 'attention', 'splits', 'kv_cache', 'kv', 'cache', 'into', 'blocks', 'for', 'memory', 'efficiency']`
- **Chunk 2 (`len = 14`):** `['attention', 'paged_attn', 'paged', 'attn', 'py', 'def', 'allocate_kv_cache', 'allocate', 'kv', 'cache', 'return', 'paged_blocks', 'paged', 'blocks']`
- **Chunk 3 (`len = 11`):** `['features', 'lora', 'md', 'lo', 'ra', 'adapters', 'reuse', 'memory', 'across', 'multiple', 'requests']`
- **Chunk 4 (`len = 10`):** `['engine', 'metrics', 'py', 'def', 'record_kv_cache_usage', 'record', 'kv', 'cache', 'usage', 'pass']`
- **Chunk 5 (`len = 17`):** `['design', 'kv_cache', 'kv', 'cache', 'md', 'kv_cache', 'kv', 'cache', 'stores', 'key', 'value', 'tensors', 'kv_cache', 'kv', 'cache', 'avoids', 'recompute']`

### Step 3: Build Inverted Index (`self._inverted_index[token][chunk_id] = tf`)
For each chunk, `Counter(tokens)` records **local term frequencies** (`tf`) per token:

| Token | Postings `{chunk_id: tf}` | Document Frequency (`df`) |
| :--- | :--- | :---: |
| `'paged'` | `{1: 2, 2: 2}` | 2 |
| `'attention'` | `{1: 2, 2: 1}` | 2 |
| `'kv_cache'` | `{1: 1, 5: 3}` | 2 |
| `'kv'` | `{1: 1, 2: 1, 4: 1, 5: 3}` | 4 |
| `'cache'` | `{1: 1, 2: 1, 4: 1, 5: 3}` | 4 |
| `'memory'` | `{1: 1, 3: 1}` | 2 |
| `'lora'` | `{3: 1}` | 1 |

*(Only relevant tokens are shown above; all tokens from all 5 chunks are stored in `_inverted_index`.)*

### Step 4: Store Corpus Length Stats
- `_total_tokens_len = 16 + 14 + 11 + 10 + 17 = 68`
- `_avgdl = 68 / 5 = 13.6`

### Step 5: Compute Global IDF (`_calc_idf()`)
Using $\text{IDF}(w) = \ln\left(\frac{N - df + 0.5}{df + 0.5} + 1\right)$ with $N = 5$:
- Rare across these chunks (`df = 2`, e.g. `'paged'`, `'attention'`, `'kv_cache'`):
  $$\ln\left(\frac{5 - 2 + 0.5}{2 + 0.5} + 1\right) = \ln\left(\frac{3.5}{2.5} + 1\right) = \ln(2.4) \approx \mathbf{0.8755}$$
- Common across these chunks (`df = 4`, e.g. `'kv'`, `'cache'`):
  $$\ln\left(\frac{5 - 4 + 0.5}{4 + 0.5} + 1\right) = \ln\left(\frac{1.5}{4.5} + 1\right) = \ln(1.3333) \approx \mathbf{0.2877}$$

Once `save()` runs, `_chunks`, `_k1`, `_b`, `_inverted_index`, `_doc_lengths`, `_avgdl`, `_idf`, and `_total_tokens_len` are persisted to `data/processed/bm25_index.pkl`.

---

## 3. Phase 2 — Query Search (`BM25Index.search(query, top_k=5)`)

Suppose the incoming query is:
```text
"How does PagedAttention manage kv_cache?"
```

### Step 1: Tokenize the Query (`skip_stopwords=True`)
`self._tokenize(query)` runs:
1. `"How"`, `"does"` are removed as stopwords.
2. `"PagedAttention"` splits to `['paged', 'attention']`.
3. `"manage"` -> `['manage']`.
4. `"kv_cache"` expands to `['kv_cache', 'kv', 'cache']`.

Final query tokens:
```python
['paged', 'attention', 'manage', 'kv_cache', 'kv', 'cache']
```

### Step 2: Walk Only Matching Postings (`scored_chunks`)
Instead of scanning all chunks (Chunk 3 is never even touched!), `search()` iterates over each query token:
- `'manage'` is **not** in `self._inverted_index` -> skipped immediately (`continue`).
- For each other token, look up its `postings` (`{chunk_id: tf}`) and global `idf`, then add BM25's **local TF + length-normalized score** to `scored_chunks[chunk_id]`:

$$\text{term\_score} = \text{idf} \times \frac{tf \cdot (1.5 + 1)}{tf + 1.5 \cdot \left(1 - 0.75 + 0.75 \cdot \frac{\text{chunk\_len}}{13.6}\right)}$$

#### Exact Score Breakdown

- **Chunk 1 (`chunk_len = 16`, matches all 5 indexed tokens):**
  - `'paged'` (`tf=2`, `idf=0.8755`): `1.1835`
  - `'attention'` (`tf=2`, `idf=0.8755`): `1.1835`
  - `'kv_cache'` (`tf=1`, `idf=0.8755`): `0.8111`
  - `'kv'` (`tf=1`, `idf=0.2877`): `0.2665`
  - `'cache'` (`tf=1`, `idf=0.2877`): `0.2665`
  - **Total = `3.7112`**

- **Chunk 2 (`chunk_len = 14`, matches 4 tokens):**
  - `'paged'` (`tf=2`): `1.2390` + `'attention'` (`tf=1`): `0.8640` + `'kv'` (`tf=1`): `0.2839` + `'cache'` (`tf=1`): `0.2839`
  - **Total = `2.6708`**

- **Chunk 5 (`chunk_len = 17`, repeats `kv_cache` 3 times, missing `paged` & `attention`):**
  - `'kv_cache'` (`tf=3`): `1.3733` + `'kv'` (`tf=3`): `0.4513` + `'cache'` (`tf=3`): `0.4513`
  - **Total = `2.2758`**
  - *Notice why BM25 works well:* even though Chunk 5 repeats `kv_cache` 3 times, **Chunk 1 and Chunk 2 beat it** because matching more distinct rare query words (`paged`, `attention`) outweighs repeating one phrase.

- **Chunk 4 (`chunk_len = 10`, matches only `kv` and `cache`):**
  - `'kv'` (`tf=1`): `0.3266` + `'cache'` (`tf=1`): `0.3266`
  - **Total = `0.6532`**

- **Chunk 3 (`lora.md`):** no query tokens matched -> not in `scored_chunks` (`0.0`).

### Step 3: Sort & Return Top-k
`sorted(scored_chunks, key=lambda cid: scored_chunks[cid], reverse=True)[:top_k]` returns:
```python
[(3.7112, Chunk(1)), (2.6708, Chunk(2)), (2.2758, Chunk(5)), (0.6532, Chunk(4))]
```
`HybridRetriever` then takes this rank order `[Chunk 1, Chunk 2, Chunk 5, Chunk 4]` and fuses it with `VectorIndex` using Reciprocal Rank Fusion (`RRF`).
