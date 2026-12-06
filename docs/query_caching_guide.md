# Step-by-Step Guide: Implementing `QueryCache` (Bonus 4)

This guide explains **every attribute and method** in [src/caching/cache.py](../src/caching/cache.py) so you can implement the **Two-Tier Query Caching** subsystem (`Bonus 4`) manually, matching [uml_code_design.md](../uml_code_design.md) and your existing codebase.

---

## 1. Big Picture: Why & Where `QueryCache` Runs

Without caching, every CLI run repeats expensive work:
1. Importing `sentence_transformers` (~`6.1s`) + loading `BAAI/bge-small-en-v1.5` (~`1.5s`) in [VectorIndex](../src/indexing/vector.py)
2. Tokenizing & scoring chunks in [BM25Index](../src/indexing/bm25.py) + vector dot products + RRF fusion in [HybridRetriever](../src/retrieval/hybrid.py)
3. Loading & running `Qwen/Qwen3-0.6B` in [QwenLLM](../src/generation/qwen_llm.py)

By placing `QueryCache` in [RAGCLI](../src/cli.py) (and future `RAGFastAPIApp`) **before** initializing `IndexManager`, `HybridRetriever`, or `QwenLLM`:
- **Memory hits** (`OrderedDict`) return in sub-millisecond time (`~0.1ms`).
- **Disk hits** (`data/processed/cache/`) survive across separate CLI invocations and skip loading `SentenceTransformer` and `QwenLLM` altogether.
- **Invalidation** checks `ProcessedState` (`hashed_files.pkl`) so changed files or a different `--max_chunk_size` never serve stale results.

---

## 2. Attributes of `QueryCache` (What Each One Does)

Inside `QueryCache.__init__` in [src/caching/cache.py](../src/caching/cache.py):

| Attribute | Type | Purpose |
| :--- | :--- | :--- |
| `self._memory_lru` | `OrderedDict[str, Any]` | **Tier 1 (RAM):** Stores recently used entries in `O(1)` access order. Most-recently-used entries stay at the back (`move_to_end`); oldest entries sit at index `0` (`popitem(last=False)`). |
| `self._cache_dir` | `Path` | **Tier 2 (Disk):** Directory (`data/processed/cache/`) where cached entries and state metadata survive process restarts. |
| `self._max_size` | `int` | **LRU Capacity:** Maximum entries kept in `_memory_lru` (default `1024`) so RAM usage stays bounded. |
| `self._fingerprint` | `Optional[str]` *(recommended to add)* | Hash of the current corpus + `max_chunk_size` state (`hashed_files.pkl`). Used to auto-clear stale entries when the index changes. |
| `self._lock` | `threading.Lock` *(recommended to add)* | Thread safety for concurrent access (needed later if you add Bonus 5 FastAPI). |
| `self._hits` / `self._misses` | `int` *(optional)* | Counters for debugging / demonstrating cache hit rate during defense. |

> **Schema note (`Chunk` vs `MinimalSource`):**  
> In [src/cli.py](../src/cli.py#L98-L103), `RAGCLI.search()` prints `chunk.content[:160]`, whereas `MinimalSource` only has `file_path`, `first_character_index`, and `last_character_index`. In [src/models/schemas.py](../src/models/schemas.py#L37-L40), `Chunk` **subclasses** `MinimalSource`. Caching `Chunk` objects (instead of stripping `.content`) satisfies both `MinimalSource` typing and `RAGCLI.search()` previews.

---

## 3. Recommended Private Helper Methods (Build These First)

Adding 3 small private helpers keeps `get_query`, `set_query`, `get_answer`, `set_answer`, and `clear` concise with zero duplicated logic:

### Helper 1: `_normalize_query(query: str) -> str`
- **Purpose:** Ensure minor whitespace differences hit the same entry without breaking case-sensitive code symbols (`FP8_MIN`).
- **Logic:**
  ```python
  return " ".join(query.split())
  ```
- `"  What   is vLLM? "` -> `"What is vLLM?"`.

### Helper 2: `_compute_fingerprint() -> str`
- **Purpose:** Detect when indexed data (`data/raw/`) or `max_chunk_size` changed so stale cached answers/sources are invalidated.
- **How it leverages your `ProcessedState`:**  
  In [src/chunking/manager.py](../src/chunking/manager.py), `hashed_files.pkl` already stores `ProcessedState(file_hashes=..., max_chunk_size=...)`, and [src/indexing/manager.py](../src/indexing/manager.py#L46-L47) only writes `hashed_files.pkl` when files or `max_chunk_size` actually change.
- **Logic:**
  1. Read `Path("data/processed/hashed_files.pkl")` bytes (if missing, return `"empty"`).
  2. Hash those bytes with `hashlib.sha256(...)` -> `hexdigest()`.
  3. *(Note: hashing the **bytes** is safer than hashing `mtime`!)*

### Helper 3: `_make_key(namespace: str, query: str, k: int) -> str`
- **Purpose:** Produce a collision-free cache key separating `"query"` vs `"answer"`, different `k`, and different index states.
- **Logic:**
  1. Normalize query: `norm = self._normalize_query(query)`
  2. Combine: `raw = f"{namespace}:{self._fingerprint}:{norm}:{k}"`
  3. Return raw string for `_memory_lru` (or `hashlib.sha256(raw.encode("utf-8")).hexdigest()` so the same string is safe as a filename `<key>.json` on disk!).
- **Why include `k`?** `HybridRetriever.retrieve(query, k)` requests `max(k * 10, 50)` candidates, so `k=5` and `k=10` can rank slightly differently.

### Helper 4 (Optional Shared LRU + Disk Helpers): `_get_entry` / `_set_entry`
Notice `get_query` and `get_answer` do the exact same lookup steps, just with `"query"` vs `"answer"`! Same for `set_query` and `set_answer`. Extracting shared `_get_entry(namespace, query, k)` and `_set_entry(namespace, query, k, value)` avoids duplicating LRU + disk code in 4 places.

---

## 4. Deep Step-by-Step Guide for Every Public Method

### Method 1: `__init__(self, cache_dir: Path = Path("data/processed/cache"), max_size: int = 1024)`
**Steps:**
1. Store `self._memory_lru`, `self._cache_dir = Path(cache_dir)`, `self._max_size = max(1, max_size)`.
2. Initialize `self._lock = threading.Lock()` and `self._fingerprint = self._compute_fingerprint()`.
3. Call `self._cache_dir.mkdir(parents=True, exist_ok=True)`.
4. **Stale check on startup (Tier 2 meta file):**
   - Check a small `meta.json` (or `fingerprint.txt`) inside `self._cache_dir`.
   - If a previous fingerprint exists and `saved_fp != self._fingerprint`, call `self.clear()` right away and write the new fingerprint!

---

### Method 2: `set_query(self, query: str, k: int, results: List[MinimalSource]) -> None`
**Implement this together with `get_query` as your first milestone.**

**Step-by-step:**
1. **Guard invalid inputs:** If `not query or not query.strip() or k <= 0`, return early (do not pollute cache with degenerate inputs).
2. **Build key:** `key = self._make_key("query", query, k)`.
3. **Update Tier 1 (`_memory_lru`) under lock:**
   - Copy the list: `value = list(results)` (prevents callers from mutating cached lists later).
   - If `key in self._memory_lru`: `self._memory_lru.move_to_end(key)`
   - Set `self._memory_lru[key] = value`
   - While `len(self._memory_lru) > self._max_size`: `self._memory_lru.popitem(last=False)` (evicts least-recently-used entry).
4. **Persist to Tier 2 (`_cache_dir`) atomically:**
   - Target path: `self._cache_dir / f"{key}.json"` (or `.pkl`).
   - Serialize `[item.model_dump() for item in value]` to JSON (or `pickle.dumps`).
   - **Atomic write pattern** (prevents corrupt half-written files on `Ctrl+C`):
     ```python
     tmp_path = target_path.with_suffix(".tmp")
     tmp_path.write_text(json_str, encoding="utf-8")
     tmp_path.replace(target_path)
     ```

---

### Method 3: `get_query(self, query: str, k: int) -> Optional[List[MinimalSource]]`
**Step-by-step:**
1. **Guard invalid inputs:** If `not query or not query.strip() or k <= 0`, return `None`.
2. **Validate fingerprint (optional mid-process guard):** If `self._compute_fingerprint() != self._fingerprint`, call `self.clear()` and return `None`.
3. **Build key:** `key = self._make_key("query", query, k)`.
4. **Check Tier 1 (`_memory_lru`) under lock:**
   - If `key in self._memory_lru`:
     - Call `self._memory_lru.move_to_end(key)` (refresh recency).
     - Return `list(self._memory_lru[key])` (**RAM Cache Hit**).
5. **Check Tier 2 (`_cache_dir / f"{key}.json"`) on RAM miss:**
   - If the disk file exists, read & deserialize it back into `[Chunk.model_validate(item) for item in data]` inside `try ... except (OSError, ValueError, json.JSONDecodeError)` (so corrupt files act as clean misses instead of crashing!).
   - Promote the loaded list back into `self._memory_lru` (with LRU eviction if full) so the next lookup in the same process hits RAM.
   - Return `list(loaded)` (**Disk Cache Hit**).
6. Otherwise return `None` (**Cache Miss**).

---

### Method 4: `set_answer(self, query: str, k: int, answer: str) -> None`
**Step-by-step:**
1. **Guard invalid inputs:** If `not query or not query.strip() or k <= 0 or not answer`, return early.
2. **Build key with `"answer"` namespace:** `key = self._make_key("answer", query, k)`.
   - *(Tip: if you also want `RAGCLI.answer()` to print `Sources:` on a cache hit, store a `MinimalAnswer` JSON or `{"answer": answer, "sources": ...}` rather than bare `str`!)*
3. **Store in `_memory_lru` + evict oldest if over `_max_size`** (exact same LRU steps as `set_query`).
4. **Write atomically to `self._cache_dir / f"{key}.json"`** via `.tmp` -> `.replace()`.

---

### Method 5: `get_answer(self, query: str, k: int) -> Optional[str]`
**Step-by-step:**
1. **Guard invalid inputs:** If `not query or not query.strip() or k <= 0`, return `None`.
2. **Validate fingerprint** (`_compute_fingerprint() != self._fingerprint` -> `clear()` + `None`).
3. **Build key:** `key = self._make_key("answer", query, k)`.
4. **Check Tier 1 (`_memory_lru`):** On hit, `move_to_end(key)` and return the string.
5. **Check Tier 2 (`_cache_dir / f"{key}.json"`):** Load safely inside `try/except`, promote into `_memory_lru`, and return.
6. Otherwise return `None`.

---

### Method 6: `clear(self) -> None`
**Step-by-step:**
1. Acquire `self._lock`.
2. Reset RAM state:
   - `self._memory_lru.clear()`
   - Reset counters if tracked (`self._hits = 0`, `self._misses = 0`).
3. Clean Tier 2 disk files safely:
   - If `self._cache_dir.is_dir()`: iterate `for p in self._cache_dir.iterdir(): if p.is_file(): p.unlink()`
   - Refresh `self._fingerprint = self._compute_fingerprint()` and rewrite `meta.json` if using one.

---

## 5. Wiring `QueryCache` Into `RAGCLI` ([src/cli.py](../src/cli.py))

Once `QueryCache` works on its own, hook it into [RAGCLI](../src/cli.py):

1. **`__init__`:** Add `self._cache = QueryCache()` (fast, zero heavy model imports).
2. **`search(query, k)`:**
   - Check `cached = self._cache.get_query(query, k)` **before** `_get_index_manager()` / `_get_retriever()`.
   - On hit -> print sources and `return` immediately.
   - On miss -> retrieve normally -> `self._cache.set_query(query, k, top_chunks)` -> print.
3. **`search_dataset(dataset_path, k, save_directory)`:**
   - Inside the `for question in ...` loop: check `get_query(question.question, k)`; only call `self._retriever.retrieve(...)` on a miss (lazy-creating `_retriever` on the first miss!), then `set_query(...)`.
   - *Result:* Running `search_dataset` a second time never imports `sentence_transformers` or loads `VectorIndex`.
4. **`answer(query, k)`:**
   - Check `cached = self._cache.get_answer(query, k)` **before** loading `QwenLLM()`.
   - On hit -> print answer and `return`.
   - On miss -> generate normally -> `self._cache.set_answer(...)`.

*(Optional speedup for `index` with 0 changes: lazy-import `SentenceTransformer` inside a `_get_model()` helper in [src/indexing/vector.py](../src/indexing/vector.py) instead of at module import time.)*

---

## 6. Recommended Build & Test Order

1. **Milestone 1 (Memory LRU):** Implement `_normalize_query`, `_make_key`, `set_query`, `get_query` in RAM. Test hit, miss, whitespace normalization, and `max_size=2` eviction.
2. **Milestone 2 (Disk + `clear`):** Add atomic JSON save/load under `data/processed/cache/` and `clear()`. Test creating `c1 = QueryCache(...)`, calling `set_query`, then reading with a brand-new `c2 = QueryCache(...)`.
3. **Milestone 3 (Invalidation):** Wire `_compute_fingerprint()` from `data/processed/hashed_files.pkl`. Modify a dummy file or change `max_chunk_size`, re-run `ChunkManager`, and confirm stale keys miss automatically.
4. **Milestone 4 (Answer Cache + CLI):** Implement `set_answer` / `get_answer`, wire into [src/cli.py](../src/cli.py), check `uv run flake8 src/caching/`, and time a repeated `uv run python -m src search "..."` run before vs after caching.
