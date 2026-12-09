# BM25 Score Formula Explained Simply (No Heavy Math)

This document breaks down **only the scoring formula** from [bm25.py](../src/indexing/bm25.py) in plain language, focusing on **what each piece means** and **how every variable pushes the score up or down**.

---

## 1. The Exact Formula in Your Code

In [bm25.py](../src/indexing/bm25.py#L93-L96) and [`_calc_idf()`](../src/indexing/bm25.py#L175-L181), for **each word** in the query, BM25 computes:

```python
# Part A: Global rarity of the word across ALL chunks
idf = math.log(((N - df + 0.5) / (df + 0.5)) + 1)

# Part B: Local strength of the word inside THIS chunk
numerator = tf * (k1 + 1)
denominator = tf + k1 * (1 - b + b * (chunk_len / avgdl))
tf_score = numerator / denominator

# Total contribution of this query word for this chunk:
term_score = idf * tf_score
```

Then for a full query (e.g., `["paged", "attention", "kv_cache"]`), you simply **add** `term_score` across all query words found in that chunk.

---

## 2. Plain-English Meaning of Every Variable

Think of searching for the best **page** (chunk) in a **1,000-page book** (all chunks):

| Variable | Plain-English Meaning | Scope |
| :--- | :--- | :--- |
| **`tf`** | How many times the search word appears on **this page** | Local (this chunk) |
| **`chunk_len`** | How long **this page** is (in tokens) | Local (this chunk) |
| **`avgdl`** | Length of a **normal/average page** in the book | Global (all chunks) |
| **`N`** | **Total number** of pages in the book | Global (all chunks) |
| **`df`** | Number of pages that contain this word **at least once** | Global (all chunks) |
| **`k1`** (`1.5`) | **Repetition ceiling dial:** how quickly repeating a word stops helping | Tuning knob |
| **`b`** (`0.75`) | **Length fairness dial:** how strongly long pages are penalized vs short ones | Tuning knob |

---

## 3. How the Elements Relate to Each Other

### Relationship 1: `tf` vs `k1` — *"Diminishing Returns" (Why repeating a word 20x doesn't give 20x points)*

Imagine a page is average length (`chunk_len == avgdl`). That makes `chunk_len / avgdl = 1.0`, so `(1 - b + b * 1.0)` simplifies completely to `1.0`. Now `tf_score` is just:

$$\text{tf\_score} = \frac{tf \times (k_1 + 1)}{tf + k_1}$$

Look at what happens as `tf` grows (using `k1 = 1.5`):

| Times word appears (`tf`) | `tf_score` | Extra gain from previous step |
| :---: | :---: | :--- |
| **0** | `0.00` | — |
| **1** | **`1.00`** | Baseline (`+1.00`) |
| **2** | `1.43` | `+0.43` |
| **5** | `1.92` | `+0.49` across 3 more repeats |
| **10** | `2.17` | `+0.25` across 5 more repeats |
| **100** | `2.46` | Almost flat — **never passes `k1 + 1 = 2.50`!** |

**Why the formula is shaped this way (2 clever tricks):**
1. **Why `(k1 + 1)` is multiplied on top:**  
   When a word appears **1 time** in an average-length chunk (`tf = 1`):  
   `1 * (k1 + 1) / (1 + k1) = (k1 + 1) / (k1 + 1) = 1.0`.  
   It guarantees "1 hit in an average chunk = cleanly `1.0 * idf`".
2. **Why `k1` controls the ceiling (`k1 + 1`):**  
   When `tf` is gigantic (say `tf = 1000`), adding `+ k1` in the denominator barely matters compared to `tf`, so `tf * (k1 + 1) / tf` approaches **`k1 + 1`**.
   - **`k1 = 0.0`:** ceiling is `1.0` -> BM25 stops counting repeats completely (only cares whether the word appeared: yes/no).
   - **`k1 = 1.2`:** ceiling is `2.2` -> hits saturation faster (helps code search where variable names repeat).
   - **`k1 = 1.5`:** ceiling is `2.5` -> allows slightly more boost for repeated mentions.
   - **`k1 = 5.0`:** ceiling is `6.0` -> rewards repetition heavily.

> **Key takeaway:** Because repeating 1 word hits a ceiling around `~2.5x`, a chunk matching **2 different rare words once each** (`1.0 + 1.0 = 2.0` -> times `idf`) easily beats a chunk repeating **1 word 10 times**!

---

### Relationship 2: `chunk_len`, `avgdl`, and `b` — *"Page-Length Fairness"*

Suppose two chunks both mention `"kv_cache"` **2 times** (`tf = 2`):
- **Chunk A** is short (`chunk_len = 0.5 * avgdl`): half of the chunk is about `kv_cache` -> **focused!**
- **Chunk B** is huge (`chunk_len = 2.0 * avgdl`): `"kv_cache"` only showed up twice by accident in a massive wall of text -> **noisy!**

Look at the length part in the denominator:
```python
length_factor = 1 - b + b * (chunk_len / avgdl)
```

With `b = 0.75` and `tf = 2` (`k1 = 1.5`):

| Chunk Size (`chunk_len / avgdl`) | `length_factor` | Denominator (`tf + k1 * length_factor`) | `tf_score` (`5.0 / denom`) | Meaning |
| :---: | :---: | :---: | :---: | :--- |
| **Short (`0.5x` average)** | `0.625` | `2 + 1.5 * 0.625 = 2.94` | **`1.70`** | Smaller bottom -> **boosted** |
| **Average (`1.0x`)** | `1.000` | `2 + 1.5 * 1.000 = 3.50` | **`1.43`** | Neutral |
| **Long (`2.0x` average)** | `1.750` | `2 + 1.5 * 1.750 = 4.63` | **`1.08`** | Bigger bottom -> **penalized** |

**What does `b` do (`0.0` to `1.0`)?**
`b` mixes two numbers: `1 - b` (fixed) and `b` (scaled by `chunk_len / avgdl`):
- **`b = 0.0`:** `length_factor = 1 - 0 + 0 = 1.0` -> length is completely ignored.
- **`b = 1.0`:** `length_factor = chunk_len / avgdl` -> full strict length penalty.
- **`b = 0.75`:** strong length fairness (`75%`), while still leaving `25%` cushion so naturally detailed long files aren't crushed.

---

### Relationship 3: Why `k1` and `length_factor` are Multiplied Together (`tf + k1 * length_factor`)

Notice that in the denominator:
$$\text{denominator} = tf + (k_1 \times \text{length\_factor})$$

- When **`tf` is small** (`tf = 1`), `k1 * length_factor` makes up most of the denominator, so **chunk length matters a lot**.
- When **`tf` is huge** (`tf = 30`), `tf` outweighs `k1 * length_factor`, meaning **strong repeated focus overrides mild length differences**.
- And if you turn `k1` toward `0`, length scaling shrinks along with `k1` (because `k1 = 0` means "we only care if the word is present at all, not density").

---

### Relationship 4: `N`, `df`, `+ 0.5`, `+ 1`, and `math.log` inside `IDF` — *"How Much Does This Word Matter?"*

Look closely at the inside of `IDF`:

```python
idf = math.log(((N - df + 0.5) / (df + 0.5)) + 1)
```

Read it in plain English:
- **`N - df`** = chunks that do **NOT** contain the word.
- **`df`** = chunks that **DO** contain the word.
- So `(N - df) / df` literally asks: **"How many non-matching chunks exist for every 1 matching chunk?"**

See how `IDF` reacts for a corpus of `N = 1,000` chunks:

| How common is the word? (`df` out of `1,000`) | Meaning | `idf` value |
| :---: | :--- | :---: |
| **`df = 1`** | Ultra-rare (only 1 chunk has it!) | **`6.50`** |
| **`df = 2`** | Very rare | **`5.99`** |
| **`df = 50`** | Moderately specific | **`2.99`** |
| **`df = 500`** | Half of all chunks have it | **`0.69`** |
| **`df = 900`** | Everywhere / noise word | **`0.11`** |

**Why each small piece of `IDF` exists:**
1. **Why `+ 0.5`?** Smooths tiny numbers so `df = 0` never divides by zero (`0 / 0`).
2. **Why `+ 1`?** `math.log(x)` turns **negative** whenever `x < 1` (which happens if a word is in more than half the chunks, e.g. `df > 500`, making `(N - df) / df < 1`). Adding `+ 1` guarantees `(ratio + 1) >= 1`, so **`math.log(...) >= 0` always** (a matching word can never *subtract* points!).
3. **Why `math.log(...)`?** Without `log`, a word with `df = 1` vs `df = 500` would have ratio `~1000` vs `~1` (**1,000x** gap!), letting one super-rare typo or random word drown out everything else. `log` shrinks `1,000x` into a balanced `6.50` vs `0.69` (~`9.4x`).

---

## 4. Quick Relationship Cheat Sheet

| If this increases... | What happens to the chunk's score? | Why? |
| :--- | :---: | :--- |
| **`tf`** (word repeats in chunk) | **Up** (fast at first, then flattens) | More evidence, capped by `k1 + 1` ceiling |
| **`chunk_len`** (chunk gets longer) | **Down** | Same `tf` spread over more words = less focused |
| **`avgdl`** (average chunk gets longer) | **Up** (relative to same `chunk_len`) | Makes `chunk_len` look shorter/more focused by comparison |
| **`df`** (word appears in more chunks) | **Down** | Word is common globally, so less distinctive |
| **`N`** (more total chunks, same `df`) | **Up** | Same `df` in a bigger corpus means the word is rarer |
| **`k1`** (`1.2` -> `1.5`) | Raises ceiling for repeated `tf` | Rewards chunks repeating a term multiple times |
| **`b`** (`0.0` -> `0.75`) | Stronger length boost/penalty | Short chunks get boosted more, long chunks penalized more |

### One-Sentence Mental Picture
> **`BM25` = (How rare the word is globally) × (How focused this chunk is on that word, capped so spam repeats can't cheat, adjusted for chunk size).**
