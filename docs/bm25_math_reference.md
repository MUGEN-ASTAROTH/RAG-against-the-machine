# BM25 Mathematical Foundations & Implementation Reference

This document provides a complete, rigorous explanation of all mathematical formulas, constants, hyperparameters, and design choices implemented in our custom Lexical Index (`BM25Index`).

---

## 1. The Master BM25 Formula

For a query $Q = \{q_1, q_2, \dots, q_m\}$ and a candidate document (chunk) $D$:

$$\text{BM25}(D, Q) = \sum_{w \in Q} \underbrace{\text{IDF}(w)}_{\text{Rarity Weight}} \times \underbrace{\frac{\text{tf}(w, D) \cdot (k_1 + 1)}{\text{tf}(w, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}}_{\text{Saturated Term Frequency with Length Normalization}}$$

---

## 2. Component 1: Inverse Document Frequency (IDF)

### The Formula
$$\text{IDF}(w) = \ln\left( \frac{N - df(w) + 0.5}{df(w) + 0.5} + 1 \right)$$

### Variable & Constant Breakdown

| Term / Number | Meaning in Code | Why this exact value? |
| :--- | :--- | :--- |
| **$N$** | `len(self._chunks)` | Total number of chunks in the corpus (e.g. 25,109). |
| **$df(w)$** | `len(self._inverted_index[w])` | **Document Frequency**: Number of chunks containing word $w$. |
| **$N - df(w)$** | Number of chunks without $w$ | Measures how absent/rare the word is across the repository. |
| **$+ 0.5$** | Smoothing constant | **Robertson-Spärck Jones smoothing**: Prevents division by zero if $df=0$; represents a Bayesian prior of half a document containing the term. |
| **$+ 1.0$** | Safety floor (Lucene standard) | **Prevents negative scores**: Guarantees $\text{ratio} + 1 \ge 1.0$, ensuring $\ln(\ge 1) \ge 0$. Without this, terms present in $>50\%$ of chunks produce negative IDF. |
| **$\ln$** | `math.log(...)` (Natural log, base $e$) | **Shannon Information compression**: Compresses giant numerical differences (e.g., 25,000 becomes 10.1). Transforms multiplicative odds into additive scores. |

### Concrete IDF Numerical Comparison ($N = 25,000$)

| Term Rarity | Occurrences ($df$) | Raw Fraction | With $+1$ | Final IDF ($\ln$) | Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ultra-Rare** (`LLMEngine`) | 1 chunk | $\frac{24999.5}{1.5} = 16,666.3$ | $16,667.3$ | **$9.72$** | High-value keyword; gives massive boost. |
| **Moderate** (`tokenizer`) | 500 chunks | $\frac{24500.5}{500.5} = 48.95$ | $49.95$ | **$3.91$** | Informative technical term. |
| **Frequent** (`def`) | 12,500 chunks | $\frac{12500.5}{12500.5} = 1.00$ | $2.00$ | **$0.69$** | Weak signal; common in almost every file. |
| **Omnipresent** (`import`) | 24,000 chunks | $\frac{1000.5}{24000.5} = 0.04$ | $1.04$ | **$0.04$** | Near-zero weight; filtered automatically. |

---

## 3. Component 2: Term Frequency (TF) & Saturation ($k_1$)

### The Formula (Isolated)
$$\text{TF\_Score}(\text{tf}) = \frac{\text{tf} \cdot (k_1 + 1)}{\text{tf} + k_1}$$

### Variable & Constant Breakdown

| Term / Number | Name | Why this exact value? |
| :--- | :--- | :--- |
| **$\text{tf}$** | Term Frequency | Count of times word $w$ appears in this chunk (`postings[chunk_id]`). |
| **$k_1 = 1.5$** | Saturation Parameter | Controls the speed at which term frequency saturates. Standard default across Lucene, Elasticsearch, and BM25s. |
| **$(k_1 + 1) = 2.5$** | Asymptotic Ceiling | As $\text{tf} \to \infty$, the maximum multiplier any word can achieve is $k_1 + 1 = 2.5$. |

### Why Saturation Matters (Diminishing Returns)

Classic TF-IDF scales linearly ($100\times \text{mentions} = 100\times \text{score}$). BM25 enforces an upper bound:

| Word Mentions ($\text{tf}$) | TF Component Score ($k_1 = 1.5$) | Additional Gain |
| :--- | :--- | :--- |
| **0** | **0.00** | — |
| **1** | **1.00** | $+1.00$ (Massive initial signal) |
| **2** | **1.43** | $+0.43$ (Useful confirmation) |
| **3** | **1.67** | $+0.24$ |
| **5** | **1.92** | $+0.12$ |
| **10** | **2.17** | $+0.05$ |
| **50** | **2.43** | $+0.004$ (Virtually flat) |
| **$\infty$** | **2.50 (Ceiling)** | **Hard maximum ceiling** |

---

## 4. Component 3: Document Length Normalization ($b, \text{avgdl}$)

### The Formula
$$\text{Penalty Factor} = 1 - b + b \cdot \left(\frac{|D|}{\text{avgdl}}\right)$$

### Variable & Constant Breakdown

| Term / Number | Name | Why this exact value? |
| :--- | :--- | :--- |
| **$|D|$** | `self._doc_lengths[chunk_id]` | Number of tokens in this specific chunk. |
| **$\text{avgdl}$** | `self._avgdl` | **Average Document Length**: $\frac{\sum |D|}{N}$ (in vLLM, $\approx 114.2$ tokens). |
| **$\frac{\|D\|}{\text{avgdl}}$** | Relative Length Ratio | If $>1$, chunk is longer than average. If $<1$, chunk is shorter than average. |
| **$b = 0.75$** | Normalization Intensity | Balances verbosity penalty. $b=1$ means full penalty; $b=0$ means no penalty. $0.75$ is the empirical gold standard. |
| **$1 - b = 0.25$** | Neutral Offset | Ensures that when $|D| = \text{avgdl}$, the whole factor equals $(1 - 0.75) + 0.75(1) = \mathbf{1.0}$ (neutral). |

### Behavior Across Different Chunk Lengths

| Chunk Size | $|D| / \text{avgdl}$ | Factor ($1 - b + b \cdot \text{ratio}$) | Effect on Final BM25 Score |
| :--- | :--- | :--- | :--- |
| **Very Short (Concise)** | $0.2 \times \text{avgdl}$ | $1 - 0.75 + 0.75(0.2) = \mathbf{0.40}$ | **Boosted**: Denominator shrinks $\to$ score increases. |
| **Average** | $1.0 \times \text{avgdl}$ | $1 - 0.75 + 0.75(1.0) = \mathbf{1.00}$ | **Neutral**: No adjustment. |
| **Long (Wordy)** | $3.0 \times \text{avgdl}$ | $1 - 0.75 + 0.75(3.0) = \mathbf{2.50}$ | **Penalized**: Denominator grows $\to$ score decreases. |

---

## 5. Tokenizer Engineering (Code-Aware Lexical Matching)

Codebases contain mixed naming conventions that standard natural language tokenizers fail on.

### The Regex Pipeline

```python
# Step 1: camelCase and numbers followed by uppercase
text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
# Example: "getLLMConfig" -> "get LLMConfig"
# Example: "var2Name"     -> "var2 Name"

# Step 2: Acronyms followed by PascalCase
text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
# Example: "LLMEngine"    -> "LLM Engine"
# Example: "HTTPResponse" -> "HTTP Response"

# Step 3: Alphanumeric extraction (lowercased)
words = re.findall(r"[a-z0-9_]+", text.lower())

# Step 4: Snake_case expansion
tokens = []
for w in words:
    tokens.append(w)
    if "_" in w:
        sub = [sw for sw in w.split("_") if sw]
        tokens.extend(sub)
# Example: "model_weights_path" -> ['model_weights_path', 'model', 'weights', 'path']
```

### Why this is critical for 42 Evaluation:
1. When a user searches for `"LLMEngine"`, the query produces `['llm', 'engine']`.
2. A file defining `class LLMEngine:` contains `['llm', 'engine']`.
3. An exact match occurs even if the user searches for `"llm engine"` or `"LLMEngine"`.
4. When a user searches for `"model_weights"`, it matches both the full identifier and individual words `"model"` and `"weights"`.

---

## 6. Mathematical Complexity & Performance

| Operation | Implementation Complexity | Real Benchmark Runtime (vLLM 25,109 Chunks) |
| :--- | :--- | :--- |
| **Tokenization** | $O(L)$ where $L$ is text length | $\sim 1.0$ second across all files |
| **Index Construction (`build`)** | $O(\sum |D|)$ linear scan | **$1.43$ seconds** |
| **Search Query (`search`)** | $O(\sum_{w \in Q} \text{len}(\text{postings}[w]))$ | **$2$ to $15$ milliseconds** |
| **Dynamic Chunk Update / Delete** | $O(|D_{\text{chunk}}|)$ dictionary updates | **$< 1$ millisecond** |
