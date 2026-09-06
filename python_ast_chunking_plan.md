# Implementation Plan: Python AST Chunking Strategy & Two-Tier Hierarchy

This document clarifies why **AST (Abstract Syntax Tree)** remains the primary and essential strategy for Python code chunking, and how it pairs with fallback slicing for oversized blocks.

---

## 1. Goal Description

The subject requires two distinct chunking strategies:
1. **Python code chunking**
2. **Markdown / text chunking**

For normal operations (default `--max_chunk_size 2000`), naive fixed-size or sliding-window splitting blindly cuts through function signatures, docstrings, or indentations. **AST parsing is crucial** because it preserves complete, self-contained semantic units (classes, functions, methods).

The fallback slicer is simply a **safety net** for when an AST node exceeds `max_chunk_size` (e.g. a huge 3000-char function, or when `--max_chunk_size` is manually set to a tiny number like 5).

---

## 2. Two-Tier Hierarchical Architecture

```mermaid
flowchart TD
    A["Python File (.py)"] --> B["AST Parser (ast.parse)"]
    
    B -->|"Extract Top-Level Nodes"| C{"Node Size vs max_chunk_size"}
    
    C -->|"Node Size <= max_chunk_size<br/>(e.g., 600 chars <= 2000)"| D["Tier 1: Emit AST Chunk<br/>(Complete Function / Method)"]
    
    C -->|"Class > max_chunk_size"| E["Break Class into Member Methods"]
    E --> C
    
    C -->|"Single Node > max_chunk_size<br/>(or max_chunk_size=5)"| F["Tier 2: Safety Slicer<br/>(Line / Character Window)"]
    
    B -->|"AST Parse Fails<br/>(SyntaxError / Templates)"| F
```

---

## 3. Why AST is Essential for RAG Quality

| Approach | What happens to `def process_batch(items):` | Recall@5 Impact |
| :--- | :--- | :--- |
| **Naive / Sliding Window only** | Cuts functions in the middle; docstrings separated from implementation; broken indentation. | Low recall (~20-30%) because context is fragmented. |
| **AST-Based (Tier 1)** | Keeps the function header, type annotations, docstrings, and body as **one coherent chunk**. | High recall (> 50% on code) matching subject criteria. |

---

## 4. Implementation Logic for `PythonCodeChunker`

```python
class PythonCodeChunker(BaseChunker):
    """AST-driven chunker for Python source files with graceful fallback."""

    def chunk(self, file_path: Path, content: str) -> list[Chunk]:
        if not content.strip():
            return []

        try:
            tree = ast.parse(content)
        except SyntaxError:
            # Fallback if file has syntax errors (e.g. jinja templates)
            return self._sliding_window_fallback(file_path, content, 0, len(content))

        chunks: list[Chunk] = []
        # 1. Traverse top-level AST nodes (Functions, Classes, Docstrings)
        # 2. If node <= max_chunk_size -> emit as AST chunk
        # 3. If Class > max_chunk_size -> chunk each method
        # 4. If Method > max_chunk_size -> use _sliding_window_fallback on that node span
        return chunks
```

---

## 5. Summary

- **We DO use AST**: It is our primary strategy for Python code to achieve the required $\ge 50\%$ Recall@5.
- **Fallback slicer**: Only activates when an individual function is larger than `max_chunk_size` or under extreme test configs (like `max_chunk_size = 5`).
