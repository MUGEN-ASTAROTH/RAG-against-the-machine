# Inside an LLM From Scratch: From Prompt to Answer (`Qwen3-0.6B` & PyTorch)

How does a cold folder of `600,000,000` floating-point numbers read your question, understand Python code, and write back an answer word by word?

This guide traces **every single step**—from typing a string in Python, through PyTorch Tensors in CPU RAM and GPU VRAM, all the way through every Transformer layer inside `Qwen/Qwen3-0.6B`.

---

## 0. The Entire Journey in One Picture

```text
User Prompt: "What endpoint loads LoRA?"
       │
       ▼  1. ChatML Template (special role tags)
"<|im_start|>user\nWhat endpoint loads LoRA?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
       │
       ▼  2. Tokenizer (BPE dictionary lookup)
input_ids = [151644, 872, 198, ..., 151645, 198, 151644, 77091, ...]   (shape: 1 × T)
       │
       ▼  3. PyTorch .to("cuda")  (PCIe copy: CPU RAM -> GPU VRAM)
GPU Tensor allocated in VRAM next to the ~1.2 GB of model weights
       │
       ▼  4. embed_tokens  (151,936 × 1,024 lookup table)
Each token ID becomes a 1,024-number "Meaning Arrow"   (shape: 1 × T × 1024)
       │
       ▼  5. 28 × Transformer Layers  (Attention + MLP + Residual Stream)
Tokens talk to earlier tokens via Dot Product (@) and refine their arrows 28 times!
       │
       ▼  6. lm_head  (1,024 × 151,936 matrix multiply)
The LAST token's arrow is scored against all 151,936 dictionary words -> Logits!
       │
       ▼  7. Pick highest score -> Append token -> Repeat with KV-Cache until <|im_end|>!
Output: "/v1" -> "_load" -> "_lora" -> "_adapter" -> "<|im_end|>"
```

---

## 1. Step 1: ChatML Formatting (Teaching the Model Who Is Talking)

Before the neural network ever sees your text, `apply_chat_template` wraps your list of messages into one flat string using Qwen's special delimiter tags:

```text
<|im_start|>system
Answer using ONLY the provided context.<|im_end|>
<|im_start|>user
Context: Send a POST request to /v1/load_lora_adapter.
Question: What endpoint loads LoRA?<|im_end|>
<|im_start|>assistant
<think>

</think>

```

* **`<|im_start|>` and `<|im_end|>`** are special **single tokens** (not ordinary letters!). Think of them like `{` and `}` in C—they mark where the system rules end, where the user question ends, and where the assistant must start writing.
* **Assistant Prefilling (`<think>\n\n</think>\n\n`):** Because an LLM is purely a next-token autocompleter, putting an empty `<think>` block at the end tricks the model into thinking *"I already finished my internal thinking step—time to write the final answer right now!"* (That's what `enable_thinking=False` does.)

---

## 2. Step 2: Tokenizer (Text $\longrightarrow$ Integers)

Neural networks only multiply numbers—they have no concept of `'A'`, `'B'`, or `'C'`.

Qwen3 uses a **Subword Tokenizer (BPE — Byte-Pair Encoding)** with a dictionary of **`151,936` pieces**:
* Very common words get **1 whole ID**: `" endpoint"` $\rightarrow$ `16204`
* Rare code identifiers get **split into reusable pieces**:
  `"/v1/load_lora_adapter"` $\rightarrow$ `["/", "v", "1", "/load", "_l", "ora", "_adapter"]`
* Special tags get reserved IDs at the end of the dictionary:
  * `<|im_start|>` $\rightarrow$ `151644`
  * `<|im_end|>` $\rightarrow$ `151645`
  * `</think>` $\rightarrow$ `151668`

### Why Subwords instead of Whole Words or Single Letters?
* **If it used single letters (`'a'..'z'`):** A 2,000-character chunk would become 2,000 tokens—way too slow, and the model would struggle to remember the start of a paragraph!
* **If it used whole words only:** Every new Python variable like `my_custom_vllm_tensor_v2` wouldn't exist in the dictionary (`<UNK>` error!).
* **Subwords give the best of both worlds:** Common words stay short (`1` token), while brand-new Python variables break cleanly into readable syllables!

---

## 3. Step 3: PyTorch Tensors, CPU RAM, and GPU VRAM

When you run:
```python
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
```

### What is a Tensor?
A **Tensor (`torch.Tensor`)** is PyTorch's version of a NumPy array—with one critical difference in memory hardware:

| Container | Where Memory Is Allocated (C Analogy) | Can GPU Compute On It? |
| :--- | :--- | :---: |
| **Python `list`** | Scattered heap objects (`malloc` per box) | ❌ |
| **NumPy `ndarray`** | Contiguous **CPU RAM** (`malloc`) | ❌ |
| **PyTorch CPU Tensor** | Contiguous **CPU RAM** (`malloc`) | ❌ |
| **PyTorch GPU Tensor** | Contiguous **GPU VRAM** (`cudaMalloc`) | ✅ |

### What happens inside `model_inputs`?
`tokenizer([text], return_tensors="pt")` builds two 2D Tensors in CPU RAM:
1. **`input_ids`**: shape `(1, seq_len)` — e.g. `[[151644, 872, 198, ...]]` (batch size `1` × `seq_len` tokens).
2. **`attention_mask`**: shape `(1, seq_len)` — `[[1, 1, 1, ...]]` (`1` = real token, `0` = padding if batching sentences of different lengths).

Then **`.to(model.device)`** copies those two tiny tensors across the PCIe slot (`cudaMemcpy`) into your **GPU VRAM**, right next to the model weights!

### What is sitting inside VRAM when `Qwen3-0.6B` loads?
`AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", torch_dtype="auto")`:
* Reads **`600,000,000` (`0.6B`) trained floating-point numbers** from `model.safetensors`.
* Because `torch_dtype="auto"` uses **`bfloat16` / `float16`** (2 bytes per float), it allocates **`600M × 2 bytes ≈ 1.2 GB` in VRAM**.
* Calling **`with torch.no_grad():`** during answering tells PyTorch: *"We are only running forward inference, NOT training—do not allocate extra VRAM for calculus gradients!"*

---

## 4. Step 4: `embed_tokens` — Every Token Gets a Meaning Arrow

Now the forward pass begins inside `model`!

The very first layer is `model.embed_tokens`, a giant lookup table of shape **`(151,936 × 1,024)`**:
* Every one of the `151,936` words/pieces in Qwen's dictionary has its own **1,024-number Meaning Arrow**.
* Input tensor shape `(1, seq_len)` turns into a **3D Tensor of shape `(1, seq_len, 1024)`**!

```text
Token ID:  "endpoint" (16204)  ──►  embed_tokens[16204]  ──►  [0.012, -0.084, 0.219, ... (1024 floats)]
Token ID:  "LoRA"     (...)    ──►  embed_tokens[...]    ──►  [-0.141, 0.305, 0.008, ... (1024 floats)]
```

**Important limitation at Step 4:**  
Right now, each token's arrow only knows its **static dictionary definition**. The word `"bank"` in `"river bank"` and `"bank account"` has the **exact same starting arrow**.  
Fixing that is the job of the **28 Transformer Layers**!

---

## 5. Step 5: Inside the 28 Transformer Layers (How the Model "Thinks")

Think of the `(seq_len × 1024)` grid as **`seq_len` arrows riding down an assembly line (called the Residual Stream)** through **28 consecutive workstations (Layers 0 to 27)**.

Each workstation **does not replace** a token's arrow—it **adds notes onto it**:
$$\text{Arrow}_{\text{after}} = \text{Arrow}_{\text{before}} + \text{Attention\_Update} + \text{MLP\_Update}$$

Inside **every single layer**, the exact same 4 steps repeat on every arrow:

```text
           Incoming Arrow (1,024 floats)
                 │
                 ├───────────────────────────────┐  (Skip / Residual Wire)
                 ▼                               │
          1. RMSNorm (stabilize scale)           │
                 ▼                               │
          2. Self-Attention                      │
             (Tokens talk to earlier tokens!)    │
                 │                               │
                 ▼                               │
                 +  ◄────────────────────────────┘
                 │
                 ├───────────────────────────────┐  (Skip / Residual Wire)
                 ▼                               │
          3. RMSNorm (stabilize scale)           │
                 ▼                               │
          4. MLP / SwiGLU Feed-Forward           │
             (Fact & pattern memory bank)        │
                 │                               │
                 ▼                               │
                 +  ◄────────────────────────────┘
                 │
                 ▼
           Refined Arrow (1,024 floats) ──► Next Layer!
```

---

### Deep Dive Into the Two Engines Inside Every Layer

#### Engine A: Self-Attention (The Context Detective)
Suppose the text is:
> `"Send POST to /v1/load_lora_adapter. Question: What endpoint loads LoRA?"`

How does the final token **`"?"`** find out the answer is **`/v1/load_lora_adapter`**?

Inside Attention, learned weight matrices project every token's arrow into **3 specialized mini-arrows**:
1. **Query (`Q`):** *"What information am I searching for right now?"*
   * Token `"?"` builds a `Q` arrow meaning: *"Looking for an HTTP endpoint related to loading LoRA!"*
2. **Key (`K`):** *"What label/tag do I advertise to others?"*
   * Token `"/v1/load_lora_adapter"` builds a `K` arrow meaning: *"I am an HTTP API route in the LoRA context!"*
   * Token `"the"` builds a `K` arrow meaning: *"Just filler grammar."*
3. **Value (`V`):** *"If you match my Key, here is the actual payload to copy!"*

Then the GPU runs **Dot Product (`@`)** between `Q` and every earlier token's `K` (**exact same math as `VectorIndex`!**):
* `Q("?") @ K("/v1/load_lora_adapter")` $\rightarrow$ **High score (`92%` attention weight!)**
* `Q("?") @ K("POST")` $\rightarrow$ **Small score (`6%`)**
* `Q("?") @ K("the")` $\rightarrow$ **Zero score (`0.1%`)**

Finally, it blends their `V` payloads together:  
`0.92 * V("/v1/load_lora_adapter") + 0.06 * V("POST") + ...` and **adds it straight onto `"?"`'s arrow!**

* **Causal Mask (No Cheating!):** Before taking percentages (Softmax), Attention puts `-infinity` on all *future* tokens (`j > i`) so token #5 can only attend to tokens `#1..#5`.
* **RoPE (Rotary Position Embedding):** Slightly rotates `Q` and `K` arrows depending on word position (`1st`, `2nd`, `50th`) so `"A calls B"` and `"B calls A"` never look identical!
* **Multi-Head / GQA:** Instead of 1 detective looking at everything, `Qwen3-0.6B` runs **16 Attention Heads in parallel**—one head tracks Python indentation, one tracks variable names, one tracks subject-verb grammar, one tracks pronouns (`"it"` $\to$ `"LoRA"`)!

#### Engine B: MLP / SwiGLU (Where Knowledge Lives)
After Attention copies context into the arrow, the **MLP (Multi-Layer Perceptron)** runs on each token independently:
* Expands the `1,024`-D arrow up to `3,072` dimensions, filters out negative signals (**SwiGLU** gate), and compresses back down to `1,024`.
* Think of the MLP weights as **millions of learned "If-Then" detectors**:
  * *"IF the arrow has `[HTTP] + [POST] + [LoRA]`, THEN add `[endpoint] + [/v1/load_lora_adapter]` features!"*
  * This is where most of the **600 million floats** actually live (~2/3 of the model!)—it acts as the model's compressed encyclopedia of English, logic, and Python!

---

### How the Arrow Changes From Layer 0 $\longrightarrow$ Layer 27 (Concrete Example!)

Follow the **very last token's arrow** on our LoRA prompt as it travels through `Qwen3-0.6B`:

| Layer Depth | What Those Layers Do | What the Last Token's Arrow Represents Now |
| :--- | :--- | :--- |
| **Input (`embed_tokens`)** | Raw word lookup | Just the token `"\n"` after `</think>\n\n`. |
| **Early Layers (`0–7`)** | **Syntax, punctuation & phrases** | Pairs `"POST"` + `"request"`, groups `"/v1"` + `"_lora_adapter"`, recognizes markdown headings & Python syntax. |
| **Middle Layers (`8–19`)** | **Intent, entity linking & reasoning** | Realizes: *"The user asked a 'What endpoint' question; the context block `[1]` explicitly defines a POST route for LoRA adapters!"* |
| **Late Layers (`20–27`)** | **Answer planning & formatting** | Stops thinking about abstract meaning and **aims the arrow directly at the exact first token to speak next**: `"To"` or `"/v1"`! |

---

## 6. Step 6: `lm_head` — Final Arrow $\longrightarrow$ Next Word (Logits)

At the end of Layer 27, we only care about the **very last token's 1,024-D arrow** (`hidden_states[0, -1, :]`).

Now `model.lm_head` multiplies that single `1,024`-D arrow against a matrix of **`(1,024 × 151,936)`** (one `1,024`-D arrow for every word in Qwen's vocabulary):

$$\underbrace{\text{Final Arrow}}_{(1 \times 1024)} \mathbin{\texttt{@}} \underbrace{\texttt{lm\_head}}_{(1024 \times 151,936)} = \underbrace{\text{Logits}}_{(151,936,)}$$

Out pops **151,936 raw scores (logits)**:
```text
"To"     -> +16.84  (Winner with do_sample=False!)
"The"    -> +15.92
"/v1"    -> +14.10
"POST"   -> +11.45
...
"banana" ->  -4.81
```

### Picking the Winner: Greedy vs. Sampling
* **Greedy (`do_sample=False` / `argmax`):** Always picks the single highest logit (`"To"`). Deterministic, repeatable, and **best for factual RAG** where we don't want creative guessing!
* **Sampling (`do_sample=True`, `temperature=0.6`):** Converts logits into percentages via **Softmax** and rolls weighted dice—good for creative writing, risky for factual code Q&A.

---

## 7. Step 7: The Autoregressive Loop & KV-Cache (Why `model.generate()` Is Fast)

To write a full sentence, `model.generate()` repeats Step 4–6 in a loop, **one token at a time**:

1. Predict `"To"` $\longrightarrow$ append `"To"` to prompt.
2. Predict `" dynamically"` $\longrightarrow$ append `" dynamically"`.
3. ...
4. Predict `<|im_end|>` (`151645`) $\longrightarrow$ **STOP!**

### Wait—Doesn't Re-Reading 3,000 Tokens Every Word Take Forever? (**KV-Cache!**)
Without optimization, generating 100 words on a 3,000-token prompt would re-run the 28 layers over `3,000 + 3,001 + ...` tokens = **300,000 token passes**!

**How `use_cache=True` (KV-Cache) solves this inside `model.generate()`:**
1. **Prefill Phase (Step 1):** Runs all `3,000` prompt tokens in **parallel** on GPU, and **saves every token's `Key` (`K`) and `Value` (`V`) tensors in GPU VRAM**.
2. **Decode Phase (Steps 2–100):** The prompt never changes! So on every new word, the GPU **only pushes the 1 brand-new token** through the 28 layers, and looks up the cached `K` and `V` tensors for all earlier tokens from VRAM!

That turns `300,000` token passes into **`3,000 + 99`**, making `model.generate()` **15×–20× faster**!

---

## 8. Putting It All Back Into Python (`test.py` Lines 31–41)

```python
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
answer = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
```
1. `generated_ids` has shape `(1, prompt_len + answer_len)` (input + output glued together).
2. `[len(model_inputs.input_ids[0]):]` slices away your prompt so only the **newly generated tokens** remain.
3. `tokenizer.decode(..., skip_special_tokens=True)` converts `[1249, 25140, ..., 151645]` back into clean human text and strips `<|im_end|>`.

---

## Quick Glossary Cheat Sheet

| Term | Meaning in Plain English |
| :--- | :--- |
| **Token / Subword** | A chunk of text (~3–4 chars) mapped to an integer ID (`0..151,935`). |
| **Tensor** | A PyTorch multi-dimensional array that can live in **GPU VRAM**. |
| **Weights (`0.6B`)** | The `600M` learned `bfloat16`/`float16` numbers (~1.2 GB) loaded into VRAM. |
| **Residual Stream** | The `1,024`-D arrow conveyor belt carried and updated from Layer 0 to Layer 27. |
| **Attention (`Q, K, V`)** | Dot-product (`@`) matching so tokens pull relevant facts from earlier tokens. |
| **MLP / Feed-Forward** | The giant pattern-matching memory banks inside each layer. |
| **Logits** | Raw scores across all `151,936` dictionary tokens before picking the next token. |
| **KV-Cache** | Saving earlier tokens' `K` and `V` vectors in VRAM so `.generate()` doesn't recompute the prompt on every new word. |
