# LLM From Scratch

Building a transformer-based large language model entirely from first principles in PyTorch — no high-level abstractions.

The goal is to deeply understand the mechanics behind modern LLMs (tokenization → attention → pretraining → finetuning) before working with them at scale.

Structured around Sebastian Raschka's *Build a Large Language Model (From Scratch)*, with my own implementations, annotations, and experiments layered on top.

---

## Structure

```
01-tokenization/       BPE tokenizer — vocabulary construction, encode/decode, special tokens
02-attention/          Self-attention, causal masking, multi-head attention
03-gpt-architecture/   Full GPT-2 style model: LayerNorm, GELU, FFN, residual connections
04-pretraining/        Pretraining loop: next-token prediction, loss, checkpointing
05-finetuning/         Instruction finetuning (SFT) and classification finetuning
notebooks/             Visualization notebooks for attention, loss curves, generation
```

---

## Chapters

### 01 — Tokenization
Character-level tokenizer built from scratch, then Byte Pair Encoding (BPE) — the same algorithm behind GPT-2 and GPT-4. Covers vocabulary construction from a raw corpus, encoding/decoding text to token IDs, and handling unknown + special tokens (`<|endoftext|>`).

### 02 — Attention Mechanisms
From simplified dot-product self-attention (no learned weights) up to full multi-head causal attention. Implements trainable Q/K/V projections, causal masking to prevent attending to future positions, dropout regularization, and parallel attention heads with output projection.

### 03 — GPT Architecture
Assembles the complete GPT-2 style model: token embeddings + positional embeddings feeding into N transformer blocks, each with pre-norm LayerNorm, multi-head attention, GELU feed-forward network, and residual connections. Ends with a tied output projection back to vocabulary size.

### 04 — Pretraining
Next-token prediction training loop on raw text. Covers sliding-window DataLoader construction, cross-entropy loss, gradient clipping, learning rate scheduling, train/val loss tracking, text generation during training, and loading official GPT-2 weights from OpenAI.

### 05 — Finetuning
Instruction finetuning with Alpaca-style prompt templates and classification finetuning with a task-specific head. Covers dataset preparation, layer freezing, SFT training loop, and checkpoint saving.

---

## Stack

- Python 3.11+
- PyTorch 2.x
- tiktoken (OpenAI BPE reference)
- NumPy
- Matplotlib (notebooks)

---

## Status

Active — working through chapters sequentially. Each module is implemented from math → code with no library shortcuts.
