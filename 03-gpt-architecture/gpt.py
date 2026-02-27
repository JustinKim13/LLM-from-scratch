# Chapter 4 — GPT Architecture
#
# Covers:
#   - Layer normalization (pre-norm placement for training stability)
#   - GELU activation function
#   - Feed-forward network (position-wise MLP inside each transformer block)
#   - Shortcut (residual) connections
#   - Full transformer block: LayerNorm → Attention → Residual → LayerNorm → FFN → Residual
#   - Assembling the complete GPT-2 style model:
#       token embeddings + positional embeddings → N transformer blocks → output projection
