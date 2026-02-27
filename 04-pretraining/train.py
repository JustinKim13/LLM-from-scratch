# Chapter 5 — Pretraining on Unlabeled Data
#
# Covers:
#   - Next-token prediction as the pretraining objective (causal language modeling)
#   - Cross-entropy loss over a token sequence
#   - DataLoader setup: sliding-window context chunks from raw text
#   - Training loop: forward pass → loss → backward → optimizer step
#   - Learning rate scheduling and gradient clipping
#   - Tracking train/val loss curves; detecting overfitting
#   - Saving and loading model checkpoints
#   - Text generation during training (greedy decoding + temperature sampling)
#   - Loading pretrained GPT-2 weights from OpenAI into our architecture
