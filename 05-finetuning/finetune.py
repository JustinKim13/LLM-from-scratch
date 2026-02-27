# Chapter 6 & 7 — Finetuning
#
# Covers:
#   - Instruction finetuning vs. classification finetuning
#   - Preparing labeled datasets: prompt-response pairs formatted for SFT
#   - Classification head: replacing the final projection with a binary/multi-class layer
#   - Freezing lower layers to preserve pretrained representations
#   - Supervised finetuning (SFT) training loop on instruction data
#   - Alpaca-style prompt templates: ### Instruction / ### Input / ### Response
#   - Evaluating instruction-following quality vs. raw perplexity
#   - Saving LoRA / full-weight finetuned checkpoints
