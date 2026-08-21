# tiny-gpt-from-scratch

A small, focused scaffold for learning and implementing your own character-level GPT on tiny Shakespeare.

## Scope (v1)

This repository intentionally covers only:
- backprop fundamentals (micrograd-level understanding)
- character-level GPT training on tiny Shakespeare

Explicitly out of scope for v1:
- chat UI
- instruction tuning / RLHF
- nanochat-scale features

## Repository layout

- `/src/gpt_small` — model and data utilities
- `/scripts` — fetch, preprocess, train, and generate entrypoints
- `/notebooks` — optional scratch notebooks
- `/data/raw` — downloaded source text
- `/data/processed` — encoded tensors and metadata
- `/checkpoints` — model checkpoints (resumable)
- `/experiments` — isolated break-and-fix experiments

## Setup

1. Create environment (Python 3.10+):
   - `python -m venv .venv`
   - `source .venv/bin/activate`
2. Install dependencies:
   - `pip install -r requirements.txt`

## Baseline workflow

1. Fetch data:
   - `python scripts/fetch_tiny_shakespeare.py`
2. Preprocess:
   - `python scripts/preprocess.py`
3. Run scaffold checks:
   - `python scripts/train.py --sanity_checks`
4. Implement your own model + training + generation code:
   - `src/gpt_small/model.py`
   - `scripts/train.py`
   - `scripts/generate.py`

## What is intentionally not pre-coded

- GPT attention blocks
- training loop and optimizer step
- evaluation loop and checkpoint logic
- text generation logic

This is deliberate so you can build it yourself end-to-end.

## Debug-first guardrails to add while implementing

- tensor shape assertions in your model forward pass
- causal mask shape checks
- batching sanity checks (`scripts/train.py --sanity_checks`)
- periodic train/val loss eval, tokens/sec logging, sample text logging

## Checkpointing and Colab reliability plan

When you implement training, include:
- periodic checkpoint save (`--checkpoint_every`)
- resume from checkpoint (`--resume_from`)

For Colab free tier:
- mount Google Drive
- set `--out_dir` to a Drive-backed path
- resume from latest checkpoint after timeout/session loss

## Learning order

1. micrograd-style backprop understanding
2. reimplement GPT flow from memory
3. compare your implementation against nanoGPT after yours works

## Milestones

- A: data pipeline + tokenizer artifacts verified
- B: end-to-end CPU training run works
- C: generated text quality improves with longer runs / GPU
- D: fresh-clone reproducibility confirmed

## Notes

Use `/experiments` for deliberate failure/debug exercises so the core training path stays clean.
