# tiny-gpt-from-scratch

A small, focused repo for learning and implementing a character-level GPT on tiny Shakespeare.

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
3. Train:
   - `python scripts/train.py --max_iters 500`
4. Generate:
   - `python scripts/generate.py --prompt "ROMEO:" --max_new_tokens 200`

## Debug-first guardrails included

- tensor shape assertions in model forward pass
- causal mask shape checks
- batching sanity checks
- optional one-batch overfit sanity check (`--sanity_checks`)
- periodic train/val loss eval, tokens/sec logging, sample text logging

## Checkpointing and Colab reliability

Training saves checkpoints periodically and supports resume:
- save interval: `--checkpoint_every`
- resume path: `--resume_from`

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
