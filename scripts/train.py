from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gpt_small.model import GPTConfig, GPTLanguageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sanity_checks", action="store_true")
    return parser.parse_args()


def get_batch(split: str, train_data: torch.Tensor, val_data: torch.Tensor, batch_size: int, block_size: int, device: str):
    data = train_data if split == "train" else val_data
    if len(data) <= block_size + 1:
        raise ValueError("dataset too small for selected block_size")
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    if x.shape != y.shape or x.shape != (batch_size, block_size):
        raise ValueError("batch/target shapes must match")
    return x.to(device), y.to(device)


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir

    train_path = data_dir / "train.pt"
    val_path = data_dir / "val.pt"
    meta_path = data_dir / "meta.json"
    for p in (train_path, val_path, meta_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run preprocess first.")

    train_data = torch.load(train_path, weights_only=True)
    val_data = torch.load(val_path, weights_only=True)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    config = GPTConfig(
        vocab_size=meta["vocab_size"],
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = GPTLanguageModel(config).to(args.device)

    if args.sanity_checks:
        xb, yb = get_batch("train", train_data, val_data, args.batch_size, args.block_size, args.device)
        if xb.shape != (args.batch_size, args.block_size):
            raise ValueError("unexpected batch shape")
        if yb.shape != (args.batch_size, args.block_size):
            raise ValueError("unexpected target shape")
        print("Data/batching sanity checks passed.")

    print("Scaffold is ready. Next steps for you:")
    print("1) Implement GPTLanguageModel.forward in src/gpt_small/model.py")
    print("2) Implement GPTLanguageModel.generate in src/gpt_small/model.py")
    print("3) Add optimizer + training loop in scripts/train.py")
    print("4) Add periodic eval, logging, and checkpoint save/resume")
    print(f"Model initialized with vocab_size={config.vocab_size}, block_size={config.block_size} on {args.device}.")

    # Keep a reference to avoid lint-like unused-variable complaints in future setup.
    _ = model


if __name__ == "__main__":
    main()
