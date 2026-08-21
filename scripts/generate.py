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
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ckpt_final.pt"))
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    stoi = meta["stoi"]
    itos = {int(k): v for k, v in meta["itos"].items()}

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    train_args = ckpt["args"]

    config = GPTConfig(
        vocab_size=meta["vocab_size"],
        block_size=train_args["block_size"],
        n_embd=train_args["n_embd"],
        n_head=train_args["n_head"],
        n_layer=train_args["n_layer"],
        dropout=train_args["dropout"],
    )
    model = GPTLanguageModel(config).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    missing = [ch for ch in args.prompt if ch not in stoi]
    if missing:
        raise ValueError(f"Prompt contains unknown characters: {missing}")

    context_tokens = [stoi[c] for c in args.prompt]
    context = torch.tensor([context_tokens], dtype=torch.long, device=args.device)
    out = model.generate(context, max_new_tokens=args.max_new_tokens)[0].tolist()
    text = "".join(itos[t] for t in out)
    print(text)


if __name__ == "__main__":
    main()
