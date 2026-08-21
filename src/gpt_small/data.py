from __future__ import annotations

import json
from pathlib import Path

import torch


def build_vocab(text: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return chars, stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in text]


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[t] for t in tokens)


def preprocess_text(
    input_path: Path,
    output_dir: Path,
    split_ratio: float = 0.9,
) -> None:
    text = input_path.read_text(encoding="utf-8")
    chars, stoi, itos = build_vocab(text)
    data = torch.tensor(encode(text, stoi), dtype=torch.long)

    split_idx = int(split_ratio * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(train_data, output_dir / "train.pt")
    torch.save(val_data, output_dir / "val.pt")
    meta = {
        "vocab_size": len(chars),
        "chars": chars,
        "stoi": stoi,
        "itos": {str(k): v for k, v in itos.items()},
        "split_ratio": split_ratio,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
