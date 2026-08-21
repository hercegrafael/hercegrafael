from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gpt_small.model import GPTConfig, GPTLanguageModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--max_iters", type=int, default=500)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--checkpoint_every", type=int, default=250)
    parser.add_argument("--resume_from", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--sanity_checks", action="store_true")
    return parser.parse_args()


def load_meta(meta_path: Path) -> dict:
    return json.loads(meta_path.read_text(encoding="utf-8"))


def get_batch(split: str, train_data: torch.Tensor, val_data: torch.Tensor, batch_size: int, block_size: int, device: str):
    data = train_data if split == "train" else val_data
    assert len(data) > block_size + 1, "dataset too small for selected block_size"

    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])

    assert x.shape == y.shape == (batch_size, block_size), "batch/target shapes must match"
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: GPTLanguageModel, train_data: torch.Tensor, val_data: torch.Tensor, args: argparse.Namespace):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(split, train_data, val_data, args.batch_size, args.block_size, args.device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def run_sanity_checks(model: GPTLanguageModel, train_data: torch.Tensor, val_data: torch.Tensor, args: argparse.Namespace) -> None:
    x, y = get_batch("train", train_data, val_data, args.batch_size, args.block_size, args.device)
    logits, loss = model(x, y)
    assert logits.shape == (args.batch_size, args.block_size, model.config.vocab_size), "unexpected logits shape"
    assert torch.isfinite(loss), "loss must be finite"

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    x1, y1 = get_batch("train", train_data, val_data, args.batch_size, args.block_size, args.device)
    _, l0 = model(x1, y1)
    start_loss = l0.item()
    for _ in range(10):
        _, l = model(x1, y1)
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
    _, l1 = model(x1, y1)
    end_loss = l1.item()
    assert end_loss <= start_loss, "one-batch overfit sanity check failed"


def save_checkpoint(path: Path, model: GPTLanguageModel, optimizer: torch.optim.Optimizer, step: int, args: argparse.Namespace) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "args": vars(args),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    data_dir = args.data_dir
    train_data = torch.load(data_dir / "train.pt")
    val_data = torch.load(data_dir / "val.pt")
    meta = load_meta(data_dir / "meta.json")

    config = GPTConfig(
        vocab_size=meta["vocab_size"],
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )

    model = GPTLanguageModel(config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    start_iter = 0
    if args.resume_from is not None:
        ckpt = torch.load(args.resume_from, map_location=args.device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_iter = int(ckpt["step"]) + 1
        print(f"Resumed from {args.resume_from} at step {start_iter}")

    if args.sanity_checks:
        run_sanity_checks(model, train_data, val_data, args)
        print("Sanity checks passed.")

    t0 = time.time()
    tokens_since_log = 0

    for step in range(start_iter, args.max_iters):
        if step % args.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, args)
            print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            sample_ctx = torch.zeros((1, 1), dtype=torch.long, device=args.device)
            sample = model.generate(sample_ctx, max_new_tokens=120)[0].tolist()
            itos = {int(k): v for k, v in meta["itos"].items()}
            text = "".join(itos[t] for t in sample)
            print("sample:")
            print(text)

        xb, yb = get_batch("train", train_data, val_data, args.batch_size, args.block_size, args.device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        tokens_since_log += args.batch_size * args.block_size
        if step % args.log_interval == 0 and step > start_iter:
            dt = time.time() - t0
            tps = tokens_since_log / max(dt, 1e-6)
            print(f"step {step}: loss {loss.item():.4f}, tokens/sec {tps:.2f}")
            t0 = time.time()
            tokens_since_log = 0

        if (step + 1) % args.checkpoint_every == 0:
            ckpt_path = args.out_dir / f"ckpt_step_{step + 1}.pt"
            save_checkpoint(ckpt_path, model, optimizer, step, args)
            print(f"saved checkpoint: {ckpt_path}")

    final_ckpt = args.out_dir / "ckpt_final.pt"
    save_checkpoint(final_ckpt, model, optimizer, args.max_iters - 1, args)
    print(f"saved final checkpoint: {final_ckpt}")


if __name__ == "__main__":
    main()
