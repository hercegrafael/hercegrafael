from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1


class GPTLanguageModel(nn.Module):
    """
    Starter skeleton.
    Implement your own GPT blocks, forward pass, loss, and generation logic here.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        if idx.dim() != 2:
            raise ValueError("idx must be shape (B, T)")
        _, t = idx.shape
        if t > self.config.block_size:
            raise ValueError("input sequence longer than block_size")
        raise NotImplementedError("Implement attention blocks, logits computation, and loss.")

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        raise NotImplementedError("Implement autoregressive token generation.")
