"""Sanity check -- overfit a tiny subset to verify the model can learn."""

from __future__ import annotations

import argparse
import os

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from data.dataset import LMDataset
from data.tokenizer_utils import build_tokenizer, load_tokenizer, tokenize_split
from model.config import GPTConfig
from model.gpt import GPTMini
from utils.helpers import get_device, set_seed


def sanity_check(args: argparse.Namespace) -> None:
    """Overfit ~1 000 sequences to verify the model can drive loss toward zero."""
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"[sanity] device = {device}")

    # ---- Data & tokenizer ----------------------------------------
    print("[sanity] Loading data ...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1")

    tok_path = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        tokenizer = load_tokenizer(args.tokenizer_dir)
    else:
        def _texts():
            for ex in ds["train"]:
                t = ex["text"].strip()
                if t:
                    yield t

        tokenizer = build_tokenizer(_texts(), args.vocab_size, args.tokenizer_dir)

    vocab_size = tokenizer.get_vocab_size()

    # Grab a small slice -- enough for ~1 000 sequences
    train_ids = tokenize_split(ds["train"], tokenizer, max_examples=500, desc="Sanity data")
    block_size = args.block_size
    n_seqs = min(1000, (len(train_ids) - 1) // block_size)
    train_ids = train_ids[: n_seqs * block_size + 1]

    train_ds = LMDataset(train_ids, block_size)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True
    )

    # ---- Model (dropout = 0 for pure overfit) --------------------
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=0.0,
    )
    model = GPTMini(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(
        f"[sanity] {len(train_ds)} sequences, params={model.count_parameters():,}, "
        f"overfitting for 20 epochs ..."
    )

    model.train()
    for epoch in range(1, 21):
        total_loss = 0.0
        n_batches = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        avg = total_loss / max(n_batches, 1)
        print(f"  epoch {epoch:2d}  loss {avg:.4f}")

    if avg < 1.0:
        print("[sanity] PASSED -- loss dropped well below 1.0; model can learn.")
    else:
        print(
            "[sanity] WARNING -- loss is still above 1.0.  "
            "Try more epochs or check hyperparameters."
        )
