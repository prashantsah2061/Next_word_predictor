#!/usr/bin/env python3
"""
run.py -- CLI entry point for the Minimal GPT project.

Usage
-----
    python run.py                                # train (default)
    python run.py --sanity_check                 # quick overfit test
    python run.py --interact                     # interactive generation
    python run.py --device cuda --epochs 2       # GPU training
"""

from __future__ import annotations

import argparse

from training.interact import interact
from training.sanity import sanity_check
from training.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a tiny GPT on WikiText-103",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model architecture
    g = p.add_argument_group("Model")
    g.add_argument("--block_size", type=int, default=128, help="Context length")
    g.add_argument("--n_layer", type=int, default=4, help="Transformer layers")
    g.add_argument("--n_head", type=int, default=4, help="Attention heads")
    g.add_argument("--n_embd", type=int, default=256, help="Embedding dimension")
    g.add_argument("--dropout", type=float, default=0.1, help="Dropout rate")
    g.add_argument(
        "--vocab_size",
        type=int,
        default=8192,
        help="BPE vocab size (only when training a new tokenizer)",
    )

    # Training
    g = p.add_argument_group("Training")
    g.add_argument("--batch_size", type=int, default=16)
    g.add_argument("--epochs", type=int, default=1)
    g.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    g.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Stop after N gradient steps (default: full epochs)",
    )
    g.add_argument("--log_interval", type=int, default=100, help="Log every N steps")
    g.add_argument(
        "--train_subset",
        type=int,
        default=None,
        help="Use only this many text examples from train split (saves RAM)",
    )

    # Paths
    g = p.add_argument_group("Paths")
    g.add_argument("--tokenizer_dir", type=str, default="tokenizer")
    g.add_argument("--save_dir", type=str, default="checkpoints")
    g.add_argument("--results_dir", type=str, default="results",
                   help="Directory for CSV logs (runs.csv, per-epoch CSVs)")
    g.add_argument("--run_id", type=str, default=None,
                   help="Unique run identifier (auto-generated if omitted)")

    # Generation (interact mode)
    g = p.add_argument_group("Generation")
    g.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (interact mode)",
    )
    g.add_argument(
        "--top_k",
        type=int,
        default=40,
        help="Top-k sampling cutoff (interact mode)",
    )
    g.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Max tokens to generate per prompt (interact mode)",
    )

    # Misc
    g = p.add_argument_group("Misc")
    g.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'cpu', 'cuda', 'mps', or 'auto'",
    )
    g.add_argument("--seed", type=int, default=42, help="Random seed")
    g.add_argument(
        "--sanity_check",
        action="store_true",
        help="Run a quick overfit test instead of full training",
    )
    g.add_argument(
        "--interact",
        action="store_true",
        help="Load a checkpoint and enter interactive generation mode",
    )

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.interact:
        interact(args)
    elif args.sanity_check:
        sanity_check(args)
    else:
        train(args)
