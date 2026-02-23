#!/usr/bin/env python3
"""
sweep.py -- Run ablation experiments automatically.
=======================================================

Defines experiment configs and runs them sequentially, logging everything
to results/runs.csv so analyze.py can plot the results.

Usage
-----
    python sweep.py                      # run all ablations
    python sweep.py --ablation model     # run only model-size ablation
    python sweep.py --ablation data      # run only data-vs-steps ablation
    python sweep.py --ablation batch     # run only batch-size/LR ablation
    python sweep.py --ablation context   # run only context-length ablation
    python sweep.py --dry_run            # print configs without running
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    """One experiment configuration."""
    run_id: str
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    block_size: int = 128
    batch_size: int = 64
    lr: float = 3e-4
    epochs: int = 3
    train_subset: int | None = 200000
    max_train_steps: int | None = None
    dropout: float = 0.1
    description: str = ""


# ============================================================
# Ablation A: Model size
# Question: For fixed compute, which model size is best?
# ============================================================

MODEL_SIZE_ABLATION = [
    ExperimentConfig(
        run_id="model_tiny",
        n_layer=2, n_head=2, n_embd=128,
        description="~0.7M params (tiny)",
    ),
    ExperimentConfig(
        run_id="model_small",
        n_layer=4, n_head=4, n_embd=256,
        description="~5.3M params (small, baseline)",
    ),
    ExperimentConfig(
        run_id="model_medium",
        n_layer=6, n_head=4, n_embd=256,
        description="~7.9M params (deeper)",
    ),
    ExperimentConfig(
        run_id="model_wide",
        n_layer=4, n_head=8, n_embd=512,
        description="~21M params (wider)",
    ),
    ExperimentConfig(
        run_id="model_deep_wide",
        n_layer=8, n_head=8, n_embd=512,
        description="~40M params (deep+wide)",
    ),
]


# ============================================================
# Ablation B: Data vs steps (same total tokens seen)
# Question: More data or more epochs on less data?
# ============================================================

DATA_VS_STEPS_ABLATION = [
    ExperimentConfig(
        run_id="data_100k_ep6",
        train_subset=100000, epochs=6,
        description="100k examples x 6 epochs (more epochs, less data)",
    ),
    ExperimentConfig(
        run_id="data_200k_ep3",
        train_subset=200000, epochs=3,
        description="200k examples x 3 epochs (baseline)",
    ),
    ExperimentConfig(
        run_id="data_full_ep1",
        train_subset=None, epochs=1,
        description="Full dataset x 1 epoch (most data, fewest passes)",
    ),
]


# ============================================================
# Ablation C: Batch size and learning rate
# Question: Which batch size is most efficient?
# ============================================================

BATCH_LR_ABLATION = [
    ExperimentConfig(
        run_id="batch16_lr3e4",
        batch_size=16, lr=3e-4,
        description="BS=16, LR=3e-4",
    ),
    ExperimentConfig(
        run_id="batch32_lr3e4",
        batch_size=32, lr=3e-4,
        description="BS=32, LR=3e-4",
    ),
    ExperimentConfig(
        run_id="batch64_lr3e4",
        batch_size=64, lr=3e-4,
        description="BS=64, LR=3e-4 (baseline)",
    ),
    ExperimentConfig(
        run_id="batch128_lr6e4",
        batch_size=128, lr=6e-4,
        description="BS=128, LR=6e-4 (linear scaling rule)",
    ),
    ExperimentConfig(
        run_id="batch64_lr1e3",
        batch_size=64, lr=1e-3,
        description="BS=64, LR=1e-3 (higher LR)",
    ),
    ExperimentConfig(
        run_id="batch64_lr1e4",
        batch_size=64, lr=1e-4,
        description="BS=64, LR=1e-4 (lower LR)",
    ),
]


# ============================================================
# Ablation D: Context length
# Question: Does longer context justify the cost?
# ============================================================

CONTEXT_ABLATION = [
    ExperimentConfig(
        run_id="ctx64",
        block_size=64, batch_size=128,
        description="Context=64, BS=128 (short context, big batch)",
    ),
    ExperimentConfig(
        run_id="ctx128",
        block_size=128, batch_size=64,
        description="Context=128, BS=64 (baseline)",
    ),
    ExperimentConfig(
        run_id="ctx256",
        block_size=256, batch_size=32,
        description="Context=256, BS=32 (long context, smaller batch)",
    ),
]


# ============================================================
# Registry
# ============================================================

ALL_ABLATIONS = {
    "model": ("Model Size", MODEL_SIZE_ABLATION),
    "data": ("Data vs Steps", DATA_VS_STEPS_ABLATION),
    "batch": ("Batch Size & LR", BATCH_LR_ABLATION),
    "context": ("Context Length", CONTEXT_ABLATION),
}


def build_command(cfg: ExperimentConfig) -> list[str]:
    """Build the python run.py command for an experiment config."""
    cmd = [
        sys.executable, "run.py",
        "--run_id", cfg.run_id,
        "--n_layer", str(cfg.n_layer),
        "--n_head", str(cfg.n_head),
        "--n_embd", str(cfg.n_embd),
        "--block_size", str(cfg.block_size),
        "--batch_size", str(cfg.batch_size),
        "--lr", str(cfg.lr),
        "--epochs", str(cfg.epochs),
        "--dropout", str(cfg.dropout),
    ]
    if cfg.train_subset is not None:
        cmd.extend(["--train_subset", str(cfg.train_subset)])
    if cfg.max_train_steps is not None:
        cmd.extend(["--max_train_steps", str(cfg.max_train_steps)])
    return cmd


def run_sweep(ablation_names: list[str], dry_run: bool = False) -> None:
    """Run all experiments in the specified ablations."""
    for name in ablation_names:
        title, configs = ALL_ABLATIONS[name]
        print(f"\n{'#' * 70}")
        print(f"  ABLATION: {title}  ({len(configs)} runs)")
        print(f"{'#' * 70}\n")

        for i, cfg in enumerate(configs, 1):
            cmd = build_command(cfg)
            print(f"  [{i}/{len(configs)}] {cfg.run_id}: {cfg.description}")
            print(f"           cmd: {' '.join(cmd)}")

            if dry_run:
                print("           (dry run -- skipping)\n")
                continue

            print()
            result = subprocess.run(cmd, cwd=".")
            if result.returncode != 0:
                print(f"\n  WARNING: {cfg.run_id} exited with code {result.returncode}\n")
            print()

    if not dry_run:
        print(f"\n{'=' * 70}")
        print(f"  All sweeps complete!  Results logged to results/runs.csv")
        print(f"  Run 'python analyze.py' to generate plots.")
        print(f"{'=' * 70}\n")


def main():
    p = argparse.ArgumentParser(
        description="Run ablation experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ablation",
        type=str,
        nargs="+",
        choices=list(ALL_ABLATIONS.keys()) + ["all"],
        default=["all"],
        help="Which ablation(s) to run",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing",
    )
    args = p.parse_args()

    if "all" in args.ablation:
        names = list(ALL_ABLATIONS.keys())
    else:
        names = args.ablation

    run_sweep(names, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
