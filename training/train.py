"""Main training loop, evaluation, and structured logging."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict
from datetime import datetime

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import LMDataset
from data.tokenizer_utils import build_tokenizer, load_tokenizer, tokenize_split
from model.config import GPTConfig
from model.gpt import GPTMini
from utils.helpers import get_device, set_seed


# ------------------------------------------------------------------
# CSV column definitions (single source of truth)
# ------------------------------------------------------------------

RUNS_CSV_COLUMNS = [
    "run_id", "timestamp", "seed", "device",
    # model
    "n_layer", "n_head", "n_embd", "block_size", "vocab_size", "n_params",
    # training config
    "batch_size", "lr", "dropout", "epochs_cfg", "max_train_steps_cfg", "train_subset",
    # data
    "train_tokens", "val_tokens", "train_seqs", "val_seqs",
    # results
    "epochs_completed", "steps", "total_tokens_seen",
    "final_train_loss", "best_val_loss", "best_val_ppl",
    # compute
    "wall_time_sec", "tokens_per_sec",
    # gpu
    "gpu_mem_peak_mb",
]

EPOCHS_CSV_COLUMNS = [
    "run_id", "epoch", "train_loss", "val_loss", "val_ppl",
    "epoch_time_sec", "cumulative_steps", "cumulative_tokens",
]


# ------------------------------------------------------------------
# Logging helpers
# ------------------------------------------------------------------

def _append_csv(path: str, columns: list[str], row: dict) -> None:
    """Append a single row to a CSV file, creating it with headers if needed."""
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _gpu_peak_mb() -> float:
    """Return peak GPU memory allocated in MB (0.0 if no CUDA)."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: GPTMini, dataloader: DataLoader, device: str) -> float:
    """Return mean cross-entropy loss over *dataloader*."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        total_batches += 1
    avg_loss = total_loss / max(total_batches, 1)
    model.train()
    return avg_loss


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Full training run: data -> tokenizer -> model -> train -> evaluate."""
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"[device] {device}")

    # ---- Run ID --------------------------------------------------
    run_id = getattr(args, "run_id", None)
    if not run_id:
        run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results_dir = getattr(args, "results_dir", "results")
    os.makedirs(results_dir, exist_ok=True)
    print(f"[run] {run_id}  (results -> {results_dir}/)")

    # Reset peak GPU memory counter
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # ---- Data ----------------------------------------------------
    print("[data] Loading WikiText-103 ...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1")

    # ---- Tokenizer -----------------------------------------------
    tok_path = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        print(f"[tokenizer] Loading from {tok_path}")
        tokenizer = load_tokenizer(args.tokenizer_dir)
    else:
        print("[tokenizer] Training byte-level BPE (this may take a few minutes) ...")

        def _train_texts():
            for ex in ds["train"]:
                t = ex["text"].strip()
                if t:
                    yield t

        tokenizer = build_tokenizer(_train_texts(), args.vocab_size, args.tokenizer_dir)

    vocab_size = tokenizer.get_vocab_size()
    print(f"[tokenizer] vocab_size = {vocab_size}")

    # ---- Tokenize splits -----------------------------------------
    max_train = args.train_subset if args.train_subset else None
    print("[data] Tokenizing train split ...")
    train_ids = tokenize_split(
        ds["train"], tokenizer, max_examples=max_train, desc="Train tokenize"
    )
    print("[data] Tokenizing validation split ...")
    val_ids = tokenize_split(ds["validation"], tokenizer, desc="Val tokenize")
    print(f"[data] Train tokens: {len(train_ids):,}   Val tokens: {len(val_ids):,}")

    # ---- Datasets & loaders --------------------------------------
    block_size = args.block_size
    train_ds = LMDataset(train_ids, block_size)
    val_ds = LMDataset(val_ids, block_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    print(f"[data] Train seqs: {len(train_ds):,}   Val seqs: {len(val_ds):,}")

    # ---- Model ---------------------------------------------------
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPTMini(config).to(device)
    n_params = model.count_parameters()
    print(
        f"[model] GPTMini  layers={config.n_layer}  heads={config.n_head}  "
        f"embd={config.n_embd}  params={n_params:,}"
    )

    # ---- Optimizer -----------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # ---- Training ------------------------------------------------
    os.makedirs(args.save_dir, exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0
    log_interval = args.log_interval
    max_steps = args.max_train_steps
    total_wall_time = 0.0
    epochs_completed = 0
    final_train_loss = 0.0

    # Per-epoch CSV path
    epochs_csv_path = os.path.join(results_dir, f"{run_id}_epochs.csv")

    print(f"\n{'=' * 60}")
    print(f"  Training for {args.epochs} epoch(s)   "
          f"(max_steps={'unlimited' if max_steps is None else max_steps})")
    print(f"{'=' * 60}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_steps += 1
            global_step += 1

            if global_step % log_interval == 0:
                avg = epoch_loss / epoch_steps
                pbar.set_postfix(loss=f"{avg:.4f}", step=global_step)

            if max_steps and global_step >= max_steps:
                break

        epoch_time = time.time() - t0
        total_wall_time += epoch_time
        train_avg = epoch_loss / max(epoch_steps, 1)
        final_train_loss = train_avg
        epochs_completed = epoch

        # ---- Validation ------------------------------------------
        val_loss = evaluate(model, val_loader, device)
        val_ppl = math.exp(min(val_loss, 20.0))  # clamp to avoid overflow

        print(
            f"  Epoch {epoch} | train loss {train_avg:.4f} | "
            f"val loss {val_loss:.4f} | val ppl {val_ppl:.2f} | "
            f"time {epoch_time:.1f}s"
        )

        # ---- Log epoch to CSV ------------------------------------
        cumulative_tokens = global_step * args.batch_size * block_size
        _append_csv(epochs_csv_path, EPOCHS_CSV_COLUMNS, {
            "run_id": run_id,
            "epoch": epoch,
            "train_loss": round(train_avg, 6),
            "val_loss": round(val_loss, 6),
            "val_ppl": round(val_ppl, 4),
            "epoch_time_sec": round(epoch_time, 2),
            "cumulative_steps": global_step,
            "cumulative_tokens": cumulative_tokens,
        })

        # ---- Checkpoint ------------------------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(args.save_dir, "best_model.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_loss": val_loss,
                },
                ckpt_path,
            )
            print(f"  -> Best checkpoint saved to {ckpt_path}")

        if max_steps and global_step >= max_steps:
            print("  Reached max_train_steps -- stopping.")
            break

    # ---- Save config ---------------------------------------------
    cfg_path = os.path.join(args.save_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(asdict(config), f, indent=2)

    # ---- Compute summary -----------------------------------------
    total_tokens_seen = global_step * args.batch_size * block_size
    tokens_per_sec = total_tokens_seen / max(total_wall_time, 1e-6)
    best_ppl = math.exp(min(best_val_loss, 20.0))

    # ---- Final summary -------------------------------------------
    print(f"\n{'=' * 60}")
    print(f"  FINAL SUMMARY  ({run_id})")
    print(f"{'=' * 60}")
    print(f"  Model params     : {n_params:,}")
    print(f"  Training steps   : {global_step:,}")
    print(f"  Total tokens     : {total_tokens_seen:,}")
    print(f"  Wall time        : {total_wall_time:.1f}s")
    print(f"  Tokens/sec       : {tokens_per_sec:,.0f}")
    print(f"  Final train loss : {final_train_loss:.4f}")
    print(f"  Best val loss    : {best_val_loss:.4f}")
    print(f"  Best val ppl     : {best_ppl:.2f}")
    print(f"  GPU peak mem     : {_gpu_peak_mb():.0f} MB")
    print(f"  Checkpoint       : {os.path.join(args.save_dir, 'best_model.pt')}")
    print(f"  Tokenizer        : {os.path.join(args.tokenizer_dir, 'tokenizer.json')}")
    print(f"  Epoch log        : {epochs_csv_path}")
    print(f"{'=' * 60}\n")

    # ---- Log run summary to runs.csv -----------------------------
    runs_csv_path = os.path.join(results_dir, "runs.csv")
    _append_csv(runs_csv_path, RUNS_CSV_COLUMNS, {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "seed": args.seed,
        "device": device,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_embd": config.n_embd,
        "block_size": config.block_size,
        "vocab_size": config.vocab_size,
        "n_params": n_params,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "dropout": args.dropout,
        "epochs_cfg": args.epochs,
        "max_train_steps_cfg": args.max_train_steps or "",
        "train_subset": args.train_subset or "full",
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_seqs": len(train_ds),
        "val_seqs": len(val_ds),
        "epochs_completed": epochs_completed,
        "steps": global_step,
        "total_tokens_seen": total_tokens_seen,
        "final_train_loss": round(final_train_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_ppl": round(best_ppl, 4),
        "wall_time_sec": round(total_wall_time, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "gpu_mem_peak_mb": round(_gpu_peak_mb(), 1),
    })
    print(f"[log] Run summary appended to {runs_csv_path}")

    # ---- Sample generation ---------------------------------------
    print("[generate] Sampling text from the trained model ...")
    prompt_text = "The meaning of life"
    enc = tokenizer.encode(prompt_text)
    input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
    generated = model.generate(input_ids, max_new_tokens=80, temperature=0.8, top_k=40)
    decoded = tokenizer.decode(generated[0].tolist())
    print(f"  Prompt  : {prompt_text}")
    print(f"  Output  : {decoded}\n")
