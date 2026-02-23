#!/usr/bin/env python3
"""
analyze.py -- Plot scaling experiment results.
===============================================

Reads results/runs.csv and per-epoch CSVs, generates plots for each
ablation, and prints a summary table with the efficiency frontier.

Usage
-----
    python analyze.py                          # generate all plots
    python analyze.py --results_dir results    # custom results dir
    python analyze.py --no_show                # save only, don't pop up

Outputs
-------
    results/plots/
        model_size_ppl_vs_params.png
        model_size_ppl_vs_tokens.png
        model_size_ppl_vs_time.png
        data_vs_steps_comparison.png
        batch_lr_comparison.png
        context_length_comparison.png
        efficiency_frontier.png
        loss_curves.png
        summary_table.txt
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# Check for matplotlib early
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend (works without display)
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is required for plotting. Install it with:")
    print("  pip install matplotlib")
    sys.exit(1)

import csv


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------

def load_runs(results_dir: str) -> list[dict]:
    """Load results/runs.csv into a list of dicts."""
    path = os.path.join(results_dir, "runs.csv")
    if not os.path.exists(path):
        print(f"[error] {path} not found. Run some experiments first.")
        sys.exit(1)
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # Convert numeric fields
    for r in rows:
        for key in ["n_layer", "n_head", "n_embd", "block_size", "vocab_size",
                     "n_params", "batch_size", "epochs_cfg", "epochs_completed",
                     "steps", "total_tokens_seen", "train_tokens", "val_tokens",
                     "train_seqs", "val_seqs"]:
            if key in r and r[key]:
                try:
                    r[key] = int(r[key])
                except ValueError:
                    pass
        for key in ["lr", "dropout", "final_train_loss", "best_val_loss",
                     "best_val_ppl", "wall_time_sec", "tokens_per_sec",
                     "gpu_mem_peak_mb"]:
            if key in r and r[key]:
                try:
                    r[key] = float(r[key])
                except ValueError:
                    pass
    return rows


def load_epoch_csv(results_dir: str, run_id: str) -> list[dict]:
    """Load a per-epoch CSV for a given run_id."""
    path = os.path.join(results_dir, f"{run_id}_epochs.csv")
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for r in rows:
        for key in ["epoch", "cumulative_steps", "cumulative_tokens"]:
            if key in r and r[key]:
                r[key] = int(r[key])
        for key in ["train_loss", "val_loss", "val_ppl", "epoch_time_sec"]:
            if key in r and r[key]:
                r[key] = float(r[key])
    return rows


def filter_runs(runs: list[dict], prefix: str) -> list[dict]:
    """Filter runs whose run_id starts with a given prefix."""
    return [r for r in runs if r["run_id"].startswith(prefix)]


# ------------------------------------------------------------------
# Plotting helpers
# ------------------------------------------------------------------

def save_plot(fig, plots_dir: str, name: str) -> None:
    """Save figure and close."""
    path = os.path.join(plots_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


def make_bar_chart(
    runs: list[dict],
    x_key: str,
    y_key: str,
    label_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    plots_dir: str,
    filename: str,
) -> None:
    """Generic bar chart from run data."""
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [r[label_key] for r in runs]
    values = [r[y_key] for r in runs]
    x_vals = [r[x_key] for r in runs]

    bars = ax.bar(range(len(runs)), values, color="steelblue", edgecolor="black")
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    save_plot(fig, plots_dir, filename)


# ------------------------------------------------------------------
# Ablation plots
# ------------------------------------------------------------------

def plot_model_size(runs: list[dict], results_dir: str, plots_dir: str) -> None:
    """Plot model-size ablation: PPL vs params, tokens, time."""
    subset = filter_runs(runs, "model_")
    if len(subset) < 2:
        print("  [skip] model-size ablation: fewer than 2 runs found")
        return

    subset.sort(key=lambda r: r["n_params"])

    # PPL vs params
    fig, ax = plt.subplots(figsize=(8, 5))
    params = [r["n_params"] / 1e6 for r in subset]
    ppls = [r["best_val_ppl"] for r in subset]
    ax.plot(params, ppls, "o-", color="steelblue", linewidth=2, markersize=8)
    for p, ppl, r in zip(params, ppls, subset):
        ax.annotate(r["run_id"].replace("model_", ""),
                    (p, ppl), textcoords="offset points", xytext=(5, 8), fontsize=8)
    ax.set_xlabel("Parameters (millions)")
    ax.set_ylabel("Best Val Perplexity")
    ax.set_title("Perplexity vs Model Size")
    ax.grid(True, alpha=0.3)
    save_plot(fig, plots_dir, "model_size_ppl_vs_params.png")

    # PPL vs wall time
    fig, ax = plt.subplots(figsize=(8, 5))
    times = [r["wall_time_sec"] / 60 for r in subset]
    ax.plot(times, ppls, "s-", color="coral", linewidth=2, markersize=8)
    for t, ppl, r in zip(times, ppls, subset):
        ax.annotate(r["run_id"].replace("model_", ""),
                    (t, ppl), textcoords="offset points", xytext=(5, 8), fontsize=8)
    ax.set_xlabel("Wall Time (minutes)")
    ax.set_ylabel("Best Val Perplexity")
    ax.set_title("Perplexity vs Compute Time")
    ax.grid(True, alpha=0.3)
    save_plot(fig, plots_dir, "model_size_ppl_vs_time.png")

    # PPL vs total tokens
    fig, ax = plt.subplots(figsize=(8, 5))
    tokens = [r["total_tokens_seen"] / 1e6 for r in subset]
    ax.plot(tokens, ppls, "^-", color="forestgreen", linewidth=2, markersize=8)
    for tk, ppl, r in zip(tokens, ppls, subset):
        ax.annotate(r["run_id"].replace("model_", ""),
                    (tk, ppl), textcoords="offset points", xytext=(5, 8), fontsize=8)
    ax.set_xlabel("Total Tokens Seen (millions)")
    ax.set_ylabel("Best Val Perplexity")
    ax.set_title("Perplexity vs Tokens Processed")
    ax.grid(True, alpha=0.3)
    save_plot(fig, plots_dir, "model_size_ppl_vs_tokens.png")


def plot_data_vs_steps(runs: list[dict], results_dir: str, plots_dir: str) -> None:
    """Plot data-vs-steps ablation."""
    subset = filter_runs(runs, "data_")
    if len(subset) < 2:
        print("  [skip] data-vs-steps ablation: fewer than 2 runs found")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    labels = [r["run_id"].replace("data_", "") for r in subset]
    ppls = [r["best_val_ppl"] for r in subset]
    tokens = [r["total_tokens_seen"] / 1e6 for r in subset]

    # PPL comparison
    bars = ax1.bar(range(len(subset)), ppls, color=["#e74c3c", "#3498db", "#2ecc71"],
                   edgecolor="black")
    ax1.set_xticks(range(len(subset)))
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Best Val Perplexity")
    ax1.set_title("Data vs Steps: Perplexity")
    for bar, val in zip(bars, ppls):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=10)

    # Tokens comparison
    bars = ax2.bar(range(len(subset)), tokens, color=["#e74c3c", "#3498db", "#2ecc71"],
                   edgecolor="black")
    ax2.set_xticks(range(len(subset)))
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Total Tokens Seen (M)")
    ax2.set_title("Data vs Steps: Compute")
    for bar, val in zip(bars, tokens):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.0f}M", ha="center", va="bottom", fontsize=10)

    fig.suptitle("More Data vs More Epochs", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, plots_dir, "data_vs_steps_comparison.png")


def plot_batch_lr(runs: list[dict], results_dir: str, plots_dir: str) -> None:
    """Plot batch-size/LR ablation."""
    subset = filter_runs(runs, "batch")
    if len(subset) < 2:
        print("  [skip] batch/LR ablation: fewer than 2 runs found")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    labels = [r["run_id"] for r in subset]
    ppls = [r["best_val_ppl"] for r in subset]
    tps = [r["tokens_per_sec"] for r in subset]

    # PPL
    bars = ax1.bar(range(len(subset)), ppls, color="steelblue", edgecolor="black")
    ax1.set_xticks(range(len(subset)))
    ax1.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax1.set_ylabel("Best Val Perplexity")
    ax1.set_title("Batch/LR: Quality")
    for bar, val in zip(bars, ppls):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # Throughput
    bars = ax2.bar(range(len(subset)), tps, color="coral", edgecolor="black")
    ax2.set_xticks(range(len(subset)))
    ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("Tokens/sec")
    ax2.set_title("Batch/LR: Throughput")
    for bar, val in zip(bars, tps):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                 f"{val:,.0f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Batch Size & Learning Rate Sweep", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, plots_dir, "batch_lr_comparison.png")


def plot_context(runs: list[dict], results_dir: str, plots_dir: str) -> None:
    """Plot context-length ablation."""
    subset = filter_runs(runs, "ctx")
    if len(subset) < 2:
        print("  [skip] context-length ablation: fewer than 2 runs found")
        return

    subset.sort(key=lambda r: r["block_size"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ctx = [r["block_size"] for r in subset]
    ppls = [r["best_val_ppl"] for r in subset]
    times = [r["wall_time_sec"] / 60 for r in subset]

    ax1.plot(ctx, ppls, "o-", color="purple", linewidth=2, markersize=10)
    ax1.set_xlabel("Context Length (block_size)")
    ax1.set_ylabel("Best Val Perplexity")
    ax1.set_title("Quality vs Context")
    ax1.grid(True, alpha=0.3)

    ax2.plot(ctx, times, "s-", color="orange", linewidth=2, markersize=10)
    ax2.set_xlabel("Context Length (block_size)")
    ax2.set_ylabel("Wall Time (minutes)")
    ax2.set_title("Cost vs Context")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Context Length Ablation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_plot(fig, plots_dir, "context_length_comparison.png")


def plot_loss_curves(runs: list[dict], results_dir: str, plots_dir: str) -> None:
    """Plot train/val loss curves from per-epoch CSVs for all runs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.tab10.colors
    plotted = 0

    for i, r in enumerate(runs):
        epochs_data = load_epoch_csv(results_dir, r["run_id"])
        if not epochs_data:
            continue
        color = colors[i % len(colors)]
        ep = [e["epoch"] for e in epochs_data]
        train_l = [e["train_loss"] for e in epochs_data]
        val_l = [e["val_loss"] for e in epochs_data]
        label = r["run_id"]
        ax1.plot(ep, train_l, "o-", color=color, label=label, markersize=4)
        ax2.plot(ep, val_l, "o-", color=color, label=label, markersize=4)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("  [skip] loss curves: no per-epoch CSVs found")
        return

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss")
    ax1.set_title("Training Loss Curves")
    ax1.legend(fontsize=7, loc="upper right")
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Loss")
    ax2.set_title("Validation Loss Curves")
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    save_plot(fig, plots_dir, "loss_curves.png")


def plot_efficiency_frontier(runs: list[dict], plots_dir: str) -> None:
    """Plot all runs on a compute vs quality scatter, highlight the frontier."""
    if len(runs) < 2:
        print("  [skip] efficiency frontier: fewer than 2 runs")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    tokens = [r["total_tokens_seen"] / 1e6 for r in runs]
    ppls = [r["best_val_ppl"] for r in runs]
    labels = [r["run_id"] for r in runs]
    params = [r["n_params"] / 1e6 for r in runs]

    # Scatter with size proportional to params
    sizes = [max(20, p * 3) for p in params]
    scatter = ax.scatter(tokens, ppls, s=sizes, c="steelblue", alpha=0.6,
                         edgecolors="black", linewidth=0.5)

    # Label each point
    for x, y, label in zip(tokens, ppls, labels):
        ax.annotate(label, (x, y), textcoords="offset points",
                    xytext=(5, 5), fontsize=7, alpha=0.8)

    # Compute Pareto frontier (lower PPL is better, lower tokens is better)
    # Sort by tokens, then keep only points that improve PPL
    indexed = sorted(enumerate(runs), key=lambda t: t[1]["total_tokens_seen"])
    frontier_indices = []
    best_ppl_so_far = float("inf")
    for idx, r in indexed:
        if r["best_val_ppl"] < best_ppl_so_far:
            best_ppl_so_far = r["best_val_ppl"]
            frontier_indices.append(idx)

    if len(frontier_indices) >= 2:
        f_tokens = [tokens[i] for i in frontier_indices]
        f_ppls = [ppls[i] for i in frontier_indices]
        ax.plot(f_tokens, f_ppls, "r--", linewidth=2, alpha=0.7, label="Efficiency frontier")
        ax.scatter(f_tokens, f_ppls, s=100, c="red", zorder=5, edgecolors="darkred")
        ax.legend()

    ax.set_xlabel("Total Tokens Seen (millions)")
    ax.set_ylabel("Best Val Perplexity")
    ax.set_title("Efficiency Frontier: All Runs\n(bubble size = model params)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_plot(fig, plots_dir, "efficiency_frontier.png")


# ------------------------------------------------------------------
# Summary table
# ------------------------------------------------------------------

def print_summary_table(runs: list[dict], plots_dir: str) -> None:
    """Print and save a text summary table."""
    if not runs:
        return

    header = (
        f"{'run_id':<22} {'params':>8} {'layers':>6} {'embd':>5} "
        f"{'BS':>4} {'LR':>8} {'steps':>7} {'tokens_M':>9} "
        f"{'time_m':>7} {'tok/s':>8} {'val_ppl':>8} {'GPU_MB':>7}"
    )
    sep = "-" * len(header)

    lines = [sep, header, sep]
    for r in sorted(runs, key=lambda x: x.get("best_val_ppl", 999)):
        line = (
            f"{r['run_id']:<22} "
            f"{r.get('n_params', 0):>8,} "
            f"{r.get('n_layer', ''):>6} "
            f"{r.get('n_embd', ''):>5} "
            f"{r.get('batch_size', ''):>4} "
            f"{r.get('lr', ''):>8} "
            f"{r.get('steps', 0):>7,} "
            f"{r.get('total_tokens_seen', 0) / 1e6:>9.1f} "
            f"{r.get('wall_time_sec', 0) / 60:>7.1f} "
            f"{r.get('tokens_per_sec', 0):>8,.0f} "
            f"{r.get('best_val_ppl', 0):>8.2f} "
            f"{r.get('gpu_mem_peak_mb', 0):>7.0f}"
        )
        lines.append(line)
    lines.append(sep)

    table_text = "\n".join(lines)
    print(f"\n{table_text}\n")

    # Save to file
    path = os.path.join(plots_dir, "summary_table.txt")
    with open(path, "w") as f:
        f.write(table_text + "\n")
    print(f"  saved: {path}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Analyze scaling experiment results")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--no_show", action="store_true",
                   help="Don't try to display plots (save only)")
    args = p.parse_args()

    results_dir = args.results_dir
    plots_dir = os.path.join(results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print(f"[analyze] Loading runs from {results_dir}/runs.csv ...")
    runs = load_runs(results_dir)
    print(f"[analyze] Found {len(runs)} run(s)\n")

    print("[analyze] Generating plots ...")
    plot_model_size(runs, results_dir, plots_dir)
    plot_data_vs_steps(runs, results_dir, plots_dir)
    plot_batch_lr(runs, results_dir, plots_dir)
    plot_context(runs, results_dir, plots_dir)
    plot_loss_curves(runs, results_dir, plots_dir)
    plot_efficiency_frontier(runs, plots_dir)

    print("\n[analyze] Summary table (sorted by best val perplexity):")
    print_summary_table(runs, plots_dir)

    print(f"\n[analyze] All outputs saved to {plots_dir}/")


if __name__ == "__main__":
    main()
