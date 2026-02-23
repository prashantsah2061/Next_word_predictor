"""Interactive text generation from a trained checkpoint."""

from __future__ import annotations

import argparse
import os

import torch

from data.tokenizer_utils import load_tokenizer
from model.config import GPTConfig
from model.gpt import GPTMini
from utils.helpers import get_device


def interact(args: argparse.Namespace) -> None:
    """Load a saved checkpoint and generate text interactively."""
    device = get_device(args.device)

    # ---- Load tokenizer ------------------------------------------
    tok_path = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"[error] Tokenizer not found at {tok_path}")
        print("        Train a model first, or point --tokenizer_dir to the right path.")
        return
    tokenizer = load_tokenizer(args.tokenizer_dir)

    # ---- Load checkpoint -----------------------------------------
    ckpt_path = os.path.join(args.save_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"[error] Checkpoint not found at {ckpt_path}")
        print("        Train a model first, or point --save_dir to the right path.")
        return

    print(f"[interact] Loading checkpoint from {ckpt_path} ...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    config = GPTConfig(**ckpt["config"])
    model = GPTMini(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"[interact] Model loaded  (params={model.count_parameters():,}, device={device})")
    print(f"[interact] Settings: temperature={args.temperature}, "
          f"top_k={args.top_k}, max_new_tokens={args.max_new_tokens}")
    print(f"[interact] Type a prompt and press Enter. Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        enc = tokenizer.encode(prompt)
        if not enc.ids:
            print("  (empty encoding -- try a different prompt)\n")
            continue

        input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
        decoded = tokenizer.decode(output_ids[0].tolist())
        print(f"  {decoded}\n")
