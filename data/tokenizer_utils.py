"""Tokenizer helpers -- train, save, load, and encode dataset splits."""

from __future__ import annotations

import os

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tqdm import tqdm


def build_tokenizer(texts_iter, vocab_size: int, save_dir: str) -> Tokenizer:
    """Train a byte-level BPE tokenizer on *texts_iter* and save to disk."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        min_frequency=2,
        show_progress=True,
    )

    tokenizer.train_from_iterator(texts_iter, trainer=trainer)

    os.makedirs(save_dir, exist_ok=True)
    tok_path = os.path.join(save_dir, "tokenizer.json")
    tokenizer.save(tok_path)
    print(f"[tokenizer] Saved to {tok_path}  (vocab_size={tokenizer.get_vocab_size()})")
    return tokenizer


def load_tokenizer(save_dir: str) -> Tokenizer:
    """Load a previously saved tokenizer from *save_dir*."""
    tok_path = os.path.join(save_dir, "tokenizer.json")
    return Tokenizer.from_file(tok_path)


def tokenize_split(
    dataset_split,
    tokenizer: Tokenizer,
    max_examples: int | None = None,
    desc: str = "Tokenizing",
) -> torch.Tensor:
    """Tokenize a dataset split -> flat LongTensor of token IDs.

    Uses batched encoding for speed.
    """
    all_ids: list[int] = []
    batch: list[str] = []
    batch_limit = 1024
    n = 0

    for ex in tqdm(dataset_split, desc=desc):
        text = ex["text"].strip()
        if not text:
            continue
        batch.append(text)
        n += 1

        if len(batch) >= batch_limit:
            for enc in tokenizer.encode_batch(batch):
                all_ids.extend(enc.ids)
            batch = []

        if max_examples and n >= max_examples:
            break

    # Flush remaining
    if batch:
        for enc in tokenizer.encode_batch(batch):
            all_ids.extend(enc.ids)

    return torch.tensor(all_ids, dtype=torch.long)
