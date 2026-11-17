"""Character-level encoding and PyTorch Dataset for hostname classification."""

import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

PAD, UNK = 0, 1 #reserved ids : padding and unknown characters

def build_vocab (texts, min_count=1):
    """Map each character seen in the TRAINING texts to an integer id (0 and 1 are reserved for padding and unknown characters)."""
    counts = Counter(ch for t in texts for ch in t)
    charts = sorted(ch for ch, c in counts.items() if c>= min_count)
    return {ch: i+2 for i, ch in enumerate(charts)}

def encode (text, vocab, max_len):
    """Encode a string as a fixed-length list of ids.

    Long strings keep their LAST max_len characters: for hostnames, the TLD and
    registered domain are at the end. Short strings are right-padded with PAD.
    """
    ids = [vocab.get(ch, UNK) for ch in text[-max_len:]]
    return ids + [PAD] * (max_len - len(ids))

class CharDataset(Dataset):
    """Pre-encodes all texts once; __getitem__ returns (ids, label) like the course examples."""

    def __init__(self, texts, labels, vocab, max_len):
        self.x = torch.tensor([encode(t, vocab, max_len) for t in texts], dtype=torch.long)
        self.y = torch.tensor(list(labels), dtype=torch.float32) #float for BCEWithLogisticLoss

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def save_vocab(vocab, path):
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False))

def load_vocab (path):
    return json.loads(Path(path).read_text())


def make_loaders(df, text_col, split_col, max_len, batch_size=256, vocab=None):
    """Build vocab (on train only, unless one is given) and the train/val/test DataLoaders."""
    tr, va, te = (df[df[split_col] == s] for s in ("train", "val", "test"))
    if vocab is None:
        vocab = build_vocab(tr[text_col])

    def make_ds(d):
        # Nested function: sees text_col, vocab and max_len from make_loaders
        return CharDataset(d[text_col], d["is_phishing"], vocab, max_len)

    loaders = (DataLoader(make_ds(tr), batch_size=batch_size, shuffle=True),   # shuffle train only
               DataLoader(make_ds(va), batch_size=1024),
               DataLoader(make_ds(te), batch_size=1024))
    return vocab, loaders