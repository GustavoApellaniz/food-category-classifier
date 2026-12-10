"""PyTorch model: a fastText-style text branch fused with an MLP on nutrients.

Text branch
    Every product text is turned into a bag of hashed features: words, word
    bigrams and character 3- to 5-grams of each word (the subword trick from
    fastText). An ``nn.EmbeddingBag`` averages their embeddings. Hashing means
    there is no vocabulary to build or store, and subwords help with typos and
    with the many languages in Open Food Facts.

Nutrient branch
    log1p-transformed nutrients, median-imputed, standardised, plus one
    "was missing" flag per nutrient, fed to a small MLP.

Fusion
    The two vectors are concatenated and passed to a linear classifier.
    Either branch can be switched off for the ablation.
"""

from __future__ import annotations

import copy
import functools
import re
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import NUTRIENT_COLUMNS
from .evaluate import scores

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass
class TorchConfig:
    inputs: str = "both"  # "text", "nutrients" or "both"
    buckets: int = 2**20
    emb_dim: int = 64
    char_ngrams: tuple = (3, 5)
    hidden: int = 64
    dropout: float = 0.2
    lr: float = 3e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 15
    patience: int = 3
    class_weighted: bool = True
    seed: int = 0
    num_threads: int = 4
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.char_ngrams = tuple(self.char_ngrams)  # hashable, for the cache


def _hash(token: str, buckets: int) -> int:
    # zlib.crc32 is stable across runs, unlike Python's salted hash().
    return zlib.crc32(token.encode("utf-8")) % buckets


@functools.lru_cache(maxsize=None)
def text_to_ids(text: str, buckets: int, char_ngrams: tuple[int, int] = (3, 5)) -> np.ndarray:
    """Hash a product text into feature ids (cached: every run reuses them)."""
    words = _WORD_RE.findall(text.lower())
    tokens = ["w:" + w for w in words]
    tokens += ["b:" + a + "_" + b for a, b in zip(words, words[1:])]
    lo, hi = char_ngrams
    for w in set(words):
        padded = f"<{w}>"
        for n in range(lo, hi + 1):
            tokens += ["c:" + padded[i : i + n] for i in range(len(padded) - n + 1)]
    if not tokens:
        tokens = ["<empty>"]
    return np.fromiter((_hash(t, buckets) for t in tokens), dtype=np.int64)


class NutrientScaler:
    """Fit on the training set only, then apply to every split."""

    def fit(self, df: pd.DataFrame) -> "NutrientScaler":
        x = np.log1p(df[NUTRIENT_COLUMNS].to_numpy(dtype=np.float32))
        self.median = np.nanmedian(x, axis=0)
        filled = np.where(np.isnan(x), self.median, x)
        self.mean = filled.mean(axis=0)
        self.std = filled.std(axis=0) + 1e-6
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = np.log1p(df[NUTRIENT_COLUMNS].to_numpy(dtype=np.float32))
        missing = np.isnan(x).astype(np.float32)
        x = (np.where(np.isnan(x), self.median, x) - self.mean) / self.std
        return np.concatenate([x, missing], axis=1).astype(np.float32)


class ProductDataset(Dataset):
    def __init__(self, ids: list[np.ndarray], nutrients: np.ndarray, labels: np.ndarray):
        self.ids, self.nutrients, self.labels = ids, nutrients, labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.nutrients[i], self.labels[i]


def collate(batch):
    ids, nutrients, labels = zip(*batch)
    lengths = [len(x) for x in ids]
    offsets = torch.tensor([0] + lengths[:-1]).cumsum(0)
    return (
        torch.from_numpy(np.concatenate(ids)),
        offsets,
        torch.from_numpy(np.stack(nutrients)),
        torch.tensor(labels, dtype=torch.long),
    )


class FusionClassifier(nn.Module):
    def __init__(self, n_classes: int, n_nutrient_features: int, cfg: TorchConfig):
        super().__init__()
        self.use_text = cfg.inputs in ("text", "both")
        self.use_nutrients = cfg.inputs in ("nutrients", "both")
        width = 0
        if self.use_text:
            self.embedding = nn.EmbeddingBag(cfg.buckets, cfg.emb_dim, mode="mean", sparse=True)
            nn.init.uniform_(self.embedding.weight, -0.05, 0.05)
            width += cfg.emb_dim
        if self.use_nutrients:
            self.nutrient_mlp = nn.Sequential(
                nn.Linear(n_nutrient_features, cfg.hidden), nn.ReLU(),
                nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU(),
            )
            width += cfg.hidden
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(width, n_classes))

    def forward(self, ids, offsets, nutrients):
        parts = []
        if self.use_text:
            parts.append(self.embedding(ids, offsets))
        if self.use_nutrients:
            parts.append(self.nutrient_mlp(nutrients))
        return self.head(torch.cat(parts, dim=1))


class TorchTrainer:
    """Train with early stopping on validation macro-F1 and keep the best weights."""

    def __init__(self, cfg: TorchConfig):
        self.cfg = cfg
        self.history: list[dict] = []

    def _dataset(self, df: pd.DataFrame, labels: np.ndarray) -> ProductDataset:
        if self.cfg.inputs == "nutrients":
            ids = [np.zeros(1, dtype=np.int64)] * len(df)
        else:
            ids = [text_to_ids(t, self.cfg.buckets, self.cfg.char_ngrams) for t in df["text"]]
        return ProductDataset(ids, self.scaler.transform(df), labels)

    def _predict_loader(self, loader) -> np.ndarray:
        self.model.eval()
        out = []
        with torch.no_grad():
            for ids, offsets, nut, _ in loader:
                out.append(torch.softmax(self.model(ids, offsets, nut), dim=1).numpy())
        return np.concatenate(out)

    def fit(self, train: pd.DataFrame, y_train, val: pd.DataFrame, y_val) -> "TorchTrainer":
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.set_num_threads(cfg.num_threads)

        self.classes_ = np.array(sorted(pd.unique(y_train)))
        index = {c: i for i, c in enumerate(self.classes_)}
        ytr = np.array([index[c] for c in y_train])
        yva = np.array([index[c] for c in y_val])

        self.scaler = NutrientScaler().fit(train)
        train_ds = self._dataset(train, ytr)
        val_ds = self._dataset(val, yva)
        gen = torch.Generator().manual_seed(cfg.seed)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                  collate_fn=collate, generator=gen)
        val_loader = DataLoader(val_ds, batch_size=1024, collate_fn=collate)

        self.model = FusionClassifier(len(self.classes_), train_ds.nutrients.shape[1], cfg)
        weight = None
        if cfg.class_weighted:
            counts = np.bincount(ytr, minlength=len(self.classes_))
            weight = torch.tensor(len(ytr) / (len(counts) * counts), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        # The embedding table is large (buckets x emb_dim) but each batch only
        # touches a few thousand rows. Sparse gradients + SparseAdam update only
        # those rows; the dense layers use AdamW as usual.
        emb = [p for n, p in self.model.named_parameters() if n.startswith("embedding")]
        dense = [p for n, p in self.model.named_parameters() if not n.startswith("embedding")]
        optimizers = [torch.optim.AdamW(dense, lr=cfg.lr, weight_decay=cfg.weight_decay)]
        if emb:
            optimizers.append(torch.optim.SparseAdam(emb, lr=cfg.lr))

        best, best_state, bad = -1.0, None, 0
        for epoch in range(1, cfg.max_epochs + 1):
            start = time.time()
            self.model.train()
            total = 0.0
            for ids, offsets, nut, y in train_loader:
                for opt in optimizers:
                    opt.zero_grad()
                loss = loss_fn(self.model(ids, offsets, nut), y)
                loss.backward()
                for opt in optimizers:
                    opt.step()
                total += loss.item() * len(y)
            val_pred = self._predict_loader(val_loader).argmax(axis=1)
            s = scores(yva, val_pred)
            self.history.append({"epoch": epoch, "train_loss": total / len(ytr),
                                 "val_macro_f1": s["macro_f1"], "seconds": time.time() - start})
            print(f"  epoch {epoch:2d}  loss {total / len(ytr):.4f}  "
                  f"val macro-F1 {s['macro_f1']:.4f}  ({time.time() - start:.0f}s)", flush=True)
            if s["macro_f1"] > best:
                best, best_state, bad = s["macro_f1"], copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        self.model.load_state_dict(best_state)
        self.best_val_macro_f1 = best
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        ds = self._dataset(df, np.zeros(len(df), dtype=np.int64))
        return self._predict_loader(DataLoader(ds, batch_size=1024, collate_fn=collate))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(df).argmax(axis=1)]

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
