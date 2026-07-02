from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class DatasetBundle:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    input_dim: int
    metadata: dict
    templates: "torch.Tensor | None" = None  # (n_classes, input_dim) per-class mean signals


def _split_train_val(x: np.ndarray, y: np.ndarray, val_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_val = int(round(len(x) * val_fraction))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def load_mnist1d(seed: int = 42, val_fraction: float = 0.1, num_samples: int | None = None) -> DatasetBundle:
    from mnist1d.data import get_dataset_args, make_dataset

    args = get_dataset_args()
    args.seed = seed
    if num_samples is not None:
        args.num_samples = int(num_samples)
    data = make_dataset(args)
    x_train, y_train, x_val, y_val = _split_train_val(data["x"], data["y"], val_fraction, seed)
    x_test, y_test = data["x_test"], data["y_test"]

    # Per-class mean signals downsampled to template_len (12) points.
    # Computed from full dataset so all splits are represented; downsampling keeps them
    # in the same normalized space as the 40-point training samples.
    # Used as reconstruction targets when template_targets=True (decoder output_dim=12).
    all_x = np.concatenate([data["x"], data["x_test"]], axis=0)
    all_y = np.concatenate([data["y"], data["y_test"]], axis=0)
    n_classes = int(all_y.max()) + 1
    template_len = int(data["templates"]["x"].shape[1])  # 12
    seq_len_full = int(x_train.shape[1])                  # 40
    src = np.linspace(0, 1, seq_len_full)
    dst = np.linspace(0, 1, template_len)
    class_means_40 = np.stack([all_x[all_y == c].mean(axis=0) for c in range(n_classes)])
    class_means_12 = np.stack([np.interp(dst, src, row) for row in class_means_40])
    templates = torch.tensor(class_means_12, dtype=torch.float32)

    def ds(x, y):
        return TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))

    return DatasetBundle(
        train=ds(x_train, y_train),
        val=ds(x_val, y_val),
        test=ds(x_test, y_test),
        input_dim=int(x_train.shape[1]),
        metadata={"name": "mnist1d", "space": "normalized", "t": data["t"].tolist()},
        templates=templates,
    )


def load_mixture_gaussians(n: int = 2000, dim: int = 8, modes: int = 2, seed: int = 0) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(modes, dim))
    labels = rng.integers(0, modes, size=n)
    x = centers[labels] + rng.normal(0, 0.5, size=(n, dim))
    x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-8)
    y = labels.astype(np.int64)
    x_train, y_train, x_val, y_val = _split_train_val(x[: int(0.8 * n)], y[: int(0.8 * n)], 0.15, seed)
    x_test, y_test = x[int(0.8 * n) :], y[int(0.8 * n) :]

    def ds(a, b):
        return TensorDataset(torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.long))

    return DatasetBundle(ds(x_train, y_train), ds(x_val, y_val), ds(x_test, y_test), dim, {"name": "mixture_gaussians"})


def make_loaders(bundle: DatasetBundle, batch_size: int) -> dict[str, DataLoader]:
    return {
        "train": DataLoader(bundle.train, batch_size=batch_size, shuffle=True),
        "val": DataLoader(bundle.val, batch_size=batch_size, shuffle=False),
        "test": DataLoader(bundle.test, batch_size=batch_size, shuffle=False),
    }
