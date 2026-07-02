from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latent_dynamics.analysis import analyze_model
from latent_dynamics.data import load_mixture_gaussians, load_mnist1d, make_loaders
from latent_dynamics.models import MLPAutoencoder
from latent_dynamics.training import device_from_config, train_autoencoder


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_bundle(cfg: dict):
    name = cfg["data"].get("name", "mnist1d")
    seed = int(cfg.get("seed", 0))
    if name == "mnist1d":
        num_samples = cfg["data"].get("num_samples", None)
        return load_mnist1d(seed=seed, num_samples=num_samples)
    if name == "mixture_gaussians":
        return load_mixture_gaussians(seed=seed)
    raise ValueError(f"Unknown dataset: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    set_seed(int(cfg.get("seed", 0)))
    out_dir = Path(cfg.get("output_dir", "runs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    bundle = load_bundle(cfg)
    loaders = make_loaders(bundle, int(cfg["training"].get("batch_size", 128)))
    output_dim = cfg["model"].get("output_dim", None)
    if output_dim is not None:
        output_dim = int(output_dim)
    model = MLPAutoencoder(
        input_dim=bundle.input_dim,
        latent_dim=int(cfg["model"].get("latent_dim", 2)),
        hidden_dims=list(cfg["model"].get("hidden_dims", [128, 64])),
        output_dim=output_dim,
    )
    train_summary = train_autoencoder(model, loaders, cfg, out_dir, templates=bundle.templates)
    print("analysis started", flush=True)
    device = device_from_config(cfg.get("device", "auto"))
    analysis = analyze_model(model, loaders, cfg, out_dir, device)
    print("analysis done", flush=True)
    summary = {
        "output_dir": str(out_dir),
        "device": train_summary["device"],
        "final_losses": train_summary["history"][-1],
        "n_clusters": len(analysis["clusters"]),
        "status_counts": {s: analysis["statuses"].count(s) for s in sorted(set(analysis["statuses"]))},
        "warning": analysis["interpretation_warning"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
