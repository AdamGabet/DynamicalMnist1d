from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


def device_from_config(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def evaluate(model: nn.Module, loader, device: torch.device, templates=None) -> float:
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            target = templates[y.long()].to(device) if templates is not None else x
            total += float(loss_fn(model(x), target).cpu())
            n += target.numel()
    return total / max(n, 1)


def train_autoencoder(model: nn.Module, loaders, cfg: dict, out_dir: Path, templates=None) -> dict:
    device = device_from_config(cfg.get("device", "auto"))
    model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"].get("lr", 1e-3)),
        weight_decay=float(cfg["training"].get("weight_decay", 0.0)),
    )
    loss_fn = nn.MSELoss()
    history = []
    epochs = int(cfg["training"].get("epochs", 20))
    denoise = float(cfg["training"].get("denoising_std", 0.0))
    aug_shift_frac = float(cfg["training"].get("aug_shift_frac", 0.0))
    latent_l2 = float(cfg["training"].get("latent_l2", 0.0))
    mask_ratio = float(cfg["training"].get("mask_ratio", 0.0))
    use_template_targets = bool(cfg["training"].get("template_targets", False)) and templates is not None
    if use_template_targets:
        templates = templates.to(device)
    for epoch in range(1, epochs + 1):
        model.train()
        running, batches = 0.0, 0
        for x, y in loaders["train"]:
            x = x.to(device)
            if aug_shift_frac > 0:
                # Per-sample circular shift — reconstruct shape at any phase
                max_shift = max(1, int(x.shape[-1] * aug_shift_frac))
                shifts = torch.randint(-max_shift, max_shift + 1, (x.shape[0],)).tolist()
                x = torch.stack([torch.roll(x[i], int(s), dims=-1) for i, s in enumerate(shifts)])
            x_in = x.clone()
            if mask_ratio > 0:
                # Random per-sample boolean mask — zeroes out masked positions
                mask = torch.bernoulli(torch.full_like(x_in, 1.0 - mask_ratio))
                x_in = x_in * mask
            if denoise > 0:
                x_in = x_in + denoise * torch.randn_like(x_in)
            target = templates[y.long()] if use_template_targets else x
            opt.zero_grad(set_to_none=True)
            z = model.encode(x_in)
            loss = loss_fn(model.decode(z), target)
            if latent_l2 > 0:
                loss = loss + latent_l2 * z.pow(2).mean()
            loss.backward()
            opt.step()
            running += float(loss.detach().cpu())
            batches += 1
        tmpl_eval = templates if use_template_targets else None
        row = {
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "val_mse": evaluate(model, loaders["val"], device, templates=tmpl_eval),
            "test_mse": evaluate(model, loaders["test"], device, templates=tmpl_eval),
        }
        history.append(row)
        print(f"epoch {epoch}/{epochs}  loss={row['train_loss']:.4f}  val={row['val_mse']:.4f}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "model.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return {"device": str(device), "history": history}
