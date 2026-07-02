"""
Training diagnostic — run with: uv run python scripts/plot_training_diagnostic.py

Saves two PNGs next to this script (or into runs/<run>/):
  training_diagnostic.png   — inputs, augmentation, objective, loss curves
  reconstruction_quality.png — per-class input vs D(E(x)) for the best run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# ── data ─────────────────────────────────────────────────────────────────────
from mnist1d.data import get_dataset_args, make_dataset

args = get_dataset_args()
args.seed = 42
args.num_samples = 5000
data = make_dataset(args)
x_all        = data["x"]          # (N, 40)
y_all        = data["y"]
t_axis       = data["t"]          # (40,)
templates_raw = data["templates"]

classes = sorted(set(y_all.tolist()))
examples: dict[int, np.ndarray] = {}
for xi, yi in zip(x_all, y_all):
    c = int(yi)
    if c not in examples:
        examples[c] = xi.copy()
    if len(examples) == len(classes):
        break

# ── config defaults (overridden by best run's saved cfg below) ────────────────
aug_shift_frac = 0.20
latent_l2      = 0.1
seq_len        = x_all.shape[1]
max_shift      = max(1, int(seq_len * aug_shift_frac))

# ── find finished runs ────────────────────────────────────────────────────────
run_dir = ROOT / "runs"
histories: list[tuple[str, list]] = []
best_model_path: Path | None = None
best_val = float("inf")
best_run_name = ""
for h_path in sorted(run_dir.glob("*/history.json")):
    hist = json.loads(h_path.read_text())
    histories.append((h_path.parent.name, hist))
    fv = hist[-1]["val_mse"]
    mp = h_path.parent / "model.pt"
    if fv < best_val and mp.exists():
        best_val, best_model_path, best_run_name = fv, mp, h_path.parent.name

# pull config from best model if available
if best_model_path:
    import torch
    ckpt_peek = torch.load(best_model_path, map_location="cpu", weights_only=False)
    tr_cfg = ckpt_peek.get("cfg", {}).get("training", {})
    aug_shift_frac = float(tr_cfg.get("aug_shift_frac", aug_shift_frac))
    latent_l2      = float(tr_cfg.get("latent_l2", latent_l2))
    max_shift      = max(1, int(seq_len * aug_shift_frac))

# ── figure A-D ────────────────────────────────────────────────────────────────
n_cls = len(classes)
fig = plt.figure(figsize=(18, 16))
fig.suptitle("Training diagnostic — what goes in & what the objective is",
             fontsize=14, fontweight="bold")
outer = gridspec.GridSpec(4, 1, figure=fig, hspace=0.55,
                          height_ratios=[2.2, 2.2, 1.8, 2.5])

# A — raw inputs + template overlay
fig.text(0.01, 0.985, "A — Raw inputs: one MNIST1D sample per class (top) + template overlay (bottom)",
         fontsize=9, fontweight="bold", va="top")
inner_a = gridspec.GridSpecFromSubplotSpec(2, n_cls, subplot_spec=outer[0],
                                           hspace=0.6, wspace=0.25)
for idx, c in enumerate(classes):
    x = examples[c]
    ax = fig.add_subplot(inner_a[0, idx])
    ax.plot(t_axis, x, lw=1.4, color="#4488cc")
    ax.set_title(f"digit {c}", fontsize=8, pad=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    if idx == 0:
        ax.set_ylabel("amplitude", fontsize=7)

    tmpl_x = np.array(templates_raw["x"])
    tmpl_y = np.array(templates_raw["y"])
    matches = tmpl_x[tmpl_y == c]
    ax2 = fig.add_subplot(inner_a[1, idx])
    ax2.plot(t_axis, x, lw=1.2, color="#aaaaaa", alpha=0.7)
    if len(matches):
        t12 = matches[0]
        tmpl_up = np.interp(np.linspace(0, 1, seq_len), np.linspace(0, 1, len(t12)), t12)
        scale = np.std(x) / (np.std(tmpl_up) + 1e-8)
        ax2.plot(t_axis, (tmpl_up - tmpl_up.mean()) * scale + x.mean(), lw=2.0, color="#e85050")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.spines[["top", "right"]].set_visible(False)
    if idx == 0:
        ax2.set_ylabel("+ template", fontsize=7)

# B — augmentation
fig.text(0.01, 0.725,
         f"B — Augmentation: circular shift ±{max_shift} samples (±{aug_shift_frac:.0%}). "
         "Encoder sees shifted x; MSE target is also the shifted x.",
         fontsize=9, fontweight="bold", va="top")
inner_b = gridspec.GridSpecFromSubplotSpec(1, n_cls, subplot_spec=outer[1], wspace=0.25)
rng = np.random.default_rng(0)
for idx, c in enumerate(classes):
    x = examples[c]
    ax = fig.add_subplot(inner_b[idx])
    ax.plot(t_axis, x, lw=1.5, color="#4488cc", label="original", zorder=3)
    for s, col in zip(rng.integers(-max_shift, max_shift + 1, size=3),
                      ["#f5a623", "#e8504e", "#7ed321"]):
        ax.plot(t_axis, np.roll(x, int(s)), lw=1.0, color=col, alpha=0.55, label=f"shift {s:+d}")
    ax.set_title(f"digit {c}", fontsize=8, pad=2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    if idx == 0:
        ax.set_ylabel("amplitude", fontsize=7)
        ax.legend(fontsize=5.5, loc="upper right", framealpha=0.6)

# C — objective diagram
fig.text(0.01, 0.475, "C — Training objective (per batch step)",
         fontsize=9, fontweight="bold", va="top")
ax_obj = fig.add_subplot(outer[2])
ax_obj.set_xlim(0, 10); ax_obj.set_ylim(0, 3); ax_obj.axis("off")

for bx, by, bw, bh, label, col in [
    (0.6, 1.1, 1.2, 0.8, "x\n(shifted)", "#4488cc"),
    (2.5, 1.1, 1.2, 0.8, "Encoder E\n[40→128→64→d]", "#7b5ea7"),
    (4.5, 1.1, 1.2, 0.8, "z ∈ ℝᵈ\n(latent)", "#e8a020"),
    (6.5, 1.1, 1.2, 0.8, "Decoder D\n[d→64→128→40]", "#7b5ea7"),
    (8.5, 1.1, 1.2, 0.8, "x̂\n(recon)", "#44aa66"),
]:
    ax_obj.add_patch(mpatches.FancyBboxPatch(
        (bx, by), bw, bh, boxstyle="round,pad=0.08",
        fc=col, ec="white", alpha=0.88, lw=1.5))
    ax_obj.text(bx + bw / 2, by + bh / 2, label,
                ha="center", va="center", fontsize=8, color="white", fontweight="bold")

for x0, x1 in [(1.8, 2.5), (3.7, 4.5), (5.7, 6.5), (7.7, 8.5)]:
    ax_obj.annotate("", xy=(x1, 1.5), xytext=(x0, 1.5),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.5))

ax_obj.annotate("", xy=(8.5, 0.6), xytext=(0.6, 0.6),
                arrowprops=dict(arrowstyle="<->", color="#cc3333", lw=1.8, linestyle="dashed"))
ax_obj.text(4.7, 0.25,
            f"Loss = MSE(x̂, x_shifted)  +  {latent_l2}·‖z‖²\n"
            "(without noise there is still an objective — the shift augmentation means\n"
            " the model must reconstruct each signal at any phase, not just its input phase)",
            ha="center", va="bottom", fontsize=8, color="#cc3333", fontweight="bold")

# D — loss curves
fig.text(0.01, 0.26, "D — Training & validation loss curves",
         fontsize=9, fontweight="bold", va="top")
ax_loss = fig.add_subplot(outer[3])
if histories:
    cmap = plt.get_cmap("tab10")
    for i, (name, hist) in enumerate(histories):
        col = cmap(i % 10)
        epochs = [h["epoch"] for h in hist]
        ax_loss.plot(epochs, [h["train_loss"] for h in hist],
                     lw=1.8, color=col, label=f"{name} train")
        ax_loss.plot(epochs, [h["val_mse"] for h in hist],
                     lw=1.8, color=col, linestyle="--", alpha=0.7, label=f"{name} val")
    ax_loss.set_xlabel("epoch", fontsize=9)
    ax_loss.set_ylabel("MSE", fontsize=9)
    ax_loss.legend(fontsize=7, ncol=2)
    ax_loss.spines[["top", "right"]].set_visible(False)
    ax_loss.set_title("Solid = train loss · Dashed = val MSE", fontsize=8)
else:
    ax_loss.text(0.5, 0.5, "No completed runs yet — launch one from the Streamlit app.",
                 ha="center", va="center", fontsize=10, color="gray", transform=ax_loss.transAxes)
    ax_loss.axis("off")

out = ROOT / "scripts" / "training_diagnostic.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"saved: {out}")

# ── reconstruction quality (if model available) ───────────────────────────────
if best_model_path:
    import torch
    from latent_dynamics.models import MLPAutoencoder

    ckpt = torch.load(best_model_path, map_location="cpu", weights_only=False)
    cfg  = ckpt["cfg"]
    model = MLPAutoencoder(
        input_dim=seq_len,
        latent_dim=int(cfg["model"]["latent_dim"]),
        hidden_dims=list(cfg["model"]["hidden_dims"]),
    )
    model.load_state_dict(ckpt["model"])
    model.eval()

    fig2, axes = plt.subplots(2, n_cls, figsize=(16, 5), constrained_layout=True)
    fig2.suptitle(f"Reconstruction quality — {best_run_name}  (val MSE={best_val:.4f})",
                  fontsize=12, fontweight="bold")

    with torch.no_grad():
        for idx, c in enumerate(classes):
            x_np = examples[c]
            x_t  = torch.tensor(x_np, dtype=torch.float32).unsqueeze(0)
            x_hat = model.decode(model.encode(x_t)).squeeze(0).numpy()
            mse_v = float(np.mean((x_np - x_hat) ** 2))

            ax = axes[0, idx]
            ax.plot(t_axis, x_np,  lw=1.5, color="#4488cc", label="input x")
            ax.plot(t_axis, x_hat, lw=1.8, color="#e8504e", linestyle="--", label="x̂")
            ax.set_title(f"digit {c}  MSE={mse_v:.4f}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.spines[["top", "right"]].set_visible(False)
            if idx == 0:
                ax.legend(fontsize=6.5); ax.set_ylabel("amplitude", fontsize=7)

            ax2 = axes[1, idx]
            ax2.plot(t_axis, x_np - x_hat, lw=1.2, color="#888888")
            ax2.axhline(0, color="black", lw=0.6)
            ax2.set_xticks([]); ax2.set_yticks([])
            ax2.spines[["top", "right"]].set_visible(False)
            if idx == 0:
                ax2.set_ylabel("residual", fontsize=7)

    out2 = ROOT / "scripts" / "reconstruction_quality.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    print(f"saved: {out2}")
else:
    print("No trained model found — skipping reconstruction plot.")
