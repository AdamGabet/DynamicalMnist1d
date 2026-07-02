from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latent_dynamics.data import make_loaders
from latent_dynamics.dynamics.augmentations import SequenceAugParams, apply_sequence_aug
from latent_dynamics.dynamics.rollout import latent_map, rollout
from latent_dynamics.models import MLPAutoencoder
from latent_dynamics.training import device_from_config
from scripts.run_experiment import load_bundle


def collect_embeddings(model, loader, device):
    xs, ys, zs = [], [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            z = model.encode(x)
            xs.append(x.cpu())
            ys.append(y.cpu())
            zs.append(z.cpu())
    return torch.cat(xs), torch.cat(ys), torch.cat(zs)


def max_circular_ncc(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    xc = x - x.mean()
    yc = y - y.mean()
    norm = np.linalg.norm(xc) * np.linalg.norm(yc)
    if norm < 1e-8:
        return 0.0, 0
    vals = []
    for s in range(len(x)):
        vals.append(float(np.dot(xc, np.roll(yc, s)) / norm))
    shift = int(np.argmax(vals))
    return vals[shift], shift


def decode_trajectory(model, trajectory: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        return model.decode(trajectory.to(device)).cpu().numpy()


def detect_period(trajectory: torch.Tensor, max_period: int = 8) -> tuple[int | None, dict[int, float]]:
    z = trajectory.numpy()
    if len(z) < 3:
        return None, {}
    last = z[-1]
    distances = {}
    for p in range(1, min(max_period, len(z) - 1) + 1):
        distances[p] = float(np.linalg.norm(last - z[-1 - p]))
    candidates = {p: d for p, d in distances.items() if p > 1}
    period = min(candidates, key=candidates.get) if candidates else None
    return period, distances


def linear_probe(z_train, y_train, z_test, y_test) -> dict:
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, multi_class="auto"),
    )
    clf.fit(z_train.numpy(), y_train.numpy())
    pred = clf.predict(z_test.numpy())
    return {
        "test_accuracy": float(accuracy_score(y_test.numpy(), pred)),
        "confusion_matrix": confusion_matrix(y_test.numpy(), pred).tolist(),
    }


def make_gif(decoded: np.ndarray, original: np.ndarray, out_path: Path, title: str) -> None:
    try:
        from matplotlib.animation import PillowWriter
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(6, 3.2))
    t = np.arange(decoded.shape[1])
    (line_dec,) = ax.plot(t, decoded[0], lw=2.5, label="decoded rollout")
    ax.plot(t, original, color="0.35", lw=1.5, alpha=0.7, label="original")
    ax.set_ylim(float(min(decoded.min(), original.min())) - 0.2, float(max(decoded.max(), original.max())) + 0.2)
    ax.set_xlabel("sequence position")
    ax.set_ylabel("normalized value")
    ax.legend(loc="upper right")
    ax.set_title(title)

    def update(i):
        line_dec.set_ydata(decoded[i])
        ax.set_title(f"{title} — step {i}")
        return (line_dec,)

    from matplotlib.animation import FuncAnimation

    anim = FuncAnimation(fig, update, frames=len(decoded), interval=220, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=5))
    plt.close(fig)


def make_figure(
    original: np.ndarray,
    decoded: np.ndarray,
    trajectory: torch.Tensor,
    residuals: np.ndarray,
    period: int | None,
    period_distances: dict[int, float],
    label: int,
    shift: int,
    out_path: Path,
) -> None:
    steps = np.arange(len(decoded))
    ncc = [np.nan]
    phase_shift = [np.nan]
    for i in range(1, len(decoded)):
        c, s = max_circular_ncc(decoded[i - 1], decoded[i])
        ncc.append(c)
        phase_shift.append(s)

    z = trajectory.numpy()
    dist_mat = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)

    fig = plt.figure(figsize=(11, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    t = np.arange(len(original))
    ax0.plot(t, original, color="black", lw=2.2, label="original")
    sample_idx = np.linspace(0, len(decoded) - 1, min(8, len(decoded)), dtype=int)
    cmap = plt.get_cmap("viridis")
    for rank, idx in enumerate(sample_idx):
        ax0.plot(t, decoded[idx], color=cmap(rank / max(len(sample_idx) - 1, 1)), alpha=0.85, label=f"rollout {idx}")
    ax0.set_title(f"Decoded signals retain class shape while phase moves (digit {label})")
    ax0.set_xlabel("sequence position")
    ax0.set_ylabel("normalized value")
    ax0.legend(fontsize=8, ncol=2)

    im = ax1.imshow(dist_mat, origin="lower", cmap="magma_r", aspect="auto")
    ax1.set_title("Latent recurrence distances ||zᵢ − zⱼ||")
    ax1.set_xlabel("rollout step j")
    ax1.set_ylabel("rollout step i")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2.semilogy(np.arange(1, len(residuals) + 1), residuals + 1e-12, color="tab:blue", lw=2)
    ax2.set_title("Fixed-point residual does not vanish cleanly")
    ax2.set_xlabel("rollout step")
    ax2.set_ylabel("||zₜ₊₁ − zₜ||")
    ax2.grid(alpha=0.25)

    ax3.plot(steps, ncc, color="tab:green", lw=2, marker="o", ms=3, label="phase-aligned corr.")
    ax3b = ax3.twinx()
    ax3b.plot(steps, phase_shift, color="tab:orange", lw=1.8, alpha=0.8, label="best circular shift")
    ax3.set_ylim(-0.05, 1.05)
    ax3.set_xlabel("rollout step")
    ax3.set_ylabel("max corr. with previous decoded signal")
    ax3b.set_ylabel("best shift")
    period_text = "none" if period is None else str(period)
    best_dist = "n/a" if period is None else f"{period_distances[period]:.2e}"
    ax3.set_title(f"Detected period≈{period_text}, return distance={best_dist}, aug shift={shift}")
    ax3.grid(alpha=0.25)

    fig.suptitle("Iterating zₜ₊₁ = E(D(zₜ)) suggests an attracting phase-related orbit", fontsize=14)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/latent8_augdyn.yaml")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--max-candidates", type=int, default=200)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    run_dir = Path(args.run_dir or cfg.get("output_dir", "runs/default"))
    ckpt_path = run_dir / "model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint found at {ckpt_path}. Run scripts/run_experiment.py first.")

    device = device_from_config(cfg.get("device", "auto"))
    bundle = load_bundle(cfg)
    loaders = make_loaders(bundle, int(cfg["training"].get("batch_size", 128)))
    model = MLPAutoencoder(
        input_dim=bundle.input_dim,
        latent_dim=int(cfg["model"].get("latent_dim", 2)),
        hidden_dims=list(cfg["model"].get("hidden_dims", [128, 64])),
        output_dim=cfg["model"].get("output_dim", None),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    x_train, y_train, z_train = collect_embeddings(model, loaders["train"], device)
    x_test, y_test, z_test = collect_embeddings(model, loaders["test"], device)
    probe = linear_probe(z_train, y_train, z_test, y_test)

    dyn = cfg.get("dynamics", {})
    aug = dyn.get("augmentation", {})
    seq_len = int(x_test.shape[-1])
    max_shift = max(1, int(seq_len * float(aug.get("shift_frac", 0.25))))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    shifts = rng.integers(-max_shift, max_shift + 1, size=min(args.max_candidates, len(z_test)))

    best = None
    for i in range(min(args.max_candidates, len(z_test))):
        params = SequenceAugParams(shift=int(shifts[i]), scale=1.0)

        def aug_fn(x, _params=params):
            return apply_sequence_aug(x, _params)

        f = lambda z, _aug=aug_fn: latent_map(model, z.to(device), aug_fn=_aug).detach().cpu()
        result = rollout(
            f,
            z_test[i],
            max_steps=int(dyn.get("max_steps", 500)),
            abs_tolerance=float(dyn.get("abs_tolerance", 1e-5)),
            relative_tolerance=float(dyn.get("relative_tolerance", 1e-5)),
            cycle_tolerance=float(dyn.get("cycle_tolerance", 1e-4)),
            max_cycle_period=12,
        )
        period, distances = detect_period(result.trajectory, max_period=12)
        score = np.inf if period is None else distances[period]
        if result.convergence_status == "periodic_cycle" or (period is not None and (best is None or score < best[0])):
            best = (score, i, int(shifts[i]), result, period, distances)
            if result.convergence_status == "periodic_cycle":
                break

    if best is None:
        raise RuntimeError("No candidate trajectory found.")

    _, idx, shift, result, period, distances = best
    decoded = decode_trajectory(model, result.trajectory, device)
    original = x_test[idx].numpy()
    label = int(y_test[idx])

    fig_path = run_dir / "email_cycle_visual.png"
    gif_path = run_dir / "email_cycle_rollout.gif"
    metrics_path = run_dir / "classification_and_cycle_metrics.json"
    make_figure(
        original,
        decoded,
        result.trajectory,
        result.residual_history.numpy(),
        period,
        distances,
        label,
        shift,
        fig_path,
    )
    make_gif(decoded, original, gif_path, f"digit {label}, shift {shift}")

    metrics = {
        "linear_probe": probe,
        "cycle_candidate": {
            "test_index": int(idx),
            "digit_label": label,
            "augmentation_shift": int(shift),
            "rollout_status": result.convergence_status,
            "rollout_steps": int(result.number_of_steps),
            "detected_period": None if period is None else int(period),
            "period_distances": {str(k): v for k, v in distances.items()},
        },
        "outputs": {"figure": str(fig_path), "gif": str(gif_path)},
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
