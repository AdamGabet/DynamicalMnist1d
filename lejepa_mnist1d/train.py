from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def device_from_name(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def mlp(widths: list[int], activation: type[nn.Module] = nn.SiLU) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(widths) - 1):
        layers.append(nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.net = mlp([input_dim, *hidden_dims, latent_dim])

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x.flatten(start_dim=1))


class Predictor(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int):
        super().__init__()
        self.net = mlp([latent_dim, hidden_dim, latent_dim])

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class Decoder12(nn.Module):
    def __init__(self, latent_dim: int, output_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.net = mlp([latent_dim, *hidden_dims, output_dim])

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class SIGReg(nn.Module):
    """Sketched isotropic Gaussian regularizer via characteristic functions."""

    def __init__(self, knots: int = 17, num_slices: int = 128, t_max: float = 3.0):
        super().__init__()
        t = torch.linspace(0, t_max, knots, dtype=torch.float32)
        dt = t_max / max(knots - 1, 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        gaussian_cf = torch.exp(-0.5 * t.square())
        self.num_slices = int(num_slices)
        self.register_buffer("t", t)
        self.register_buffer("gaussian_cf", gaussian_cf)
        self.register_buffer("weights", weights * gaussian_cf)

    def forward(self, z: Tensor) -> Tensor:
        # z: [N, D]
        dim = z.shape[-1]
        directions = torch.randn(dim, self.num_slices, device=z.device, dtype=z.dtype)
        directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-8)
        projected = z @ directions  # [N, S]
        x_t = projected.unsqueeze(-1) * self.t.to(dtype=z.dtype)  # [N, S, K]
        real_err = x_t.cos().mean(dim=0) - self.gaussian_cf.to(dtype=z.dtype)
        imag_err = x_t.sin().mean(dim=0)
        err = real_err.square() + imag_err.square()
        statistic = (err @ self.weights.to(dtype=z.dtype)) * z.shape[0]
        return statistic.mean()


@dataclass
class Config:
    seed: int = 7
    device: str = "auto"
    num_samples: int = 20000
    epochs: int = 200
    steps_per_epoch: int = 100
    batch_size: int = 128
    num_views: int = 4
    input_dim: int = 40
    template_dim: int = 12
    decoder_output_dim: int = 40
    latent_dim: int = 16
    hidden_dim: int = 128
    predictor_hidden_dim: int = 64
    encoder_lr: float = 1e-3
    decoder_lr: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    pred_weight: float = 1.0
    sigreg_weight: float = 0.02
    sigreg_slices: int = 128
    sigreg_knots: int = 17
    shift_frac: float = 0.25
    noise_std: float = 0.05
    scale_low: float = 0.9
    scale_high: float = 1.1
    analysis_points_per_digit: int = 5
    analysis_full_points_per_digit: int = 25
    analysis_max_steps: int = 200
    analysis_tolerance: float = 1e-5
    analysis_dedup_threshold: float = 0.1
    out_dir: str = "runs/lejepa_mnist1d"


def load_templates(device: torch.device) -> Tensor:
    from mnist1d.data import get_templates

    templates = get_templates()
    xs = np.asarray(templates["x"], dtype=np.float32)
    ys = np.asarray(templates["y"], dtype=np.int64)
    xs = xs[np.argsort(ys)]
    return torch.tensor(xs, dtype=torch.float32, device=device)


def load_generated_view_pool(cfg: Config, device: torch.device) -> Tensor:
    """Load real MNIST1D-generated 40-point samples grouped by digit.

    This matches the package generator: pad, dilate, translate, correlated
    background noise, iid noise, shear, downsample, then dataset-normalize.
    """
    from mnist1d.data import get_dataset_args, make_dataset

    args = get_dataset_args()
    args.num_samples = int(cfg.num_samples)
    args.seed = int(cfg.seed)
    data = make_dataset(args)
    xs = np.concatenate([data["x"], data["x_test"]], axis=0).astype(np.float32)
    ys = np.concatenate([data["y"], data["y_test"]], axis=0).astype(np.int64)
    grouped = []
    for digit in range(10):
        digit_x = xs[ys == digit]
        if len(digit_x) == 0:
            raise ValueError(f"No generated MNIST1D samples for digit {digit}.")
        grouped.append(torch.tensor(digit_x, dtype=torch.float32, device=device))
    min_count = min(g.shape[0] for g in grouped)
    return torch.stack([g[:min_count] for g in grouped], dim=0)


def upsample_templates(templates12: Tensor, output_dim: int) -> Tensor:
    return F.interpolate(
        templates12.unsqueeze(1), size=output_dim, mode="linear", align_corners=True
    ).squeeze(1)


def sample_view_batch(view_pool: Tensor, batch_size: int, num_views: int) -> tuple[Tensor, Tensor]:
    """Sample [B, V, 40] real generated views from the same digit identity."""
    num_digits, views_per_digit, _ = view_pool.shape
    labels = torch.randint(0, num_digits, (batch_size,), device=view_pool.device)
    view_idx = torch.randint(0, views_per_digit, (batch_size, num_views), device=view_pool.device)
    views = view_pool[labels[:, None], view_idx]
    return views, labels


def predictive_alignment_loss(z_views: Tensor, predictor: nn.Module) -> Tensor:
    """Predict each view's latent toward the detached same-digit view mean."""
    target = z_views.mean(dim=1, keepdim=True).detach()
    pred = predictor(z_views.flatten(0, 1)).view_as(z_views)
    return (pred - target).square().mean()


def _encode_generated_views(
    encoder: nn.Module,
    view_pool: Tensor,
    cfg: Config,
    points_per_digit: int,
) -> tuple[Tensor, Tensor, Tensor]:
    labels = torch.arange(view_pool.shape[0], device=view_pool.device).repeat_interleave(points_per_digit)
    idx = torch.randint(0, view_pool.shape[1], (len(labels),), device=view_pool.device)
    views = view_pool[labels, idx]
    with torch.no_grad():
        z = encoder(views)
    return views, z, labels


def _mncc(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if len(x) != len(y):
        y = np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, len(y)), y)
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom < 1e-8:
        return 0.0
    corr = np.fft.irfft(np.fft.rfft(xc) * np.conj(np.fft.rfft(yc)), n=len(x))
    return float(np.max(corr) / denom)


def _cluster_final_states(finals: np.ndarray, threshold: float) -> tuple[list[dict], list[int]]:
    clusters: list[dict] = []
    labels: list[int] = []
    for i, z in enumerate(finals):
        assigned = None
        for ci, c in enumerate(clusters):
            if np.linalg.norm(z - np.asarray(c["center"], dtype=np.float32)) <= threshold:
                assigned = ci
                break
        if assigned is None:
            clusters.append({"center": z.tolist(), "members": [i], "size": 1})
            labels.append(len(clusters) - 1)
        else:
            c = clusters[assigned]
            c["members"].append(i)
            c["size"] = len(c["members"])
            c["center"] = finals[c["members"]].mean(axis=0).tolist()
            labels.append(assigned)
    return clusters, labels


def _batch_circular_shift(x: Tensor, shifts: Tensor) -> Tensor:
    seq_len = x.shape[-1]
    idx = (torch.arange(seq_len, device=x.device)[None, :] - shifts.long()[:, None]) % seq_len
    return x.gather(1, idx)


def rollout_lejepa_vectorized(
    encoder: nn.Module,
    decoder: nn.Module,
    z0: Tensor,
    shifts: Tensor,
    cfg: Config,
) -> tuple[list[list[list[float]]], list[list[float]], list[str], list[int], np.ndarray]:
    """Vectorized LeJEPA rollout matching z_next = E(T(D40(z)))."""
    n = z0.shape[0]
    z = z0.clone()
    active = torch.ones(n, dtype=torch.bool, device=z.device)
    statuses = ["max_steps_reached"] * n
    trajectories = [[z0[i].detach().cpu().numpy().tolist()] for i in range(n)]
    residual_histories: list[list[float]] = [[] for _ in range(n)]
    steps = [0] * n

    with torch.no_grad():
        for step in range(1, cfg.analysis_max_steps + 1):
            active_idx = torch.nonzero(active, as_tuple=False).flatten()
            if active_idx.numel() == 0:
                break
            z_act = z[active_idx]
            s_act = shifts[active_idx]
            decoded40 = decoder(z_act)
            transformed = _batch_circular_shift(decoded40, s_act)
            z_next_act = encoder(transformed)
            residuals = torch.linalg.norm(z_next_act - z_act, dim=1)

            z[active_idx] = z_next_act
            finished = residuals <= cfg.analysis_tolerance
            for local_i, global_i_t in enumerate(active_idx):
                global_i = int(global_i_t.detach().cpu())
                residual = float(residuals[local_i].detach().cpu())
                residual_histories[global_i].append(residual)
                trajectories[global_i].append(z_next_act[local_i].detach().cpu().numpy().tolist())
                steps[global_i] = step
                if bool(finished[local_i].detach().cpu()):
                    statuses[global_i] = "fixed_point"

            active[active_idx[finished]] = False

    finals = z.detach().cpu().numpy().astype(np.float32)
    return trajectories, residual_histories, statuses, steps, finals


def write_app_analysis(
    cfg: Config,
    device: torch.device,
    encoder: nn.Module,
    decoder: nn.Module,
    templates12: Tensor,
    view_pool: Tensor,
    history: list[dict],
) -> None:
    """Write the minimal analysis files expected by app/main.py.

    LeJEPA dynamics are visualized as z_{t+1}=E(T(D40(z_t))). The decoder
    outputs the same 40-point view space that the encoder is trained on.
    """
    out_dir = Path(cfg.out_dir)
    encoder.eval()
    decoder.eval()

    initial_x, z0, labels = _encode_generated_views(encoder, view_pool, cfg, cfg.analysis_points_per_digit)
    full_x, z0_full, labels_full = _encode_generated_views(encoder, view_pool, cfg, cfg.analysis_full_points_per_digit)

    max_shift = max(1, int(cfg.input_dim * cfg.shift_frac))
    aug_shifts = [int(((i * 7) % (2 * max_shift + 1)) - max_shift) for i in range(z0.shape[0])]
    shifts_t = torch.tensor(aug_shifts, dtype=torch.long, device=device)
    trajectories, residual_histories, statuses, steps, final_states = rollout_lejepa_vectorized(
        encoder, decoder, z0, shifts_t, cfg
    )
    clusters, cluster_labels = _cluster_final_states(final_states, cfg.analysis_dedup_threshold)
    centers = torch.tensor([c["center"] for c in clusters], dtype=torch.float32, device=device) if clusters else torch.empty(0, cfg.latent_dim, device=device)
    with torch.no_grad():
        decoded_attractors = decoder(centers).detach().cpu().numpy() if len(clusters) else np.empty((0, cfg.decoder_output_dim), dtype=np.float32)

    templates_np = templates12.detach().cpu().numpy()
    attractor_scores = []
    for decoded in decoded_attractors:
        scores = [_mncc(decoded, tmpl) for tmpl in templates_np]
        best = int(np.argmax(scores)) if scores else None
        attractor_scores.append({"best_class": best, "best_score": float(scores[best]) if best is not None else None, "scores": scores})

    jacobian = []
    for ci, c in enumerate(clusters):
        members = c.get("members", [])
        first_member = members[0] if members else 0
        jacobian.append({
            "cluster": ci,
            "spectral_radius": None,
            "aug_shift": aug_shifts[first_member] if first_member < len(aug_shifts) else None,
            "aug_scale": 1.0,
        })

    payload = {
        "kind": "lejepa_mnist1d",
        "dynamics": "z_next = E(T(D40(z)))",
        "z0": z0.detach().cpu().tolist(),
        "z0_full": z0_full.detach().cpu().tolist(),
        "labels": labels.detach().cpu().tolist(),
        "labels_full": labels_full.detach().cpu().tolist(),
        "statuses": statuses,
        "steps": steps,
        "cluster_labels": cluster_labels,
        "clusters": clusters,
        "initial_x": initial_x.detach().cpu().tolist(),
        "templates": templates12.detach().cpu().tolist(),
        "trajectories": trajectories,
        "residual_histories": residual_histories,
        "final_states": final_states.tolist(),
        "decoded_attractors": decoded_attractors.tolist(),
        "attractor_template_scores": attractor_scores,
        "jacobian": jacobian,
    }
    (out_dir / "analysis.json").write_text(json.dumps(payload, indent=2))

    last = history[-1] if history else {}
    summary = {
        "kind": "lejepa_mnist1d",
        "output_dir": str(out_dir),
        "device": str(device),
        "config": asdict(cfg),
        "final_losses": {
            "train_loss": last.get("total_loss"),
            "test_mse": last.get("decoder_loss"),
            "pred_loss": last.get("pred_loss"),
            "sigreg_loss": last.get("sigreg_loss"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def train(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = device_from_name(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    templates12 = load_templates(device)
    view_pool = load_generated_view_pool(cfg, device)
    templates40 = view_pool.mean(dim=1)

    encoder = Encoder(cfg.input_dim, cfg.latent_dim, [cfg.hidden_dim, cfg.hidden_dim]).to(device)
    predictor = Predictor(cfg.latent_dim, cfg.predictor_hidden_dim).to(device)
    decoder = Decoder12(cfg.latent_dim, cfg.decoder_output_dim, [cfg.hidden_dim, cfg.hidden_dim]).to(device)
    sigreg = SIGReg(knots=cfg.sigreg_knots, num_slices=cfg.sigreg_slices).to(device)

    enc_opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=cfg.encoder_lr,
        weight_decay=cfg.weight_decay,
    )
    dec_opt = torch.optim.AdamW(decoder.parameters(), lr=cfg.decoder_lr, weight_decay=cfg.weight_decay)

    history = []
    best_loss = float("inf")
    epochs_without_improvement = 0
    for epoch in range(1, cfg.epochs + 1):
        epoch_pred = epoch_sig = epoch_dec = epoch_total = 0.0
        for _ in range(cfg.steps_per_epoch):
            views, _ = sample_view_batch(view_pool, cfg.batch_size, cfg.num_views)
            z_views = encoder(views.flatten(0, 1)).view(cfg.batch_size, cfg.num_views, cfg.latent_dim)

            pred_loss = predictive_alignment_loss(z_views, predictor)
            sig_loss = sigreg(z_views.flatten(0, 1))
            enc_loss = cfg.pred_weight * pred_loss + cfg.sigreg_weight * sig_loss

            enc_opt.zero_grad(set_to_none=True)
            enc_loss.backward()
            enc_opt.step()

            with torch.no_grad():
                decoder_targets = views.flatten(0, 1).detach()
                z_detached = encoder(decoder_targets).detach()
            decoded40 = decoder(z_detached)
            dec_loss = F.mse_loss(decoded40, decoder_targets)

            dec_opt.zero_grad(set_to_none=True)
            dec_loss.backward()
            dec_opt.step()

            epoch_pred += float(pred_loss.detach().cpu())
            epoch_sig += float(sig_loss.detach().cpu())
            epoch_dec += float(dec_loss.detach().cpu())
            epoch_total += float((enc_loss + dec_loss).detach().cpu())

        denom = max(cfg.steps_per_epoch, 1)
        row = {
            "epoch": epoch,
            "pred_loss": epoch_pred / denom,
            "sigreg_loss": epoch_sig / denom,
            "decoder_loss": epoch_dec / denom,
            "total_loss": epoch_total / denom,
        }
        history.append(row)
        print(
            f"epoch {epoch}/{cfg.epochs} pred={row['pred_loss']:.4f} "
            f"sig={row['sigreg_loss']:.4f} dec={row['decoder_loss']:.4f}",
            flush=True,
        )
        if cfg.early_stopping_patience > 0:
            if row["total_loss"] < best_loss - cfg.early_stopping_min_delta:
                best_loss = row["total_loss"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= cfg.early_stopping_patience:
                    print(
                        f"early stopping at epoch {epoch}: best_total_loss={best_loss:.4f}",
                        flush=True,
                    )
                    break

    with torch.no_grad():
        z_templates = encoder(templates40)
        decoded = decoder(z_templates)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "decoder": decoder.state_dict(),
            "cfg": asdict(cfg),
        },
        out_dir / "model.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "latents.json").write_text(
        json.dumps(
            {
                "template12": templates12.detach().cpu().tolist(),
                "template40": templates40.detach().cpu().tolist(),
                "z_templates": z_templates.detach().cpu().tolist(),
                "decoded40": decoded.detach().cpu().tolist(),
            },
            indent=2,
        )
    )
    write_app_analysis(cfg, device, encoder, decoder, templates12, view_pool, history)
    return {"device": str(device), "history": history, "out_dir": str(out_dir)}


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-views", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--decoder-output-dim", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--early-stopping-min-delta", type=float, default=None)
    parser.add_argument("--pred-weight", type=float, default=None)
    parser.add_argument("--sigreg-weight", type=float, default=None)
    parser.add_argument("--sigreg-slices", type=int, default=None)
    parser.add_argument("--shift-frac", type=float, default=None)
    parser.add_argument("--noise-std", type=float, default=None)
    parser.add_argument("--scale-low", type=float, default=None)
    parser.add_argument("--scale-high", type=float, default=None)
    parser.add_argument("--analysis-points-per-digit", type=int, default=None)
    parser.add_argument("--analysis-full-points-per-digit", type=int, default=None)
    parser.add_argument("--analysis-max-steps", type=int, default=None)
    parser.add_argument("--analysis-tolerance", type=float, default=None)
    parser.add_argument("--analysis-dedup-threshold", type=float, default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    values = asdict(Config())
    if args.config is not None:
        import yaml

        loaded = yaml.safe_load(Path(args.config).read_text())
        if not isinstance(loaded, dict):
            raise ValueError("LeJEPA config must be a YAML mapping.")
        valid = {f.name for f in fields(Config)}
        unknown = sorted(set(loaded) - valid)
        if unknown:
            raise ValueError(f"Unknown LeJEPA config keys: {unknown}")
        values.update(loaded)
    for key, value in vars(args).items():
        if key != "config" and value is not None:
            values[key] = value
    return Config(**values)


if __name__ == "__main__":
    summary = train(parse_args())
    print(json.dumps({"device": summary["device"], "out_dir": summary["out_dir"]}, indent=2))
