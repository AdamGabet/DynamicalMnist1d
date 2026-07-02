from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from latent_dynamics.dynamics.augmentations import (
    SequenceAugParams, apply_sequence_aug, make_sequence_aug_factory,
    make_mnist1d_aug_fn, mnist1d_deterministic_transform,
)
from latent_dynamics.dynamics.clustering import greedy_threshold_clusters
from latent_dynamics.dynamics.jacobian import jacobian_stats
from latent_dynamics.dynamics.rollout import latent_map, rollout_batch, rollout_batch_vectorized


def collect_embeddings(model, loader, device, max_points: int | None = None):
    xs, ys, zs = [], [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            z = model.encode(x)
            xs.append(x.detach().cpu())
            ys.append(y.detach().cpu())
            zs.append(z.detach().cpu())
            if max_points and sum(len(t) for t in zs) >= max_points:
                break
    x = torch.cat(xs)[:max_points]
    y = torch.cat(ys)[:max_points]
    z = torch.cat(zs)[:max_points]
    return x, y, z


def _max_circular_ncc(x: np.ndarray, y: np.ndarray) -> float:
    """Maximum normalized cross-correlation over all circular shifts.
    Both x and y must have the same length. Returns value in [-1, 1].
    1.0 = identical shape regardless of shift and amplitude.
    """
    xc = x - x.mean()
    yc = y - y.mean()
    norm = np.linalg.norm(xc) * np.linalg.norm(yc)
    if norm < 1e-8:
        return 0.0
    corr = np.fft.irfft(np.fft.rfft(xc) * np.conj(np.fft.rfft(yc)), n=len(x))
    return float(np.max(corr) / norm)


def _score_attractor_vs_templates(
    decoded_attractor: np.ndarray,
    templates: list,
) -> dict:
    """Compute MNCC between a decoded attractor and each template class.

    Templates are 12-point; attractor is 40-point. Template is upsampled to
    match the attractor length before comparison.
    Returns best_class, best_score, and all per-class scores.
    """
    n = len(decoded_attractor)
    scores = []
    for tmpl in templates:
        tmpl_arr = np.array(tmpl, dtype=np.float32)
        # upsample template from 12 → n points
        xs_src = np.linspace(0, 1, len(tmpl_arr))
        xs_dst = np.linspace(0, 1, n)
        tmpl_up = np.interp(xs_dst, xs_src, tmpl_arr)
        scores.append(_max_circular_ncc(decoded_attractor, tmpl_up))
    best_class = int(np.argmax(scores))
    return {"best_class": best_class, "best_score": round(scores[best_class], 4), "scores": [round(s, 4) for s in scores]}


def _load_templates(cfg: dict) -> list | None:
    """Return the 10 clean digit templates from MNIST1D sorted by class, or None."""
    if cfg.get("data", {}).get("name", "mnist1d") != "mnist1d":
        return None
    try:
        # Templates are the fixed clean digit prototypes — independent of seed and of how
        # many noisy samples are drawn. get_templates() returns them directly, avoiding the
        # full make_dataset() sample-generation pass (~0.8s) we only threw away.
        from mnist1d.data import get_templates
        t = get_templates()
        xs = np.array(t["x"])   # (10, 12)
        ys = np.array(t["y"])   # (10,)
        order = np.argsort(ys)
        return xs[order].tolist()
    except Exception:
        return None


def analyze_model(model, loaders, cfg: dict, out_dir: Path, device: torch.device) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(cfg.get("analysis", {}).get("n_initial_points", 30))
    # Full test set embeddings for visualization (independent of rollout count)
    x_full, y_full, z0_full = collect_embeddings(model, loaders["test"], device, max_points=None)
    # Rollout subset (controls analysis speed)
    x, y, z0 = x_full[:n], y_full[:n], z0_full[:n]
    dyn = cfg.get("dynamics", {})
    aug_cfg = dyn.get("augmentation", {})
    aug_enabled = bool(aug_cfg.get("enabled", False)) if isinstance(aug_cfg, dict) else False

    rollout_kwargs = dict(
        max_steps=int(dyn.get("max_steps", 100)),
        abs_tolerance=float(dyn.get("abs_tolerance", 1e-5)),
        relative_tolerance=float(dyn.get("relative_tolerance", 1e-5)),
        cycle_tolerance=float(dyn.get("cycle_tolerance", 1e-4)),
    )

    scale_low = float(aug_cfg.get("scale_low", 0.85)) if isinstance(aug_cfg, dict) else 0.85
    scale_high = float(aug_cfg.get("scale_high", 1.15)) if isinstance(aug_cfg, dict) else 1.15
    shift_only = aug_enabled and scale_low == 1.0 and scale_high == 1.0

    if shift_only:
        # Fast vectorized path: batched decode+shift+encode per step instead of N serial calls
        seq_len = int(x.shape[-1])
        shift_frac = float(aug_cfg.get("shift_frac", 0.20))
        max_shift = max(1, int(seq_len * shift_frac))
        rng = np.random.default_rng(int(cfg.get("seed", 0)))
        aug_shifts_np = rng.integers(-max_shift, max_shift + 1, size=len(z0))
        aug_shifts = torch.tensor(aug_shifts_np, dtype=torch.long)

        # Detect asymmetric decoder + MNIST1D dataset → use the deterministic
        # MNIST1D pipeline (pad → dilate → shift → resample) so the encoder sees
        # signals structurally identical to its training distribution, not a naive
        # linear upsample which is out-of-distribution.
        use_mnist1d_transform = (
            hasattr(model, "output_dim")
            and model.output_dim != model.input_dim
            and cfg.get("data", {}).get("name", "mnist1d") == "mnist1d"
        )
        decode_transform = None
        mnist1d_transform_kwargs: dict = {}
        if use_mnist1d_transform:
            from mnist1d.data import get_dataset_args
            ds_args = get_dataset_args()
            padding_fixed = int((ds_args.padding[0] + ds_args.padding[1]) / 2)
            dilated_len = ds_args.template_len + ds_args.padding[-1]
            final_len = ds_args.final_seq_length
            mnist1d_transform_kwargs = dict(
                padding=padding_fixed, dilated_len=dilated_len, final_len=final_len
            )
            def decode_transform(x_dec, shifts, **kw):
                return mnist1d_deterministic_transform(x_dec, shifts, **mnist1d_transform_kwargs)

        results = rollout_batch_vectorized(
            model, z0, aug_shifts, device,
            decode_transform=decode_transform,
            **rollout_kwargs,
        )

        # Attach aug_fn closures (needed by Jacobian computation)
        for r, s in zip(results, aug_shifts_np.tolist()):
            if use_mnist1d_transform:
                r.aug_fn = make_mnist1d_aug_fn(int(s), **mnist1d_transform_kwargs)
            else:
                params = SequenceAugParams(shift=int(s), scale=1.0)
                def _make_aug(p=params):
                    def aug_fn(x_t, _p=p):
                        return apply_sequence_aug(x_t, _p)
                    aug_fn.params = p
                    return aug_fn
                r.aug_fn = _make_aug()

    elif aug_enabled:
        # General path (supports amplitude scaling)
        seq_len = int(x.shape[-1])
        aug_factory = make_sequence_aug_factory(
            seq_len,
            shift_frac=float(aug_cfg.get("shift_frac", 0.20)),
            scale_low=scale_low,
            scale_high=scale_high,
        )
        f = lambda z, aug_fn=None: latent_map(model, z.to(device), aug_fn=aug_fn).detach().cpu()
        results = rollout_batch(
            f, z0, aug_factory=aug_factory,
            aug_seed=int(cfg.get("seed", 0)), **rollout_kwargs,
        )
    else:
        f = lambda z: latent_map(model, z.to(device)).detach().cpu()
        results = rollout_batch(f, z0, **rollout_kwargs)

    finals = np.stack([r.final_state.numpy() for r in results])
    statuses = [r.convergence_status for r in results]
    threshold = float(cfg.get("analysis", {}).get("dedup_threshold", 0.05))
    metric = cfg.get("analysis", {}).get("dedup_metric", "euclidean")
    clusters, labels = greedy_threshold_clusters(finals, threshold=threshold, metric=metric)
    centers = np.stack([c.center for c in clusters]) if clusters else np.empty((0, z0.shape[1]))

    jac = []
    if bool(cfg.get("analysis", {}).get("estimate_jacobian", True)) and z0.shape[1] <= 16:
        for c in clusters:
            medoid_aug = results[c.medoid_index].aug_fn
            f_jac = lambda zz, _a=medoid_aug: latent_map(model, zz.to(device), aug_fn=_a)
            entry = jacobian_stats(f_jac, torch.tensor(c.center, dtype=z0.dtype, device=device))
            if medoid_aug is not None and hasattr(medoid_aug, "params"):
                entry["aug_shift"] = int(medoid_aug.params.shift)
                entry["aug_scale"] = float(medoid_aug.params.scale)
            jac.append(entry)

    decoded = []
    if len(centers):
        with torch.no_grad():
            decoded = model.decode(
                torch.tensor(centers, dtype=z0.dtype, device=device)
            ).detach().cpu().numpy().tolist()

    templates = _load_templates(cfg)

    # MNCC score: how similar is each decoded attractor to the digit templates?
    attractor_template_scores = []
    if templates and decoded:
        for d in decoded:
            attractor_template_scores.append(
                _score_attractor_vs_templates(np.array(d, dtype=np.float32), templates)
            )

    payload = {
        "initial_x": x.numpy().tolist(),
        "labels": y.numpy().tolist(),
        "z0": z0.numpy().tolist(),
        "z0_full": z0_full.numpy().tolist(),
        "labels_full": y_full.numpy().tolist(),
        "trajectories": [r.trajectory.numpy().tolist() for r in results],
        "final_states": finals.tolist(),
        "statuses": statuses,
        "steps": [r.number_of_steps for r in results],
        "residual_histories": [r.residual_history.numpy().tolist() for r in results],
        "cluster_labels": labels.tolist(),
        "clusters": [
            {"center": c.center.tolist(), "medoid_index": c.medoid_index,
             "size": len(c.member_indices), "members": c.member_indices}
            for c in clusters
        ],
        "decoded_attractors": decoded,
        "jacobian": jac,
        "templates": templates,
        "attractor_template_scores": attractor_template_scores,
        "interpretation_warning": (
            "For latent_dim=2, plots can show the actual latent plane. "
            "For latent_dim>2, 2D views are projections and may distort dynamics."
        ),
    }
    (out_dir / "analysis.json").write_text(json.dumps(payload))
    return payload
