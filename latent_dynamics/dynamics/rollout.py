from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
from torch import Tensor, nn


@dataclass
class RolloutResult:
    trajectory: Tensor
    final_state: Tensor
    residual_history: Tensor
    relative_step_history: Tensor
    convergence_status: str
    number_of_steps: int
    cycle_period: int | None = None
    aug_fn: object = None  # fixed augmentation closure used for this rollout; None = no aug


def latent_map(model: nn.Module, z: Tensor, aug_fn: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
    x_hat = model.decode(z)
    if aug_fn is not None:
        x_hat = aug_fn(x_hat)
    elif x_hat.shape[-1] != model.input_dim:
        # Fallback linear upsample when no aug_fn provided and dims differ
        x_hat = torch.nn.functional.interpolate(
            x_hat.unsqueeze(1), size=model.input_dim, mode="linear", align_corners=True
        ).squeeze(1)
    return model.encode(x_hat)


def _batch_circular_shift(x: Tensor, shifts: Tensor) -> Tensor:
    """Per-sample circular shift without a Python loop.  x: (B, L), shifts: (B,) long."""
    B, L = x.shape
    idx = (torch.arange(L, device=x.device).unsqueeze(0) - shifts.unsqueeze(1)) % L
    return x.gather(1, idx)


def _small_cycle_period(history: list[Tensor], z_next: Tensor, tol: float, max_period: int) -> int | None:
    for p in range(1, min(max_period, len(history)) + 1):
        if torch.linalg.norm(z_next - history[-p]) <= tol:
            return p
    return None


def rollout(
    f: Callable[[Tensor], Tensor],
    z0: Tensor,
    max_steps: int,
    abs_tolerance: float,
    relative_tolerance: float,
    store_all: bool = True,
    cycle_tolerance: float = 1e-4,
    consecutive: int = 2,
    divergence_radius: float = 1e6,
    max_cycle_period: int = 8,
) -> RolloutResult:
    """Iteratively apply z_{t+1}=f(z_t) for one latent initial state."""
    z = z0.detach().clone()
    if z.ndim != 1:
        z = z.flatten()
    trajectory = [z.clone()]
    residuals: list[Tensor] = []
    relatives: list[Tensor] = []
    small_count = 0
    eps = torch.tensor(1e-12, device=z.device, dtype=z.dtype)
    status = "max_steps_reached"
    period: int | None = None
    with torch.no_grad():
        for step in range(1, max_steps + 1):
            try:
                z_next = f(z.unsqueeze(0)).squeeze(0)
            except Exception:
                status = "numerical_failure"
                break
            if not torch.isfinite(z_next).all():
                status = "numerical_failure"
                break
            update = z_next - z
            residual = torch.linalg.norm(update)
            rel = residual / (torch.linalg.norm(z) + eps)
            residuals.append(residual.detach().cpu())
            relatives.append(rel.detach().cpu())
            if torch.linalg.norm(z_next) > divergence_radius:
                z = z_next
                trajectory.append(z.detach().clone())
                status = "divergent"
                break
            period = _small_cycle_period(trajectory, z_next, cycle_tolerance, max_cycle_period)
            if period is not None and period > 1:
                z = z_next
                trajectory.append(z.detach().clone())
                status = "periodic_cycle"
                break
            if residual < abs_tolerance or rel < relative_tolerance:
                small_count += 1
            else:
                small_count = 0
            z = z_next
            if store_all:
                trajectory.append(z.detach().clone())
            if small_count >= consecutive:
                status = "fixed_point" if residual < abs_tolerance else "approximate_fixed_point"
                break
    traj = torch.stack(trajectory).detach().cpu() if trajectory else z0.detach().cpu().unsqueeze(0)
    return RolloutResult(
        trajectory=traj,
        final_state=z.detach().cpu(),
        residual_history=torch.stack(residuals) if residuals else torch.empty(0),
        relative_step_history=torch.stack(relatives) if relatives else torch.empty(0),
        convergence_status=status,
        number_of_steps=max(0, len(trajectory) - 1),
        cycle_period=period,
    )


def rollout_batch_vectorized(
    model: nn.Module,
    z0: Tensor,
    aug_shifts: Tensor,
    device: torch.device,
    max_steps: int = 500,
    abs_tolerance: float = 1e-5,
    relative_tolerance: float = 1e-5,
    cycle_tolerance: float = 1e-4,
    divergence_radius: float = 1e6,
    consecutive: int = 2,
    max_cycle_period: int = 8,
    decode_transform: Optional[Callable] = None,
) -> list[RolloutResult]:
    """Batched rollout: all N trajectories advanced with one decode+shift+encode per step.

    All active trajectories are processed in one forward pass per step instead of
    N sequential passes — gives ~N× wall-clock speedup for small MLPs on CPU/GPU.

    aug_shifts: (N,) long tensor of per-trajectory circular shifts (isometric augmentation).
    """
    N, D = z0.shape
    z = z0.to(device=device, dtype=torch.float32).clone()
    shifts = aug_shifts.to(device=device).long()

    active = torch.ones(N, dtype=torch.bool, device=device)
    small_counts = torch.zeros(N, dtype=torch.long, device=device)
    eps = 1e-12

    # On-device accumulators — sliced to per-trajectory length and copied to CPU once at the end.
    # Keeping everything on-device avoids the per-element .item()/.to() calls that dominate
    # MPS/CUDA runtime (each forces a full device sync).
    traj_buf = torch.empty((max_steps + 1, N, D), device=device, dtype=torch.float32)
    traj_buf[0] = z
    res_buf = torch.zeros((max_steps, N), device=device, dtype=torch.float32)
    rel_buf = torch.zeros((max_steps, N), device=device, dtype=torch.float32)
    stop_step = torch.full((N,), max_steps, dtype=torch.long, device=device)  # steps advanced
    status_code = torch.zeros(N, dtype=torch.long, device=device)  # 0=max_steps; see _STATUS below
    periods = torch.zeros(N, dtype=torch.long, device=device)

    window: list[Tensor] = []  # last <=max_cycle_period z_next states, shape (N, D) each, on device

    model.eval()
    with torch.no_grad():
        for t in range(max_steps):
            if not bool(active.any()):
                break

            act_idx = active.nonzero(as_tuple=True)[0]   # (n_act,)
            z_act = z[act_idx]                             # (n_act, D)
            s_act = shifts[act_idx]                        # (n_act,)

            # One batched decode → transform+shift → encode for all active trajectories
            x_hat = model.decode(z_act)                            # (n_act, out_len)
            if decode_transform is not None:
                x_aug = decode_transform(x_hat, s_act)             # transform includes shift
            else:
                if x_hat.shape[-1] != model.input_dim:
                    x_hat = torch.nn.functional.interpolate(
                        x_hat.unsqueeze(1), size=model.input_dim, mode="linear", align_corners=True
                    ).squeeze(1)
                x_aug = _batch_circular_shift(x_hat, s_act)        # (n_act, seq_len)
            z_next_act = model.encode(x_aug)                       # (n_act, D)

            z_next = z.clone()
            z_next[act_idx] = z_next_act

            # Vectorized residuals / convergence (computed for all N; only `active` acted on)
            res = (z_next - z).norm(dim=1)           # (N,)
            rel = res / (z.norm(dim=1) + eps)
            improving = (res < abs_tolerance) | (rel < relative_tolerance)
            small_counts = torch.where(
                improving & active, small_counts + 1,
                torch.where(~improving & active, torch.zeros_like(small_counts), small_counts),
            )
            fully_converged = (small_counts >= consecutive) & active

            # Store step results on-device (row t for residuals, row t+1 for the new state)
            traj_buf[t + 1] = z_next
            res_buf[t] = res
            rel_buf[t] = rel

            # Vectorized cycle detection: smallest period p in 1..max_cycle_period with
            # ||z_next - state_{t-p}|| <= tol. Periodic only if that smallest p > 1.
            if window:
                W = torch.stack(window[::-1])                      # (k, N, D); index 0 == p=1
                cyc_d = (z_next.unsqueeze(0) - W).norm(dim=2)      # (k, N)
                match = cyc_d <= cycle_tolerance                   # (k, N)
                has_match = match.any(dim=0)                       # (N,)
                smallest_p = match.float().argmax(dim=0) + 1       # (N,) (1-based; junk where ~has_match)
            else:
                has_match = torch.zeros(N, dtype=torch.bool, device=device)
                smallest_p = torch.ones(N, dtype=torch.long, device=device)

            diverged = z_next.norm(dim=1) > divergence_radius
            diverge_now = active & diverged
            cycle_now = active & ~diverge_now & has_match & (smallest_p > 1)
            conv_now = active & ~diverge_now & ~cycle_now & fully_converged

            status_code = torch.where(diverge_now, torch.full_like(status_code, 1), status_code)
            # 2 = fixed_point, 3 = approximate_fixed_point
            conv_code = torch.where(res < abs_tolerance, torch.full_like(status_code, 2),
                                    torch.full_like(status_code, 3))
            status_code = torch.where(cycle_now, torch.full_like(status_code, 4), status_code)
            status_code = torch.where(conv_now, conv_code, status_code)
            periods = torch.where(cycle_now, smallest_p, periods)

            newly_done = diverge_now | cycle_now | conv_now
            stop_step = torch.where(newly_done, torch.full_like(stop_step, t + 1), stop_step)

            # Slide cycle-detection window (states stored AFTER this step's check)
            window.append(z_next)
            if len(window) > max_cycle_period:
                window.pop(0)

            active = active & ~newly_done
            z = z_next

    # Single host transfer of everything, then slice per trajectory.
    _STATUS = {0: "max_steps_reached", 1: "divergent", 2: "fixed_point",
               3: "approximate_fixed_point", 4: "periodic_cycle"}
    traj_cpu = traj_buf.cpu()
    res_cpu = res_buf.cpu()
    rel_cpu = rel_buf.cpu()
    stop_cpu = stop_step.cpu().tolist()
    code_cpu = status_code.cpu().tolist()
    period_cpu = periods.cpu().tolist()
    final_cpu = z.cpu()

    results = []
    for i in range(N):
        ns = stop_cpu[i]
        results.append(RolloutResult(
            trajectory=traj_cpu[: ns + 1, i].clone(),
            final_state=final_cpu[i].clone(),
            residual_history=res_cpu[:ns, i].clone() if ns else torch.empty(0),
            relative_step_history=rel_cpu[:ns, i].clone() if ns else torch.empty(0),
            convergence_status=_STATUS[code_cpu[i]],
            number_of_steps=ns,
            cycle_period=(period_cpu[i] or None),
            aug_fn=None,
        ))
    return results


def rollout_batch(
    f: Callable,
    z0: Tensor,
    aug_factory: Optional[Callable] = None,
    aug_seed: int = 0,
    **kwargs,
) -> list[RolloutResult]:
    """Legacy sequential rollout used when aug_factory is provided as a closure factory."""
    if aug_factory is None:
        return [rollout(f, z, **kwargs) for z in z0]

    rng = np.random.default_rng(aug_seed)
    results = []
    for z in z0:
        aug_fn = aug_factory(rng)
        f_fixed = lambda zt, _a=aug_fn: f(zt, _a)
        r = rollout(f_fixed, z, **kwargs)
        results.append(dataclasses.replace(r, aug_fn=aug_fn))
    return results
