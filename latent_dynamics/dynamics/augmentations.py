from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def mnist1d_deterministic_transform(
    x: Tensor,
    shifts: Tensor,
    padding: int = 48,
    dilated_len: int = 72,
    final_len: int = 40,
) -> Tensor:
    """Deterministic MNIST1D pipeline: pad → dilate → circular shift → resample.

    Replicates what make_dataset does to a 12-pt template, but with all random
    elements fixed (no noise, no shear, no amplitude scaling), so the encoder
    sees signals structurally identical to its training distribution.

    x      : (B, template_len=12)
    shifts : (B,) long — per-sample circular shift in the dilated space
    returns: (B, final_len=40)
    """
    B = x.shape[0]
    device, dtype = x.device, x.dtype

    # 1. Pad with zeros (template sits at the front, background = 0)
    x_pad = torch.cat(
        [x, torch.zeros(B, padding, device=device, dtype=dtype)], dim=1
    )  # (B, 12+padding)

    # 2. Dilate to dilated_len via linear interpolation
    x_dil = torch.nn.functional.interpolate(
        x_pad.unsqueeze(1), size=dilated_len, mode="linear", align_corners=True
    ).squeeze(1)  # (B, dilated_len)

    # 3. Circular shift (translate) in the dilated space — keeps signal in-distribution
    idx = (
        torch.arange(dilated_len, device=device).unsqueeze(0)
        - (shifts.long() % dilated_len).unsqueeze(1)
    ) % dilated_len
    x_shifted = x_dil.gather(1, idx)  # (B, dilated_len)

    # 4. Resample down to final_len
    x_out = torch.nn.functional.interpolate(
        x_shifted.unsqueeze(1), size=final_len, mode="linear", align_corners=True
    ).squeeze(1)  # (B, final_len)

    return x_out


def make_mnist1d_aug_fn(
    shift: int,
    padding: int = 48,
    dilated_len: int = 72,
    final_len: int = 40,
):
    """Return a single-sample aug_fn closure using the deterministic MNIST1D transform.

    Compatible with latent_map / jacobian_stats which call aug_fn(x) where x may be
    1-D (single sample) or 2-D (small batch).
    """
    def aug_fn(x: Tensor) -> Tensor:
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        shifts_t = torch.full((x.shape[0],), shift, device=x.device, dtype=torch.long)
        out = mnist1d_deterministic_transform(x, shifts_t, padding, dilated_len, final_len)
        return out.squeeze(0) if squeeze else out

    aug_fn.params = SequenceAugParams(shift=int(shift), scale=1.0)
    return aug_fn


@dataclass(frozen=True)
class SequenceAugParams:
    shift: int
    scale: float


def sample_sequence_aug(
    rng: np.random.Generator,
    seq_len: int,
    shift_frac: float = 0.20,
    scale_low: float = 0.85,
    scale_high: float = 1.15,
) -> SequenceAugParams:
    max_shift = max(1, int(seq_len * shift_frac))
    shift = int(rng.integers(-max_shift, max_shift + 1))
    scale = float(rng.uniform(scale_low, scale_high))
    return SequenceAugParams(shift=shift, scale=scale)


def apply_sequence_aug(x: Tensor, params: SequenceAugParams) -> Tensor:
    """Circular shift + amplitude scale. Shape: (..., seq_len)."""
    if params.shift != 0:
        x = torch.roll(x, params.shift, dims=-1)
    return x * params.scale


def make_sequence_aug_factory(
    seq_len: int,
    shift_frac: float = 0.20,
    scale_low: float = 0.85,
    scale_high: float = 1.15,
):
    """Return a factory: rng -> (Tensor -> Tensor) closure with fixed params.

    The returned closure captures one SequenceAugParams sampled at call time
    and applies the same transformation every time it is called — so every
    step of a single rollout sees the identical augmentation.
    """
    def factory(rng: np.random.Generator):
        params = sample_sequence_aug(rng, seq_len, shift_frac, scale_low, scale_high)
        def aug_fn(x: Tensor, _params: SequenceAugParams = params) -> Tensor:
            return apply_sequence_aug(x, _params)
        aug_fn.params = params  # expose for logging / analysis
        return aug_fn
    return factory


def dummy_jj_onboarding_marker() -> str:
    """Small dummy function used to demonstrate a jj working-copy change."""
    return "jj onboarding demo"
