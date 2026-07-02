from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def exact_jacobian(f, z: Tensor) -> Tensor:
    """Full Jacobian for small latent dimensions."""
    z = z.detach().clone().requires_grad_(True)

    def wrapped(inp):
        return f(inp.unsqueeze(0)).squeeze(0)

    return torch.autograd.functional.jacobian(wrapped, z, vectorize=True)


def jacobian_stats(f, z: Tensor) -> dict:
    j = exact_jacobian(f, z).detach().cpu()
    eig = torch.linalg.eigvals(j).numpy()
    svals = torch.linalg.svdvals(j).numpy()
    return {
        "spectral_radius": float(np.max(np.abs(eig))),
        "spectral_norm": float(np.max(svals)),
        "eigenvalues_real": np.real(eig).tolist(),
        "eigenvalues_imag": np.imag(eig).tolist(),
    }
