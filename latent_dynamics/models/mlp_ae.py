from __future__ import annotations

from torch import Tensor, nn

from latent_dynamics.models.adapters import AutoencoderAdapter


def _mlp(widths: list[int], activation: type[nn.Module] = nn.SiLU) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(widths) - 1):
        layers.append(nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class MLPAutoencoder(AutoencoderAdapter):
    """Small vector/sequence autoencoder for MNIST1D and synthetic data."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dims: list[int] | None = None,
                 output_dim: int | None = None):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        self.input_dim = input_dim
        self.output_dim = output_dim if output_dim is not None else input_dim
        self.latent_dim = latent_dim
        self.encoder = _mlp([input_dim, *hidden_dims, latent_dim])
        self.decoder = _mlp([latent_dim, *reversed(hidden_dims), self.output_dim])

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x.flatten(start_dim=1))

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)
