from __future__ import annotations

from torch import Tensor, nn


class AutoencoderAdapter(nn.Module):
    """Common interface for native, pretrained, or surrogate autoencoders."""

    def encode(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def decode(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))
