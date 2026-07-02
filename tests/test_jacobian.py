import torch

from latent_dynamics.dynamics.jacobian import exact_jacobian, jacobian_stats


def test_autograd_jacobian_matches_linear_map():
    a = torch.tensor([[0.2, 0.1], [-0.3, 0.4]], dtype=torch.float32)

    def f(z):
        return z @ a.T

    j = exact_jacobian(f, torch.tensor([1.0, 2.0]))

    assert torch.allclose(j, a, atol=1e-6)


def test_jacobian_stats_reports_stable_spectral_radius():
    a = torch.tensor([[0.5, 0.0], [0.0, 0.25]], dtype=torch.float32)


    def f(z):
        return z @ a.T

    stats = jacobian_stats(f, torch.tensor([0.0, 0.0]))

    assert abs(stats["spectral_radius"] - 0.5) < 1e-6
    assert stats["spectral_norm"] < 1.0
