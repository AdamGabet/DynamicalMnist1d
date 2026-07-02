import torch

from latent_dynamics.dynamics.rollout import rollout


def test_linear_contraction_converges_to_closed_form_fixed_point():
    a = torch.tensor([[0.5, 0.0], [0.0, 0.25]])
    b = torch.tensor([1.0, -0.5])
    expected = torch.linalg.solve(torch.eye(2) - a, b)

    result = rollout(lambda z: z @ a.T + b, torch.tensor([8.0, 3.0]), max_steps=200, abs_tolerance=1e-6, relative_tolerance=1e-7)

    assert result.convergence_status in {"fixed_point", "approximate_fixed_point"}
    assert torch.allclose(result.final_state, expected, atol=2e-5)


def test_unstable_linear_map_flags_divergence():
    result = rollout(lambda z: 2.0 * z, torch.tensor([1.0]), max_steps=100, abs_tolerance=1e-6, relative_tolerance=1e-6, divergence_radius=100.0)

    assert result.convergence_status == "divergent"


def test_two_cycle_detection():
    result = rollout(lambda z: -z, torch.tensor([1.0, 0.0]), max_steps=20, abs_tolerance=1e-8, relative_tolerance=1e-8, cycle_tolerance=1e-8)

    assert result.convergence_status == "periodic_cycle"
    assert result.cycle_period == 2
