import numpy as np

from latent_dynamics.reduction import compute_projection, flatten_trajectories


def _toy_trajectories():
    ts = []
    for i in range(8):
        start = np.array([float(i), np.sin(i), 0.1 * i, 1.0])
        ts.append(np.stack([start * (0.8**t) for t in range(6)]))
    return ts


def test_projection_methods_return_3d_coordinates():
    points, idx, source_ids = flatten_trajectories(_toy_trajectories(), max_trajectories=8, max_points=100)
    labels = np.asarray(source_ids) % 2
    for method in ["PCA sanity check", "Diffusion map", "Isomap", "Koopman/VAMP-lite"]:
        result = compute_projection(method, points, idx, basin_labels=labels, n_neighbors=5)
        assert result.coordinates.shape == (len(points), 3)
        assert np.isfinite(result.coordinates).all()
        assert "trustworthiness" in result.metrics
