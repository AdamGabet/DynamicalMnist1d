import numpy as np

from latent_dynamics.dynamics.clustering import greedy_threshold_clusters


def test_two_mode_clustering_returns_two_attractors_and_basin_assignments():
    points = np.array([
        [0.00, 0.00],
        [0.02, 0.01],
        [-0.01, 0.00],
        [5.00, 5.00],
        [5.03, 5.01],
        [4.98, 5.02],
    ])
    clusters, labels = greedy_threshold_clusters(points, threshold=0.1, metric="euclidean")

    assert len(clusters) == 2
    assert sorted([c.size if hasattr(c, "size") else len(c.member_indices) for c in clusters]) == [3, 3]
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
