from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AttractorCluster:
    center: np.ndarray
    medoid_index: int
    member_indices: list[int]


def pairwise_distance(a: np.ndarray, b: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    if metric == "euclidean":
        return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    if metric == "cosine":
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        return 1.0 - an @ bn.T
    raise ValueError(f"Unsupported metric: {metric}")


def greedy_threshold_clusters(points: np.ndarray, threshold: float, metric: str = "euclidean") -> tuple[list[AttractorCluster], np.ndarray]:
    """Simple deterministic prototype clustering for terminal states."""
    if len(points) == 0:
        return [], np.empty(0, dtype=int)
    labels = -np.ones(len(points), dtype=int)
    clusters: list[list[int]] = []
    centers: list[np.ndarray] = []
    for i, p in enumerate(points):
        if not centers:
            clusters.append([i]); centers.append(p.copy()); labels[i] = 0; continue
        d = pairwise_distance(p[None, :], np.stack(centers), metric=metric)[0]
        j = int(np.argmin(d))
        if d[j] <= threshold:
            clusters[j].append(i)
            centers[j] = points[clusters[j]].mean(axis=0)
            labels[i] = j
        else:
            clusters.append([i]); centers.append(p.copy()); labels[i] = len(clusters) - 1
    out: list[AttractorCluster] = []
    for members in clusters:
        pts = points[members]
        center = pts.mean(axis=0)
        d = pairwise_distance(pts, center[None, :], metric="euclidean")[:, 0]
        out.append(AttractorCluster(center=center, medoid_index=members[int(np.argmin(d))], member_indices=members))
    return out, labels
