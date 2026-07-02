from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, trustworthiness
from sklearn.neighbors import NearestNeighbors


@dataclass
class ProjectionResult:
    name: str
    coordinates: np.ndarray
    metrics: dict[str, float | str | None]
    description: str


def flatten_trajectories(
    trajectories: list,
    max_trajectories: int = 100,
    max_points: int = 2500,
    max_abs_value: float = 1e4,
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Return display-safe sampled trajectory points, per-trajectory indices, and source ids.

    Divergent rollouts can contain huge or non-finite values. Those states are
    scientifically important in the status/residual tables, but they should not
    be fed into PCA/Isomap/diffusion-map visualizers because they dominate or
    break the numerical linear algebra. This function filters them from the
    browser projection only.
    """
    chosen = [np.asarray(t, dtype=float) for t in trajectories[:max_trajectories]]
    lengths = [len(t) for t in chosen]
    total = sum(lengths)
    if total == 0:
        return np.empty((0, 0)), [], []
    stride = max(1, int(np.ceil(total / max_points)))
    points: list[np.ndarray] = []
    traj_indices: list[np.ndarray] = []
    source_ids: list[int] = []
    cursor = 0
    point_dim = chosen[0].shape[1] if chosen and chosen[0].ndim == 2 else 0
    for tid, tr in enumerate(chosen):
        keep = np.arange(0, len(tr), stride)
        if keep[-1] != len(tr) - 1:
            keep = np.append(keep, len(tr) - 1)
        sampled = tr[keep]
        finite = np.isfinite(sampled).all(axis=1)
        bounded = np.max(np.abs(sampled), axis=1) <= max_abs_value
        sampled = sampled[finite & bounded]
        if len(sampled) == 0:
            continue
        idx = np.arange(cursor, cursor + len(keep))
        idx = np.arange(cursor, cursor + len(sampled))
        points.append(sampled)
        traj_indices.append(idx)
        source_ids.extend([tid] * len(sampled))
        cursor += len(sampled)
    if not points:
        return np.empty((0, point_dim)), [], []
    return np.concatenate(points, axis=0), traj_indices, source_ids


def _safe_components(y: np.ndarray, n_components: int = 3) -> np.ndarray:
    if y.shape[1] >= n_components:
        return y[:, :n_components]
    pad = np.zeros((len(y), n_components - y.shape[1]))
    return np.concatenate([y, pad], axis=1)


def pca_projection(points: np.ndarray) -> ProjectionResult:
    points = np.nan_to_num(points, nan=0.0, posinf=1e4, neginf=-1e4)
    if points.shape[1] <= 3:
        coords = _safe_components(points, 3)
        evr = None
    else:
        pca = PCA(n_components=3).fit(points)
        coords = pca.transform(points)
        evr = float(np.sum(pca.explained_variance_ratio_))
    return ProjectionResult(
        name="PCA",
        coordinates=coords,
        metrics={"variance_explained_3d": evr},
        description="Linear sanity check. Stable and reproducible, but only preserves linear variance.",
    )


def diffusion_map_projection(points: np.ndarray, n_neighbors: int = 25, diffusion_time: int = 1) -> ProjectionResult:
    """Small, explicit diffusion-map projection over the displayed trajectory points."""
    points = np.nan_to_num(points, nan=0.0, posinf=1e4, neginf=-1e4)
    n = len(points)
    if n <= 4:
        return pca_projection(points)
    k = min(max(3, n_neighbors), n - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(points)
    dist, ind = nbrs.kneighbors(points)
    local_scale = np.median(dist[:, 1:])
    eps = float(local_scale**2 + 1e-12)
    rows, cols, vals = [], [], []
    for i in range(n):
        for d, j in zip(dist[i, 1:], ind[i, 1:]):
            rows.append(i); cols.append(int(j)); vals.append(float(np.exp(-(d * d) / eps)))
    w = csr_matrix((vals, (rows, cols)), shape=(n, n))
    w = 0.5 * (w + w.T)
    degree = np.asarray(w.sum(axis=1)).ravel() + 1e-12
    p = csr_matrix(np.diag(1.0 / degree)) @ w
    try:
        vals_e, vecs = eigs(p.T, k=4, which="LR")
        order = np.argsort(-np.real(vals_e))
        vals_e, vecs = np.real(vals_e[order]), np.real(vecs[:, order])
        coords = vecs[:, 1:4] * (vals_e[1:4] ** diffusion_time)
        coords = _safe_components(coords, 3)
    except Exception:
        fallback = PCA(n_components=min(3, points.shape[1])).fit_transform(points)
        coords = _safe_components(fallback, 3)
    return ProjectionResult(
        name="Diffusion map",
        coordinates=coords,
        metrics={"neighbors": float(k), "diffusion_time": float(diffusion_time)},
        description="Connectivity view: nearby means connected by many short high-density paths. Good for basins and bottlenecks.",
    )


def isomap_projection(points: np.ndarray, n_neighbors: int = 12) -> ProjectionResult:
    points = np.nan_to_num(points, nan=0.0, posinf=1e4, neginf=-1e4)
    n = len(points)
    if n <= 4:
        return pca_projection(points)
    k = min(max(3, n_neighbors), n - 1)
    try:
        coords = Isomap(n_neighbors=k, n_components=3).fit_transform(points)
    except Exception:
        coords = PCA(n_components=min(3, points.shape[1])).fit_transform(points)
    return ProjectionResult(
        name="Isomap",
        coordinates=_safe_components(coords, 3),
        metrics={"neighbors": float(k)},
        description="Manifold-distance audit view. Attempts to preserve graph geodesic distances; can be fragile if the neighbor graph is poor.",
    )


def koopman_projection(points: np.ndarray, traj_indices: list[np.ndarray]) -> ProjectionResult:
    """Dynamics-first coordinates from a least-squares linear approximation y ~= Kx.

    This is a lightweight Koopman/VAMP-style diagnostic, not a full spectral
    estimation package. Coordinates are the real parts of projections onto slow
    eigen-directions of the fitted one-step operator.
    """
    points = np.nan_to_num(points, nan=0.0, posinf=1e4, neginf=-1e4)
    x_pairs, y_pairs = [], []
    for idx in traj_indices:
        if len(idx) > 1:
            x_pairs.append(points[idx[:-1]])
            y_pairs.append(points[idx[1:]])
    if not x_pairs or points.shape[1] < 2:
        return pca_projection(points)
    x = np.concatenate(x_pairs, axis=0)
    y = np.concatenate(y_pairs, axis=0)
    mean = x.mean(axis=0, keepdims=True)
    scale = x.std(axis=0, keepdims=True) + 1e-8
    xs = (x - mean) / scale
    ys = (y - mean) / scale
    k_op, *_ = np.linalg.lstsq(xs, ys, rcond=1e-6)
    eigvals, eigvecs = np.linalg.eig(k_op)
    order = np.argsort(np.abs(np.abs(eigvals) - 1.0))[:3]
    basis = np.real(eigvecs[:, order])
    coords = ((points - mean) / scale) @ basis
    coords = _safe_components(np.real(coords), 3)
    return ProjectionResult(
        name="Koopman/VAMP-lite",
        coordinates=coords,
        metrics={"selected_eigenvalue_abs_mean": float(np.mean(np.abs(eigvals[order])))},
        description="Dynamics-first view: points are close if their fitted one-step future behavior is similar. Lightweight diagnostic, not a proof.",
    )


def projection_quality(points: np.ndarray, coords: np.ndarray, basin_labels: np.ndarray | None = None) -> dict[str, float | None]:
    points = np.nan_to_num(points, nan=0.0, posinf=1e4, neginf=-1e4)
    coords = np.nan_to_num(coords, nan=0.0, posinf=1e4, neginf=-1e4)
    out: dict[str, float | None] = {"trustworthiness": None, "distance_spearman": None, "basin_neighbor_purity": None}
    if len(points) < 8:
        return out
    k = min(12, len(points) - 1)
    try:
        out["trustworthiness"] = float(trustworthiness(points, coords, n_neighbors=k))
    except Exception:
        pass
    try:
        rng = np.random.default_rng(0)
        pairs = rng.integers(0, len(points), size=(min(5000, len(points) * 4), 2))
        hi = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
        lo = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
        out["distance_spearman"] = float(spearmanr(hi, lo).statistic)
    except Exception:
        pass
    if basin_labels is not None and len(basin_labels) == len(points):
        try:
            nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
            inds = nn.kneighbors(coords, return_distance=False)[:, 1:]
            purity = [np.mean(basin_labels[inds[i]] == basin_labels[i]) for i in range(len(points))]
            out["basin_neighbor_purity"] = float(np.mean(purity))
        except Exception:
            pass
    return out


def compute_projection(method: str, points: np.ndarray, traj_indices: list[np.ndarray], basin_labels: np.ndarray | None = None, n_neighbors: int = 25) -> ProjectionResult:
    if method == "Diffusion map":
        result = diffusion_map_projection(points, n_neighbors=n_neighbors)
    elif method == "Isomap":
        result = isomap_projection(points, n_neighbors=n_neighbors)
    elif method == "Koopman/VAMP-lite":
        result = koopman_projection(points, traj_indices)
    elif method == "PCA sanity check":
        result = pca_projection(points)
    else:
        raise ValueError(f"Unknown projection method: {method}")
    result.metrics.update(projection_quality(points, result.coordinates, basin_labels=basin_labels))
    return result
