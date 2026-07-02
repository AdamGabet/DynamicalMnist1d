from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA


def project_trajectories(trajectories: list, z0: list, method: str = "pca"):
    z0_arr = np.asarray(z0)
    if z0_arr.shape[1] == 2 and method == "pca":
        return [np.asarray(t) for t in trajectories], [1.0, 1.0]
    if method != "pca":
        raise ValueError("Only PCA projection is implemented in the core runner; dashboard adds UMAP/t-SNE.")
    pca = PCA(n_components=2).fit(z0_arr)
    projected = [pca.transform(np.asarray(t)) for t in trajectories]
    return projected, pca.explained_variance_ratio_.tolist()


def trajectory_figure(payload: dict, max_traj: int = 100) -> go.Figure:
    projected, evr = project_trajectories(payload["trajectories"], payload["z0"])
    labels = np.asarray(payload.get("labels", [0] * len(projected)))
    fig = go.Figure()
    for i, tr in enumerate(projected[:max_traj]):
        fig.add_trace(go.Scatter(x=tr[:, 0], y=tr[:, 1], mode="lines+markers", marker={"size": 3}, line={"width": 1}, name=f"traj {i} y={labels[i]}", showlegend=False))
    title = "Actual 2D latent trajectories" if np.asarray(payload["z0"]).shape[1] == 2 else f"Projected latent trajectories (PCA EVR={evr}; full-space dynamics)"
    fig.update_layout(title=title, xaxis_title="dim 1", yaxis_title="dim 2")
    return fig
