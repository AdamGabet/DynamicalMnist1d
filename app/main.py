from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.subplots as psp
import streamlit as st
import torch
from torch import nn
import yaml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from latent_dynamics.models import MLPAutoencoder
from latent_dynamics.reduction import compute_projection, flatten_trajectories
from latent_dynamics.visualization import trajectory_figure


class LeJEPAMNIST1DAppModel(nn.Module):
    """Small adapter so LeJEPA checkpoints expose the app's encode/decode API."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


# ── cached helpers ────────────────────────────────────────────────────────────

@st.cache_resource
def load_model_from_run(run_path: str) -> nn.Module:
    ckpt = torch.load(f"{run_path}/model.pt", map_location="cpu", weights_only=False)
    if "encoder" in ckpt and "decoder" in ckpt:
        from lejepa_mnist1d.train import Decoder12, Encoder

        cfg = ckpt["cfg"]
        hidden_dims = [int(cfg["hidden_dim"]), int(cfg["hidden_dim"])]
        encoder = Encoder(
            input_dim=int(cfg["input_dim"]),
            latent_dim=int(cfg["latent_dim"]),
            hidden_dims=hidden_dims,
        )
        decoder = Decoder12(
            latent_dim=int(cfg["latent_dim"]),
            output_dim=int(cfg.get("decoder_output_dim", cfg["template_dim"])),
            hidden_dims=hidden_dims,
        )
        encoder.load_state_dict(ckpt["encoder"])
        decoder.load_state_dict(ckpt["decoder"])
        model = LeJEPAMNIST1DAppModel(encoder, decoder)
        model.eval()
        return model

    input_dim = ckpt["model"]["encoder.0.weight"].shape[1]
    cfg = ckpt["cfg"]
    output_dim = cfg["model"].get("output_dim", None)
    if output_dim is not None:
        output_dim = int(output_dim)
    model = MLPAutoencoder(
        input_dim=input_dim,
        latent_dim=int(cfg["model"]["latent_dim"]),
        hidden_dims=list(cfg["model"]["hidden_dims"]),
        output_dim=output_dim,
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@st.cache_data(show_spinner=False)
def _load_digit_templates() -> list | None:
    """Load clean 12-point templates directly from MNIST1D (fallback if not in payload)."""
    try:
        from mnist1d.data import get_dataset_args, make_dataset
        args = get_dataset_args()
        data = make_dataset(args)
        t = data["templates"]
        xs = np.array(t["x"])
        ys = np.array(t["y"])
        return xs[np.argsort(ys)].tolist()
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def _cached_projection(method: str, points: np.ndarray, traj_indices_t: tuple, basin_labels, n_neighbors: int):
    traj_indices = [np.array(idx) for idx in traj_indices_t]
    return compute_projection(method, points, traj_indices, basin_labels=basin_labels, n_neighbors=n_neighbors)


# ── small utilities ────────────────────────────────────────────────────────────

def _categorical_codes(values):
    labels = [str(v) for v in values]
    unique = {v: i for i, v in enumerate(sorted(set(labels)))}
    return np.asarray([unique[v] for v in labels]), unique


def _fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def _stability_icon(rho):
    if rho is None or (isinstance(rho, float) and np.isnan(rho)):
        return "—"
    if rho < 1.0:
        return "✅"
    if rho < 1.1:
        return "⚠️"
    return "❌"


def _clean_config_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in name.strip())
    if not cleaned:
        cleaned = "custom_mnist1d.yaml"
    if not cleaned.endswith((".yaml", ".yml")):
        cleaned += ".yaml"
    return cleaned


# ── page ──────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Latent Dynamics", layout="wide")
st.title("Encoder as a latent dynamical system")
st.caption(
    r"Measured map: $z_{t+1} = E\!\left(T\!\left(D(z_t)\right)\right)$ — "
    "encode → decode → augment → re-encode, iterated until convergence."
)

run_root = Path(st.sidebar.text_input("Runs directory", "runs"))
config_root = ROOT / "configs"
lejepa_config_root = ROOT / "lejepa_mnist1d" / "configs"
config_root.mkdir(exist_ok=True)

# ── sidebar: config editor ─────────────────────────────────────────────────────

st.sidebar.divider()
st.sidebar.subheader("Create / edit configs")
configs = sorted(config_root.glob("*.yaml"))
lejepa_configs_for_editor = sorted(lejepa_config_root.glob("*.yaml")) if lejepa_config_root.exists() else []
editor_configs = configs + lejepa_configs_for_editor
lejepa_configs = sorted(lejepa_config_root.glob("*.yaml")) if lejepa_config_root.exists() else []
template = """seed: 7
device: auto            # auto | cpu | cuda | mps
output_dir: runs/my_experiment

data:
  name: mnist1d         # mnist1d | mixture_gaussians
  normalize: true
  num_samples: 5000     # total dataset size (train+test); more = better generalization

model:
  type: mlp_ae
  latent_dim: 8         # dimensionality of the latent code z
  hidden_dims: [128, 64]
  output_dim: null      # null = same as input_dim (40); set to 12 with template_targets: true

training:
  epochs: 100
  batch_size: 128
  lr: 0.001
  weight_decay: 0.001   # L2 penalty on model weights
  denoising_std: 0.0    # add Gaussian noise to inputs during training (0 = off)
  mask_ratio: 0.25      # fraction of sequence positions zeroed out at training time (0 = off)
  template_targets: false  # if true, decoder target is the per-class mean signal (not the noisy input)
  aug_shift_frac: 0.20  # random circular shift per training batch (0 = off)
  latent_l2: 0.1        # penalty on ||z||^2; pulls latent codes toward origin (0 = off)

dynamics:
  max_steps: 500        # max rollout iterations per trajectory
  abs_tolerance: 0.00001
  relative_tolerance: 0.00001
  cycle_tolerance: 0.0001
  augmentation:
    enabled: true
    shift_frac: 0.25    # max circular shift as fraction of sequence length
    scale_low: 1.0      # amplitude scale range; keep 1.0/1.0 for isometric (shift-only)
    scale_high: 1.0

analysis:
  n_initial_points: 500  # number of test points to roll out from
  dedup_threshold: 0.10  # merge attractors closer than this in Euclidean distance
  dedup_metric: euclidean
  estimate_jacobian: true  # compute spectral radius at each attractor (requires latent_dim <= 16)
"""
with st.sidebar.expander("YAML config editor"):
    edit_source = st.selectbox(
        "Start from",
        [None] + editor_configs,
        format_func=lambda p: (
            "blank template" if p is None
            else f"LeJEPA / {p.name}" if lejepa_config_root in p.parents
            else p.name
        ),
    )
    default_text = template if edit_source is None else edit_source.read_text()
    editing_lejepa = edit_source is not None and lejepa_config_root in edit_source.parents
    default_name = "mnist1d_custom.yaml" if edit_source is None else f"custom_{edit_source.name}"
    save_name = st.text_input("Save as", default_name)
    yaml_text = st.text_area("Config YAML", default_text, height=380)
    if st.button("Save YAML config"):
        try:
            parsed = yaml.safe_load(yaml_text)
            if not isinstance(parsed, dict):
                raise ValueError("Top-level YAML must be a mapping.")
            target_root = lejepa_config_root if editing_lejepa else config_root
            target_root.mkdir(exist_ok=True)
            target = target_root / _clean_config_name(save_name)
            target.write_text(yaml.safe_dump(parsed, sort_keys=False))
            st.success(f"Saved {'LeJEPA / ' if editing_lejepa else ''}{target.name}.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not save: {exc}")

configs = sorted(config_root.glob("*.yaml"))

# ── sidebar: launcher with live progress ──────────────────────────────────────

st.sidebar.divider()
st.sidebar.subheader("Launch a run")
educational = {
    "latent8_augdyn.yaml": "8D latent — isometric shift augmentation",
}
all_launch_configs = configs + lejepa_configs
ordered_configs = sorted(all_launch_configs, key=lambda p: (p.name not in educational, str(p)))
selected_config = None
if ordered_configs:
    selected_config = st.sidebar.selectbox(
        "Config",
        ordered_configs,
        format_func=lambda p: (
            f"LeJEPA / {p.name}" if lejepa_config_root in p.parents
            else f"{p.name} — {educational[p.name]}" if p.name in educational
            else p.name
        ),
    )
else:
    st.sidebar.warning("No YAML configs found.")

if st.sidebar.button("Run selected config", type="primary"):
    if selected_config is None:
        st.sidebar.error("No configs found.")
    else:
        epochs_total = None
        try:
            cfg_preview = yaml.safe_load(selected_config.read_text())
            is_lejepa_config = lejepa_config_root in selected_config.parents
            if is_lejepa_config:
                epochs_total = int(cfg_preview.get("epochs", 0)) or None
                n_pts_cfg = int(cfg_preview.get("analysis_points_per_digit", 5)) * 10
                st.sidebar.caption(
                    f"LeJEPA run: rolling out **{n_pts_cfg}** trajectories "
                    "(`analysis_points_per_digit` × 10 digits)."
                )
            else:
                epochs_total = int(cfg_preview.get("training", {}).get("epochs", 0)) or None
                # n_initial_points is driven entirely by the YAML config (analysis.n_initial_points).
                n_pts_cfg = int(cfg_preview.get("analysis", {}).get("n_initial_points", 30))
                st.sidebar.caption(
                    f"Rolling out **{n_pts_cfg}** trajectories (from `analysis.n_initial_points`). "
                    "Edit the YAML config to change this. The embedding map always uses the full test set."
                )
        except Exception:
            cfg_preview = {}
            is_lejepa_config = lejepa_config_root in selected_config.parents

        import tempfile, os
        tmp_cfg = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
        try:
            tmp_cfg.write(yaml.safe_dump(cfg_preview, sort_keys=False))
            tmp_cfg.close()
            _patched_config = Path(tmp_cfg.name)
        except Exception:
            _patched_config = selected_config

        status_slot = st.sidebar.empty()
        prog_slot = st.sidebar.empty()
        out_lines: list[str] = []
        epoch_pat = re.compile(r"epoch\s+(\d+)/(\d+)")

        command = (
            [sys.executable, str(ROOT / "lejepa_mnist1d" / "train.py"), "--config", str(_patched_config)]
            if is_lejepa_config
            else [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "--config", str(_patched_config)]
        )
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            out_lines.append(line)
            m = epoch_pat.search(line)
            if m:
                cur, tot = int(m.group(1)), int(m.group(2))
                prog_slot.progress(cur / tot)
                status_slot.caption(f"Training — {line.strip()}")
            elif "analysis started" in line:
                prog_slot.progress(1.0)
                status_slot.caption("Running dynamics analysis…")
            elif "analysis done" in line:
                status_slot.caption("Analysis complete.")
        proc.wait()

        prog_slot.empty()
        if proc.returncode == 0:
            status_slot.success("Run finished.")
            with st.sidebar.expander("Output"):
                st.code("".join(out_lines)[-4000:])
            # Auto-switch the "Run" view to the run we just produced.
            new_out = cfg_preview.get("out_dir") if is_lejepa_config else cfg_preview.get("output_dir")
            if new_out:
                matches = [p for p in run_root.glob("*")
                           if (p / "analysis.json").exists() and p.name == Path(new_out).name]
                if matches:
                    st.session_state["run_select"] = matches[0]
            st.rerun()
        else:
            status_slot.error("Run failed.")
            with st.sidebar.expander("Error output", expanded=True):
                st.code("".join(out_lines)[-8000:])

# ── load run ──────────────────────────────────────────────────────────────────

runs = sorted([p for p in run_root.glob("*") if (p / "analysis.json").exists()]) if run_root.exists() else []
if not runs:
    st.info("No completed runs found. Use the sidebar to launch one.")
    st.stop()

# Drop a stale stored selection (e.g. after the runs directory changes) so the widget can't error.
if st.session_state.get("run_select") not in runs:
    st.session_state.pop("run_select", None)
run = st.sidebar.selectbox("Run", runs, format_func=lambda p: p.name, key="run_select")
payload = json.loads((run / "analysis.json").read_text())
summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}

z0_all = np.asarray(payload["z0"])           # rollout subset (n_initial_points)
z0_full = np.asarray(payload.get("z0_full", payload["z0"]))  # full test set for embedding map
labels_full = np.asarray(payload.get("labels_full", payload.get("labels", [])))
latent_dim = int(z0_all.shape[1]) if z0_all.ndim == 2 else 0
digit_labels = np.asarray(payload.get("labels", []))
statuses_all = np.asarray(payload.get("statuses", []), dtype=object)
steps_all = np.asarray(payload.get("steps", []), dtype=float)
cluster_labels_all = np.asarray(payload.get("cluster_labels", []))
final_losses = summary.get("final_losses", {})

# ── compact header ────────────────────────────────────────────────────────────

n_pts = len(payload["z0"])
n_clusters = len(payload["clusters"])
n_stable = sum(1 for j in payload.get("jacobian", []) if isinstance(j.get("spectral_radius"), float) and j["spectral_radius"] < 1.0)
n_fp = int(sum(statuses_all == "fixed_point"))
n_cycle = int(sum(statuses_all == "periodic_cycle"))
n_max = int(sum(statuses_all == "max_steps_reached"))

h = st.columns(6)
h[0].metric("Latent dim", latent_dim)
h[1].metric("Starting points", n_pts)
h[2].metric("Attractor clusters", n_clusters)
h[3].metric("Fixed points", n_fp)
h[4].metric("Periodic cycles", n_cycle)
h[5].metric("Stable (ρ<1)", n_stable)

tl = final_losses.get("train_loss")
tm = final_losses.get("test_mse")
if tl is not None:
    st.caption(f"Train loss: **{tl:.4f}** · Test MSE: **{tm:.4f}** · run: `{run.name}`")

# ── signal gallery ────────────────────────────────────────────────────────────

initial_x_all = np.asarray(payload.get("initial_x", []))
templates_raw = payload.get("templates") or _load_digit_templates()

def _find_template_position(sample: np.ndarray, template: np.ndarray) -> int:
    """Normalized cross-correlation to find where template best fits in sample."""
    tmpl = np.array(template)
    tmpl_c = tmpl - tmpl.mean()
    tmpl_n = np.linalg.norm(tmpl_c)
    best_pos, best_corr = 0, -np.inf
    for i in range(len(sample) - len(tmpl) + 1):
        w = sample[i: i + len(tmpl)]
        w_c = w - w.mean()
        w_n = np.linalg.norm(w_c)
        if tmpl_n > 1e-8 and w_n > 1e-8:
            corr = np.dot(tmpl_c, w_c) / (tmpl_n * w_n)
            if corr > best_corr:
                best_corr, best_pos = corr, i
    return best_pos


if len(initial_x_all) and len(digit_labels):
    classes = sorted(set(int(d) for d in digit_labels))
    noisy_ex: dict[int, np.ndarray] = {}
    for i, lbl in enumerate(digit_labels):
        c = int(lbl)
        if c not in noisy_ex:
            noisy_ex[c] = initial_x_all[i]
        if len(noisy_ex) == len(classes):
            break

    n_cls = len(noisy_ex)
    cols_per_row = min(n_cls, 5)
    n_rows = (n_cls + cols_per_row - 1) // cols_per_row
    fig_gal = psp.make_subplots(rows=n_rows, cols=cols_per_row,
                                 subplot_titles=[f"digit {c}" for c in sorted(noisy_ex)],
                                 horizontal_spacing=0.04, vertical_spacing=0.14)
    for idx, c in enumerate(sorted(noisy_ex)):
        row_i, col_i = divmod(idx, cols_per_row)
        noisy = noisy_ex[c]

        amp = float(np.abs(noisy).max()) * 1.5 + 1e-6

        if templates_raw is not None and c < len(templates_raw):
            tmpl = np.array(templates_raw[c])
            pos = _find_template_position(noisy, tmpl)

            # 1. orange background band — draw FIRST so it sits behind the signals
            fig_gal.add_trace(
                go.Scatter(
                    x=[pos, pos + len(tmpl) - 1, pos + len(tmpl) - 1, pos, pos],
                    y=[-amp, -amp, amp, amp, -amp],
                    fill="toself", fillcolor="rgba(255, 160, 30, 0.30)",
                    line={"width": 0}, showlegend=False, hoverinfo="skip",
                ),
                row=row_i + 1, col=col_i + 1,
            )

        # 2. noisy 40-point sample
        fig_gal.add_trace(
            go.Scatter(x=list(range(len(noisy))), y=noisy.tolist(), mode="lines",
                       line={"width": 1.4, "color": "rgba(180,180,180,0.7)"},
                       showlegend=idx == 0, name="noisy sample"),
            row=row_i + 1, col=col_i + 1,
        )

        if templates_raw is not None and c < len(templates_raw):
            tmpl = np.array(templates_raw[c])
            pos = _find_template_position(noisy, tmpl)
            xs_tmpl = list(range(pos, pos + len(tmpl)))

            # amplitude-match template to the local window
            window = noisy[pos: pos + len(tmpl)]
            scale = np.std(window) / (np.std(tmpl) + 1e-8)
            tmpl_scaled = (tmpl - tmpl.mean()) * scale + float(window.mean())

            # 3. template overlay — bright coral, thick, on top
            fig_gal.add_trace(
                go.Scatter(x=xs_tmpl, y=tmpl_scaled.tolist(), mode="lines+markers",
                           line={"width": 3, "color": "rgb(255, 80, 80)"},
                           marker={"size": 5, "color": "rgb(255, 80, 80)"},
                           showlegend=idx == 0, name="template"),
                row=row_i + 1, col=col_i + 1,
            )

    fig_gal.update_xaxes(showticklabels=False)
    fig_gal.update_yaxes(showticklabels=False)
    fig_gal.update_layout(
        height=120 * n_rows + 40,
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        legend={"orientation": "h", "y": 1.05, "x": 0},
    )
    st.plotly_chart(fig_gal, use_container_width=True)

# ── tabs ──────────────────────────────────────────────────────────────────────

tab_world, tab_journey, tab_attr, tab_2d = st.tabs([
    "Dynamics", "Signal journey", "Attractors", "2D exploration"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Dynamics (3D projected latent world)
# ══════════════════════════════════════════════════════════════════════════════

with tab_world:
    st.latex(r"z_{t+1} = E\!\left(T\!\left(D(z_t)\right)\right)")
    st.caption(
        "Each line is an actual rollout in latent space, projected to 3D. "
        "Diamonds mark where each trajectory ended. Numbered spheres are deduplicated attractor cluster centers."
    )
    if latent_dim <= 2:
        st.info(f"latent_dim={latent_dim} — the 3D view will be flat. A 3D latent run (≥3D) shows richer structure.")

    c1, c2, c3, c3b = st.columns(4)
    world_method = c1.selectbox(
        "Projection",
        ["Diffusion map", "Isomap", "Koopman/VAMP-lite", "PCA sanity check"],
        help="Diffusion map is best for basins. PCA is the stable linear baseline.",
    )
    color_mode = c2.selectbox(
        "Color by",
        ["Digit class", "Attractor basin", "Convergence status", "Final residual", "Rollout steps", "Time along trajectory"],
    )
    neighbors = c3.slider("Graph neighbors", 5, 80, 25)
    traj_tail_pct = c3b.selectbox(
        "Steps shown",
        ["All", "Last 50%", "Last 25%", "Last 10%"],
        index=0,
        help="Trim each trajectory to only its final steps before embedding. Useful for seeing attractor regions without transient noise.",
    )
    _tail_map = {"All": 1.0, "Last 50%": 0.5, "Last 25%": 0.25, "Last 10%": 0.10}

    c4, c5, c6, c7 = st.columns(4)
    max_traj_3d = c4.slider("Max trajectories", 10, 300, 120)
    max_points_3d = c5.slider("Max trajectory points", 500, 5000, 2500, step=250)
    show_attractor_centers = c6.checkbox("Show attractor centers", value=True)
    attractor_marker_size = c6.slider("Center marker size", 3, 14, 6)
    clip_outliers = c7.checkbox("Clip outlier trajectories", value=True,
                                help="Limit scene to a percentile-based view range and show cones for trajectories that escape it.")
    clip_pct = c7.slider("Clip percentile", 90, 99, 97, step=1,
                         disabled=not clip_outliers,
                         help="Coordinates beyond this percentile are considered outliers.")

    trajectories = [np.asarray(t) for t in payload["trajectories"]]

    # Digit filter
    if len(digit_labels):
        available_digits = sorted(set(int(d) for d in digit_labels))
        selected_digits = st.multiselect(
            "Show digits", available_digits, default=available_digits,
            key="world_digit_filter",
            help="Filter trajectories by digit class. Leave empty to show all.",
        )
        if not selected_digits:
            selected_digits = available_digits
        filter_indices = np.where(np.isin(digit_labels.astype(int), selected_digits))[0]
        trajectories_shown = [trajectories[i] for i in filter_indices]
    else:
        filter_indices = np.arange(len(trajectories))
        trajectories_shown = trajectories

    tail_frac = _tail_map[traj_tail_pct]
    if tail_frac < 1.0:
        trimmed = []
        for t in trajectories_shown:
            keep = max(1, int(np.ceil(len(t) * tail_frac)))
            trimmed.append(t[-keep:])
        trajectories_shown = trimmed

    points, traj_indices, source_ids_local = flatten_trajectories(trajectories_shown, max_trajectories=max_traj_3d, max_points=max_points_3d)
    if len(points) == 0:
        st.error("No finite trajectory points available. Try a different run or fewer rollout steps.")
        st.stop()

    # Remap local source ids back to original trajectory indices so all per-trajectory arrays index correctly
    source_ids = filter_indices[np.asarray(source_ids_local, dtype=int)]
    final_residuals = np.asarray([r[-1] if len(r) else np.nan for r in payload.get("residual_histories", [])], dtype=float)
    basin_labels = cluster_labels_all[source_ids] if len(cluster_labels_all) and len(source_ids) else None
    clusters_data = payload.get("clusters", [])
    cluster_centers = np.asarray([c["center"] for c in clusters_data], dtype=float) if clusters_data else np.empty((0, points.shape[1]))
    finite_mask = np.isfinite(cluster_centers).all(axis=1) & (np.max(np.abs(cluster_centers), axis=1) <= 1e4) if len(cluster_centers) else np.asarray([], dtype=bool)
    display_centers = cluster_centers[finite_mask]
    center_ids = np.nonzero(finite_mask)[0]

    projection_points = np.concatenate([points, display_centers], axis=0) if show_attractor_centers and len(display_centers) else points
    projection_basin_labels = (
        np.concatenate([basin_labels, center_ids]) if show_attractor_centers and len(display_centers) and basin_labels is not None
        else basin_labels
    )

    traj_indices_t = tuple(tuple(int(x) for x in idx) for idx in traj_indices)
    with st.spinner(f"Computing {world_method}…"):
        result = _cached_projection(world_method, projection_points, traj_indices_t, projection_basin_labels, neighbors)

    coords = result.coordinates[: len(points)]
    center_coords = result.coordinates[len(points):] if show_attractor_centers and len(display_centers) else np.empty((0, 3))

    point_times = np.zeros(len(points), dtype=float)
    for idx in traj_indices:
        if len(idx) > 1:
            point_times[idx] = np.linspace(0.0, 1.0, len(idx))

    m_cols = st.columns(4)
    m_cols[0].metric("Trustworthiness", _fmt(result.metrics.get("trustworthiness")))
    m_cols[1].metric("Distance Spearman", _fmt(result.metrics.get("distance_spearman")))
    m_cols[2].metric("Basin purity", _fmt(result.metrics.get("basin_neighbor_purity")))
    m_cols[3].metric("Points shown", len(points))
    st.caption(result.description)

    coord_spread = np.std(coords, axis=0)
    if coord_spread[-1] < 1e-6 or coord_spread[-1] < 0.02 * max(coord_spread[0], coord_spread[1], 1e-12):
        st.warning("Third coordinate has almost no spread — the latent space may be effectively low-dimensional.")

    # Compute percentile-based view bounds to stop exploding trajectories from dominating the scene
    if clip_outliers and len(coords) > 10:
        view_lo = np.percentile(coords, 100 - clip_pct, axis=0)
        view_hi = np.percentile(coords, clip_pct, axis=0)
        pad = (view_hi - view_lo) * 0.08
        view_lo -= pad; view_hi += pad
        scene_ranges = [[float(view_lo[i]), float(view_hi[i])] for i in range(3)]

        def _in_bounds(pt):
            return np.all((pt >= view_lo) & (pt <= view_hi))

        # Find trajectories whose endpoint falls outside the view bounds
        oob_cone_x, oob_cone_y, oob_cone_z = [], [], []
        n_oob = 0
        for idx in traj_indices:
            if len(idx) < 2:
                continue
            ep = coords[idx[-1]]
            if _in_bounds(ep):
                continue
            n_oob += 1
            # Walk back to find the last in-bounds point to mark
            anchor = None
            for k in reversed(range(len(idx) - 1)):
                pt = coords[idx[k]]
                if _in_bounds(pt):
                    anchor = pt
                    break
            if anchor is None:
                anchor = coords[idx[0]]
            oob_cone_x.append(float(anchor[0]))
            oob_cone_y.append(float(anchor[1]))
            oob_cone_z.append(float(anchor[2]))
        if n_oob:
            st.caption(f"⚠ {n_oob} trajectory/ies escaped the view bounds — shown as orange cones.")
    else:
        scene_ranges = None
        oob_cone_x = []
        n_oob = 0

    if color_mode == "Digit class" and len(digit_labels):
        colors = digit_labels[source_ids]; color_title = "digit"
    elif color_mode == "Attractor basin" and basin_labels is not None:
        colors = basin_labels; color_title = "basin"
    elif color_mode == "Convergence status" and len(statuses_all):
        colors, smap = _categorical_codes(statuses_all[source_ids]); color_title = "status"
        st.caption("Status codes: " + ", ".join(f"{code}={label}" for label, code in smap.items()))
    elif color_mode == "Final residual" and len(final_residuals):
        colors = np.log10(np.maximum(final_residuals[source_ids], 1e-12)); color_title = "log₁₀ residual"
    elif color_mode == "Rollout steps" and len(steps_all):
        colors = steps_all[source_ids]; color_title = "steps"
    elif color_mode == "Time along trajectory":
        colors = point_times; color_title = "time"
    else:
        colors = source_ids; color_title = "trajectory"

    hover_text = []
    for i, sid in enumerate(source_ids):
        lbl = digit_labels[sid] if len(digit_labels) else "n/a"
        basin = cluster_labels_all[sid] if len(cluster_labels_all) else "n/a"
        stat = statuses_all[sid] if len(statuses_all) else "n/a"
        ns = int(steps_all[sid]) if len(steps_all) and np.isfinite(steps_all[sid]) else "n/a"
        res = final_residuals[sid] if len(final_residuals) else np.nan
        hover_text.append(f"traj={sid}<br>digit={lbl}<br>basin={basin}<br>{stat}<br>steps={ns}<br>residual={res:.3e}<br>t={point_times[i]:.2f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
        mode="markers",
        marker={"size": 3, "color": colors, "colorscale": "Turbo", "opacity": 0.65, "colorbar": {"title": color_title}},
        text=hover_text, hovertemplate="%{text}<extra></extra>", name="latent states",
    ))
    for idx in traj_indices:
        if len(idx) > 1:
            tr = coords[idx]
            fig.add_trace(go.Scatter3d(
                x=tr[:, 0], y=tr[:, 1], z=tr[:, 2],
                mode="lines", line={"width": 2, "color": "rgba(30,30,30,0.18)"},
                hoverinfo="skip", showlegend=False,
            ))
    ep_idx = np.asarray([idx[-1] for idx in traj_indices if len(idx)])
    if len(ep_idx):
        fig.add_trace(go.Scatter3d(
            x=coords[ep_idx, 0], y=coords[ep_idx, 1], z=coords[ep_idx, 2],
            mode="markers",
            marker={"size": 7, "color": colors[ep_idx] if len(colors) else None, "colorscale": "Turbo", "symbol": "diamond", "line": {"width": 1, "color": "black"}},
            text=[hover_text[i] + "<br><b>trajectory endpoint</b>" for i in ep_idx],
            hovertemplate="%{text}<extra></extra>", name="endpoints",
        ))
    if n_oob and oob_cone_x:
        fig.add_trace(go.Scatter3d(
            x=oob_cone_x, y=oob_cone_y, z=oob_cone_z,
            mode="markers",
            marker={"size": 10, "color": "orangered", "symbol": "cross", "line": {"width": 2, "color": "white"}},
            name="diverging (escaped view)",
            hovertemplate="diverging — escaped view bounds<extra></extra>",
        ))

    if show_attractor_centers and len(center_coords):
        jac_data = payload.get("jacobian", [])
        center_hover = []
        for cid in center_ids:
            c = clusters_data[int(cid)]
            j = jac_data[int(cid)] if int(cid) < len(jac_data) else {}
            rho = j.get("spectral_radius")
            icon = _stability_icon(rho)
            rho_str = f"{rho:.3f}" if isinstance(rho, float) else "n/a"
            aug_scale = j.get("aug_scale")
            scale_str = f"{aug_scale:.3f}" if isinstance(aug_scale, float) else "n/a"
            center_hover.append(
                f"<b>attractor {cid}</b> {icon}<br>basin size={c.get('size')}<br>"
                f"ρ={rho_str}<br>"
                f"aug shift={j.get('aug_shift', 'n/a')}  scale={scale_str}"
            )
        fig.add_trace(go.Scatter3d(
            x=center_coords[:, 0], y=center_coords[:, 1], z=center_coords[:, 2],
            mode="markers+text",
            marker={"size": attractor_marker_size, "color": center_ids, "colorscale": "Turbo", "symbol": "circle", "line": {"width": 0.5, "color": "white"}},
            text=[str(i) for i in center_ids],
            hovertext=center_hover, hovertemplate="%{hovertext}<extra></extra>",
            textposition="top center", name="attractor centers",
        ))
    scene_kw = {"xaxis_title": "coord 1", "yaxis_title": "coord 2", "zaxis_title": "coord 3"}
    if scene_ranges:
        scene_kw["xaxis"] = {"title": "coord 1", "range": scene_ranges[0]}
        scene_kw["yaxis"] = {"title": "coord 2", "range": scene_ranges[1]}
        scene_kw["zaxis"] = {"title": "coord 3", "range": scene_ranges[2]}
    fig.update_layout(
        title=f"{world_method} · colored by {color_title}",
        scene=scene_kw,
        margin={"l": 0, "r": 0, "t": 45, "b": 0}, height=720,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Latent embedding map (PCA 2D/3D, PaCMAP, UMAP) ───────────────────────
    st.divider()
    st.subheader("Latent embedding map")
    st.caption("Projection of all initial codes z₀ = E(x), colored by digit class. "
               "Separated clusters = the encoder learned class structure.")

    if len(z0_full) == 0:
        st.warning("No initial embeddings available.")
    else:
        emb_method = st.radio("Method", ["PCA 2D", "PCA 3D", "PaCMAP", "UMAP"],
                              horizontal=True, key="emb_method")
        emb_colors = labels_full.astype(int) if len(labels_full) else np.arange(len(z0_full))
        emb_hover = [f"digit={int(d)}" for d in labels_full] if len(labels_full) else [f"pt={i}" for i in range(len(z0_full))]
        marker_kw = {"size": 5, "color": emb_colors, "colorscale": "Turbo",
                     "colorbar": {"title": "digit"}, "opacity": 0.85}

        if emb_method == "PCA 2D":
            pca2 = PCA(n_components=2)
            coords2 = pca2.fit_transform(z0_full)
            ve = pca2.explained_variance_ratio_
            fig_z0 = go.Figure(go.Scatter(
                x=coords2[:, 0], y=coords2[:, 1], mode="markers",
                marker=marker_kw, text=emb_hover, hovertemplate="%{text}<extra></extra>",
            ))
            fig_z0.update_layout(
                title=f"PCA 2D — variance explained {ve[0]:.1%} + {ve[1]:.1%} = {sum(ve):.1%}",
                xaxis_title=f"PC1 ({ve[0]:.1%})", yaxis_title=f"PC2 ({ve[1]:.1%})",
                height=560, margin={"l": 0, "r": 0, "t": 45, "b": 0},
            )
            st.plotly_chart(fig_z0, use_container_width=True)

        elif emb_method == "PCA 3D":
            n_comp = min(3, z0_full.shape[1])
            pca3 = PCA(n_components=n_comp)
            coords3 = pca3.fit_transform(z0_full)
            ve = pca3.explained_variance_ratio_
            if n_comp < 3:
                coords3 = np.pad(coords3, ((0, 0), (0, 3 - n_comp)))
                ve = list(ve) + [0.0] * (3 - n_comp)
            fig_z0 = go.Figure(go.Scatter3d(
                x=coords3[:, 0], y=coords3[:, 1], z=coords3[:, 2],
                mode="markers", marker={**marker_kw, "size": 4},
                text=emb_hover, hovertemplate="%{text}<extra></extra>",
            ))
            fig_z0.update_layout(
                title=f"PCA 3D — variance explained: {sum(ve):.1%}",
                scene={
                    "xaxis_title": f"PC1 ({ve[0]:.1%})",
                    "yaxis_title": f"PC2 ({ve[1]:.1%})",
                    "zaxis_title": f"PC3 ({ve[2]:.1%})",
                },
                height=600, margin={"l": 0, "r": 0, "t": 45, "b": 0},
            )
            st.plotly_chart(fig_z0, use_container_width=True)

        elif emb_method == "PaCMAP":
            import pacmap
            with st.spinner("Running PaCMAP…"):
                emb2 = pacmap.PaCMAP(n_components=2, random_state=42).fit_transform(z0_full.astype(np.float32))
            fig_z0 = go.Figure(go.Scatter(
                x=emb2[:, 0], y=emb2[:, 1], mode="markers",
                marker=marker_kw, text=emb_hover, hovertemplate="%{text}<extra></extra>",
            ))
            fig_z0.update_layout(
                title="PaCMAP of z₀",
                xaxis_title="PaCMAP 1", yaxis_title="PaCMAP 2",
                height=560, margin={"l": 0, "r": 0, "t": 45, "b": 0},
            )
            st.plotly_chart(fig_z0, use_container_width=True)

        else:  # UMAP
            with st.spinner("Running UMAP…"):
                emb2 = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(z0_full)
            fig_z0 = go.Figure(go.Scatter(
                x=emb2[:, 0], y=emb2[:, 1], mode="markers",
                marker=marker_kw, text=emb_hover, hovertemplate="%{text}<extra></extra>",
            ))
            fig_z0.update_layout(
                title="UMAP of z₀",
                xaxis_title="UMAP 1", yaxis_title="UMAP 2",
                height=560, margin={"l": 0, "r": 0, "t": 45, "b": 0},
            )
            st.plotly_chart(fig_z0, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Signal journey (animated decoded signal along one rollout)
# ══════════════════════════════════════════════════════════════════════════════

with tab_journey:
    st.latex(r"\hat{x}_t = D(z_t), \qquad z_{t+1} = E\!\left(T\!\left(\hat{x}_t\right)\right)")
    st.caption(
        "Each rollout step decodes the current latent code back to signal space. "
        "Watch how the decoded signal evolves as the system converges."
    )

    model_path = run / "model.pt"
    if not model_path.exists():
        st.warning("model.pt not found — cannot decode trajectories.")
    else:
        # trajectory selector
        traj_labels = []
        for i, (st_str, ns) in enumerate(zip(payload["statuses"], payload["steps"])):
            lbl = int(digit_labels[i]) if len(digit_labels) else "?"
            traj_labels.append(f"#{i}  digit={lbl}  {st_str}  ({int(ns)} steps)")

        sel_idx = st.selectbox("Select trajectory", range(len(traj_labels)), format_func=lambda i: traj_labels[i])

        traj_np = np.asarray(payload["trajectories"][sel_idx], dtype=np.float32)  # (T, latent_dim)
        T = len(traj_np)

        # subsample to at most 60 frames for smooth animation
        stride = max(1, T // 60)
        frame_idx = list(range(0, T, stride))
        if frame_idx[-1] != T - 1:
            frame_idx.append(T - 1)

        model_obj = load_model_from_run(str(run))
        with torch.no_grad():
            decoded_frames = model_obj.decode(torch.tensor(traj_np[frame_idx])).numpy()  # (n_frames, seq_len)

        original_x = np.asarray(payload["initial_x"][sel_idx])
        # Normalise both signals to a [0, 1] time axis so they overlay correctly
        # even when decoder output_dim differs from encoder input_dim (e.g. 12 vs 40).
        seq_pos = np.linspace(0, 1, decoded_frames.shape[1]).tolist()
        orig_pos = np.linspace(0, 1, len(original_x)).tolist()

        # show aug params for this trajectory's cluster
        cl = int(cluster_labels_all[sel_idx]) if len(cluster_labels_all) else None
        jac_entry = payload.get("jacobian", [])[cl] if cl is not None and cl < len(payload.get("jacobian", [])) else {}
        aug_info = ""
        if jac_entry.get("aug_shift") is not None:
            aug_info = f"  ·  aug T: shift={jac_entry['aug_shift']}, scale={jac_entry.get('aug_scale', 0):.3f}"
        rho = jac_entry.get("spectral_radius")
        stability_str = f"  ·  ρ = {rho:.3f} {_stability_icon(rho)}" if rho is not None else ""
        st.caption(f"Cluster {cl}{aug_info}{stability_str}")

        fig_anim = go.Figure(
            data=[
                go.Scatter(x=seq_pos, y=decoded_frames[0].tolist(), mode="lines",
                           name="D(z_t)", line={"color": "royalblue", "width": 2.5}),
                go.Scatter(x=orig_pos, y=original_x.tolist(), mode="lines",
                           name="original x₀", line={"color": "rgba(120,120,120,0.5)", "width": 1.5, "dash": "dot"}),
            ],
            frames=[
                go.Frame(
                    data=[
                        go.Scatter(x=seq_pos, y=decoded_frames[fi].tolist(), mode="lines"),
                        go.Scatter(x=orig_pos, y=original_x.tolist(), mode="lines"),
                    ],
                    name=str(fi),
                )
                for fi in range(len(frame_idx))
            ],
            layout=go.Layout(
                xaxis={"title": "normalised time (0→1)"},
                yaxis={"title": "amplitude"},
                height=420,
                margin={"l": 0, "r": 0, "t": 10, "b": 0},
                legend={"orientation": "h", "y": 1.08},
                updatemenus=[dict(
                    type="buttons", showactive=False, x=0.0, y=1.18, xanchor="left",
                    buttons=[
                        dict(label="▶ Play", method="animate",
                             args=[None, {"frame": {"duration": 120, "redraw": True}, "fromcurrent": True}]),
                        dict(label="⏸ Pause", method="animate",
                             args=[[None], {"frame": {"duration": 0}, "mode": "immediate"}]),
                    ],
                )],
                sliders=[dict(
                    active=0,
                    currentvalue={"prefix": "step: "},
                    pad={"t": 50},
                    steps=[
                        dict(method="animate",
                             args=[[str(fi)], {"frame": {"duration": 0}, "mode": "immediate"}],
                             label=str(frame_idx[fi]))
                        for fi in range(len(frame_idx))
                    ],
                )],
            ),
        )
        st.plotly_chart(fig_anim, use_container_width=True)

        # residual history below animation
        res_hist = payload["residual_histories"][sel_idx]
        if res_hist:
            fig_res = go.Figure(go.Scatter(
                y=res_hist, mode="lines",
                line={"color": "tomato", "width": 1.5},
                name="‖f(z_t) − z_t‖",
            ))
            fig_res.update_layout(
                xaxis_title="rollout step t",
                yaxis_title="residual",
                yaxis_type="log",
                height=200,
                margin={"l": 0, "r": 0, "t": 5, "b": 0},
                showlegend=False,
            )
            st.caption("Residual ‖f(z_t) − z_t‖ — convergence to fixed point means this drops to zero.")
            st.plotly_chart(fig_res, use_container_width=True)

        # MNCC — computed live on the actual final decoded state D(z_T) of this trajectory
        traj_templates = _load_digit_templates()
        if traj_templates is not None:
            final_z = torch.tensor(traj_np[-1], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                final_decoded = model_obj.decode(final_z).squeeze(0).numpy()

            def _mncc(x, y):
                xc, yc = x - x.mean(), y - y.mean()
                n = np.linalg.norm(xc) * np.linalg.norm(yc)
                if n < 1e-8:
                    return 0.0
                corr = np.fft.irfft(np.fft.rfft(xc) * np.conj(np.fft.rfft(yc)), n=len(x))
                return float(np.max(corr) / n)

            scores = []
            for tmpl in traj_templates:
                tmpl_arr = np.array(tmpl, dtype=np.float32)
                tmpl_up = np.interp(np.linspace(0, 1, len(final_decoded)),
                                    np.linspace(0, 1, len(tmpl_arr)), tmpl_arr)
                scores.append(_mncc(final_decoded, tmpl_up))

            best_cls = int(np.argmax(scores))
            bar_colors = ["rgb(255,80,80)" if i == best_cls else "steelblue" for i in range(len(scores))]
            fig_mncc = go.Figure(go.Bar(
                x=list(range(len(scores))), y=scores,
                marker_color=bar_colors,
                text=[f"{s:.2f}" for s in scores], textposition="outside",
            ))
            fig_mncc.update_layout(
                title=f"MNCC of D(z_T) vs each digit template — best match: digit {best_cls} ({scores[best_cls]:.3f})",
                xaxis={"title": "digit class", "tickmode": "linear", "dtick": 1},
                yaxis={"title": "MNCC", "range": [-0.1, 1.1]},
                height=240, margin={"l": 0, "r": 0, "t": 40, "b": 0},
                showlegend=False,
            )
            st.caption("Computed on D(z_T) — the decoded final state of this specific trajectory, not the cluster center.")
            st.plotly_chart(fig_mncc, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Attractors
# ══════════════════════════════════════════════════════════════════════════════

with tab_attr:
    st.latex(r"\rho(Df_T)\bigl|_{z^*} < 1 \;\Longrightarrow\; z^* \text{ is a stable fixed point}")
    st.caption(
        r"ρ is the spectral radius of the Jacobian of $f_T = E(T(D(\cdot)))$ at the attractor center. "
        "ρ < 1: nearby trajectories contract toward z*. "
        "ρ > 1: z* is an unstable fixed point (trajectories diverge from it locally). "
        "Periodic cycle endpoints need ρ(Df_T²) < 1 for stability — single-step ρ may exceed 1."
    )

    jac_data = payload.get("jacobian", [])
    clusters_data = payload.get("clusters", [])

    mncc_scores = payload.get("attractor_template_scores", [])

    rows = []
    for i, c in enumerate(clusters_data):
        members = c.get("members", [])
        member_statuses = [payload["statuses"][m] for m in members if m < len(payload["statuses"])]
        majority = Counter(member_statuses).most_common(1)[0][0] if member_statuses else "—"
        j = jac_data[i] if i < len(jac_data) else {}
        rho = j.get("spectral_radius")
        ms = mncc_scores[i] if i < len(mncc_scores) else {}
        rows.append({
            "cluster": i,
            "size": c.get("size", len(members)),
            "convergence": majority,
            "stability": _stability_icon(rho),
            "ρ": round(rho, 4) if isinstance(rho, float) else None,
            "best digit": ms.get("best_class"),
            "MNCC": ms.get("best_score"),
            "aug shift": j.get("aug_shift"),
        })

    n_st = sum(1 for r in rows if isinstance(r["ρ"], float) and r["ρ"] < 1.0)
    n_un = sum(1 for r in rows if isinstance(r["ρ"], float) and r["ρ"] >= 1.0)
    n_cy = sum(1 for r in rows if r["convergence"] == "periodic_cycle")
    good_mncc = sum(1 for r in rows if isinstance(r["MNCC"], float) and r["MNCC"] > 0.6)
    st.markdown(
        f"**{n_st} stable (ρ<1)** · **{n_un} unstable** · **{n_cy} periodic** · "
        f"**{good_mncc} digit-like (MNCC>0.6)** · {len(rows)} total"
    )

    import pandas as pd
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=460)

    # decoded attractor signals with best-match template overlay
    decoded = np.asarray(payload.get("decoded_attractors", []))
    templates_attr = payload.get("templates")
    if decoded.size > 0:
        st.divider()
        st.subheader("Decoded attractor vs. best-match template")
        st.caption(
            "Blue = D(z*), the decoded fixed point. "
            "Orange (dashed) = best-matching digit template upsampled and amplitude-scaled. "
            "MNCC measures shape similarity regardless of shift and amplitude."
        )
        k = st.slider("Attractor index", 0, max(len(decoded) - 1, 1), 0) if len(decoded) > 1 else 0
        rho_k = jac_data[k].get("spectral_radius") if k < len(jac_data) else None
        ms_k = mncc_scores[k] if k < len(mncc_scores) else {}
        best_cls = ms_k.get("best_class")
        mncc_val = ms_k.get("best_score")

        fig_dec = go.Figure()
        fig_dec.add_trace(go.Scatter(
            y=decoded[k], mode="lines+markers", name="D(z*)",
            line={"color": "steelblue", "width": 2.5}, marker={"size": 4},
        ))

        if templates_attr is not None and best_cls is not None and best_cls < len(templates_attr):
            tmpl = np.array(templates_attr[best_cls], dtype=np.float32)
            xs_src = np.linspace(0, 1, len(tmpl))
            xs_dst = np.linspace(0, 1, len(decoded[k]))
            tmpl_up = np.interp(xs_dst, xs_src, tmpl)
            # amplitude-match to attractor
            att = decoded[k]
            scale = np.std(att) / (np.std(tmpl_up) + 1e-8)
            tmpl_scaled = (tmpl_up - tmpl_up.mean()) * scale + np.mean(att)
            fig_dec.add_trace(go.Scatter(
                y=tmpl_scaled.tolist(), mode="lines", name=f"template digit {best_cls}",
                line={"color": "darkorange", "width": 2, "dash": "dash"},
            ))

        title_str = f"Attractor {k}  ·  ρ = {f'{rho_k:.3f}' if isinstance(rho_k, float) else 'n/a'}  {_stability_icon(rho_k)}"
        if mncc_val is not None:
            title_str += f"  ·  best match: digit {best_cls}  MNCC={mncc_val:.3f}"
        fig_dec.update_layout(
            title=title_str,
            xaxis_title="sequence position", yaxis_title="amplitude",
            height=320, margin={"l": 0, "r": 0, "t": 45, "b": 0},
            legend={"orientation": "h", "y": 1.12},
        )
        st.plotly_chart(fig_dec, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — 2D exploration
# ══════════════════════════════════════════════════════════════════════════════

with tab_2d:
    st.caption("2D projections of all trajectory points — not literal vector fields, but useful for spotting cluster structure.")
    method_2d = st.selectbox("Projection method", ["pca", "umap", "tsne"])

    all_trajectories = [np.asarray(t) for t in payload["trajectories"]]
    z0_for_2d = np.asarray(payload["z0"])

    if method_2d == "pca":
        st.plotly_chart(
            trajectory_figure(payload, max_traj=st.slider("Max trajectories", 10, 300, 100)),
            use_container_width=True,
        )
    elif method_2d == "umap":
        all_pts = np.concatenate(all_trajectories, axis=0)
        with st.spinner("Running UMAP…"):
            # n_jobs=1 avoids macOS semaphore limits (IOError 35) from joblib threading
            emb = UMAP(n_components=2, n_neighbors=25, min_dist=0.1, random_state=42, n_jobs=1).fit_transform(all_pts)
        fig2 = go.Figure(go.Scatter(x=emb[:, 0], y=emb[:, 1], mode="markers", marker={"size": 3, "opacity": 0.6}))
        fig2.update_layout(title="UMAP of all trajectory points", height=560, margin={"l": 0, "r": 0, "t": 40, "b": 0})
        st.plotly_chart(fig2, use_container_width=True)
    else:
        all_pts = np.concatenate(all_trajectories, axis=0)
        with st.spinner("Running t-SNE…"):
            emb = TSNE(n_components=2, perplexity=min(30, max(5, len(all_pts) // 20)), init="pca", learning_rate="auto").fit_transform(all_pts)
        fig2 = go.Figure(go.Scatter(x=emb[:, 0], y=emb[:, 1], mode="markers", marker={"size": 3, "opacity": 0.6}))
        fig2.update_layout(title="t-SNE of all trajectory points", height=560, margin={"l": 0, "r": 0, "t": 40, "b": 0})
        st.plotly_chart(fig2, use_container_width=True)
