# Encoder as a Dynamical System

This repository studies an autoencoder latent self-map

`f(z) = E(D(z))`

as a **discrete** dynamical system. The first supported real dataset is MNIST1D,
treated as a 40-dimensional continuous sequence rather than as an image.

## Quick start

```bash
uv sync --group dev
uv run pytest
uv run python scripts/run_experiment.py --config configs/mnist1d_latent2.yaml
uv run streamlit run app/main.py
```

For a remote GPU server:

```bash
uv run streamlit run app/main.py --server.address 0.0.0.0 --server.port 8501
ssh -L 8501:localhost:8501 user@gpu-server
```

Open http://localhost:8501 locally.

See [`docs/gpu_setup.md`](docs/gpu_setup.md) for a fuller GPU/remote setup guide.

## Conservative interpretation

The code distinguishes measured quantities from interpretation. A terminal state is
reported as a fixed point candidate only when rollout criteria are met; local
stability is separately measured with Jacobians where feasible. PCA/UMAP/t-SNE
plots are projections of full-space trajectories, not proof of global basin
geometry.

## Browser views

The Streamlit app includes a **3D latent world** tab with the best projection
views for this problem:

- **Diffusion map**: default connectivity/basin/bottleneck view.
- **Isomap**: approximate manifold-distance audit view.
- **Koopman/VAMP-lite**: dynamics-first coordinates from a lightweight fitted one-step operator.
- **PCA sanity check**: stable linear baseline.

It also reports projection diagnostics such as trustworthiness and basin-neighbor
purity so attractive plots are not treated as automatic evidence.

The sidebar can launch safe predefined configs from `configs/`. Good educational
runs are:

- `mnist1d_latent1_bottleneck.yaml`: severe compression and likely class/basin collapse.
- `mnist1d_latent3_world.yaml`: true 3D latent state, useful for checking whether the 3D view is actually volumetric.
- `mnist1d_latent8.yaml`: high-dimensional latent state projected to 3D.
- `mnist1d_latent8_denoising.yaml`: compare denoising pressure against the plain latent8 run.
- `mnist1d_latent16_100ep.yaml`: more serious 16D/100-epoch baseline with Jacobian estimates.
- `mnist1d_latent32_100ep.yaml`: higher-capacity 32D/100-epoch run; Jacobians disabled for speed.
- `mnist1d_latent64_150ep.yaml`: high-capacity 64D/150-epoch stress test.
