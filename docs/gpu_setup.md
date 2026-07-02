# GPU / remote server setup

## Do you need a GPU?

For the current MNIST1D experiments, usually **no**.

MNIST1D has only 5,000 samples and each input is a 40-dimensional sequence. On a
modern laptop, the included configs are fast enough for exploration:

- `configs/mixture_gaussians.yaml`: quick smoke test.
- `configs/mnist1d_latent2.yaml`: main interpretable 2D demo.
- `configs/mnist1d_latent8.yaml`: higher-dimensional latent demo.

Use a GPU when you move to:

- many seeds / capacity sweeps,
- bigger sequence or image datasets,
- pretrained encoders,
- high-dimensional latent rollouts with many initial points,
- expensive Jacobian or dictionary experiments.

The code uses `device: auto`, which chooses CUDA if available, then Apple MPS,
then CPU.

## Local setup

From the repository root:

```bash
uv sync --group dev
uv run pytest
uv run python scripts/run_experiment.py --config configs/mnist1d_latent2.yaml
uv run streamlit run app/main.py
```

Then open:

```text
http://localhost:8501
```

## Remote GPU setup

SSH into the GPU server and clone the repo:

```bash
git clone https://github.com/AdamGabet/learningDynamics.git
cd learningDynamics
```

Install dependencies:

```bash
uv sync --group dev
```

Check whether PyTorch sees CUDA:

```bash
uv run python - <<'PY'
import torch
print('cuda available:', torch.cuda.is_available())
print('device count:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
PY
```

Run tests:

```bash
uv run pytest
```

Run an experiment:

```bash
uv run python scripts/run_experiment.py --config configs/mnist1d_latent2.yaml
```

Start the dashboard on the GPU server:

```bash
uv run streamlit run app/main.py --server.address 0.0.0.0 --server.port 8501
```

## SSH port forwarding

From your local machine, open a second terminal:

```bash
ssh -L 8501:localhost:8501 USER@GPU_SERVER
```

Then open locally:

```text
http://localhost:8501
```

If port 8501 is already taken locally, use another local port:

```bash
ssh -L 8502:localhost:8501 USER@GPU_SERVER
```

Then open:

```text
http://localhost:8502
```

## Running on a specific GPU

If the server has multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/run_experiment.py --config configs/mnist1d_latent2.yaml
```

The config can keep:

```yaml
device: auto
```

because CUDA visibility is controlled by the environment variable.

## Suggested workflow

For quick thinking and visualization:

1. Run MNIST1D locally.
2. Inspect the Streamlit dashboard.
3. Adjust tolerances, latent dimension, or training epochs.

For heavier science runs:

1. Push config changes to GitHub.
2. Pull on the GPU server.
3. Run experiments there.
4. Start Streamlit remotely.
5. Forward the port back to your laptop.

## Notes on interpretation

GPU speed does not change the mathematical object being studied. The implemented
system remains the discrete latent map

```text
z_{t+1} = E(D(z_t))
```

and any 2D PCA/UMAP/t-SNE view is only a visualization of full-dimensional
trajectories unless `latent_dim: 2`.
