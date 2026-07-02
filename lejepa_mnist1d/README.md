# Standalone LeJEPA MNIST1D Prototype Experiment

This directory is intentionally separate from the existing autoencoder/dynamics code.

Goal:

```text
12-point clean digit template
  -> real MNIST1D generator creates many 40-point views
  -> encoder maps views to latent space
  -> predictor aligns latents from views of the same digit
  -> SIGReg prevents collapse and keeps latents Gaussianized
  -> decoder is trained from detached latents to reconstruct 40-point views
```

The decoder loss does **not** update the encoder. The decoder outputs 40-point
signals so the app dynamics stay distribution-compatible: decoder outputs live
in the same space the encoder was trained to read.

The views come from `mnist1d.data.make_dataset`, not a homemade linear upsample.
That means they include the actual MNIST1D padding, translation, correlated
background noise, iid noise, shear, downsampling, and dataset normalization.

Run a quick experiment:

```bash
uv run python lejepa_mnist1d/train.py --config lejepa_mnist1d/configs/dynamics_compatible.yaml
```

LeJEPA configs enable early stopping by default:

```yaml
early_stopping_patience: 20
early_stopping_min_delta: 0.0001
```

The monitored quantity is epoch `total_loss`.

Smoke test:

```bash
uv run python lejepa_mnist1d/train.py --epochs 1 --steps-per-epoch 2 --batch-size 16 --out-dir runs/lejepa_smoke
```

Outputs:

- `model.pt`: encoder, predictor, decoder state dicts and config
- `history.json`: per-epoch losses
- `latents.json`: final template latents and decoded 40-point outputs
- `analysis.json` / `summary.json`: app-compatible dynamics files, so the run appears in the Streamlit dashboard

Open the dashboard with its normal command and select the LeJEPA run from `runs/`.
The displayed map is `z_next = E(T(D40(z)))`: decode to 40 points, apply the view transform, then re-encode.
