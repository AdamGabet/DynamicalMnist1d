# Methods checklist

## Implemented in this first build

- Autoencoder interface with `encode`, `decode`, and `forward`.
- Discrete latent self-map `f(z)=E(D(z))`.
- Rollouts storing full trajectories, residual histories, relative steps, convergence status, and cycle period.
- Terminal-state deduplication with Euclidean or cosine threshold clustering.
- Exact Jacobian, eigenvalues, spectral radius, and spectral norm for small latent dimensions.
- MNIST1D treated as continuous normalized sequence data.
- Mixture-of-Gaussians synthetic sanity-check runner.
- Interactive Streamlit/Plotly dashboard.
- Browser projection views: 3D diffusion map, 3D Isomap, lightweight Koopman/VAMP-style dynamics coordinates, and PCA sanity check.
- Projection diagnostics: trustworthiness, high/low-dimensional distance Spearman correlation, and displayed-neighborhood basin purity.

## Interpretation rules

- A converged terminal state is a fixed-point candidate; local stability is only claimed after Jacobian analysis.
- 2D projections for latent dimensions greater than two are visual aids, not literal vector fields.
- Decoded attractors are reported in normalized reconstruction space unless otherwise stated.

## Not yet implemented

- Full capacity/regularization sweep orchestration.
- Decoder-induced distances and pullback-metric graph weights for projections.
- PHATE and learned flow-preserving 3D summaries.
- OOD AUROC/FPR95 experiments.
- Data-free sparse dictionary experiment.
- Remote job launcher; use standard SSH port forwarding for now.
