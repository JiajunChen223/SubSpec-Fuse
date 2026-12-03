# SubSpec-Fuse

Subspace-guided hyperspectral fusion from a low-resolution HSI and a registered PAN, RGB, or MSI guide. One checkpoint serves all three guides. The model combines signed spectral transfer (SVNT), directional footprint refinement (DFR), and guide-conditioned spectral redistribution (GRSR).

## Quick start

Install PyTorch for your CPU or CUDA runtime, then run \`python -m pip install -e .\`.

\`\`\`python
import torch
from subspec_fuse import build_model, reconstruct

model = build_model("shared.pt", device="cpu")
# low: [B, h, w], guide: [C, 4h, 4w], response: [B, C]
# C = 1 (PAN), 3 (RGB), or 4 (MSI). Inputs are aligned float tensors.
fused = reconstruct(model, low, guide, response)  # [B, 4h, 4w]
\`\`\`

Use your trained checkpoint and the matching spectral response. This repository provides the model code. Inference uses aligned ×4 box sampling.
