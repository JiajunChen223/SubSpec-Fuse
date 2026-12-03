# SubSpec-Fuse

SubSpec-Fuse (Subspace-Guided Spectral Fusion) reconstructs a high-resolution hyperspectral cube from a low-resolution hyperspectral observation and a registered PAN, RGB, or four-channel MSI guide. The guide response determines the observable spectral subspace. Signed spectral transfer, directional footprint refinement, and guide-conditioned redistribution estimate missing fine detail before measurement reconciliation.

## Install

Python 3.10 or newer. Install PyTorch for the target CUDA runtime first if using a GPU.

\`\`\`sh
python -m pip install -e .
subspec-fuse --help
\`\`\`

## Input arrays

All commands take NumPy \`.npy\` arrays with normalized floating-point intensities. Inference takes LR-HSI \`[B,h,w]\`, guide \`[C,4h,4w]\` with \`C=1,3,4\`, and a spectral response matrix \`[B,C]\`. The guide is modeled as \`response.T @ X\` at each target pixel. Training reads a separate normalized HWC cube containing only the training region, plus the RGB response. An optional integer \`[N,2]\` patch grid lists zero-based row and column positions within that crop. Keep train and test pixels spatially disjoint.

## Train and infer

\`\`\`sh
subspec-fuse train --train-cube train_hwc.npy --rgb-response rgb_response.npy --output runs/shared.pt --device cuda
subspec-fuse infer --low low.npy --guide guide.npy --response response.npy --checkpoint runs/shared.pt --output runs/fused.npy --device cuda
subspec-fuse score --reference target_chw.npy --prediction runs/fused.npy
\`\`\`

The trainer defaults to the paper's 5,000-update budget, switching the residual update on after 2,000 updates. PAN, RGB, and MSI alternate within the same model. The package supports the aligned box-degradation ×4 protocol. Inference uses the archived tiling, overlap, and observation reconciliation. The output preserves its reconciled values; the reference evaluator applies the benchmark's own clipping convention.

## Reproduce the published protocol

The standalone trainer accepts one user-prepared region and its patch grid. Exact reproduction requires the registered normalized arrays, training coordinates, RGB responses, and checkpoints. This staging tree contains the shared model, public-facing commands, and reference metric code. It does not contain datasets, trained weights, external baseline implementations, or the cloud scheduler. The bundled software has been verified on synthetic inputs independently of the stored benchmark scores.

The source manifest identifies the archived configuration and original source hashes. A repository license has not yet been selected.
