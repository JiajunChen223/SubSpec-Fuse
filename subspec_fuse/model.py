"""Checkpoint-compatible SubSpec-Fuse reconstruction model."""

import torch
from torch import nn

from ._dfr import directional_refinement
from ._geometry import _center, _from_blocks
from ._grsr import SpectralRedistribution, subtract_visible
from ._svnt import transfer_fields


class _SpectralGains(nn.Module):
    def __init__(self):
        super().__init__()
        self.aligned_gain = nn.Parameter(torch.tensor(-1.1))
        # Keep the frozen field so archived checkpoints load strictly.
        self.residual_gain = nn.Parameter(torch.tensor(0.), requires_grad=False)


class SubSpecFuse(nn.Module):
    """Estimate a high-resolution HSI before observation reconciliation."""

    def __init__(self):
        super().__init__()
        self.base = _SpectralGains()
        self.inverse = SpectralRedistribution()

    def forward(self, obs):
        if not obs.exact_box or len(obs.guide) not in (1, 3, 4):
            raise ValueError("SubSpec-Fuse expects aligned box sampling and a PAN, RGB, or MSI guide.")
        anchor, basis, guide, regression = transfer_fields(obs)
        svnt = 2 * self.base.aligned_gain.sigmoid() * (guide @ regression)
        dfr = directional_refinement(obs, basis, regression)
        observed = anchor + _center(guide @ basis.T + svnt + dfr)
        coarse_spectra = obs.low.permute(1, 2, 0).reshape(-1, len(obs.low))
        hidden = subtract_visible(coarse_spectra, basis)
        grsr = _center(subtract_visible(self.inverse(obs, hidden), basis))
        return _from_blocks(observed.transpose(-1, -2), obs) + _from_blocks(grsr.transpose(-1, -2), obs)
