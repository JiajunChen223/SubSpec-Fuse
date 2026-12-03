"""Base 7 transfer-only backbone with hooks for one independent experiment."""

import torch

from .dual_gram_reduction_model import GramReduction
from .unified_second_gram import _center, _coarse_factor, _from_blocks, _hr_blocks, _orthogonal_frame, _visible


class SNTModule(GramReduction):
    def __init__(self):
        super().__init__("drop_residual_remove_cap")

    def regress(self, obs, coarse, spectral, coarse_visible, coarse_hidden, default_B):
        return default_B

    def transfer(self, obs, guide, guide_frame, B):
        coordinates = (guide_frame.transpose(-1, -2) @ guide) @ B
        return guide_frame @ coordinates

    def extra(self, obs, coarse, spectral, guide, guide_frame, B, aligned):
        return 0.

    def forward(self, obs):
        scale = obs.scale
        anchor = _hr_blocks(obs.anchor(), scale).transpose(-1, -2).mean(dim=-2, keepdim=True)
        if not len(obs.guide):
            return _from_blocks(anchor.expand(-1, scale**2, -1).transpose(-1, -2), obs)
        coarse = _coarse_factor(obs)
        spectral, guide = _visible(obs)
        guide_frame, _ = _orthogonal_frame(guide)
        coarse_visible = coarse @ spectral
        coarse_hidden = coarse - coarse_visible @ spectral.T
        transpose = coarse_visible.transpose(-1, -2)
        gram = transpose @ coarse_visible
        ridge = 0.1 * gram.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-8)
        system = gram + torch.diag_embed(ridge[:, None].expand_as(gram[..., 0]))
        default = torch.linalg.solve_ex(system, transpose @ coarse_hidden)[0]
        B = self.regress(obs, coarse, spectral, coarse_visible, coarse_hidden, default)
        aligned = self.transfer(obs, guide, guide_frame, B)
        correction = self.extra(obs, coarse, spectral, guide, guide_frame, B, aligned)
        detail = guide @ spectral.T + (2 * self.aligned_gain.sigmoid()) * aligned + correction
        return _from_blocks((anchor + _center(detail)).transpose(-1, -2), obs)
