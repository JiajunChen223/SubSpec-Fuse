"""Base 7 with independent switches for the residual path and energy cap."""

import torch

from .unified_second_gram import (
    GramBase, _center, _coarse_factor, _from_blocks, _hr_blocks, _orthogonal_frame,
    _phase_basis, _visible,
)


VARIANTS = ("drop_residual", "fix_residual_gain", "remove_cap",
            "drop_residual_remove_cap", "fix_residual_gain_remove_cap")


class GramReduction(GramBase):
    def __init__(self, variant):
        super().__init__()
        self.use_residual = not variant.startswith("drop_residual")
        self.fit_residual = self.use_residual and not variant.startswith("fix_residual_gain")
        self.use_cap = "remove_cap" not in variant
        if not self.fit_residual:
            self.residual_gain.requires_grad_(False)

    def forward(self, obs):
        scale = obs.scale
        anchor = _hr_blocks(obs.anchor(), scale).transpose(-1, -2).mean(dim=-2, keepdim=True)
        coarse = _coarse_factor(obs)
        visible, aligned, guide_frame = 0., 0., None
        residual = coarse
        if len(obs.guide):
            spectral, guide = _visible(obs)
            guide_frame, _ = _orthogonal_frame(guide)
            visible_coarse = coarse @ spectral
            hidden_coarse = coarse - visible_coarse @ spectral.T
            transpose = visible_coarse.transpose(-1, -2)
            gram = transpose @ visible_coarse
            ridge = 0.1 * gram.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-8)
            system = gram + torch.diag_embed(ridge[:, None].expand_as(gram[..., 0]))
            regression = torch.linalg.solve_ex(system, transpose @ hidden_coarse)[0]
            if self.use_residual or self.use_cap:
                fitted = visible_coarse @ regression
                residual = hidden_coarse - fitted
            visible = guide @ spectral.T
            coordinates = (guide_frame.transpose(-1, -2) @ guide) @ regression
            gain = 2 * self.aligned_gain.sigmoid()
            if self.use_cap:
                budget = (scale / 3) * torch.linalg.matrix_norm(fitted)
                energy = torch.linalg.matrix_norm(coordinates).clamp_min(1e-8)
                gain = gain * (budget / energy).clamp_max(1)[:, None, None]
            aligned = guide_frame @ (gain * coordinates)

        completed = 0.
        if self.use_residual:
            positions = torch.arange(scale, device=obs.low.device, dtype=obs.low.dtype)
            center = (scale - 1) / 2 if obs.exact_box else obs.phase
            frame, lengths = _orthogonal_frame(_phase_basis((positions - center) / scale), guide_frame)
            gain = 2 * self.residual_gain.sigmoid() if self.fit_residual else 1.
            completed = frame @ (lengths[..., None] * residual) * gain
        blocks = anchor + _center(visible + aligned + completed)
        return _from_blocks(blocks.transpose(-1, -2), obs)
