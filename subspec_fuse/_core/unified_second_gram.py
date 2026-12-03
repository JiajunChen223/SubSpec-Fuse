"""Centered subpixel Gram completion in the sensor-visible and hidden spaces."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .unified_math_geometry import _from_blocks, _hr_blocks


_MODES = ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2))


def _center(values):
    return values - values.mean(dim=-2, keepdim=True)


def _phase_basis(axis):
    constant = torch.ones_like(axis) / math.sqrt(3)
    linear = (axis - axis.mean()) / math.sqrt(2)
    quadratic = 3 * (axis.square() - axis.square().mean()) / math.sqrt(6)
    polynomials = (constant, linear, quadratic)
    return torch.stack([
        torch.outer(polynomials[y], polynomials[x]).flatten() for y, x in _MODES
    ], dim=1)


def _exclude(frame, values):
    return values - frame @ (frame.transpose(-1, -2) @ values)


def _orthogonal_frame(columns, exclude=None):
    """Build a thin centered frame with rank masking and reorthogonalization."""
    eps = 32 * torch.finfo(columns.dtype).eps
    columns = _center(columns)
    scales = torch.linalg.vector_norm(columns, dim=-2)
    if exclude is not None:
        columns = _exclude(exclude, _exclude(exclude, columns))
    vectors, lengths = [], []
    for index, column in enumerate(columns.unbind(-1)):
        if vectors:
            previous = torch.cat(vectors, dim=-1)
            column = _exclude(previous, _exclude(previous, column[..., None]))[..., 0]
        column = _center(column[..., None])[..., 0]
        length = torch.linalg.vector_norm(column, dim=-1)
        keep = length > eps * scales[..., index].clamp_min(eps)
        norm = torch.where(keep, length, 1.)
        vectors.append((column / norm[..., None] * keep[..., None])[..., None])
        lengths.append(torch.where(keep, length, 0.))
    return torch.cat(vectors, dim=-1), torch.stack(lengths, dim=-1)


def _coarse_factor(obs):
    low = obs.low
    padding = "circular" if obs.boundary == "circular" else "replicate"
    patch = F.unfold(F.pad(low[None], (1, 1, 1, 1), mode=padding), 3)
    patch = patch[0].T.reshape(-1, len(low), 9).transpose(-1, -2)
    basis = _phase_basis(low.new_tensor((-1., 0., 1.)))
    return basis.T @ _center(patch)


def _visible(obs):
    """Coordinates of centered guide samples in the numerical response range."""
    response = obs.response
    spectral, singular, sensor = torch.linalg.svd(response, full_matrices=False)
    active = singular > (1e-6 * singular.amax()).clamp_min(torch.finfo(response.dtype).tiny)
    safe = torch.where(active, singular, 1.)
    if obs.exact_box:
        inverse = 1 / safe
    else:
        ridge = 0.05 * response.square().sum().div(len(obs.guide)).clamp_min(1e-6)
        inverse = safe / (safe.square() + ridge)
    spectral = spectral * active
    guide = _hr_blocks(obs.guide, obs.scale).transpose(-1, -2)
    coordinates = (_center(guide) @ sensor.T) * (inverse * active)
    return spectral, _center(coordinates)


def _reflect(coordinates):
    """Reflect alternating frame axes while preserving the coefficient Gram."""
    signs = torch.arange(coordinates.shape[-2], device=coordinates.device).remainder(2) * 2 - 1
    return coordinates * signs[:, None]


class GramBase(nn.Module):
    """Factor the coarse centered Gram into guide-aligned and residual detail."""

    def __init__(self, control=False):
        super().__init__()
        self.control = control
        self.aligned_gain = nn.Parameter(torch.tensor(-1.1))
        self.residual_gain = nn.Parameter(torch.tensor(0.))

    def forward(self, obs):
        s = obs.scale
        scale_positions = torch.arange(s, device=obs.low.device, dtype=obs.low.dtype)
        center = (s - 1) / 2 if obs.exact_box else obs.phase
        phase_basis = _phase_basis((scale_positions - center) / s)
        coarse = _coarse_factor(obs)
        anchor = _hr_blocks(obs.anchor(), s).transpose(-1, -2).mean(dim=-2, keepdim=True)
        aligned, visible, guide_frame = 0., 0., None
        residual = coarse
        if len(obs.guide):
            spectral, guide = _visible(obs)
            guide_frame, _ = _orthogonal_frame(guide)
            visible_coarse = coarse @ spectral
            hidden_coarse = coarse - visible_coarse @ spectral.T
            visible_transpose = visible_coarse.transpose(-1, -2)
            gram = visible_transpose @ visible_coarse
            ridge = 0.1 * gram.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-8)
            system = gram + torch.diag_embed(ridge[:, None].expand_as(gram[..., 0]))
            regression = torch.linalg.solve_ex(system, visible_transpose @ hidden_coarse)[0]
            fitted = visible_coarse @ regression
            residual = hidden_coarse - fitted
            visible = guide @ spectral.T
            coordinates = (guide_frame.transpose(-1, -2) @ guide) @ regression
            # Limit extrapolation when the guide has much more contrast than
            # the part of the centered LR patch explained by the response.
            # The s/3 factor compares RMS energy on s*s and 3*3 samples.
            budget = (s / 3) * torch.linalg.matrix_norm(fitted)
            energy = torch.linalg.matrix_norm(coordinates).clamp_min(1e-8)
            weight = (budget / energy).clamp_max(1) * (2 * self.aligned_gain.sigmoid())
            if self.control:
                coordinates = _reflect(coordinates)
            aligned = guide_frame @ (weight[:, None, None] * coordinates)

        phase_frame, lengths = _orthogonal_frame(phase_basis, guide_frame)
        coefficients = lengths[..., None] * residual
        if self.control:
            coefficients = _reflect(coefficients)
        completed = phase_frame @ coefficients * (2 * self.residual_gain.sigmoid())
        blocks = anchor + _center(visible + aligned + completed)
        return _from_blocks(blocks.transpose(-1, -2), obs)
