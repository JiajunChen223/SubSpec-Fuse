"""Guide-conditioned residual spectral redistribution."""

import torch
from torch import nn

from ._geometry import _hr_blocks


def subtract_visible(blocks, basis):
    return blocks - (blocks @ basis) @ basis.T


def normalized_guide(obs):
    guide = obs.guide
    avg = guide.mean(dim=(-2, -1), keepdim=True)
    scale = (guide - avg).square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6).sqrt()
    return (guide - avg) / scale


def neighbor_map(height, width, device):
    axis = torch.arange(-2, 3, device=device)
    offsets = torch.cartesian_prod(axis, axis)
    index = torch.arange(height * width, device=device)
    y = index[:, None] // width + offsets[:, 0]
    x = index[:, None] % width + offsets[:, 1]
    valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
    return y.clamp(0, height - 1) * width + x.clamp(0, width - 1), offsets, valid


def allocation(router, pixels, detector, offsets, valid, scale, stride):
    q, k = pixels.shape[1], len(offsets)
    cells = len(pixels)
    mean_gap = detector - pixels.mean(1, keepdim=True)
    subpixel_gap = pixels - pixels.mean(1, keepdim=True)
    difference = pixels[:, :, None] - detector[:, None]
    local_power = (mean_gap.square().mean((1, 2)) + subpixel_gap.square().mean((1, 2))).clamp_min(.003)
    normalized_sq = difference.square().mean(-1) / local_power[:, None, None]
    norm_mean = mean_gap.square().mean(-1) / local_power[:, None]
    norm_sub = subpixel_gap.square().mean(-1) / local_power[:, None]
    agreement = (subpixel_gap[:, :, None] * mean_gap[:, None]).mean(-1) / local_power[:, None, None]
    phase = (torch.arange(scale, device=pixels.device, dtype=pixels.dtype) + .5) / scale - .5
    py, px = torch.cartesian_prod(phase, phase).T
    oy, ox = offsets.to(pixels).T / (2 * stride)
    distance = oy.square() + ox.square()
    features = torch.stack((
        normalized_sq.clamp_max(25).log1p(),
        norm_mean[:, None].expand(-1, q, -1).clamp_max(25).log1p(),
        norm_sub[:, :, None].expand(-1, -1, k).clamp_max(25).log1p(), agreement.clamp(-5, 5),
        oy.reshape(1, 1, k).expand(cells, q, k), ox.reshape(1, 1, k).expand(cells, q, k),
        py.reshape(1, q, 1).expand(cells, q, k), px.reshape(1, q, 1).expand(cells, q, k),
        (py[:, None] * oy).expand(cells, -1, -1), (px[:, None] * ox).expand(cells, -1, -1),
        distance.reshape(1, 1, k).expand(cells, q, k), difference.abs().amax(-1).clamp_max(10).log1p(),
    ), dim=-1)
    prior = -(normalized_sq.clamp_max(50) + .5 * distance)
    logits = router(features) + prior[..., None] * features.new_tensor((.5, 1.5))
    weights = logits.masked_fill(~valid[:, None, :, None], -torch.inf).softmax(2)
    return 1.25 * weights[..., 0] - .25 * weights[..., 1]


def guide_fit(weights, candidate, pixels, valid):
    observed = candidate - (candidate * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
    observed = observed * valid[..., None]
    difference = pixels - weights @ candidate
    normal = observed.transpose(1, 2) @ observed
    ridge = .08 * normal.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(.003)
    identity = torch.eye(pixels.shape[-1], dtype=pixels.dtype, device=pixels.device)
    solution = torch.linalg.solve(normal + ridge[:, None, None] * identity, difference.transpose(1, 2))
    update = (observed @ solution).transpose(1, 2)
    mass = update.abs().sum(-1, keepdim=True)
    return update / mass.clamp_min(1)


def _radiance_update(weights, candidate, pixels, valid):
    mask = valid[..., None]
    average = (candidate * mask).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
    observed = (candidate - average) * mask
    residual = pixels - weights @ candidate
    variance = observed.square().sum(1)
    ridge = .08 * variance.mean(-1).clamp_min(.003)
    coefficient = residual / (variance + ridge[:, None])[:, None, :]
    # For one guide channel the same coefficient scales every neighbor.
    mass = coefficient.abs() * observed.abs().sum(1, keepdim=True)
    return (coefficient / mass.clamp_min(1)) @ observed.transpose(1, 2)


class SpectralRedistribution(nn.Module):
    """Fit signed allocations and correct them against the measured guide."""

    def __init__(self):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 2)
        )
        self.amount = nn.Parameter(torch.zeros(()))
        self.variant_gain = nn.Parameter(torch.zeros(()))

    def forward(self, obs, hidden):
        height, width = obs.low.shape[-2:]
        pixels = _hr_blocks(normalized_guide(obs), obs.scale).transpose(1, 2)
        adjacent, offsets, valid = neighbor_map(height, width, pixels.device)
        candidates = pixels.mean(1)[adjacent]
        atoms = hidden[adjacent] - hidden[:, None]
        weights = allocation(self.router, pixels, candidates, offsets, valid, obs.scale, 1)
        if pixels.shape[-1] == 1:
            update = _radiance_update(weights, candidates, pixels, valid)
        else:
            update = guide_fit(weights, candidates, pixels, valid)
        return (2 * self.amount.tanh() * weights + self.variant_gain.tanh() * update) @ atoms
