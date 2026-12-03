"""Three warm-start variants of joint-null-space detector spectral demixing."""

import torch
from torch import nn
from torch.nn import functional as F

from .fire_strong_inverse import DetectorDemixing, FIREInverse, _hr_blocks, neighbor_map, normalized_guide


VARIANTS = ("purity_atoms", "radiance_constrained", "multiscale_dictionary")
NARRATIVES = {
    "purity_atoms": "Unmix the neighborhood spectral atoms before allocating them, with detector mixture evidence from the HR guide.",
    "radiance_constrained": "Correct signed atom allocations with a local inverse solve against each HR guide's observed radiance.",
    "multiscale_dictionary": "Add a low-frequency contextual atom dictionary beside the original compact detector neighborhood.",
}


def neighborhoods(obs, stride):
    h, w = obs.low.shape[-2:]
    grid, offsets, valid = neighbor_map(h, w, obs.low.device)
    if stride == 1:
        return grid, offsets, valid
    offsets = offsets * stride
    center = torch.arange(h * w, device=grid.device)
    ys = center[:, None] // w + offsets[:, 0]
    xs = center[:, None] % w + offsets[:, 1]
    return ys.clamp(0, h - 1) * w + xs.clamp(0, w - 1), offsets, (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)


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


def pure_atoms(obs, guide, hidden):
    h, w = obs.low.shape[-2:]
    radiance = guide.T.reshape(-1, h, w)
    source = hidden.T.reshape(-1, h, w)
    radio = F.pad(radiance, (1, 1, 1, 1), mode="replicate")
    spectra = F.pad(source, (1, 1, 1, 1), mode="replicate")
    benefit = guide.new_zeros((h, w))
    correction = torch.zeros_like(source)
    local = obs.hsi_of(obs.detail(normalized_guide(obs)).square()).mean(0)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        candidate = radio[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        distant = (candidate - radiance).square().mean(0)
        weight = local / (local + distant + .003)
        atom = spectra[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        correction = correction + (source - atom) * weight
        benefit = benefit + weight
    return (correction / benefit.clamp_min(1)).flatten(1).T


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


class VariantDemixing(DetectorDemixing):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.variant_gain = nn.Parameter(torch.zeros(()))

    def forward(self, obs, hidden):
        original = super().forward(obs, hidden)
        h, w = obs.low.shape[-2:]
        pixels = _hr_blocks(normalized_guide(obs), obs.scale).transpose(-1, -2)
        detector = pixels.mean(1)
        stride = 2 if self.variant == "multiscale_dictionary" else 1
        adjacent, offsets, valid = neighborhoods(obs, stride)
        candidate = detector[adjacent]
        weights = allocation(self.router, pixels, candidate, offsets, valid, obs.scale, stride)
        atoms = hidden[adjacent] - hidden[:, None]
        if self.variant == "purity_atoms":
            correction = pure_atoms(obs, detector, hidden)
            proposed = weights @ (correction[adjacent] - correction[:, None])
        elif self.variant == "radiance_constrained":
            proposed = guide_fit(weights, candidate, pixels, valid) @ atoms
        else:
            proposed = weights @ atoms
        return original + self.variant_gain.tanh() * proposed


def build(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown demixing variant {variant}.")
    model = FIREInverse("detector_demixing")
    model.inverse = VariantDemixing(variant)
    return model
