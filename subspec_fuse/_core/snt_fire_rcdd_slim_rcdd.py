"""Lean detector transport and radiance correction for box observations."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .fire_demix_variants import allocation, guide_fit
from .fire_strong_inverse import DetectorDemixing, _hr_blocks, neighbor_map, normalized_guide


FIXED_ROUTERS = frozenset(("R7", "R9", "fixed_no_residual"))
LINEAR_ROUTERS = frozenset(("R6", "R8", "linear_no_residual"))
NO_RESIDUAL = frozenset(("no_residual", "fixed_no_residual", "linear_no_residual"))
CONVEX_ROUTES = frozenset(("R8", "R9", "fixed_no_residual"))
VARIANTS = ("exact", *(f"R{number}" for number in range(1, 13)),
            "no_residual", "fixed_no_residual", "linear_no_residual", "remove")


def _radiance_update(weights, candidate, pixels, valid, diagonal=False):
    mask = valid[..., None]
    average = (candidate * mask).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
    observed = (candidate - average) * mask
    residual = pixels - weights @ candidate
    variance = observed.square().sum(1)
    ridge = .08 * variance.mean(-1).clamp_min(.003)
    coefficient = residual / (variance + ridge[:, None])[:, None, :]
    if diagonal and pixels.shape[-1] > 1:
        update = coefficient @ observed.transpose(1, 2)
        return update / update.abs().sum(-1, keepdim=True).clamp_min(1)

    # For one guide channel the same coefficient scales every neighbor.
    mass = coefficient.abs() * observed.abs().sum(1, keepdim=True)
    return (coefficient / mass.clamp_min(1)) @ observed.transpose(1, 2)


def _allocation(router, pixels, candidate, full_candidate, offsets, valid, scale, *, fixed, convex, split):
    cells, phases, _ = pixels.shape
    neighbors = len(offsets)
    detector = pixels.mean(1, keepdim=True)
    subpixel_gap = pixels - detector
    # Compact support leaves the original 25-point radiance normalization intact.
    full_gap = full_candidate - detector
    power = (full_gap.square().mean((1, 2)) + subpixel_gap.square().mean((1, 2))).clamp_min(.003)
    difference = pixels[:, :, None] - candidate[:, None]
    normalized_sq = difference.square().mean(-1) / power[:, None, None]
    oy, ox = offsets.to(pixels).T / 2
    distance = oy.square() + ox.square()
    prior = -(normalized_sq.clamp_max(50) + .5 * distance)
    logits = prior[..., None] * pixels.new_tensor((.5, 1.5))
    if not fixed:
        mean_gap = candidate - detector
        norm_mean = (mean_gap.square().mean(-1) / power[:, None]).clamp_max(25).log1p()
        norm_sub = (subpixel_gap.square().mean(-1) / power[:, None]).clamp_max(25).log1p()
        agreement = ((subpixel_gap[:, :, None] * mean_gap[:, None]).mean(-1) / power[:, None, None]).clamp(-5, 5)
        normalized_sq = normalized_sq.clamp_max(25).log1p()
        largest_gap = difference.abs().amax(-1).clamp_max(10).log1p()
        axis = (torch.arange(scale, device=pixels.device, dtype=pixels.dtype) + .5) / scale - .5
        py, px = torch.cartesian_prod(axis, axis).T
        geometry = torch.stack((
            oy.expand(phases, neighbors), ox.expand(phases, neighbors),
            py[:, None].expand(phases, neighbors), px[:, None].expand(phases, neighbors),
            py[:, None] * oy, px[:, None] * ox, distance.expand(phases, neighbors),
        ), dim=-1)
        if split:
            first = router[0]
            joint = torch.stack((normalized_sq, agreement, largest_gap), dim=-1)
            activation = F.linear(joint, first.weight[:, (0, 3, 11)], first.bias)
            activation = activation + F.linear(geometry, first.weight[:, 4:11])
            activation = activation + F.linear(norm_mean[..., None], first.weight[:, 1:2])[:, None]
            activation = activation + F.linear(norm_sub[..., None], first.weight[:, 2:3])[:, :, None]
            response = router[4](router[3](router[2](router[1](activation))))
        else:
            features = torch.stack((
                normalized_sq, norm_mean[:, None].expand(-1, phases, -1),
                norm_sub[:, :, None].expand(-1, -1, neighbors), agreement,
                *geometry.expand(cells, -1, -1, -1).unbind(-1), largest_gap,
            ), dim=-1)
            response = router(features)
        logits = logits + response

    probabilities = logits.masked_fill(~valid[:, None, :, None], -torch.inf).softmax(2)
    if convex:
        return probabilities.mean(-1)
    return 1.25 * probabilities[..., 0] - .25 * probabilities[..., 1]


class SlimRCDD(DetectorDemixing):
    """Return detector-phase spectral increments before the outer joint-null projection."""

    def __init__(self, variant="exact", chunk_size=128):
        super().__init__()
        if variant in ("no_rcdd", "full_removal"):
            variant = "remove"
        if variant not in VARIANTS:
            raise ValueError(f"Unknown RCDD slimming variant {variant!r}.")
        if chunk_size < 1:
            raise ValueError("RCDD chunk size must be positive.")
        self.variant = variant
        self.chunk_size = chunk_size
        self.enable_residual = variant not in NO_RESIDUAL and variant != "remove"
        if variant == "R5":
            self.router = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 16),
                                        nn.SiLU(), nn.Linear(16, 2))
        elif variant in LINEAR_ROUTERS:
            self.router = nn.Linear(12, 2)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)
        elif variant in FIXED_ROUTERS or variant == "remove":
            self.router = nn.Identity()

        if variant in NO_RESIDUAL or variant == "remove":
            self.register_buffer("variant_gain", torch.zeros(()))
        else:
            self.variant_gain = nn.Parameter(torch.zeros(()))
        if variant == "remove":
            self.amount.requires_grad_(False)

    def _transport(self, pixels, candidate, full_candidate, offsets, valid, atoms, scale):
        variant = self.variant
        if variant in FIXED_ROUTERS or variant in LINEAR_ROUTERS or variant in ("R4", "R10", "R11"):
            weights = _allocation(self.router, pixels, candidate, full_candidate, offsets, valid, scale,
                                  fixed=variant in FIXED_ROUTERS, convex=variant in CONVEX_ROUTES,
                                  split=variant == "R4")
        else:
            weights = allocation(self.router, pixels, candidate, offsets, valid, scale, 1)

        amount = 2 * self.amount.tanh()
        if variant in NO_RESIDUAL or not self.enable_residual:
            return (amount * weights) @ atoms
        if variant == "R12" or (pixels.shape[-1] == 1 and variant != "R1"):
            update = _radiance_update(weights, candidate, pixels, valid, diagonal=variant == "R12")
        else:
            update = guide_fit(weights, candidate, pixels, valid)
        gain = self.variant_gain.tanh()
        if variant == "R2":
            return gain * (update @ atoms)
        return (amount * weights + gain * update) @ atoms

    def forward(self, obs, hidden):
        if self.variant == "remove":
            return hidden.new_zeros((len(hidden), obs.scale**2, hidden.shape[-1]))
        if self.variant == "R2" and not self.enable_residual:
            return super().forward(obs, hidden)

        h, w = obs.low.shape[-2:]
        pixels = _hr_blocks(normalized_guide(obs), obs.scale).transpose(1, 2)
        adjacent, offsets, valid = neighbor_map(h, w, pixels.device)
        full_candidate = pixels.mean(1)[adjacent]
        candidate = full_candidate
        if self.variant in ("R10", "R11"):
            if self.variant == "R10":
                keep = offsets.square().sum(-1) <= 4
            else:
                keep = offsets.abs().amax(-1) <= 1
            adjacent, offsets, valid = adjacent[:, keep], offsets[keep], valid[:, keep]
            candidate = candidate[:, keep]

        if self.variant == "R3" and len(pixels) > self.chunk_size:
            chunks = []
            for start in range(0, len(pixels), self.chunk_size):
                region = slice(start, start + self.chunk_size)
                atoms = hidden[adjacent[region]] - hidden[region, None]
                args = (pixels[region], candidate[region], full_candidate[region], offsets, valid[region],
                        atoms, obs.scale)
                if self.training and torch.is_grad_enabled():
                    result = checkpoint(self._transport, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    result = self._transport(*args)
                chunks.append(result)
            return torch.cat(chunks)

        atoms = hidden[adjacent] - hidden[:, None]
        result = self._transport(pixels, candidate, full_candidate, offsets, valid, atoms, obs.scale)
        if self.variant == "R2":
            return super().forward(obs, hidden) + result
        return result
