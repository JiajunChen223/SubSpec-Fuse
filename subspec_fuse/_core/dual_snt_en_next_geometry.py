"""Plaquette corner placement and sub-footprint occupancy on SNT+E+N."""

import torch
from torch.nn import functional as F

from .dual_snt_e_moments import MomentDetector
from .unified_second_gram import _hr_blocks


def _unexplained(contrast, spectral, regression):
    visible = contrast @ spectral
    hidden = contrast - visible @ spectral.T - (visible.unsqueeze(-2) @ regression).squeeze(-2)
    return hidden - (hidden @ spectral) @ spectral.T


def _plaquette_detail(obs, pixels, spectral, regression, mode):
    """Place detector mixed contrast using joint or separable HR activity."""
    height, width, scale, _, _ = pixels.shape
    if min(height, width) < 2:
        return obs.low.new_zeros((height * width, scale**2, len(obs.low)))

    low = obs.low.permute(1, 2, 0)
    regression = regression.unflatten(0, (height, width))
    plaquette = low.roll((-1, -1), (0, 1)) - low.roll(-1, 0) - low.roll(-1, 1) + low
    fit = (regression + regression.roll(-1, 0) + regression.roll(-1, 1)
           + regression.roll((-1, -1), (0, 1))) / 4
    contrast = _unexplained(plaquette, spectral, fit)

    top = torch.cat((pixels, pixels.roll(-1, 1)), dim=3)
    node = torch.cat((top, top.roll(-1, 0)), dim=2)
    activity = torch.linalg.vector_norm(node.diff(dim=2).diff(dim=3), dim=-1)
    activity = activity + 0.25 * activity.mean(dim=(-2, -1), keepdim=True) + 1e-6

    # The difference of adjacent box means telescopes with triangular
    # multiplicities. Tensoring the multiplicities gives the exact mixed
    # contrast quadrature for the four-box detector plaquette.
    edge = torch.arange(1, 2 * scale, dtype=low.dtype, device=low.device)
    mass = torch.minimum(edge, 2 * scale - edge) / scale
    quadrature = mass[:, None] * mass[None, :]
    density = activity / (activity * quadrature).sum(dim=(-2, -1), keepdim=True)
    if mode == "control":
        row = (density * mass[None, :]).sum(dim=-1, keepdim=True)
        column = (density * mass[:, None]).sum(dim=-2, keepdim=True)
        density = row * column

    # Remove the constant mixed derivative already represented by N. Double
    # integration yields only the displacement around that quadratic model.
    displacement = density - 1 / scale**2
    surface = F.pad(displacement.cumsum(dim=-2).cumsum(dim=-1), (1, 0, 1, 0))
    valid = torch.ones((height, width), dtype=torch.bool, device=low.device)
    if obs.boundary != "circular":
        valid[-1, :] = False
        valid[:, -1] = False

    result = low.new_zeros((height, width, scale, scale, low.shape[-1]))
    count = torch.zeros_like(low[..., :1])
    for y in (0, 1):
        for x in (0, 1):
            patch = surface[..., y * scale:(y + 1) * scale, x * scale:(x + 1) * scale]
            patch = patch - patch.mean(dim=-1, keepdim=True)
            patch = patch - patch.mean(dim=-2, keepdim=True)
            contribution = (patch * valid[..., None, None])[..., None] * contrast[:, :, None, None, :]
            result = result + contribution.roll((y, x), (0, 1))
            count = count + valid.roll((y, x), (0, 1))[..., None]
    return (result / count.clamp_min(1)[..., None, None]).flatten(0, 1).flatten(1, 2)


def _quadratic_design(y, x):
    return torch.stack((torch.ones_like(x), x, y, x.square() - 2 / 3, y.square() - 2 / 3, x * y), dim=-1)


def _occupancy_detail(obs, pixels, spectral, regression, mode):
    """Estimate a material-interface contrast from quadratically detrended box occupancies."""
    height, width, scale, _, channels = pixels.shape
    low = obs.low.permute(1, 2, 0).reshape(-1, len(obs.low))
    pixels = pixels.reshape(-1, scale**2, channels)
    if min(height, width) < 3:
        return low.new_zeros((len(low), scale**2, len(obs.low)))

    unit = torch.arange(-1, 2, device=low.device)
    oy, ox = torch.meshgrid(unit, unit, indexing="ij")
    oy, ox = oy.flatten(), ox.flatten()
    cells = torch.arange(len(low), device=low.device)
    ly, lx = cells.div(width, rounding_mode="floor"), cells.remainder(width)
    valid = (ly > 0) & (ly < height - 1) & (lx > 0) & (lx < width - 1)
    if obs.boundary == "circular":
        valid = torch.ones_like(valid)
    neighbors = ((ly[:, None] + oy).remainder(height) * width
                 + (lx[:, None] + ox).remainder(width))

    # Use the guide channel strongest within the receiving footprint. Fix this
    # channel and its threshold across all nine neighboring detector boxes.
    variance, channel = pixels.var(dim=1, unbiased=False).max(dim=-1)
    local_mean = pixels.mean(dim=1).gather(1, channel[:, None])
    sample = pixels[neighbors, :, channel[:, None]]
    coordinate = (sample - local_mean[:, None]) / variance.clamp_min(1e-8).sqrt()[:, None, None]
    occupancy = torch.tanh(coordinate * 2) if mode == "full" else coordinate
    boxes = occupancy.mean(dim=-1)

    # Fit the same six spatial nuisance terms in both arms. On a centered 3x3
    # detector lattice these columns are orthogonal, so no local solve is needed.
    design = _quadratic_design(oy.to(low), ox.to(low))
    coefficients = (boxes @ design) / design.square().sum(dim=0)
    unique = boxes - coefficients @ design.T
    energy = unique.square().sum(dim=-1)
    total = (boxes - boxes.mean(dim=-1, keepdim=True)).square().sum(dim=-1)

    axis = (torch.arange(scale, dtype=low.dtype, device=low.device) - (scale - 1) / 2) / scale
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    sampled = _quadratic_design(y.flatten(), x.flatten())
    profile = occupancy[:, 4] - coefficients @ sampled.T
    profile = profile - profile.mean(dim=-1, keepdim=True)
    # Penalize weak detector-scale leverage relative to the size of the HR
    # extrapolation required by the same candidate occupancy.
    leverage = profile.square().mean(dim=-1)
    weights = unique / (energy + 0.15 * total + leverage + 1e-6)[:, None]
    contrast = (weights.unsqueeze(-2) @ low[neighbors]).squeeze(-2)
    contrast = _unexplained(contrast, spectral, regression)
    signal = variance / (variance + 1e-6)
    profile = profile * (signal * valid)[:, None]
    return profile[..., None] * contrast[:, None, :]


class _DetectorGeometry(MomentDetector):
    def __init__(self, letter, mode):
        super().__init__("quadratic")
        self.letter = letter
        self.geometry_mode = mode

    def extra(self, obs, coarse, spectral, guide, guide_frame, regression, aligned):
        original = super().extra(obs, coarse, spectral, guide, guide_frame, regression, aligned)
        if not obs.exact_box:
            return original
        height, width = obs.low.shape[-2:]
        scale = obs.scale
        pixels = _hr_blocks(obs.guide, scale).transpose(-1, -2).reshape(
            height, width, scale, scale, len(obs.guide))
        geometry = _plaquette_detail if self.letter == "s" else _occupancy_detail
        return original + geometry(obs, pixels, spectral, regression, self.geometry_mode)


def build_model(letter, mode):
    if letter not in {"s", "t"} or mode not in {"full", "control"}:
        raise ValueError(f"Unknown SNT+E+N detector geometry variant {letter!r}/{mode!r}.")
    return _DetectorGeometry(letter, mode)
