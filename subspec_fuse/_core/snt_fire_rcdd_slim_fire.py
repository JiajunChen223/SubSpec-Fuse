"""Frozen FIRE corrections for the SNT/FIRE/RCDD simplification controls."""

import torch

from .dual_snt_e_moments import centered_difference, detector_moments, hidden_residual
from .dual_snt_en_next_geometry import _occupancy_detail, _quadratic_design, _unexplained
from .dual_snt_geometry import _horizontal_potential
from .unified_second_gram import _hr_blocks


# Directional integration, second detector moments, and linear occupancy.
_VARIANTS = {
    "original": ("original", "quadratic", "original"),
    "exact": ("scan", "quadratic", "means"),
    "f1": ("scan", "quadratic", "original"),
    "f2": ("original", "quadratic", "means"),
    "f3": ("scan", "axial", "means"),
    "f4": ("scan", None, "means"),
    "f5": ("scan", "quadratic", None),
    "f6": ("scan", "trace", "means"),
    "f7": ("transverse_mean", "quadratic", "means"),
    "f8": ("scan", None, None),
    "f9": ("uniform", "quadratic", "means"),
    "off": (None, None, None),
    "no_direction": (None, "quadratic", "means"),
    "axial_no_occupancy": ("scan", "axial", None),
}


def _directional_potential(low, pixels, spectral, regression, mode, circular):
    """Place one axis of first detector differences inside its two boxes."""
    height, width, scale = pixels.shape[:3]
    if width == 1:
        return low.new_zeros((height, width, scale, scale, low.shape[-1]))
    if mode == "original":
        return _horizontal_potential(low, pixels, spectral, regression, True, circular)

    difference = low.roll(-1, 1) - low
    pair_regression = (regression + regression.roll(-1, 1)) / 2
    residual = _unexplained(difference, spectral, pair_regression)
    if mode == "uniform":
        phase = torch.arange(scale, device=low.device, dtype=low.dtype) / scale
        near = far = phase[None, None, None, :] - phase.mean()
    else:
        pair = torch.cat((pixels, pixels.roll(-1, 1)), dim=-2)
        activity = torch.linalg.vector_norm(pair.diff(dim=-2), dim=-1)
        activity = activity + 0.25 * activity.mean(dim=(-2, -1), keepdim=True) + 1e-6
        if mode == "transverse_mean":
            activity = activity.mean(-2, keepdim=True)
        edge = torch.arange(1, 2 * scale, device=low.device, dtype=low.dtype)
        mass = torch.minimum(edge, 2 * scale - edge) / scale
        normalizer = (activity * mass).sum(-1).mean(-1, keepdim=True).unsqueeze(-1)
        gradient = activity / normalizer
        integral = torch.cat((torch.zeros_like(gradient[..., :1]), gradient.cumsum(-1)), dim=-1)
        near, far = integral.split(scale, dim=-1)
        near = near - near.mean(dim=-1, keepdim=True)
        far = far - far.mean(dim=-1, keepdim=True)

    has_next = ((torch.arange(width, device=low.device) < width - 1) | circular)[None, :, None, None, None]
    has_previous = has_next.roll(1, 1)
    outgoing = near[..., None] * residual[:, :, None, None]
    incoming = far.roll(1, 1)[..., None] * residual.roll(1, 1)[:, :, None, None]
    count = has_previous.to(low.dtype) + has_next.to(low.dtype)
    return (incoming * has_previous + outgoing * has_next) / count


def _directional_detail(obs, pixels, spectral, regression, mode):
    low = obs.low.permute(1, 2, 0)
    regression = regression.unflatten(0, low.shape[:2])
    circular = obs.boundary == "circular"
    horizontal = _directional_potential(low, pixels, spectral, regression, mode, circular)
    vertical = _directional_potential(
        low.transpose(0, 1), pixels.transpose(0, 1).transpose(2, 3), spectral,
        regression.transpose(0, 1), mode, circular,
    ).transpose(0, 1).transpose(2, 3)
    return (horizontal + vertical).flatten(0, 1).flatten(1, 2)


def _trace_moment(obs, spectral, regression):
    low = obs.low.permute(1, 2, 0)
    circular = obs.boundary == "circular"
    trace = (centered_difference(low, 0, circular) + centered_difference(low, 1, circular)) / 2
    hidden = hidden_residual(trace, spectral, regression.unflatten(0, low.shape[:2]))
    axis = (torch.arange(obs.scale, device=low.device, dtype=low.dtype) - (obs.scale - 1) / 2) / obs.scale
    curved = (axis.square() - axis.square().mean()) / 2
    profile = curved[:, None] + curved[None, :]
    return (profile[None, None, :, :, None] * hidden[:, :, None, None, :]).flatten(0, 1).flatten(1, 2)


def _linear_occupancy(obs, pixels, spectral, regression):
    """Evaluate the original linear occupancy from detector means and three residual modes."""
    height, width, scale, _, channels = pixels.shape
    low = obs.low.permute(1, 2, 0)
    if min(height, width) < 3:
        return low.new_zeros((height * width, scale**2, low.shape[-1]))

    pixels = pixels.reshape(-1, scale**2, channels)
    unit = torch.arange(-1, 2, device=low.device)
    oy, ox = (offset.flatten() for offset in torch.meshgrid(unit, unit, indexing="ij"))
    cells = torch.arange(len(pixels), device=low.device)
    ly, lx = cells.div(width, rounding_mode="floor"), cells.remainder(width)
    valid = (ly > 0) & (ly < height - 1) & (lx > 0) & (lx < width - 1)
    if obs.boundary == "circular":
        valid = torch.ones_like(valid)
    neighbors = ((ly[:, None] + oy).remainder(height) * width
                 + (lx[:, None] + ox).remainder(width))

    variance, channel = pixels.var(dim=1, unbiased=False).max(dim=-1)
    means = pixels.mean(dim=1)
    local_mean = means[cells, channel][:, None]
    sigma = variance.clamp_min(1e-8).sqrt()[:, None]
    # Carry each block mean as a sample and a small offset so that differencing
    # near-constant, bright guide blocks does not discard the offset in float32.
    first = pixels[:, 0]
    offset = (pixels - first[:, None]).mean(dim=1)
    sample = first[neighbors, channel[:, None]] - local_mean
    boxes = (sample + offset[neighbors, channel[:, None]]) / sigma
    center = (pixels[cells, :, channel] - local_mean) / sigma

    design = _quadratic_design(oy.to(low), ox.to(low))
    coefficients = (boxes @ design) / design.square().sum(dim=0)
    x, y, qx, qy = design[:, 1:5].T
    # These are the three tensor-product modes left after subtracting the fit.
    complement = torch.stack((qx * y, x * qy, qx * qy), dim=-1)
    squared_norm = complement.square().sum(dim=0)
    coordinates = boxes @ complement
    energy = (coordinates.square() / squared_norm).sum(dim=-1)
    total = (boxes - boxes.mean(dim=-1, keepdim=True)).square().sum(dim=-1)

    axis = (torch.arange(scale, dtype=low.dtype, device=low.device) - (scale - 1) / 2) / scale
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    sampled = _quadratic_design(y.flatten(), x.flatten())
    profile = center - coefficients @ sampled.T
    profile = profile - profile.mean(dim=-1, keepdim=True)
    leverage = profile.square().mean(dim=-1)
    denominator = energy + 0.15 * total + leverage + 1e-6
    weight = (coordinates / squared_norm / denominator[:, None]).unflatten(0, (height, width))

    # Contract the complement with LR spectra without gathering nine full spectra per site.
    low_x = low.roll(-1, 1) - low.roll(1, 1)
    low_qx = centered_difference(low, 1, True) / 3
    contrast = weight[..., 0, None] * (low_qx.roll(-1, 0) - low_qx.roll(1, 0))
    contrast = contrast + weight[..., 1, None] * (centered_difference(low_x, 0, True) / 3)
    contrast = contrast + weight[..., 2, None] * (centered_difference(low_qx, 0, True) / 3)
    contrast = _unexplained(contrast.flatten(0, 1), spectral, regression)
    signal = variance / (variance + 1e-6)
    profile = profile * (signal * valid)[:, None]
    return profile[..., None] * contrast[:, None, :]


def fire_extra(obs, spectral, regression, aligned, variant):
    """Return the FIRE increment as [footprints, subpixels, HSI bands]."""
    key = variant.lower()
    if key == "full":
        key = "original"
    if key not in _VARIANTS:
        raise ValueError(f"Unknown FIRE simplification {variant!r}.")
    direction, moments, occupancy = _VARIANTS[key]
    bands, height, width = obs.low.shape
    scale = obs.scale
    shape = (height * width, scale**2, bands)
    if not obs.exact_box or len(obs.guide) == 0 or key == "off":
        return obs.low.new_zeros(shape)

    pixels = _hr_blocks(obs.guide, scale).transpose(-1, -2).reshape(
        height, width, scale, scale, len(obs.guide),
    )
    correction = 0.0
    if direction is not None:
        correction = _directional_detail(obs, pixels, spectral, regression, direction)
    if moments == "trace":
        correction = correction + _trace_moment(obs, spectral, regression)
    elif moments is not None:
        correction = correction + detector_moments(obs, spectral, regression, moments)
    if occupancy == "original":
        correction = correction + _occupancy_detail(obs, pixels, spectral, regression, "control")
    elif occupancy == "means":
        correction = correction + _linear_occupancy(obs, pixels, spectral, regression)
    return correction.reshape_as(aligned) if aligned is not None else correction.reshape(shape)
