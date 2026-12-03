"""Lightweight SNT field construction for the frozen SNT+FIRE reconstruction."""

from math import sqrt

import torch
from torch.nn import functional as F

from .unified_second_gram import _center, _coarse_factor, _hr_blocks, _orthogonal_frame, _visible


_CROSS = ((-1, 0), (0, -1), (0, 1), (1, 0))
_NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
VARIANTS = ("original", "S1", "S2", "S3", "S4", "S5", "S5_spd", "exact",
            "S6", "S7", "S8", "S8_jacobi", "S9")


def _response_svd(obs):
    response = obs.response
    # Tiles share the response tensor. Its version invalidates a cached factor after in-place edits.
    # Inference tensors have no version counter. A tile driver can supply precomputed factors.
    supplied = getattr(obs, "_slim_response_svd", None)
    if supplied is not None:
        return supplied
    if response.requires_grad and torch.is_grad_enabled():
        return torch.linalg.svd(response, full_matrices=False)
    cacheable = not response.is_inference()
    if cacheable:
        version = response._version
        cached = getattr(response, "_slim_snt_response_cache", None)
        if cached is not None and cached[0] == version:
            return cached[1]
    with torch.inference_mode(False), torch.no_grad():
        factors = torch.linalg.svd(response, full_matrices=False)
    if cacheable:
        response._slim_snt_response_cache = (version, factors)
    return factors


def _visible_reused(obs):
    spectral, singular, sensor = _response_svd(obs)
    response = obs.response
    active = singular > (1e-6 * singular.amax()).clamp_min(torch.finfo(response.dtype).tiny)
    safe = torch.where(active, singular, 1.)
    if obs.exact_box:
        inverse = 1 / safe
    else:
        ridge = 0.05 * response.square().sum().div(len(obs.guide)).clamp_min(1e-6)
        inverse = safe / (safe.square() + ridge)
    guide = _hr_blocks(obs.guide, obs.scale).transpose(-1, -2)
    coordinates = (_center(guide) @ sensor.T) * (inverse * active)
    return spectral * active, _center(coordinates)


def _system(gram):
    ridge = 0.1 * gram.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-8)
    return gram + torch.diag_embed(ridge[:, None].expand_as(gram[..., 0]))


def _ridge_solve(gram, rhs, variant):
    if gram.shape[-1] == 1 and variant != "original":
        return rhs / (gram + 0.1 * gram.clamp_min(1e-8))
    system = _system(gram)
    if variant in {"S8", "S8_jacobi"}:
        diagonal = system.diagonal(dim1=-1, dim2=-2)[..., None]
        estimate = rhs / diagonal
        if variant == "S8_jacobi":
            estimate = estimate + (rhs - system @ estimate) / diagonal
        return estimate
    if variant == "S5_spd":
        factor = torch.linalg.cholesky_ex(system)[0]
        return torch.cholesky_solve(rhs, factor)
    return torch.linalg.solve_ex(system, rhs)[0]


def _padded_low(obs):
    return F.pad(obs.low, (1, 1, 1, 1), mode=obs.boundary)


def _patch_differences(obs, offsets, stride):
    height, width = obs.low.shape[-2:]
    padded = _padded_low(obs)
    # Include the central zero difference through the sample count in the covariance below.
    neighbors = torch.stack([
        padded[:, y + 1:y + 1 + height:stride, x + 1:x + 1 + width:stride] for y, x in offsets
    ], dim=-1)
    differences = neighbors.sub_(obs.low[:, ::stride, ::stride, None])
    return differences.permute(1, 2, 3, 0).reshape(-1, len(offsets), len(obs.low))


def _first_moments(obs):
    height, width = obs.low.shape[-2:]
    low = _padded_low(obs)
    # The separable linear-by-constant modes in the existing orthonormal 3 by 3 basis.
    horizontal = ((low[:, :height, 2:] - low[:, :height, :-2])
                  + (low[:, 1:height + 1, 2:] - low[:, 1:height + 1, :-2])
                  + (low[:, 2:, 2:] - low[:, 2:, :-2]))
    vertical = ((low[:, 2:, :width] - low[:, :-2, :width])
                + (low[:, 2:, 1:width + 1] - low[:, :-2, 1:width + 1])
                + (low[:, 2:, 2:] - low[:, :-2, 2:]))
    return torch.stack((vertical, horizontal), dim=-1).permute(1, 2, 3, 0).flatten(0, 1) / sqrt(6.)


def _direct_stats(samples, spectral, count):
    if count is not None:
        # The symmetric square root of I - 11ᵀ / count embeds the missing central
        # zero while producing the centered Gram from only count - 1 rows.
        shrink = 1 / (count + sqrt(count))
        samples = samples - shrink * samples.sum(1, keepdim=True)
    visible = samples @ spectral
    transpose = visible.transpose(-1, -2)
    gram = transpose @ visible
    cross = transpose @ samples
    return gram, cross - gram @ spectral.T


def _interpolate_regression(regression, height, width, stride):
    coarse_height, coarse_width = (height + stride - 1) // stride, (width + stride - 1) // stride
    regression = regression.unflatten(0, (coarse_height, coarse_width))
    # Interpolate at the actual index positions, replicating the final estimate at the boundary.
    for axis, length in enumerate((height, width)):
        positions = torch.arange(length, device=regression.device)
        lo = positions.div(stride, rounding_mode="floor")
        hi = (lo + 1).clamp_max(regression.shape[axis] - 1)
        shape = [1] * regression.ndim
        shape[axis] = length
        weight = positions.remainder(stride).to(regression).reshape(shape) / stride
        regression = torch.lerp(regression.index_select(axis, lo), regression.index_select(axis, hi), weight)
    return regression.flatten(0, 1)


def snt_fields(obs, model, variant):
    """Return anchor, coarse factor, spectral frame, guide, guide frame, regression and transfer.

    S1 through S5 are single substitutions against the original backbone. ``exact``
    combines them with the scalar PAN solve and the existing multichannel solve.
    S6 through S9 use the exact path as their starting point. Optimized field
    construction leaves the unused coarse factor or guide frame as ``None``.
    The aligned term excludes the learned gain, which the caller applies once.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown SNT slimming variant {variant!r}.")
    combined = variant in {"exact", "S6", "S7", "S8", "S8_jacobi", "S9"}
    if obs.exact_box and (variant == "S1" or combined):
        anchor = obs.low.flatten(1).T[:, None, :]
    else:
        anchor = _hr_blocks(obs.anchor(), obs.scale).transpose(-1, -2).mean(dim=-2, keepdim=True)
    if not len(obs.guide):
        return anchor, None, None, None, None, None, None

    spectral, guide = _visible_reused(obs) if variant == "S4" or combined else _visible(obs)
    coarse = None
    if variant == "S3" or combined:
        stride = 2 if variant == "S9" else 1
        if variant == "S7":
            gram, rhs = _direct_stats(_first_moments(obs), spectral, None)
        else:
            offsets = _CROSS if variant == "S6" else _NEIGHBORS
            gram, rhs = _direct_stats(_patch_differences(obs, offsets, stride), spectral, len(offsets) + 1)
        regression = _ridge_solve(gram, rhs, variant if combined else "original")
        if stride != 1:
            regression = _interpolate_regression(regression, *obs.low.shape[-2:], stride)
    else:
        coarse = _coarse_factor(obs)
        visible = coarse @ spectral
        hidden = coarse - visible @ spectral.T
        transpose = visible.transpose(-1, -2)
        solver = variant if variant in {"S5", "S5_spd"} else "original"
        regression = _ridge_solve(transpose @ visible, transpose @ hidden, solver)
        regress = getattr(model, "regress", None)
        if regress is not None:
            regression = regress(obs, coarse, spectral, visible, hidden, regression)

    guide_frame = None
    if variant == "S2" or combined:
        aligned = guide @ regression
    else:
        guide_frame, _ = _orthogonal_frame(guide)
        transfer = getattr(model, "transfer", None)
        if transfer is None:
            aligned = guide_frame @ ((guide_frame.transpose(-1, -2) @ guide) @ regression)
        else:
            aligned = transfer(obs, guide, guide_frame, regression)
    return anchor, coarse, spectral, guide, guide_frame, regression, aligned
