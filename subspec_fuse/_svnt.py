"""Signed visible-to-null transfer and the observation anchor."""

from math import sqrt
import torch
from torch.nn import functional as F

from ._geometry import _center, _hr_blocks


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
    inverse = 1 / safe
    guide = _hr_blocks(obs.guide, obs.scale).transpose(-1, -2)
    coordinates = (_center(guide) @ sensor.T) * (inverse * active)
    return spectral * active, _center(coordinates)


def _system(gram):
    ridge = 0.1 * gram.diagonal(dim1=-1, dim2=-2).mean(-1).clamp_min(1e-8)
    return gram + torch.diag_embed(ridge[:, None].expand_as(gram[..., 0]))


def _patch_differences(obs, offsets, stride):
    height, width = obs.low.shape[-2:]
    padded = F.pad(obs.low, (1, 1, 1, 1), mode=obs.boundary)
    # Include the central zero difference through the sample count in the covariance below.
    neighbors = torch.stack([
        padded[:, y + 1:y + 1 + height:stride, x + 1:x + 1 + width:stride] for y, x in offsets
    ], dim=-1)
    differences = neighbors.sub_(obs.low[:, ::stride, ::stride, None])
    return differences.permute(1, 2, 3, 0).reshape(-1, len(offsets), len(obs.low))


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


_NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def transfer_fields(obs):
    """Fit the local ridge transfers in the observed spectral basis."""
    anchor = obs.low.flatten(1).T[:, None, :]
    basis, guide = _visible_reused(obs)
    samples = _patch_differences(obs, _NEIGHBORS, stride=1)
    gram, rhs = _direct_stats(samples, basis, len(_NEIGHBORS) + 1)
    if gram.shape[-1] == 1:
        regression = rhs / (gram + 0.1 * gram.clamp_min(1e-8))
    else:
        regression = torch.linalg.solve_ex(_system(gram), rhs)[0]
    return anchor, basis, guide, regression
