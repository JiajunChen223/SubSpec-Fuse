"""Redistribute measured detector contrasts over subpixel directional gradients."""

import torch

from .dual_snt_common import SNTModule
from .unified_second_gram import _hr_blocks


def _horizontal_potential(low, pixels, spectral, regression, observed_activity, circular):
    """Integrate adjacent box contrasts along the last axis of each footprint."""
    scale = pixels.shape[-2]
    width = low.shape[1]
    if width == 1:
        return low.new_zeros((*low.shape[:2], scale, scale, low.shape[-1]))

    difference = low.roll(-1, 1) - low
    visible = difference @ spectral
    pair_fit = (regression + regression.roll(-1, 1)) / 2
    residual = difference - visible @ spectral.T - (visible.unsqueeze(-2) @ pair_fit).squeeze(-2)
    residual = residual - (residual @ spectral) @ spectral.T

    # Across two adjacent boxes, the contrast telescopes through each HR row.
    # The edge multiplicities are 1, ..., scale, ..., 1, divided by scale**2
    # after summing over all rows and edges.
    edge = torch.arange(1, 2 * scale, device=low.device, dtype=low.dtype)
    mass = torch.minimum(edge, 2 * scale - edge) / scale
    if observed_activity:
        pair = torch.cat((pixels, pixels.roll(-1, 1)), dim=-2)
        activity = torch.linalg.vector_norm(pair.diff(dim=-2), dim=-1)
        floor = 0.25 * activity.mean(dim=(-2, -1), keepdim=True) + 1e-6
        activity = activity + floor
    else:
        activity = pixels.new_ones((*pixels.shape[:-2], 2 * scale - 1))
    normalization = (activity * mass).sum(-1).mean(-1, keepdim=True).unsqueeze(-1)
    gradient = activity / normalization

    # Each directional integral is defined up to a row constant. Remove it to
    # leave the footprint mean unchanged and avoid adding transverse contrast.
    path = (edge[:, None] <= edge[None, :]).to(low.dtype)
    integral = torch.cat((torch.zeros_like(gradient[..., :1]), gradient @ path), dim=-1)
    near, far = integral.split(scale, dim=-1)
    near = near - near.mean(-1, keepdim=True)
    far = far - far.mean(-1, keepdim=True)

    sites = torch.arange(width, device=low.device)
    has_next = ((sites < width - 1) | circular)[None, :, None, None, None]
    has_previous = has_next.roll(1, 1)
    incoming = far.roll(1, 1)[..., None] * residual.roll(1, 1)[:, :, None, None]
    outgoing = near[..., None] * residual[:, :, None, None]
    count = has_previous.to(low.dtype) + has_next.to(low.dtype)
    return (incoming * has_previous + outgoing * has_next) / count


class DirectionalGeometry(SNTModule):
    """Place unexplained coarse spectral contrast on guide-active subpixel edges.

    The control integrates the same box contrast with uniform edge activity.
    Both arms use the same spectral null projector and available LR bonds.
    """

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def extra(self, obs, coarse, spectral, guide, guide_frame, regression, aligned):
        if not obs.exact_box:
            return 0.
        height, width = obs.low.shape[-2:]
        scale = obs.scale
        low = obs.low.permute(1, 2, 0)
        pixels = _hr_blocks(obs.guide, scale).transpose(-1, -2).reshape(
            height, width, scale, scale, len(obs.guide))
        regression = regression.unflatten(0, (height, width))
        activity = self.mode == "full"
        circular = obs.boundary == "circular"
        horizontal = _horizontal_potential(low, pixels, spectral, regression, activity, circular)
        vertical = _horizontal_potential(
            low.transpose(0, 1), pixels.transpose(0, 1).transpose(2, 3), spectral,
            regression.transpose(0, 1), activity, circular,
        ).transpose(0, 1).transpose(2, 3)
        return (horizontal + vertical).reshape_as(aligned)


def build_model(mechanism, mode):
    if mechanism != "e" or mode not in {"full", "control"}:
        raise ValueError(f"Unknown SNT geometry variant {mechanism!r}/{mode!r}.")
    return DirectionalGeometry(mode)
