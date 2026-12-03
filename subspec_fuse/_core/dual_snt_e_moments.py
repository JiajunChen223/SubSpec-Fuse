"""Second detector moments and an amplitude control for SNT+E."""

import torch
from torch import nn

from .dual_snt_geometry import DirectionalGeometry


def centered_difference(cube, axis, circular):
    forward = cube.roll(-1, axis)
    backward = cube.roll(1, axis)
    if circular:
        return forward - 2 * cube + backward
    coordinate = torch.arange(cube.shape[axis], device=cube.device)
    valid = (coordinate > 0) & (coordinate < cube.shape[axis] - 1)
    shape = [1] * cube.ndim
    shape[axis] = len(coordinate)
    return (forward - 2 * cube + backward) * valid.reshape(shape)


def hidden_residual(values, spectral, regression):
    visible = torch.einsum("hwb,bg->hwg", values, spectral)
    residual = values - visible @ spectral.T - torch.einsum("hwg,hwgb->hwb", visible, regression)
    return residual - (residual @ spectral) @ spectral.T


def detector_moments(obs, spectral, regression, mode):
    """Recover centered quadratic detail from the three box-mean differences.

    For a quadratic field, box averaging adds the same intercept offset on
    identical footprints. The LR second differences therefore recover the
    quadratic coefficients in LR-cell units.
    """
    low = obs.low.permute(1, 2, 0)
    height, width, bands = low.shape
    regression = regression.unflatten(0, (height, width))
    circular = obs.boundary == "circular"
    cx = hidden_residual(centered_difference(low, 1, circular), spectral, regression)
    cy = hidden_residual(centered_difference(low, 0, circular), spectral, regression)
    scale = obs.scale
    axis = (torch.arange(scale, dtype=low.dtype, device=low.device) - (scale - 1) / 2) / scale
    curved = (axis.square() - axis.square().mean()) / 2
    axial = curved[None, None, None, :, None] * cx[:, :, None, None, :]
    axial = axial + curved[None, None, :, None, None] * cy[:, :, None, None, :]
    if mode == "axial":
        return axial.reshape(-1, scale**2, bands)

    if height < 3 or width < 3:
        xy = torch.zeros_like(low)
    else:
        xy = (low.roll((-1, -1), (0, 1)) - low.roll((-1, 1), (0, 1))
              - low.roll((1, -1), (0, 1)) + low.roll((1, 1), (0, 1))) / 4
        if not circular:
            y = torch.arange(height, device=low.device)
            x = torch.arange(width, device=low.device)
            mask = ((y[:, None] > 0) & (y[:, None] < height - 1)
                    & (x[None, :] > 0) & (x[None, :] < width - 1))
            xy = xy * mask[..., None]
    xy = hidden_residual(xy, spectral, regression)
    cross = axis[:, None] * axis[None, :]
    detail = axial + cross[None, None, :, :, None] * xy[:, :, None, None, :]
    detail = detail.reshape(-1, scale**2, bands)
    if mode == "quadratic" or scale <= 2:
        return detail

    # Isotropize the two axial coefficients. If their sum cancels, use the
    # stronger axial or mixed coefficient as the spectral direction.
    components = torch.stack((cx, cy, xy), dim=-2)
    largest = components.square().sum(dim=-1).argmax(dim=-1)
    fallback = components.gather(-2, largest[..., None, None].expand(-1, -1, 1, bands)).squeeze(-2)
    trace = cx + cy
    trace = torch.where(trace.norm(dim=-1, keepdim=True) > 1e-6, trace, fallback)
    isotropic = (curved[:, None] + curved[None, :])[None, None, :, :, None] * trace[:, :, None, None, :]
    isotropic = isotropic.reshape_as(detail)
    energy = torch.linalg.matrix_norm(detail)
    norm = torch.linalg.matrix_norm(isotropic)
    ratio = energy / torch.where(norm > 0, norm, 1.)
    return isotropic * ratio[:, None, None]


class MomentDetector(DirectionalGeometry):
    def __init__(self, variant):
        super().__init__("full")
        self.variant = variant
        if variant == "amplitude":
            self.detector_gain = nn.Parameter(torch.tensor(0.))

    def extra(self, obs, coarse, spectral, guide, guide_frame, regression, aligned):
        original = super().extra(obs, coarse, spectral, guide, guide_frame, regression, aligned)
        if not obs.exact_box:
            return original
        if self.variant == "amplitude":
            return (2 * self.detector_gain.sigmoid()) * original
        return original + detector_moments(obs, spectral, regression, self.variant)


def build_model(letter, mode):
    variants = {("n", "full"): "quadratic", ("n", "control"): "isotropic",
                ("o", "full"): "axial", ("p", "full"): "amplitude"}
    return MomentDetector(variants[letter, mode])
