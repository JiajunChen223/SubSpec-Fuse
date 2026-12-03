"""Aligned box sampling and spectral observation operators."""

import torch
from torch.nn import functional as F


class Observation:
    """CHW coarse HSI and registered high-resolution guide."""

    def __init__(self, low, guide, response, scale):
        if (
            low.ndim != 3 or guide.ndim != 3 or min(low.shape) < 1 or scale < 2
            or guide.shape[-2:] != (low.shape[-2] * scale, low.shape[-1] * scale)
            or response.shape != (low.shape[0], guide.shape[0])
        ):
            raise ValueError("Incompatible hyperspectral, guide or target grid.")
        self.low, self.guide, self.response = low, guide, response
        self.scale, self.boundary, self.exact_box = scale, "replicate", True
        self.h, self.w = guide.shape[-2:]
        self._inverse = None

    def lift_hsi(self, values):
        return values.repeat_interleave(self.scale, -2).repeat_interleave(self.scale, -1)

    def detail(self, image):
        return image - self.lift_hsi(self.hsi_of(image))

    def hsi_of(self, image):
        return F.avg_pool2d(image.unsqueeze(0), self.scale)[0]

    def guide_of(self, image):
        return torch.einsum("bm,bhw->mhw", self.response, image)

    def lift_guide(self, values):
        if self._inverse is None:
            self._inverse = torch.linalg.pinv(self.response.T, rtol=1e-6)
        return torch.einsum("bm,mhw->bhw", self._inverse, values)

    def reconcile(self, image):
        image = image + self.lift_hsi(self.low - self.hsi_of(image))
        residual = self.guide - self.guide_of(image)
        return image + self.lift_guide(self.detail(residual))


def from_reference(reference, scale, task, jitter=0.0):
    """Form PAN or MSI observations with the paper’s synthetic responses."""
    wave = torch.linspace(0, 1, len(reference), dtype=reference.dtype, device=reference.device)
    centers = reference.new_tensor([0.14, 0.37, 0.62, 0.86]) + jitter
    response = torch.exp(-0.5 * ((wave[:, None] - centers) / 0.092).square())
    response = response / response.sum(0)
    if task == "pan":
        response = response.mean(1, keepdim=True)
    elif task != "msi":
        raise ValueError(f"Unknown guidance task: {task!r}")
    low = F.avg_pool2d(reference[None], scale)[0]
    guide = torch.einsum("bm,bhw->mhw", response, reference)
    return Observation(low, guide, response, scale)
