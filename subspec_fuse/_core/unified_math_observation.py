"""Common observation operators for the five-band-count reconstruction screen."""

import torch
from torch.nn import functional as F


class Observation:
    def __init__(self, low, guide, response, scale, *, hsi_kernel=None, phase=0,
                 boundary="replicate", wave=None):
        self.low, self.guide, self.response = low, guide, response
        self.scale, self.phase, self.boundary = scale, phase, boundary
        self.exact_box = hsi_kernel is None
        self.hsi_kernel = hsi_kernel
        self.h, self.w = (dimension * scale for dimension in low.shape[-2:])
        bands = len(low)
        if (low.ndim != 3 or guide.ndim != 3 or guide.shape[-2:] != (self.h, self.w)
                or response.shape != (bands, len(guide)) or scale < 2):
            raise ValueError("Incompatible hyperspectral, guide or target grid.")
        if not 0 <= phase < scale or boundary not in {"replicate", "circular"}:
            raise ValueError("Unsupported sampling phase or boundary.")
        self.wave = wave if wave is not None else torch.linspace(
            0, 1, bands, device=low.device, dtype=low.dtype)
        if self.wave.shape != (bands,):
            raise ValueError("Expected one spectral coordinate per band.")
        self._inverse = None
        self._anchor = None
        self._hsi_mass = None
        if not self.exact_box:
            if hsi_kernel.ndim != 1 or hsi_kernel.numel() % 2 == 0:
                raise ValueError("The native PSF must be an odd separable kernel.")
            self._kernel = hsi_kernel.to(low)
            self._iy = self._padding_indices(self.h)
            self._ix = self._padding_indices(self.w)

    def _padding_indices(self, length):
        radius = self._kernel.numel() // 2
        locations = torch.arange(-radius, length + radius, device=self.low.device)
        if self.boundary == "circular":
            return locations.remainder(length)
        return locations.clamp(0, length - 1)

    def _block_expand(self, image):
        return image.repeat_interleave(self.scale, -2).repeat_interleave(self.scale, -1)

    def detail(self, image):
        coarse = F.avg_pool2d(image.unsqueeze(0), self.scale)[0]
        return image - self._block_expand(coarse)

    def hsi_of(self, image):
        if self.exact_box:
            return F.avg_pool2d(image.unsqueeze(0), self.scale)[0]
        padded_x = image.unsqueeze(1).index_select(-1, self._ix)
        spread_x = F.conv2d(padded_x, self._kernel.reshape(1, 1, 1, -1))
        padded_y = spread_x.index_select(-2, self._iy)
        spread_y = F.conv2d(padded_y, self._kernel.reshape(1, 1, -1, 1))
        return spread_y[:, 0, self.phase::self.scale, self.phase::self.scale]

    def adjoint_hsi(self, values):
        if self.exact_box:
            return self._block_expand(values) / self.scale**2
        spread = values.new_zeros((len(values), 1, self.h, self.w))
        spread[:, 0, self.phase::self.scale, self.phase::self.scale] = values
        y = F.conv_transpose2d(spread, self._kernel.reshape(1, 1, -1, 1))
        y = spread.new_zeros(spread.shape).index_add(-2, self._iy, y)
        x = F.conv_transpose2d(y, self._kernel.reshape(1, 1, 1, -1))
        return spread.new_zeros(spread.shape).index_add(-1, self._ix, x)[:, 0]

    def lift_hsi(self, values):
        if self.exact_box:
            return self._block_expand(values)
        if self._hsi_mass is None:
            self._hsi_mass = self.adjoint_hsi(values.new_ones((1, *values.shape[-2:])))
        return self.adjoint_hsi(values) / self._hsi_mass.clamp_min(1e-6)

    def guide_of(self, image):
        return torch.einsum("bm,bhw->mhw", self.response, image)

    def lift_guide(self, values):
        if not len(self.guide):
            return values.new_zeros((len(self.low), self.h, self.w))
        if self._inverse is None:
            response = self.response
            if self.exact_box:
                self._inverse = torch.linalg.pinv(response.T, rtol=1e-6)
            else:
                gram = response.T @ response
                diagonal = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
                ridge = 0.05 * gram.diagonal().mean().clamp_min(1e-6)
                self._inverse = torch.linalg.solve(gram + ridge * diagonal, response.T).T
        return torch.einsum("bm,mhw->bhw", self._inverse, values)

    def anchor(self):
        if self._anchor is None:
            image = F.interpolate(self.low[None], size=(self.h, self.w),
                                  mode="bicubic", align_corners=False)[0]
            self._anchor = image + self.lift_hsi(self.low - self.hsi_of(image))
        return self._anchor

    def reconcile(self, image):
        if self.exact_box:
            image = image + self.lift_hsi(self.low - self.hsi_of(image))
            if len(self.guide):
                residual = self.guide - self.guide_of(image)
                image = image + self.lift_guide(self.detail(residual))
            return image
        for _ in range(2):
            image = image + 0.45 * self.lift_hsi(self.low - self.hsi_of(image))
            if len(self.guide):
                image = image + 0.55 * self.lift_guide(self.guide - self.guide_of(image))
        return image

    def tile(self, y0, y1, x0, x1):
        s = self.scale
        return Observation(self.low[:, y0:y1, x0:x1],
                           self.guide[:, y0*s:y1*s, x0*s:x1*s], self.response, s,
                           hsi_kernel=self.hsi_kernel, phase=self.phase,
                           boundary=self.boundary, wave=self.wave)


def from_reference(reference, scale, task, jitter=0.0):
    """Match the existing nominal aligned RR generator without its guide limit."""
    wave = torch.linspace(0, 1, len(reference), dtype=reference.dtype, device=reference.device)
    centers = reference.new_tensor([0.14, 0.37, 0.62, 0.86]) + jitter
    response = torch.exp(-0.5 * ((wave[:, None] - centers) / 0.092).square())
    response = response / response.sum(0)
    if task == "sr":
        response = response[:, :0]
    elif task == "pan":
        response = response.mean(1, keepdim=True)
    elif task != "msi":
        raise ValueError(f"Unknown RR task {task!r}.")
    low = F.avg_pool2d(reference[None], scale)[0]
    guide = torch.einsum("bm,bhw->mhw", response, reference)
    return Observation(low, guide, response, scale, wave=wave)
