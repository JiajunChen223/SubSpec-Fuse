"""Two spatial inverse models acting exclusively on FIRE's joint null space."""

import torch
from torch import nn
from torch.nn import functional as F

from .dual_snt_en_next_geometry import build_model
from .unified_second_gram import _from_blocks, _hr_blocks


VARIANTS = ("detector_demixing", "factorized_phase")
NARRATIVES = {
    "detector_demixing": "Use the HR guide to redistribute a neighborhood dictionary of LR detector spectra inside each footprint.",
    "factorized_phase": "Factor missing detail into guide-derived subpixel patterns and wavelength-conditioned low-resolution spectral amplitudes.",
}


def spectral_frame(obs):
    basis, singular, _ = torch.linalg.svd(obs.response, full_matrices=False)
    return basis * (singular > singular.max() * 1e-6)


def subtract_visible(blocks, basis):
    return blocks - (blocks @ basis) @ basis.T


def normalized_guide(obs):
    guide = obs.guide
    avg = guide.mean(dim=(-2, -1), keepdim=True)
    scale = (guide - avg).square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6).sqrt()
    return (guide - avg) / scale


def neighbor_map(height, width, device):
    axis = torch.arange(-2, 3, device=device)
    offsets = torch.cartesian_prod(axis, axis)
    index = torch.arange(height * width, device=device)
    y = index[:, None] // width + offsets[:, 0]
    x = index[:, None] % width + offsets[:, 1]
    valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
    return y.clamp(0, height - 1) * width + x.clamp(0, width - 1), offsets, valid


class DetectorDemixing(nn.Module):
    """Fit the subpixel allocation of measured detector-level spectral atoms."""

    def __init__(self):
        super().__init__()
        self.router = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 32),
                                    nn.SiLU(), nn.Linear(32, 2))
        self.amount = nn.Parameter(torch.zeros(()))

    def forward(self, obs, hidden):
        h, w = obs.low.shape[-2:]
        guide = normalized_guide(obs)
        pixels = _hr_blocks(guide, obs.scale).transpose(-1, -2)
        detector = pixels.mean(dim=1)
        neighbor, offsets, valid = neighbor_map(h, w, guide.device)
        target = detector[neighbor]
        mean_gap = target - detector[:, None]
        subpixel_gap = pixels - detector[:, None]
        # Compare measured radiance from a single HR pixel with each LR prototype.
        difference = pixels[:, :, None] - target[:, None]
        local_power = (mean_gap.square().mean(dim=(1, 2)) + subpixel_gap.square().mean(dim=(1, 2))).clamp_min(.003)
        normalized_sq = difference.square().mean(-1) / local_power[:, None, None]
        norm_mean = mean_gap.square().mean(-1) / local_power[:, None]
        norm_sub = subpixel_gap.square().mean(-1) / local_power[:, None]
        agreement = (subpixel_gap[:, :, None] * mean_gap[:, None]).mean(-1) / local_power[:, None, None]
        axis = (torch.arange(obs.scale, device=guide.device, dtype=guide.dtype) + .5) / obs.scale - .5
        phase = torch.cartesian_prod(axis, axis)
        offsets = offsets.to(guide) / 2
        oy, ox = offsets.T
        py, px = phase.T
        q = len(phase)
        cells, k = neighbor.shape
        inputs = torch.stack((
            normalized_sq.clamp_max(25).log1p(),
            norm_mean[:, None].expand(-1, q, -1).clamp_max(25).log1p(),
            norm_sub[:, :, None].expand(-1, -1, k).clamp_max(25).log1p(), agreement.clamp(-5, 5),
            oy.view(1, 1, k).expand(cells, q, k), ox.view(1, 1, k).expand(cells, q, k),
            py.view(1, q, 1).expand(cells, q, k), px.view(1, q, 1).expand(cells, q, k),
            (py[:, None] * oy[None]).expand(cells, -1, -1), (px[:, None] * ox[None]).expand(cells, -1, -1),
            (oy.square() + ox.square()).view(1, 1, k).expand(cells, q, k),
            difference.abs().amax(dim=-1).clamp_max(10).log1p(),
        ), dim=-1)
        logits = self.router(inputs)
        reference = -(normalized_sq.clamp_max(50) + 0.5 * (oy.square() + ox.square()))
        logits = logits + reference[..., None] * logits.new_tensor((.5, 1.5))
        weights = logits.masked_fill(~valid[:, None, :, None], -torch.inf).softmax(dim=2)
        atoms = hidden[neighbor] - hidden[:, None]
        coarse = (weights[..., 0] + weights[..., 1]) * .5
        rival = weights[..., 0] - weights[..., 1]
        # Common mixing plus a signed contrast between the two transport maps.
        return (coarse + .75 * rival) @ atoms * (2 * self.amount.tanh())


class FactorizedPhase(nn.Module):
    """Separate spatial formation of unresolved texture from its spectrum."""

    def __init__(self):
        super().__init__()
        self.patterns = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(32, 32, 5, padding=2), nn.SiLU(),
                                      nn.Conv2d(32, 12, 3, padding=1))
        self.amplitudes = nn.Sequential(nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(24, 12, 1))
        self.amount = nn.Parameter(torch.zeros(()))

    def forward(self, obs, hidden):
        guide = normalized_guide(obs)
        detail = obs.detail(guide)
        signal = torch.cat((
            guide.mean(0, keepdim=True), detail.mean(0, keepdim=True),
            guide.square().mean(0, keepdim=True).add(1e-6).sqrt(),
            detail.square().mean(0, keepdim=True).add(1e-6).sqrt(),
            detail.abs().amax(0, keepdim=True),
        ), dim=0).unsqueeze(0)
        pattern = self.patterns(signal)[0].tanh()
        basis = _hr_blocks(pattern, obs.scale).transpose(-1, -2)

        b, h, w = obs.low.shape
        hidden = hidden.T.reshape(b, h, w)
        padded = F.pad(hidden[None], (1, 1, 1, 1), mode="replicate")[0]
        dx = (padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]) * .5
        dy = (padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]) * .5
        smooth = F.avg_pool2d(padded[None], 3, stride=1)[0]
        radiance = obs.low.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(.01)
        observed = obs.response.abs().sum(-1)
        observed = observed / observed.max().clamp_min(1e-7)
        guide_texture = obs.hsi_of(detail.square().mean(0, keepdim=True)).add(1e-6).sqrt().expand(b, -1, -1)
        values = torch.stack((obs.low / radiance, hidden / radiance, dx / radiance, dy / radiance,
                              (hidden - smooth) / radiance, guide_texture,
                              obs.wave[:, None, None].expand(-1, h, w),
                              observed[:, None, None].expand(-1, h, w)), dim=1).clamp(-12, 12)
        coefficient = self.amplitudes(values).tanh()
        amplitude = (.25 * radiance + dx.abs() + dy.abs() + (hidden - smooth).abs()).clamp_max(.30)
        coefficient = (coefficient * amplitude[:, None]).permute(2, 3, 1, 0).reshape(h * w, 12, b)
        return (basis @ coefficient) * (2 * self.amount.tanh())


class FIREInverse(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.base = build_model("t", "control")
        self.inverse = DetectorDemixing() if variant == "detector_demixing" else FactorizedPhase()

    def forward(self, obs):
        original = self.base(obs)
        if not obs.exact_box or not len(obs.guide):
            return original
        spectrum = spectral_frame(obs)
        hidden = subtract_visible(obs.low.permute(1, 2, 0).reshape(-1, len(obs.low)), spectrum)
        proposed = self.inverse(obs, hidden)
        hidden_detail = subtract_visible(proposed, spectrum)
        centered = hidden_detail - hidden_detail.mean(1, keepdim=True)
        return original + _from_blocks(centered.transpose(-1, -2), obs)


def build(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown inverse mechanism {variant}.")
    return FIREInverse(variant)
