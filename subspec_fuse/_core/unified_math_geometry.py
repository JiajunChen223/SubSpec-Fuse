"""Boundary and recurrence reconstructions using local sensor equations."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _sampling(obs):
    s = obs.scale
    center = (s - 1) / 2
    if obs.exact_box:
        weights = obs.low.new_full((s,), 1 / s)
        positions = torch.arange(s, device=weights.device, dtype=weights.dtype) - center
    else:
        weights = obs.hsi_kernel.to(obs.low)
        radius = len(weights) // 2
        positions = torch.arange(-radius, radius + 1, device=weights.device, dtype=weights.dtype)
        positions = positions + obs.phase - center
    return positions / s, weights


def _coordinates(axis):
    return torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)


def _patch_rows(obs):
    _, height, width = obs.low.shape
    unit = torch.arange(-1, 2, device=obs.low.device)
    offsets = _coordinates(unit)
    y, x = torch.meshgrid(torch.arange(height, device=unit.device),
                          torch.arange(width, device=unit.device), indexing="ij")
    cells = torch.stack((y.flatten(), x.flatten()), dim=-1)
    rows = cells[:, None, :] + offsets
    valid = ((rows >= 0) & (rows < unit.new_tensor((height, width)))).all(dim=-1)
    if not obs.exact_box:
        radius = len(obs.hsi_kernel) // 2
        centers = rows * obs.scale + obs.phase
        limit = unit.new_tensor((obs.h, obs.w))
        valid = valid & ((centers >= radius) & (centers < limit - radius)).all(dim=-1)
    values = F.unfold(obs.low[None], 3, padding=1)[0].T.reshape(len(cells), len(obs.low), 9)
    return cells, offsets, valid.to(obs.low), values.transpose(1, 2).contiguous()


def _hr_blocks(image, scale):
    bands, h, w = image.shape
    return image.reshape(bands, h // scale, scale, w // scale, scale).permute(1, 3, 0, 2, 4).reshape(
        (h // scale) * (w // scale), bands, scale**2
    )


def _from_blocks(values, obs):
    bands, height, width = obs.low.shape
    s = obs.scale
    return values.reshape(height, width, bands, s, s).permute(2, 0, 3, 1, 4).reshape(bands, obs.h, obs.w)


def _mix(obs, tiles, cell_gain, band_gain):
    anchor = obs.anchor()
    difference = tiles - _hr_blocks(anchor, obs.scale)
    update = _from_blocks(difference * cell_gain[:, None, None] * band_gain[None, :, None], obs)
    if obs.exact_box:
        return anchor + obs.detail(update)
    return anchor + update - 0.6 * obs.lift_hsi(obs.hsi_of(update))


class _SpectralGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
        nn.init.zeros_(self.mapping[-1].weight)
        nn.init.constant_(self.mapping[-1].bias, 0.7)

    def forward(self, obs):
        wavelength = obs.wave
        response_mass = obs.response.abs().sum(dim=-1)
        response_mass = response_mass / response_mass.amax().clamp_min(1e-7)
        coordinates = torch.stack((wavelength, wavelength.square(), response_mass), dim=-1)
        return self.mapping(coordinates)[:, 0].sigmoid()


def _boundary_stencils(obs, offsets):
    s = obs.scale
    positions, weights = _sampling(obs)
    angles = torch.arange(8, device=positions.device, dtype=positions.dtype) * (math.pi / 8)
    normals = torch.stack((angles.sin(), angles.cos()), dim=-1)
    displacements = positions.new_tensor((-0.42, -0.21, 0., 0.21, 0.42))
    thresholds = displacements.repeat(len(angles))
    normals = normals.repeat_interleave(len(displacements), dim=0)

    quadrature = _coordinates(positions.new_tensor((-0.25, 0.25))) / s
    pixels = _coordinates((torch.arange(s, device=positions.device, dtype=positions.dtype) - (s - 1) / 2) / s)
    center_nodes = pixels[:, None] + quadrature
    sensor_nodes = offsets[:, None, None] + _coordinates(positions)[None, :, None] + quadrature
    occupancy = ((sensor_nodes @ normals.T - thresholds) * (8 * s)).sigmoid().mean(dim=-2)
    sampled = torch.einsum("rnk,n->rk", occupancy, (weights[:, None] * weights).flatten())
    center = ((center_nodes @ normals.T - thresholds) * (8 * s)).sigmoid().mean(dim=-2)
    return sampled, center.T


class BoundaryBase(nn.Module):
    """Project half-plane occupancies through the sensors and estimate two local spectra."""

    def __init__(self, control=False):
        super().__init__()
        self.control = control
        self.spectral_gate = _SpectralGate()
        self.log_temperature = nn.Parameter(torch.tensor(-2.3))
        self.guide_weight = nn.Parameter(torch.tensor(0.))
        self.log_ridge = nn.Parameter(torch.tensor(-5.3))

    def forward(self, obs):
        _, offsets, valid, spectra = _patch_rows(obs)
        sampled, center = _boundary_stencils(obs, offsets)
        count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
        mean = (valid[:, None] @ spectra).squeeze(1) / count
        sampled_mean = valid @ sampled / count
        centered_samples = (sampled[None] - sampled_mean[:, None]) * valid[:, :, None]
        centered_spectra = (spectra - mean[:, None]) * valid[:, :, None]
        variance = centered_samples.square().sum(dim=1)
        covariance = centered_samples.transpose(-1, -2) @ centered_spectra
        ridge = self.log_ridge.exp().clamp(1e-4, 0.2)
        contrast = covariance / (variance[..., None] + ridge)
        energy = centered_spectra.square().sum(dim=(-1, -2), keepdim=False)
        benefit = (2 * contrast * covariance - contrast.square() * variance[..., None]).sum(dim=-1)
        score = benefit / energy[:, None].clamp_min(1e-7)
        if len(obs.guide):
            guide = _hr_blocks(obs.guide, obs.scale)
            guide = guide - guide.mean(dim=-1, keepdim=True)
            guide_stencil = center - center.mean(dim=-1, keepdim=True)
            guide_contrast = contrast @ obs.response
            guide_cross = guide @ guide_stencil.T
            guide_benefit = 2 * (guide_cross.transpose(-1, -2) * guide_contrast).sum(dim=-1)
            guide_benefit = guide_benefit - guide_contrast.square().sum(dim=-1) * guide_stencil.square().sum(dim=-1)
            guide_score = guide_benefit / guide.square().sum(dim=(-1, -2))[:, None].clamp_min(1e-7)
            score = score + self.guide_weight.sigmoid() * guide_score.clamp(-2, 1)

        if self.control:
            score = score[:, 2::5]
            sampled_mean = sampled_mean[:, 2::5]
            contrast = contrast[:, 2::5]
            center = center[2::5]
        probability = (score / self.log_temperature.exp().clamp(0.02, 1)).softmax(dim=-1)
        weighted_contrast = (probability[..., None] * contrast).transpose(-1, -2)
        center_spectrum = mean - (weighted_contrast @ sampled_mean[..., None]).squeeze(-1)
        estimate = center_spectrum[..., None] + weighted_contrast @ center
        support = (count[:, 0] / 9).square()
        agreement = (probability * score.clamp(0, 1)).sum(dim=-1)
        return _mix(obs, estimate, support * agreement, self.spectral_gate(obs))


def _fourier_basis(coordinates):
    frequencies = coordinates.new_tensor(((1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)))
    phase = (2 * math.pi / 3) * coordinates @ frequencies.T
    return torch.cat((torch.ones_like(phase[..., :1]), phase.cos(), phase.sin()), dim=-1)


def _sampling_design(obs, offsets, phases):
    positions, weights = _sampling(obs)
    node_weight = (weights[:, None] * weights).flatten()
    nodes = offsets[None, :, None, :] + _coordinates(positions)[None, None] - phases[:, None, None]
    return torch.einsum("prnd,n->prd", _fourier_basis(nodes), node_weight)


def _sources(cells, height, width):
    options = cells.new_tensor([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3) if dy or dx])
    distant = cells.new_tensor(((0, 4), (0, -4), (4, 0), (-4, 0), (3, 3), (3, -3), (-3, 3), (-3, -3)))
    targets = cells[:, None] + torch.cat((options, distant))
    valid = ((targets >= 0) & (targets < cells.new_tensor((height, width)))).all(dim=-1)
    index = targets[..., 0].clamp(0, height - 1) * width + targets[..., 1].clamp(0, width - 1)
    return index, valid


def _match_descriptors(obs, phases, cells, offsets):
    _, height, width = obs.low.shape
    if len(obs.guide):
        image = obs.guide
        spacing = obs.scale
        center = (spacing - 1) / 2
        # Suppress individual HR pixel noise while keeping phase cues across a footprint.
        image = F.avg_pool2d(F.pad(image[None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[0]
    else:
        # Single-image SR has no independent registration guide. Use smooth LR spectral summaries.
        groups = min(4, len(obs.low))
        bounds = [index * len(obs.low) // groups for index in range(groups + 1)]
        image = torch.stack([obs.low[left:right].mean(dim=0) for left, right in zip(bounds, bounds[1:])])
        spacing, center = 1, 0
    deviation = image.flatten(1).std(dim=-1, unbiased=False).clamp_min(1e-4)
    image = image / deviation[:, None, None]
    positions = (cells[None, :, None] + offsets[None, None] + phases[:, None, None]) * spacing + center
    normalization = positions.new_tensor(image.shape[-2:])
    grid = ((2 * positions + 1) / normalization - 1).flip(-1)
    sampled = F.grid_sample(image[None].expand(len(phases), -1, -1, -1), grid,
                            mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.permute(0, 2, 1, 3).reshape(len(phases), height * width, -1).contiguous()


@torch.no_grad()
def _find_matches(obs, phases, cells, offsets, valid):
    _, height, width = obs.low.shape
    candidates, in_frame = _sources(cells, height, width)
    views = _match_descriptors(obs, phases, cells, offsets)
    reference = views[0]
    distance = reference.new_full(candidates.shape, float("inf"))
    best_phase = torch.zeros_like(candidates)
    for index, view in enumerate(views):
        differences = view[candidates] - reference[:, None]
        error = differences.square().mean(dim=-1) + 0.015 * phases[index].square().sum()
        improve = error < distance
        best_phase = torch.where(improve, index, best_phase)
        distance = torch.minimum(error, distance)
    supported = in_frame & (valid.sum(dim=-1)[candidates] >= 4)
    best_error, selection = distance.masked_fill(~supported, float("inf")).topk(8, dim=-1, largest=False)
    return candidates.gather(1, selection), best_phase.gather(1, selection), best_error


def _phase_information(design):
    baseline = design[0]
    projector = torch.linalg.pinv(baseline, rtol=1e-5) @ baseline
    unseen = design - design @ projector
    gram = unseen.transpose(-1, -2) @ unseen
    flat = gram.flatten(1)
    leverage = gram.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    normalized = F.normalize(flat, dim=-1, eps=1e-6)
    return leverage, normalized @ normalized.T


class RepetitionBase(nn.Module):
    """Reconstruct local Fourier coefficients from registered LR measurements of repeats."""

    def __init__(self, control=False):
        super().__init__()
        self.control = control
        self.spectral_gate = _SpectralGate()
        self.log_temperature = nn.Parameter(torch.tensor(-1.6))
        self.log_ridge = nn.Parameter(torch.tensor(-3.4))
        self.match_gain = nn.Parameter(torch.tensor(0.))

    def forward(self, obs):
        cells, offsets, valid, spectra = _patch_rows(obs)
        shifts = obs.low.new_tensor(((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0),
                                      (-1, -1), (-1, 1), (1, -1), (1, 1))) / 3
        design = _sampling_design(obs, offsets, shifts)
        sources, phases, error = _find_matches(obs, shifts, cells, offsets, valid)
        temperature = self.log_temperature.exp().clamp(0.025, 2.)
        available = error.isfinite()
        affinity = torch.exp(-error.masked_fill(~available, 0) / temperature) * available
        if self.control:
            # Preserve the appearance shortlist and treat each source as an aligned repeat.
            source_design = design[0].expand(*phases.shape, -1, -1)
            priority = affinity
        else:
            source_design = design[phases]
            leverage, overlap = _phase_information(design)
            redundancy = (overlap[phases[..., None], phases[:, None]] * affinity[:, None]).sum(dim=-1)
            phase_value = leverage[phases] / leverage.max().clamp_min(1e-6)
            priority = affinity * (0.25 + 0.75 * phase_value) / (1 + 0.35 * redundancy)
        weights = 2 * self.match_gain.sigmoid() * priority / priority.sum(dim=-1, keepdim=True).clamp_min(1)
        observed = valid[..., None] * design[0]
        system = observed.transpose(-1, -2) @ observed
        rhs = observed.transpose(-1, -2) @ spectra
        source_valid = valid[sources] * weights[..., None]
        kernels = source_design * source_valid[..., None]
        system = system + torch.einsum("pkri,pkrj->pij", source_design, kernels)
        rhs = rhs + torch.einsum("pkri,pkrb->pib", kernels, spectra[sources])
        ridge = self.log_ridge.exp().clamp(0.005, 0.5)
        penalties = obs.low.new_tensor((0.05, 1, 1, 2, 2, 5, 5, 1, 1, 2, 2, 5, 5))
        system = system + ridge * penalties.diag()
        # Empty input patches solve to zero and are suppressed by the support gate.
        coefficients = torch.linalg.solve_ex(system, rhs)[0]
        s = obs.scale
        unit = (torch.arange(s, device=obs.low.device, dtype=obs.low.dtype) - (s - 1) / 2) / s
        estimate = coefficients.transpose(-1, -2) @ _fourier_basis(_coordinates(unit)).T
        support = (valid.sum(dim=-1) / 9).square()
        evidence = weights.sum(dim=-1).clamp_max(1)
        return _mix(obs, estimate, support * evidence, self.spectral_gate(obs))
