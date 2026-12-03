"""Reference tiling and blending for reduced-resolution inference."""
import torch

from ._core.unified_math_observation import Observation


def tile_starts(length, size, overlap):
    if length <= size:
        return [0]
    return [*range(0, length - size, size - overlap), length - size]


@torch.inference_mode()
def predict_tiled(model, obs, device, *, size=24, overlap=6, halo=5):
    """Box-aligned overlapping cores with a constant blend weight per LR footprint."""
    H, W = obs.low.shape[-2:]
    s = obs.scale
    output = torch.zeros((len(obs.low), H*s, W*s), dtype=torch.float32)
    mass = torch.zeros((H*s, W*s), dtype=torch.float32)
    response, wave = obs.response.to(device), obs.wave.to(device)
    kernel = None if obs.hsi_kernel is None else obs.hsi_kernel.to(device)
    for y in tile_starts(H, size, overlap):
        for x in tile_starts(W, size, overlap):
            y1, x1 = min(y+size, H), min(x+size, W)
            if obs.boundary == "circular":
                ya, yb, xa, xb = y-halo, y1+halo, x-halo, x1+halo
                low_y, low_x = torch.arange(ya, yb) % H, torch.arange(xa, xb) % W
                hr_y, hr_x = torch.arange(ya*s, yb*s) % (H*s), torch.arange(xa*s, xb*s) % (W*s)
                low = obs.low.index_select(1, low_y).index_select(2, low_x)
                guide = obs.guide.index_select(1, hr_y).index_select(2, hr_x)
            else:
                ya, yb, xa, xb = max(0, y-halo), min(H, y1+halo), max(0, x-halo), min(W, x1+halo)
                low = obs.low[:, ya:yb, xa:xb]
                guide = obs.guide[:, ya*s:yb*s, xa*s:xb*s]
            patch = Observation(low.to(device), guide.to(device), response, s,
                                hsi_kernel=kernel, phase=obs.phase,
                                boundary=obs.boundary, wave=wave)
            region = predict(model, patch)[:, (y-ya)*s:(y1-ya)*s, (x-xa)*s:(x1-xa)*s]
            wy = torch.hann_window(y1-y, periodic=False).clamp_min(.1)
            wx = torch.hann_window(x1-x, periodic=False).clamp_min(.1)
            weight = (wy[:, None] * wx[None, :]).repeat_interleave(s, 0).repeat_interleave(s, 1)
            area = (..., slice(y*s, y1*s), slice(x*s, x1*s))
            output[area] += region.cpu() * weight
            mass[area] += weight
    if (mass <= 0).any():
        raise RuntimeError("Tiled inference left uncovered pixels.")
    output /= mass
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite tiled output.")
    return output



@torch.inference_mode()
def raw_tiled(model, obs, device, size=24, overlap=6, halo=5):
    """RR-only tiling with the same footprint weights as the first campaign."""
    height, width = obs.low.shape[-2:]
    scale = obs.scale
    result = torch.zeros((len(obs.low), obs.h, obs.w))
    mass = torch.zeros((obs.h, obs.w))
    response, wave = obs.response.to(device), obs.wave.to(device)
    for y in tile_starts(height, size, overlap):
        for x in tile_starts(width, size, overlap):
            y1, x1 = min(y+size, height), min(x+size, width)
            ya, yb = max(0, y-halo), min(height, y1+halo)
            xa, xb = max(0, x-halo), min(width, x1+halo)
            patch = Observation(obs.low[:, ya:yb, xa:xb].to(device),
                                obs.guide[:, ya*scale:yb*scale, xa*scale:xb*scale].to(device),
                                response, scale, wave=wave)
            region = model(patch)[:, (y-ya)*scale:(y1-ya)*scale,
                                  (x-xa)*scale:(x1-xa)*scale].cpu()
            wy = torch.hann_window(y1-y, periodic=False).clamp_min(.1)
            wx = torch.hann_window(x1-x, periodic=False).clamp_min(.1)
            weight = (wy[:, None]*wx[None]).repeat_interleave(scale, 0).repeat_interleave(scale, 1)
            area = (..., slice(y*scale, y1*scale), slice(x*scale, x1*scale))
            result[area] += region * weight
            mass[area] += weight
    result /= mass
    if not torch.isfinite(result).all():
        raise RuntimeError("Invalid tiled RR candidate output.")
    return result
