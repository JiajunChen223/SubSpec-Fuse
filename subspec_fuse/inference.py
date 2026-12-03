"""Reference tiling and blending for reduced-resolution inference."""
import torch

from .observation import Observation


def tile_starts(length, size, overlap):
    if length <= size:
        return [0]
    return [*range(0, length - size, size - overlap), length - size]


@torch.inference_mode()
def raw_tiled(model, obs, device, size=24, overlap=6, halo=5):
    """RR-only tiling with the same footprint weights as the first campaign."""
    height, width = obs.low.shape[-2:]
    scale = obs.scale
    result = torch.zeros((len(obs.low), obs.h, obs.w))
    mass = torch.zeros((obs.h, obs.w))
    response = obs.response.to(device)
    for y in tile_starts(height, size, overlap):
        for x in tile_starts(width, size, overlap):
            y1, x1 = min(y+size, height), min(x+size, width)
            ya, yb = max(0, y-halo), min(height, y1+halo)
            xa, xb = max(0, x-halo), min(width, x1+halo)
            patch = Observation(obs.low[:, ya:yb, xa:xb].to(device),
                                obs.guide[:, ya*scale:yb*scale, xa*scale:xb*scale].to(device),
                                response, scale)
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
