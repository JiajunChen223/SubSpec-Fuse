"""Layout transforms on complete detector footprints."""


def _hr_blocks(image, scale):
    bands, h, w = image.shape
    return image.reshape(bands, h // scale, scale, w // scale, scale).permute(1, 3, 0, 2, 4).reshape(
        (h // scale) * (w // scale), bands, scale**2
    )


def _from_blocks(values, obs):
    bands, height, width = obs.low.shape
    s = obs.scale
    return values.reshape(height, width, bands, s, s).permute(2, 0, 3, 1, 4).reshape(bands, obs.h, obs.w)


def _center(values):
    return values - values.mean(dim=-2, keepdim=True)
