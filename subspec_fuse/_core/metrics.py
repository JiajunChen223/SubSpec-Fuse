"""Reference-based evaluation retained from the registered evaluator."""
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter


COLUMNS = ("MPSNR_dB", "MSSIM_Wang", "SAM_degrees", "ERGAS", "RMSE")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scene_scores(ref, pred, scale, mask):
    """Matched full-grid scores. SSIM is independent across spectral bands."""
    require(ref.shape == pred.shape and np.isfinite(pred).all() and not np.iscomplexobj(pred),
            "prediction must be a finite real HWC array on the exact scoring grid")
    eps = 1e-8
    ref = np.asarray(ref, dtype=np.float64)
    valid = np.linalg.norm(ref, axis=-1) > eps
    if mask is not None:
        valid &= mask
    centers = binary_erosion(valid, structure=np.ones((11, 11), dtype=bool))
    require(centers.any(), "empty valid SSIM footprint")
    clipped = np.clip(np.asarray(pred, dtype=np.float64), 0.0, 1.0)
    x, y = ref[valid], clipped[valid]
    err = np.mean((y - x)**2, axis=0)
    norms = np.linalg.norm(y, axis=-1)
    nonzero = norms > eps
    angles = np.full(len(x), 90.0)
    cosine = np.sum(x[nonzero] * y[nonzero], axis=-1) / (np.linalg.norm(x[nonzero], axis=-1) * norms[nonzero])
    angles[nonzero] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    ssim_sum = 0.0
    gauss = {"sigma": (1.5, 1.5, 0.0), "truncate": 5.0/1.5, "mode": "reflect"}
    for begin in range(0, ref.shape[-1], 8):
        a, b = ref[..., begin:begin+8], clipped[..., begin:begin+8]
        u, v = gaussian_filter(a, **gauss), gaussian_filter(b, **gauss)
        va = np.maximum(gaussian_filter(a*a, **gauss) - u*u, 0.0)
        vb = np.maximum(gaussian_filter(b*b, **gauss) - v*v, 0.0)
        cov = gaussian_filter(a*b, **gauss) - u*v
        ssim = ((2*u*v + .01**2) * (2*cov + .03**2)) / np.maximum(
            (u*u + v*v + .01**2) * (va + vb + .03**2), 1e-18)
        ssim_sum += float(ssim[centers].sum())
    scores = (
        float((-10*np.log10(np.maximum(err, 1e-12))).mean()),
        ssim_sum / (int(centers.sum()) * ref.shape[-1]),
        float(angles.mean()),
        float(100/scale * np.sqrt(np.mean(err / np.maximum(np.abs(x.mean(0)), eps)**2))),
        float(np.sqrt(err.mean())),
    )
    return {"metrics": dict(zip(COLUMNS, scores)), "valid_pixels": int(valid.sum()),
            "ssim_centers": int(centers.sum()),
            "clipped_fraction": float(np.mean((pred[valid] < 0) | (pred[valid] > 1)))}
