"""Public model and observation interfaces for SubSpec-Fuse."""
from collections.abc import Mapping

import torch

from ._core.snt_fire_rcdd_slim import SlimReconstruction, Variant
from ._core.unified_math_observation import Observation, from_reference

TASKS = ("pan", "rgb", "msi")


def build_model(checkpoint=None, *, device="cpu"):
    """Build the shared paper configuration and optionally load its frozen weights."""
    model = SlimReconstruction(Variant(snt="exact", fire="F3", rcdd="R5")).to(device)
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError("Expected a state dict or an archived shared checkpoint.")
        state = payload["models"]["shared"] if "models" in payload else payload.get("weights", payload)
        model.load_state_dict(state, strict=True)
    model.set_residual_stage(True)
    return model.eval()


def simulated_observation(reference, task, rgb_response=None, *, jitter=0.0):
    """Generate the aligned ×4 simulation with an explicit RGB response for RGB."""
    if task not in TASKS:
        raise ValueError(f"Unknown guidance task: {task!r}")
    if reference.ndim != 3 or min(reference.shape[-2:]) < 4 or any(
        n % 4 for n in reference.shape[-2:]
    ):
        raise ValueError("Expected a CHW reference cube on a grid divisible by four.")
    if task != "rgb":
        return from_reference(reference, 4, task, jitter)
    if rgb_response is None or rgb_response.shape != (len(reference), 3):
        raise ValueError("RGB simulation needs an explicit [bands, 3] response.")
    response = rgb_response.to(reference)
    if not torch.isfinite(response).all():
        raise ValueError("Nonfinite RGB response.")
    low = torch.nn.functional.avg_pool2d(reference[None], 4)[0]
    guide = torch.einsum("bm,bhw->mhw", response, reference)
    return Observation(low, guide, response, 4)


@torch.inference_mode()
def reconstruct(model, low, guide, response):
    """Fuse aligned CHW observations using the registered tiled reconstruction."""
    from .inference import raw_tiled
    for name, value in (("low", low), ("guide", guide), ("response", response)):
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite floating-point values.")
    if guide.ndim != 3 or guide.shape[0] not in (1, 3, 4):
        raise ValueError("Expected CHW PAN, RGB or four-channel MSI.")
    obs = Observation(low.float().cpu(), guide.float().cpu(), response.float().cpu(), 4)
    device = next(model.parameters()).device
    return obs.reconcile(raw_tiled(model.eval(), obs, device))
