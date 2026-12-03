"""Composable RR variants of the archived shared SNT + FIRE + RCDD method."""

from dataclasses import dataclass

import torch
from torch import nn

from .dual_snt_en_next_geometry import build_model
from .fire_demix_variants import VariantDemixing
from .fire_strong_inverse import spectral_frame, subtract_visible
from .snt_fire_rcdd_slim_fire import fire_extra
from .snt_fire_rcdd_slim_rcdd import SlimRCDD
from .snt_fire_rcdd_slim_snt import snt_fields
from .unified_second_gram import _center, _from_blocks


@dataclass(frozen=True)
class Variant:
    snt: str = "exact"
    fire: str = "exact"
    rcdd: str = "exact"
    transfer: str = "full"
    independent_fire_regression: bool = False


ARCHIVED = Variant("original", "original", "original")
EXACT = Variant()

SNT = {f"S{i}": Variant(snt=f"S{i}") for i in range(1, 10)}
FIRE = {f"F{i}": Variant(fire=f"F{i}") for i in range(1, 10)}
RCDD = {f"R{i}": Variant(rcdd=f"R{i}") for i in range(1, 13)}
CONTROLS = {
    "no_snt_transfer": Variant(transfer="off"),
    "no_fire": Variant(fire="off"),
    "no_rcdd": Variant(rcdd="remove"),
    "no_direction": Variant(fire="no_direction"),
    "no_residual": Variant(rcdd="no_residual"),
    "fixed_no_residual": Variant(rcdd="fixed_no_residual"),
    "linear_no_residual": Variant(rcdd="linear_no_residual"),
    "S6_isolated": Variant(snt="S6", independent_fire_regression=True),
    "S7_isolated": Variant(snt="S7", independent_fire_regression=True),
    "axial_no_occupancy": Variant(fire="axial_no_occupancy"),
}
VARIANTS = {"archived": ARCHIVED, "equivalent": EXACT, **SNT, **FIRE, **RCDD, **CONTROLS}
FIRST = ("S6", "S7", "F3", "F4", "F5", "F8", "R5", "R6", "R7", "R10")
EQUIVALENT_COMPONENTS = ("S1", "S2", "S3", "S4", "S5", "F1", "F2", "R1", "R2")


class SlimReconstruction(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.base = build_model("t", "control")
        if variant.rcdd == "original":
            self.inverse = VariantDemixing("radiance_constrained")
        elif variant.rcdd == "remove":
            self.inverse = None
        else:
            self.inverse = SlimRCDD(variant.rcdd)

    def set_residual_stage(self, enabled):
        if isinstance(self.inverse, SlimRCDD):
            self.inverse.enable_residual = enabled
            gain = self.inverse.variant_gain
            if isinstance(gain, nn.Parameter):
                gain.requires_grad_(enabled)
        elif self.inverse is not None and not enabled:
            raise ValueError("Two-stage training uses the equivalent slim inverse.")

    def forward(self, obs):
        variant = self.variant
        if variant == ARCHIVED:
            original = self.base(obs)
        else:
            fields = snt_fields(obs, self.base, variant.snt)
            anchor, _, spectral, guide, _, regression, aligned = fields
            if not len(obs.guide):
                return _from_blocks(anchor.expand(-1, obs.scale**2, -1).transpose(-1, -2), obs)
            fire_regression = regression
            if variant.independent_fire_regression:
                fire_regression = snt_fields(obs, self.base, "exact")[5]
            repair = fire_extra(obs, spectral, fire_regression, aligned, variant.fire)
            transfer = 0.0 if variant.transfer == "off" else 2 * self.base.aligned_gain.sigmoid() * aligned
            original = _from_blocks((anchor + _center(guide @ spectral.T + transfer + repair)).transpose(-1, -2), obs)

        if not obs.exact_box or not len(obs.guide) or self.inverse is None:
            return original
        # With a normally scaled SRF the range masks in both branches agree.
        reuse = variant.snt in {"S4", "exact", "S6", "S7", "S8", "S9"}
        frame = spectral if reuse else spectral_frame(obs)
        hidden = subtract_visible(obs.low.permute(1, 2, 0).reshape(-1, len(obs.low)), frame)
        increment = _center(subtract_visible(self.inverse(obs, hidden), frame))
        return original + _from_blocks(increment.transpose(-1, -2), obs)


def build(arm):
    return SlimReconstruction(VARIANTS[arm])


def load_compatible(model, source, *, initializing=False):
    """Copy all common weights and refuse unintended missing or mismatched keys."""
    destination = model.state_dict()
    variant = model.variant
    allowed_router_change = variant.rcdd in {
        "R5", "R6", "R7", "R8", "R9", "fixed_no_residual", "linear_no_residual",
    }
    loaded = {}
    for name, value in destination.items():
        if name in source and value.shape == source[name].shape:
            loaded[name] = source[name]
        elif initializing and name.startswith("inverse."):
            continue
        elif allowed_router_change and name.startswith("inverse.router."):
            continue
        else:
            raise ValueError(f"Unexpected missing or differently shaped source weight {name}.")
    for name in source.keys() - destination.keys():
        if variant.rcdd == "remove" and name.startswith("inverse."):
            continue
        if allowed_router_change and name.startswith("inverse.router."):
            continue
        raise ValueError(f"Unexpected source weight {name}.")
    model.load_state_dict(loaded, strict=False)
    return sorted(loaded)
