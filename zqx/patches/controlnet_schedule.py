"""Sigma schedule (and an optional per-token norm cap) for model-patch ControlNets.

Core ZImageFunControlnet / QwenImageDiffsynthControlnet (comfy_extras/nodes_model_patch.py) register patch objects
in model_options["transformer_options"]["patches"]:
  * ZImageControlPatch  -> the SAME object in "noise_refiner" and "double_block" (Z-Image Fun ControlNet Union);
  * DiffSynthCnetPatch  -> "double_block" (Qwen-Image DiffSynth ControlNets).
Both add `control * self.strength` into kwargs["img"] in place (ZImageControlPatch pops "img" from the returned
dict; the Z-Image noise_refiner caller then keeps its tensor, the double_block caller writes back only what is
returned) and skip the call outside their own sigma_range (in_sigma_range, ComfyUI >= v0.38 start/end_percent).

The wrapper keeps all of that and changes only the injected delta:
    delta = img_after - img_before            (= strength * control, linear in the patch's own strength)
    delta *= f(sigma)                         f: strength_start at sigma >= sigma_hi, linear to strength_end at <= sigma_lo
    norm cap (cap > 0): per token, if |delta_t| > cap * |img_before_t|, delta_t *= cap * |img_before_t| / |delta_t|
    img = img_before + delta                  (written back in place, so every caller convention is preserved)
f = 1 and cap = 0 call the patch unchanged; f = 0 skips the patch for that forward (sigma is constant within a
forward, the same as the patch's own out-of-range skip).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from ..core.schedule import linear_sigma_ramp, sigma_from_transformer_options

SUPPORTED = ("ZImageControlPatch", "DiffSynthCnetPatch")
LISTS = ("noise_refiner", "double_block")


def _is_core_patch(p, names=SUPPORTED) -> bool:
    t = type(p)
    return t.__name__ in names and t.__module__.endswith("nodes_model_patch")


class ScheduledControlPatch:
    def __init__(self, inner, strength_start: float, strength_end: float, sigma_hi: float, sigma_lo: float,
                 norm_cap: float):
        if sigma_hi < sigma_lo:
            raise ValueError("sigma_hi must be >= sigma_lo")
        if norm_cap < 0:
            raise ValueError("norm_cap must be >= 0")
        self.inner = inner
        self.s0, self.s1, self.hi, self.lo = float(strength_start), float(strength_end), float(sigma_hi), float(sigma_lo)
        self.cap = float(norm_cap)
        self.log: List[Tuple[float, float]] = []      # (sigma, factor) of calls that ran; for tests
        self.log_enabled = False
        self.capped_tokens = 0

    def factor(self, sigma: float) -> float:
        return linear_sigma_ramp(sigma, self.hi, self.lo, self.s0, self.s1)

    def __call__(self, kwargs):
        sigma = sigma_from_transformer_options(kwargs["transformer_options"])
        f = self.factor(sigma)
        if self.log_enabled:
            self.log.append((sigma, f))
        if f == 1.0 and self.cap == 0.0:
            return self.inner(kwargs)
        if f == 0.0:
            return kwargs
        img = kwargs["img"]
        before = img.clone()
        out = self.inner(kwargs)
        delta = (img - before) * f
        if self.cap > 0.0:
            dn = delta.float().norm(dim=-1, keepdim=True)
            lim = self.cap * before.float().norm(dim=-1, keepdim=True)
            over = dn > lim
            if bool(over.any()):
                scale = torch.where(over, lim / dn.clamp_min(torch.finfo(torch.float32).tiny), torch.ones_like(dn))
                delta = delta * scale.to(delta.dtype)
                self.capped_tokens += int(over.sum())
        img.copy_(before + delta)
        return out

    # ComfyUI calls these on patch objects (model_patches_to / model_patches_models / cleanup)
    def to(self, device_or_dtype):
        r = self.inner.to(device_or_dtype) if hasattr(self.inner, "to") else self.inner
        self.inner = r
        return self

    def models(self):
        return self.inner.models() if hasattr(self.inner, "models") else []

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def install(model_patcher, strength_start: float, strength_end: float, sigma_hi: float, sigma_lo: float,
            norm_cap: float):
    """Clone and wrap every supported ControlNet patch object.  Returns (patcher, report dict)."""
    m = model_patcher.clone()
    to = m.model_options.setdefault("transformer_options", {})
    patches = to.get("patches", {})
    dit = to.get("patches_replace", {}).get("dit", {})
    if any(type(p).__name__ == "QwenImage21FunControlBlockPatch" for p in dit.values()):
        raise ValueError("ZQX ControlNet Schedule: a QwenImage21 Fun ControlNet (block-replace patch on the QwenImage21 "
                         "model) is present; that model is not supported by this pack.")
    wrapped: Dict[int, ScheduledControlPatch] = {}
    counts: Dict[str, int] = {}
    already = 0
    for name in LISTS:
        lst = patches.get(name, [])
        for i, p in enumerate(lst):
            if isinstance(p, ScheduledControlPatch):
                already += 1
                continue
            if not _is_core_patch(p):
                continue
            w = wrapped.get(id(p))
            if w is None:
                w = ScheduledControlPatch(p, strength_start, strength_end, sigma_hi, sigma_lo, norm_cap)
                wrapped[id(p)] = w
                counts[type(p).__name__] = counts.get(type(p).__name__, 0) + 1
            lst[i] = w
    if not wrapped:
        raise ValueError("ZQX ControlNet Schedule: no supported model-patch ControlNet found on this model (expected "
                         "core ZImageFunControlnet / QwenImageDiffsynthControlnet: ZImageControlPatch or "
                         "DiffSynthCnetPatch in transformer_options['patches']"
                         + (f"; {already} patch(es) are already scheduled" if already else "") + ").")
    return m, {"wrapped": counts, "already_scheduled": already, "patches": list(wrapped.values())}
