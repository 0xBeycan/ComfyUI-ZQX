"""Offline multi-LoRA merges that write a standard LoRA file (ComfyUI glue around zqx.core.lora_merge).

All math happens in the LoRAs' own module space (lora_arith.lora_to_slice_space): Z-Image's to_q / to_k / to_v
stay three modules even though ComfyUI fuses them into attention.qkv, so nothing is ever projected across the
q / k / v outputs of a fused matrix.  Only for writing are the slices embedded into the fused weight (exact
zero padding + rank concatenation, lora_arith.slices_to_model_space) and saved with save_lora_file
(strength / alpha folded into the up factor, alpha = rank).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..core.lora_io import LoraFactors, concat_factors
from ..core.lora_merge import SSRUnit, np_lora_module
from ..core.lora_surgery import scale_factors
from .lora_arith import lora_to_slice_space, slice_name, slices_to_model_space


def _load_slices(model_patcher, name, sd):
    f, via, un = lora_to_slice_space(model_patcher, sd)
    if un:
        raise ValueError(f"ZQX: {name}: unmapped LoRA modules (refusing to drop them): {un[:10]}")
    return f, via


def parse_skip(spec: str) -> List[str]:
    return [t.strip() for t in (spec or "").split(",") if t.strip()]


# ---------------------------------------------------------------------------------------------
# NP-LoRA
# ---------------------------------------------------------------------------------------------
def np_lora_merge(model_patcher, character, realism: Sequence[Tuple[str, dict, float]], mu_char: float,
                  mu_real: float, energy: float, skip_modules: str):
    """character = (name, state_dict, strength); realism = [(name, state_dict, strength)].
    Returns (model-key-space factors, per-slice info, number of modules mapped via normalised names)."""
    if not realism:
        raise ValueError("ZQX NP-LoRA Merge: select at least one realism LoRA")
    cname, csd, cs = character
    fc, via = _load_slices(model_patcher, cname, csd)
    n_via = len(via)
    reals = []
    for name, sd, s in realism:
        fr, via = _load_slices(model_patcher, name, sd)
        n_via += len(via)
        reals.append((float(s), fr))
    skips = parse_skip(skip_modules)
    keys = set(fc)
    for _, fr in reals:
        keys |= set(fr)
    out: Dict = {}
    info: Dict[str, dict] = {}
    for k in sorted(keys, key=slice_name):
        c = scale_factors(fc[k], float(cs)) if k in fc else None
        parts = [(s, fr[k]) for s, fr in reals if k in fr]
        r = concat_factors(parts) if parts else None
        name = slice_name(k)
        if r is None:
            out[k], info[name] = c, {"path": "character only"}
        elif c is None:
            out[k], info[name] = r, {"path": "realism only"}
        elif any(t in k[0] for t in skips):
            out[k] = concat_factors([(1.0, r), (1.0, c)])
            info[name] = {"path": "skipped (copied)", "rank_out": out[k].rank}
        else:
            out[k], i = np_lora_module(c, r, mu_char, mu_real, energy)
            i["path"] = "np"
            info[name] = i
    return slices_to_model_space(out, model_patcher), info, n_via


# ---------------------------------------------------------------------------------------------
# SSR-Merge
# ---------------------------------------------------------------------------------------------
MODULE_FILTERS = ["all", "attn", "mlp"]


def ssr_merge(model_patcher, items: Sequence[Tuple[str, dict, float, list]], latent: dict, calib_sigma: float,
              ridge_eps: float, module_filter: str = "all", seed: int = 0):
    """items = [(name, state_dict, strength, conditioning)].

    Calibration: for each LoRA k, ONE model forward at calib_sigma (an Euler step over sigmas [calib_sigma, 0] at
    CFG 1, so only the cond pass runs) with only LoRA k active (bypass engine active-rows override; rows that were
    already on the incoming model stay active) and LoRA k's conditioning.  The bypass capture hook streams every
    module input into the router statistics (no activations are stored).
    Returns (model-key-space factors, per-slice info, forwards per task).
    """
    import comfy.sample
    import comfy.samplers
    from ..adapters import get_adapter
    from .bypass_lora import BypassRow, install_bypass_rows
    from .runtime_lora import load_lora_patches

    if module_filter not in MODULE_FILTERS:
        raise ValueError(f"module_filter must be one of {MODULE_FILTERS}")
    if not items:
        raise ValueError("ZQX SSR-Merge: select at least one LoRA")
    if not (0.0 < calib_sigma <= 1.0):
        raise ValueError("calib_sigma must be in (0, 1]")
    ad = get_adapter(model_patcher)
    per_task = []
    for name, sd, s, _ in items:
        f, _ = _load_slices(model_patcher, name, sd)
        per_task.append({k: scale_factors(v, float(s)) for k, v in f.items()})
    keys = set()
    for f in per_task:
        keys |= set(f)
    units: Dict = {}
    plain: Dict = {}
    for k in sorted(keys, key=slice_name):
        parts = [(t, per_task[t][k]) for t in range(len(per_task)) if k in per_task[t]]
        if module_filter != "all" and ad.module_family(k[0]) != module_filter:
            plain[k] = parts[0][1].folded(torch.float32) if len(parts) == 1 else concat_factors([(1.0, f) for _, f in parts])
        else:
            units[k] = SSRUnit(parts)
    routed = {k: u for k, u in units.items() if not u.passthrough}
    forwards = [0] * len(items)
    if routed:
        rows = []
        for name, sd, s, _ in items:
            pk, _ = load_lora_patches(model_patcher, sd)
            rows.append(BypassRow.make(name, pk, lambda sigma, v=float(s): v))
        m, eng = install_bypass_rows(model_patcher, rows)
        upstream = {r.uid for r in eng.registry[: len(eng.registry) - len(rows)]}
        by_path: Dict[str, List[SSRUnit]] = {}
        for (mkey, _), u in routed.items():
            by_path.setdefault(mkey[: -len(".weight")], []).append(u)
        samples = comfy.sample.fix_empty_latent_channels(m, latent["samples"], latent.get("downscale_ratio_spacial", None),
                                                         latent.get("downscale_ratio_temporal", None))
        if samples.shape[0] != 1:
            raise ValueError("ZQX SSR-Merge: the calibration latent must have batch size 1")
        noise = comfy.sample.prepare_noise(samples, seed)
        sigmas = torch.tensor([float(calib_sigma), 0.0], dtype=torch.float32)
        sampler = comfy.samplers.ksampler("euler")
        for t, (name, _, _, cond) in enumerate(items):
            if cond is None:
                raise ValueError(f"ZQX SSR-Merge: {name} has no calibration conditioning")

            def rec(path, x, t=t):
                for u in by_path.get(path, ()):
                    u.accumulate(t, x)
            c0 = eng.calls
            with eng.active_rows(upstream | {rows[t].uid}), eng.capture(rec):
                comfy.sample.sample_custom(m, noise, 1.0, sampler, sigmas, cond, cond, samples, disable_pbar=True,
                                           seed=seed)
            forwards[t] = eng.calls - c0
    out: Dict = {}
    info: Dict[str, dict] = {}
    for k, u in units.items():
        f, i = u.solve(ridge_eps)
        out[k] = f
        info[slice_name(k)] = i
    for k, f in plain.items():
        out[k] = f
        info[slice_name(k)] = {"passthrough": True, "filtered_out": True}
    return slices_to_model_space(out, model_patcher), info, forwards
