"""LoRA arithmetic in *model-weight-key space* (ComfyUI glue around zqx.core.lora_math).

Both LoRAs are parsed (kohya / peft / ai-toolkit / musubi key styles), mapped
onto the model's weight keys with ComfyUI's own key map
(comfy.lora.model_lora_keys_unet), slices of fused weights (Z-Image qkv) are
embedded exactly, and the arithmetic is done per model weight.  The result is
written with ComfyUI's generic base keys ("diffusion_model.<weight key>"),
kohya suffixes and alpha = rank, so ComfyUI's LoRA loader reproduces the
computed delta exactly.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import torch

from ..core import lora_math as LM
from ..core.lora_io import (LoraFactors, LoraFormatError, concat_factors, embed_slice, factors_to_state_dict,
                            parse_lora_state_dict, to_model_key_space)

MODES = ["add", "negate", "clean_col", "clean_row", "target_sub", "knots_ties", "ties_dense", "norm_cap"]
NORM_CAP_SCOPES = ["all", "top_density"]
_PREFIXES = ("diffusion_model.", "transformer.", "lora_unet_", "lycoris_", "base_model.model.", "unet.")


def _normalize(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in _PREFIXES:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k.replace(".", "_")


def model_key_map(model_patcher):
    import comfy.lora
    km = comfy.lora.model_lora_keys_unet(model_patcher.model, {})
    norm: Dict[str, object] = {}
    ambiguous = set()
    for k, v in km.items():
        n = _normalize(k)
        if n in norm and norm[n] != v:
            ambiguous.add(n)
        norm[n] = v
    for n in ambiguous:
        norm.pop(n, None)
    return km, norm


def lora_to_model_space(model_patcher, lora_sd) -> Tuple[Dict[str, LoraFactors], List[str], List[str]]:
    """Returns (factors by model weight key, lora keys mapped only via normalised names, unmapped lora keys)."""
    modules = parse_lora_state_dict(lora_sd)
    km, norm = model_key_map(model_patcher)
    full = dict(km)
    via_norm = []
    for base in modules:
        if base not in full:
            n = _normalize(base)
            if n in norm:
                full[base] = norm[n]
                via_norm.append(base)
    shapes = {k: tuple(v.shape) for k, v in model_patcher.model.state_dict().items()}
    mapped, unmapped = to_model_key_space(modules, full, shapes)
    return mapped, via_norm, unmapped


SliceKey = Tuple[str, Optional[Tuple[int, int, int]]]


def lora_to_slice_space(model_patcher, lora_sd) -> Tuple[Dict[SliceKey, LoraFactors], List[str], List[str]]:
    """Like lora_to_model_space, but fused-weight slices stay separate: {(model_key, offset or None): factors} in the
    LoRA's own module space (e.g. Z-Image to_q / to_k / to_v stay three modules).  Only output-side slices (dim 0)
    are accepted.  Returns (factors, lora keys mapped via normalised names, unmapped lora keys)."""
    modules = parse_lora_state_dict(lora_sd)
    km, norm = model_key_map(model_patcher)
    shapes = {k: tuple(v.shape) for k, v in model_patcher.model.state_dict().items()}
    out: Dict[SliceKey, LoraFactors] = {}
    via_norm, unmapped = [], []
    for base, f in modules.items():
        target = km.get(base)
        if target is None:
            target = norm.get(_normalize(base))
            if target is not None:
                via_norm.append(base)
        if target is None:
            unmapped.append(base)
            continue
        mkey, offset = target if isinstance(target, tuple) else (target, None)
        if mkey not in shapes or len(shapes[mkey]) != 2:
            raise LoraFormatError(f"key map points {base!r} at {mkey!r}, which is not a 2-D model weight")
        out_full, in_full = int(shapes[mkey][0]), int(shapes[mkey][1])
        if offset is None:
            if f.shape != (out_full, in_full):
                raise LoraFormatError(f"{base}: LoRA shape {f.shape} != weight shape {(out_full, in_full)}")
            key = (mkey, None)
        else:
            dim, start, size = (int(v) for v in offset)
            if dim != 0:
                raise LoraFormatError(f"{base}: input-side slices are not supported by this merge")
            if f.shape != (size, in_full):
                raise LoraFormatError(f"{base}: LoRA slice shape {f.shape} != ({size}, {in_full})")
            key = (mkey, (dim, start, size))
        out[key] = f if key not in out else concat_factors([(1.0, out[key]), (1.0, f)])
    return out, via_norm, unmapped


def slices_to_model_space(slices: Dict[SliceKey, LoraFactors], model_patcher) -> Dict[str, LoraFactors]:
    """Embed slice factors into their fused weights (zero padding) and rank-concatenate per weight (exact)."""
    shapes = {k: tuple(v.shape) for k, v in model_patcher.model.state_dict().items()}
    grouped: Dict[str, List[LoraFactors]] = {}
    for (mkey, offset), f in slices.items():
        shp = shapes[mkey]
        grouped.setdefault(mkey, []).append(embed_slice(f, (int(shp[0]), int(shp[1])), offset))
    return {k: (fs[0].folded(torch.float32) if len(fs) == 1 else concat_factors([(1.0, f) for f in fs]))
            for k, fs in grouped.items()}


def slice_name(key: SliceKey) -> str:
    mkey, off = key
    return mkey if off is None else f"{mkey}[{off[1]}:{off[1] + off[2]}]"


def norm_cap_keys(f1: Dict[str, LoraFactors], f2: Dict[str, LoraFactors], scope: str, density: float):
    """Shared keys the norm cap applies to.  'top_density': the ceil(density * n) shared keys with the highest
    |cos| * E1in2 (the Conflict Report's "most entangled" ranking, from lora_math.pair_stats)."""
    shared = sorted(set(f1) & set(f2))
    if scope == "all":
        return set(shared)
    if scope != "top_density":
        raise ValueError(f"norm_cap scope must be one of {NORM_CAP_SCOPES}")
    if not (0.0 < density <= 1.0):
        raise ValueError("density must be in (0, 1]")
    score = {}
    for k in shared:
        st = LM.pair_stats(f1[k], f2[k], density, dense=False)
        score[k] = abs(st.cosine) * st.energy1_in_col2
    n = int(math.ceil(density * len(shared)))
    return set(sorted(shared, key=lambda k: (-score[k], k))[:n])


def combine(f1: Dict[str, LoraFactors], f2: Dict[str, LoraFactors], mode: str, lam: float,
            w1: float = 1.0, w2: float = 1.0, density: float = 0.2, rank: int = 64,
            dare_drop: float = 0.0, seed: int = 0, sign_method: str = "total",
            cap_keys=None) -> Tuple[Dict[str, LoraFactors], Dict[str, dict]]:
    """Apply `mode` per model weight key.  Keys present in only one LoRA:
    LoRA-1-only keys are kept unchanged (w1 for the TIES modes); LoRA-2-only keys enter only in
    add / negate (+-lam) and the TIES modes (w2, untrimmed); the projection modes use LoRA 2 only as a direction.
    norm_cap: dW1 + c dW2 with c = min(1, lam ||dW1|| / ||dW2||) on `cap_keys` (None = every shared key), c = 1 on
    the other shared keys; LoRA-2-only keys are kept at full strength (no LoRA-1 update to compare against)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    out: Dict[str, LoraFactors] = {}
    info: Dict[str, dict] = {}
    keys = sorted(set(f1) | set(f2))
    for k in keys:
        a, b = f1.get(k), f2.get(k)
        if a is not None and b is not None:
            if mode == "norm_cap":
                if cap_keys is None or k in cap_keys:
                    r, i = LM.op_norm_cap(a, b, lam)
                else:
                    r, i = LM.op_add(a, b, 1.0), {"norm_cap_scale": 1.0, "capped": False}
                info[k] = i
            elif mode == "add":
                r = LM.op_add(a, b, lam)
            elif mode == "negate":
                r = LM.op_negate(a, b, lam)
            elif mode == "clean_col":
                r = LM.op_clean_col(a, b, lam)
            elif mode == "clean_row":
                r = LM.op_clean_row(a, b, lam)
            elif mode == "target_sub":
                r = LM.op_target_sub(a, b, lam)
            elif mode == "knots_ties":
                r, i = LM.op_knots_ties(a, b, w1, w2, density, dare_drop, seed, sign_method)
                info[k] = i
            else:
                r, i = LM.op_ties_dense(a, b, w1, w2, density, rank, dare_drop, seed, sign_method)
                info[k] = i
            out[k] = r
        elif a is not None:
            if mode in ("knots_ties", "ties_dense"):
                out[k] = LoraFactors(a.up * (a.scale * w1), a.down, 1.0, list(a.source_keys))
            else:
                out[k] = a.folded(torch.float32)
            info.setdefault(k, {})["only"] = "lora1"
        else:
            if mode == "norm_cap":
                out[k] = b.folded(torch.float32)
                info.setdefault(k, {})["only"] = "lora2"
            elif mode in ("add", "negate"):
                sgn = 1.0 if mode == "add" else -1.0
                out[k] = LoraFactors(b.up * (b.scale * sgn * lam), b.down, 1.0, list(b.source_keys))
                info.setdefault(k, {})["only"] = "lora2"
            elif mode in ("knots_ties", "ties_dense"):
                out[k] = LoraFactors(b.up * (b.scale * w2), b.down, 1.0, list(b.source_keys))
                info.setdefault(k, {})["only"] = "lora2"
            # projection modes: nothing to add
    return out, info


def expected_dense(a: Optional[LoraFactors], b: Optional[LoraFactors], mode: str, lam: float) -> torch.Tensor:
    """Dense reference formula for the exact modes (tests)."""
    if a is None:
        return (1 if mode == "add" else -1) * lam * b.dense()
    d1 = a.dense()
    if b is None:
        return d1
    d2 = b.dense()
    if mode == "add":
        return d1 + lam * d2
    if mode == "negate":
        return d1 - lam * d2
    if mode == "clean_col":
        q2 = LM.orth_basis(d2)
        return d1 - lam * q2 @ (q2.T @ d1)
    if mode == "clean_row":
        p2 = LM.orth_basis(d2.T)
        return d1 - lam * (d1 @ p2) @ p2.T
    if mode == "target_sub":
        q1 = LM.orth_basis(d1)
        return d1 - lam * q1 @ (q1.T @ d2)
    if mode == "norm_cap":
        n1, n2 = float(d1.norm()), float(d2.norm())
        return d1 + (1.0 if n2 == 0 else min(1.0, lam * n1 / n2)) * d2
    raise ValueError(mode)


def conflict_report(adapter, f1: Dict[str, LoraFactors], f2: Dict[str, LoraFactors], density: float = 0.2,
                    dense: bool = True) -> Tuple[str, dict]:
    """Per-layer and per-block interference statistics between two LoRAs (text table + JSON dict)."""
    shared = sorted(set(f1) & set(f2))
    rows = {}
    per_block = defaultdict(list)
    for k in shared:
        st = LM.pair_stats(f1[k], f2[k], density, dense)
        rows[k] = asdict(st)
        bi, grp = adapter.block_of_key(k)
        per_block[(grp, bi)].append(st)
    only1 = sorted(set(f1) - set(f2))
    only2 = sorted(set(f2) - set(f1))

    def mean(xs):
        xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
        return sum(xs) / len(xs) if xs else float("nan")

    lines = []
    lines.append(f"shared layers: {len(shared)}   only LoRA1: {len(only1)}   only LoRA2: {len(only2)}")
    lines.append("block      n   |dW1|    |dW2|    cos     colOv  rowOv  E1in2  E2in1  sign%all sign%top")
    blocks_json = {}
    for (grp, bi), sts in sorted(per_block.items(), key=lambda t: (t[0][0], -1 if t[0][1] is None else t[0][1])):
        name = f"{grp}{'' if bi is None else bi}"
        agg = {
            "n": len(sts),
            "norm1": math.sqrt(sum(s.norm1 ** 2 for s in sts)),
            "norm2": math.sqrt(sum(s.norm2 ** 2 for s in sts)),
            "cosine": mean([s.cosine for s in sts]),
            "col_overlap": mean([s.col_overlap for s in sts]),
            "row_overlap": mean([s.row_overlap for s in sts]),
            "energy1_in_col2": mean([s.energy1_in_col2 for s in sts]),
            "energy2_in_col1": mean([s.energy2_in_col1 for s in sts]),
            "sign_conflict_all": mean([s.sign_conflict_all for s in sts]),
            "sign_conflict_top": mean([s.sign_conflict_top for s in sts]),
        }
        blocks_json[name] = agg
        lines.append(f"{name:9s} {agg['n']:3d} {agg['norm1']:8.4f} {agg['norm2']:8.4f} {agg['cosine']:+.3f} "
                     f"{agg['col_overlap']:.3f}  {agg['row_overlap']:.3f}  {agg['energy1_in_col2']:.3f}  "
                     f"{agg['energy2_in_col1']:.3f}  {100 * agg['sign_conflict_all']:6.1f}  {100 * agg['sign_conflict_top']:6.1f}")
    top = sorted(rows.items(), key=lambda kv: -abs(kv[1]["cosine"]) * kv[1]["energy1_in_col2"])[:15]
    lines.append("")
    lines.append("most entangled layers (|cos| * E1in2):")
    for k, r in top:
        lines.append(f"  {k}: cos={r['cosine']:+.3f} E1in2={r['energy1_in_col2']:.3f} colOv={r['col_overlap']:.3f}")
    lines.append("")
    lines.append("Legend: colOv/rowOv = ||Q1^T Q2||_F^2 / min(k1,k2) (LoRA paper Sec. 7 subspace similarity); "
                 "E1in2 = fraction of LoRA1 energy inside LoRA2's output (column) space; sign% = opposite-sign "
                 "entries (all / within both top-density magnitudes, the entries TIES would resolve).")
    return "\n".join(lines), {"layers": rows, "blocks": blocks_json, "only_lora1": only1, "only_lora2": only2}
