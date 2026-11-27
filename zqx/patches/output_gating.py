"""Multi-LoRA output gating over the bypass engine's rows (LoRAtorio, LoRA Composite / Switch).

Inside the sigma window every model call runs, sequentially, the base model (no bypass rows), each LoRA alone
(rows grouped by LoRA file) and optionally a joint branch (all rows), through the inner executor with the bypass
engine's active-rows override, and combines the velocity outputs:

  loratorio  per 2 x 2 latent patch (the models' token grid): Omega = SoftMin_tau over the branches of the cosine
             similarity of each branch's channel-mean prediction to the base's (cond prediction; reused for the
             uncond chunk), tau = 1 / ((T - t) * tau_scale), T = 1000, t = sigma * T; out = sum Omega_i v_i
  composite  uniform average of the branches (LoRA Composite, arXiv 2402.16843)
  switch     one branch per sampling step, cycling with the step index (LoRA Switch, arXiv 2402.16843)

Uncond chunks (CFG > 1) are re-centred (LoRAtorio Eq. 7): u = lambda * sum Omega_i u_i + (1 - lambda) u_base.
Outside the window: one normal forward with all rows.  Only bypass rows are gated; LoRAs merged into the weights
(constant rows of the Scheduled LoRA (Bypass) nodes, LoraLoader) are part of every branch.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from ..core import gating as G
from ..core.schedule import in_sigma_window, sigma_from_transformer_options
from . import passes
from .bypass_lora import WRAPPER_KEY as BYPASS_WRAPPER_KEY, engine_from_transformer_options, engine_of

MODES = ["loratorio", "composite", "switch"]
WRAPPER_KEY = "zqx_lora_output_gating"


def row_groups(registry) -> List[Tuple[str, List[str]]]:
    """Rows grouped by LoRA file name, in registry order."""
    out: List[Tuple[str, List[str]]] = []
    for r in registry:
        for name, uids in out:
            if name == r.name:
                uids.append(r.uid)
                break
        else:
            out.append((r.name, [r.uid]))
    return out


def _step_index(to, sigma: float) -> int:
    ss = to.get("sample_sigmas", None)
    if ss is None:
        raise RuntimeError("ZQX LoRA Output Gating: switch mode needs transformer_options['sample_sigmas']")
    ss = ss.detach().flatten().float().cpu()
    return int(torch.argmin((ss - float(sigma)).abs()).item())


class OutputGatingPatch:
    def __init__(self, adapter, mode: str, tau_scale: float, include_joint: bool, sigma_start: float,
                 sigma_end: float, lambda_recenter: float, face_mask: Optional[torch.Tensor] = None,
                 face_index: int = 0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if tau_scale <= 0:
            raise ValueError("tau_scale must be > 0")
        if sigma_start < sigma_end:
            raise ValueError("sigma_start must be >= sigma_end")
        if not (0.0 <= lambda_recenter <= 1.0):
            raise ValueError("lambda_recenter must be in [0, 1]")
        if face_mask is not None and mode == "switch":
            raise ValueError("face_bias is not supported in switch mode")
        self.adapter = adapter
        self.mode = mode
        self.tau_scale = float(tau_scale)
        self.include_joint = bool(include_joint)
        self.start, self.end = float(sigma_start), float(sigma_end)
        self.lam = float(lambda_recenter)
        self.face_mask = face_mask
        self.face_index = int(face_index)
        self.forwards: List[int] = []          # forwards per model call (tests / report)
        self.branch_log: List[Tuple[float, List[str]]] = []
        self.last_weights: Optional[torch.Tensor] = None

    def wrapper(self, executor, *args, **kwargs):
        with passes.entry("enter", self, args, kwargs):
            return self._wrapper(executor, *args, **kwargs)

    def _run(self, executor, args, kwargs, eng, uids, plain: bool):
        with eng.active_rows(uids):
            if plain:
                return passes.call(executor, args, kwargs)
            with passes.entry("variant", self, args, kwargs):
                return passes.call(executor, args, kwargs)

    def _wrapper(self, executor, *args, **kwargs):
        ad = self.adapter
        to = ad.get_transformer_options(args, kwargs)
        sigma = sigma_from_transformer_options(to)
        if not in_sigma_window(sigma, self.start, self.end):
            self.forwards.append(1)
            return passes.call(executor, args, kwargs)
        eng = engine_from_transformer_options(to)
        if eng is None:
            raise RuntimeError("ZQX LoRA Output Gating: no ZQX bypass rows in this model call")
        groups = row_groups(eng.registry)
        branches = [(n, u) for n, u in groups]
        if self.include_joint:
            branches.append(("joint", None))
        x = ad.get_x(args, kwargs)
        b = int(x.shape[0])
        cou = list(to.get("cond_or_uncond", None) or [0])
        if b % len(cou) != 0:
            raise RuntimeError("ZQX LoRA Output Gating: batch is not a multiple of the chunk count")
        per = b // len(cou)
        has_uncond = any(c == 1 for c in cou)
        if self.mode == "switch":
            branches = [branches[G.switch_index(_step_index(to, sigma), len(branches))]]
        need_base = self.mode == "loratorio" or (has_uncond and self.lam != 1.0)
        n_fw = 0
        base = None
        if need_base:
            base = self._run(executor, args, kwargs, eng, [], plain=False)
            n_fw += 1
        outs = []
        for name, uids in branches:
            outs.append(self._run(executor, args, kwargs, eng, uids, plain=uids is None))
            n_fw += 1
        self.forwards.append(n_fw)
        self.branch_log.append((sigma, [nm for nm, _ in branches]))
        n = len(outs)
        vs = [ad.spatial(o) for o in outs]
        hh, ww = vs[0].shape[-2:]
        d = int(ad.patch_size)
        if self.mode == "loratorio":
            bs = ad.spatial(base).float().mean(1)
            pb = G.patch_vectors(bs, d)
            sims = torch.stack([G.patch_cosine(G.patch_vectors(v.float().mean(1), d), pb) for v in vs], dim=1)
            w = G.softmin(sims, G.loratorio_tau(sigma, self.tau_scale))            # (B, N, P)
            if has_uncond:
                conds = [j for j, c in enumerate(cou) if c == 0]
                if len(conds) != 1:
                    raise RuntimeError("ZQX LoRA Output Gating: this call has uncond chunks but not exactly one cond "
                                       "chunk (ComfyUI split the CFG batch, e.g. low VRAM, or area conds); the uncond "
                                       "weights reuse the cond weights (LoRAtorio Eq. 7) and cannot be formed.")
                src = w[conds[0] * per:(conds[0] + 1) * per]
                w = torch.cat([src if c == 1 else w[j * per:(j + 1) * per] for j, c in enumerate(cou)])
        else:
            w = torch.full((b, n, -(-hh // d) * -(-ww // d)), 1.0 / n, dtype=torch.float32, device=x.device)
        if self.face_mask is not None:
            from .reference_attention import resize_mask_to_tokens
            names = [nm for nm, _ in branches]
            if not (0 <= self.face_index < len(groups)):
                raise ValueError(f"ZQX LoRA Output Gating: face LoRA index {self.face_index + 1} > {len(groups)} LoRAs")
            fi = names.index(groups[self.face_index][0])
            m = resize_mask_to_tokens(self.face_mask, -(-hh // d), -(-ww // d)).to(w.device)    # (P,)
            onehot = torch.zeros_like(w)
            onehot[:, fi] = 1.0
            w = (1.0 - m) * w + m * onehot
        self.last_weights = w.detach()
        wu = G.upsample_patch_weights(w, d, hh, ww)                                 # (B, N, H, W)
        mix = sum(wu[:, i:i + 1].to(vs[i].dtype) * vs[i] for i in range(n))
        if has_uncond and self.lam != 1.0:
            bsp = ad.spatial(base)
            rows = torch.zeros(b, dtype=torch.bool, device=x.device)
            for j, c in enumerate(cou):
                if c == 1:
                    rows[j * per:(j + 1) * per] = True
            rc = self.lam * mix + (1.0 - self.lam) * bsp
            mix = torch.where(rows.view(-1, 1, 1, 1), rc, mix)
        return ad.from_spatial(mix.to(outs[0].dtype), outs[0])


def install(model_patcher, mode: str, tau_scale: float, include_joint: bool, sigma_start: float, sigma_end: float,
            lambda_recenter: float, face_mask=None, face_index: int = 0):
    """Clone; register the gating wrapper immediately *outside* the bypass sigma wrapper.  Returns (patcher, patch, groups)."""
    from ..adapters import get_adapter
    import comfy.patcher_extension as pe
    eng = engine_of(model_patcher)
    if eng is None or not eng.registry:
        raise ValueError("ZQX LoRA Output Gating: the model carries no ZQX bypass rows (use ZQX Scheduled LoRA (Bypass) / "
                         "Stack (Bypass) upstream; constant rows are merged and cannot be gated).")
    groups = row_groups(eng.registry)
    if len(groups) < 2 and not include_joint:
        raise ValueError("ZQX LoRA Output Gating: needs at least two LoRAs (or include_joint)")
    m = model_patcher.clone()
    if m.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY):
        raise ValueError("ZQX LoRA Output Gating: the model is already gated; use one gating node per model")
    patch = OutputGatingPatch(get_adapter(m), mode, tau_scale, include_joint, sigma_start, sigma_end, lambda_recenter,
                              face_mask, face_index)
    old = m.wrappers.get(pe.WrappersMP.DIFFUSION_MODEL, {})
    new = {}
    for k, v in old.items():
        if k == BYPASS_WRAPPER_KEY:
            new[WRAPPER_KEY] = [patch.wrapper]
        new[k] = v
    m.wrappers[pe.WrappersMP.DIFFUSION_MODEL] = new
    return m, patch, groups
