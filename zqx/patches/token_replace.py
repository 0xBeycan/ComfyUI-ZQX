"""Token replacement from a reference image (Personalize Anything, arXiv 2503.12590, Sec. 3.3-3.4), early steps only.

For every model call with sigma > tau_sigma a DIFFUSION_MODEL wrapper
  1. runs a reference branch: the model on x_ref(sigma) = (1 - sigma) x0_ref + sigma eps_ref (fixed eps_ref; the
     reference input of ZQX Reference Attention, `ReferenceAttentionPatch._ref_input`), same timestep, same
     conditioning, batch-expanded like the target (a "foreign" pass); with ref_loras_off the bypass LoRA rows are
     switched off there (active-rows override).  The double_block patch records the image-token hidden states of the
     selected blocks;
  2. runs the real forward; in the selected blocks the target's image tokens inside target_mask are replaced by the
     recorded reference tokens inside ref_mask (translation by the mask-centroid offset, optional local shuffle of the
     reference tokens).  RoPE is applied inside attention, so replaced tokens keep the target's positions.
Below tau_sigma nothing happens (one forward).  The paper's late stage (reference tokens as extra keys) is ZQX
Reference Attention, which can be chained.

Deviation from the official code (fenghora/personalize-anything, src/attn_processor.py): there the replacement is
applied to the attention input of each block (q/k/v of the target row); here to the block output hidden states via
patches["double_block"] (the hook both Qwen-Image and Z-Image provide), i.e. the next block's whole input.
"""
from __future__ import annotations

import contextlib
from typing import Dict, List, Optional

import torch

from ..adapters import AdapterError
from ..core import token_replace as TR
from ..core.schedule import parse_block_list, sigma_from_transformer_options
from . import passes
from .bypass_lora import engine_from_transformer_options
from .reference_attention import RefAttnConfig, ReferenceAttentionPatch

REF_TRAJ = ["forward_noise"]


class TokenReplacePatch:
    WRAPPER_KEY = "zqx_token_replace"

    def __init__(self, adapter, ref_latent: torch.Tensor, ref_mask: torch.Tensor, target_mask: Optional[torch.Tensor],
                 tau_sigma: float, blocks: str, shuffle_window: int, mask_morph_px: int, ref_traj: str,
                 ref_loras_off: bool, seed: int = 0):
        if ref_traj not in REF_TRAJ:
            raise ValueError(f"ref_traj must be one of {REF_TRAJ}")
        if not (0.0 <= tau_sigma < 1.0):
            raise ValueError("tau_sigma must be in [0, 1)")
        if shuffle_window < 0:
            raise ValueError("shuffle_window must be >= 0")
        if ref_latent.shape[0] != 1:
            raise ValueError("ZQX Token Replace Reference: the reference latent must have batch size 1")
        self.adapter = adapter
        self.ref = ReferenceAttentionPatch(adapter, RefAttnConfig(ref_latent=ref_latent, noise_seed=int(seed)))
        self.ref_mask = TR.morph_mask(_mask2d(ref_mask), int(mask_morph_px))
        self.target_mask = None if target_mask is None else TR.morph_mask(_mask2d(target_mask), int(mask_morph_px))
        self.tau = float(tau_sigma)
        self.block_list = parse_block_list(blocks, adapter.total_blocks)
        self.window = int(shuffle_window)
        self.loras_off = bool(ref_loras_off)
        self.seed = int(seed)
        self.state: Optional[str] = None
        self.store: Dict[int, torch.Tensor] = {}
        self.n_ref = 0
        self.mapping = None
        self.injected: List[int] = []
        self.calls_patched = 0
        self.last_counts = None
        self.ref_rows_active = None      # active-rows override seen in the last reference branch (tests)

    def _selected(self, bi) -> bool:
        return self.block_list is None or bi in self.block_list

    # double_block patch --------------------------------------------------------------------------------
    def block_patch(self, args):
        img, txt = args["img"], args["txt"]
        st = self.state
        if st is None or not self._selected(args["block_index"]):
            return {"img": img, "txt": txt}
        bi = args["block_index"]
        if st == "capture":
            if not passes.blocked(self, ("foreign", "variant")):
                self.store[bi] = img[:, :self.n_ref].detach().clone()
            return {"img": img, "txt": txt}
        if passes.blocked(self, ("foreign",)):
            return {"img": img, "txt": txt}
        src = self.store.get(bi)
        if src is None:
            raise AdapterError(f"ZQX Token Replace Reference: block {bi} was not captured in the reference branch")
        t_idx, r_idx = self.mapping
        img = img.clone()
        img[:, t_idx.to(img.device)] = src[:, r_idx.to(src.device)].to(img.device, img.dtype)
        if not passes.blocked(self, ("foreign", "variant")):
            self.injected.append(bi)
        return {"img": img, "txt": txt}

    # mapping -------------------------------------------------------------------------------------------
    def build_mapping(self, ht: int, wt: int, hr: int, wr: int, sigma: float):
        rm = TR.token_mask(self.ref_mask, hr, wr)
        if self.target_mask is None:
            if (ht, wt) != (hr, wr):
                raise ValueError("ZQX Token Replace Reference: the reference and target token grids differ "
                                 f"({hr}x{wr} vs {ht}x{wt}); connect a target_mask")
            tm = rm
        else:
            tm = TR.token_mask(self.target_mask, ht, wt)
        if not bool(rm.any()) or not bool(tm.any()):
            raise ValueError("ZQX Token Replace Reference: ref_mask / target_mask is empty on the token grid")
        t_idx, r_idx, off = TR.translation_mapping(tm, rm)
        if t_idx.numel() == 0:
            raise ValueError("ZQX Token Replace Reference: no target token maps onto the reference mask")
        if self.window > 1:
            g = torch.Generator().manual_seed(self.seed * 1000003 + int(round(sigma * 1e6)))
            perm = TR.local_shuffle_perm(hr, wr, self.window, g)
            r_idx = perm[r_idx]
        self.last_counts = {"target_tokens": int(tm.sum()), "replaced": int(t_idx.numel()), "offset": off}
        return t_idx, r_idx

    # wrapper -------------------------------------------------------------------------------------------
    def wrapper(self, executor, *args, **kwargs):
        if passes.in_foreign_pass():
            return passes.call(executor, args, kwargs)
        with passes.entry("enter", self, args, kwargs):
            return self._wrapper(executor, *args, **kwargs)

    def _wrapper(self, executor, *args, **kwargs):
        ad = self.adapter
        to = ad.get_transformer_options(args, kwargs)
        sigma = sigma_from_transformer_options(to)
        if not sigma > self.tau:
            return passes.call(executor, args, kwargs)
        x = ad.get_x(args, kwargs)
        lay = ad.layout(x, args, kwargs)
        ref_in = self.ref._ref_input(x, sigma)
        rlay = ad.layout(ref_in, args, kwargs)
        self.mapping = self.build_mapping(lay.h_tok, lay.w_tok, rlay.h_tok, rlay.w_tok, sigma)
        self.n_ref = rlay.n_img
        self.store = {}
        self.injected = []
        eng = engine_from_transformer_options(to)
        rows_off = eng.active_rows([]) if (self.loras_off and eng is not None) else contextlib.nullcontext()
        try:
            self.state = "capture"
            cargs, ckwargs = ad.replace_args(args, kwargs, x=ref_in, timestep=ad.get_timestep(args, kwargs))
            with rows_off:
                self.ref_rows_active = None if eng is None else eng._active
                with passes.entry("foreign", self, cargs, ckwargs):
                    passes.call(executor, cargs, ckwargs)
            if not self.store:
                raise AdapterError("ZQX Token Replace Reference: no block captured (check the block list)")
            self.state = "inject"
            out = passes.call(executor, args, kwargs)
        finally:
            self.state = None
        self.calls_patched += 1
        return out


def _mask2d(m: torch.Tensor) -> torch.Tensor:
    m = m.to(torch.float32)
    if m.ndim == 3:
        if m.shape[0] != 1:
            raise ValueError("ZQX: masks with batch > 1 are not supported; pass a single mask")
        m = m[0]
    if m.ndim != 2:
        raise ValueError(f"ZQX: mask must be (H, W), got {tuple(m.shape)}")
    return m


def install(model_patcher, **kw):
    from ..adapters import get_adapter
    import comfy.patcher_extension as pe
    m = model_patcher.clone()
    patch = TokenReplacePatch(get_adapter(m), **kw)
    m.set_model_double_block_patch(patch.block_patch)
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, TokenReplacePatch.WRAPPER_KEY, patch.wrapper)
    return m, patch
