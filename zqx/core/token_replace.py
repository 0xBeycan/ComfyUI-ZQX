"""Token-replacement helpers (pure torch): masks on the token grid, translation mapping, local shuffle.

Personalize Anything (arXiv 2503.12590, Sec. 3.3-3.4): in the early steps the denoising tokens inside the subject
region are replaced by the reference tokens (X = X (1 - M) + X_ref M); the replaced tokens keep the target's
positional encoding.  Patch perturbation: random local shuffling of the reference tokens within w x w windows and a
morphological dilation / erosion of the mask.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def morph_mask(mask: torch.Tensor, px: int) -> torch.Tensor:
    """(H, W) mask in [0, 1]: px > 0 dilates, px < 0 erodes by |px| pixels (square kernel), 0 = unchanged."""
    if px == 0:
        return mask
    k = 2 * abs(int(px)) + 1
    m = mask[None, None].to(torch.float32)
    if px > 0:
        out = F.max_pool2d(m, k, stride=1, padding=abs(int(px)))
    else:
        out = -F.max_pool2d(-m, k, stride=1, padding=abs(int(px)))
    return out[0, 0]


def token_mask(mask: torch.Tensor, h_tok: int, w_tok: int) -> torch.Tensor:
    """(H, W) mask -> (h_tok, w_tok) bool: area average >= 0.5."""
    m = mask.to(torch.float32)
    if m.ndim == 3:
        if m.shape[0] != 1:
            raise ValueError("ZQX: masks with batch > 1 are not supported; pass a single mask")
        m = m[0]
    if m.ndim != 2:
        raise ValueError(f"ZQX: mask must be (H, W), got {tuple(mask.shape)}")
    if torch.any(m < 0) or torch.any(m > 1):
        raise ValueError("ZQX: mask values must be in [0, 1]")
    return F.interpolate(m[None, None], size=(h_tok, w_tok), mode="area")[0, 0] >= 0.5


def centroid(m: torch.Tensor) -> Tuple[float, float]:
    ij = torch.nonzero(m).to(torch.float64)
    if ij.shape[0] == 0:
        raise ValueError("ZQX: empty token mask")
    return float(ij[:, 0].mean()), float(ij[:, 1].mean())


def translation_mapping(target: torch.Tensor, ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Target token p (inside `target`) takes the reference token p - offset, offset = rounded centroid shift,
    when that position is inside the reference grid and inside `ref`.  Returns flat (target_idx, ref_idx, offset)."""
    ct, cr = centroid(target), centroid(ref)
    off = (int(round(ct[0] - cr[0])), int(round(ct[1] - cr[1])))
    hr, wr = ref.shape
    wt = target.shape[1]
    ij = torch.nonzero(target)
    si, sj = ij[:, 0] - off[0], ij[:, 1] - off[1]
    ok = (si >= 0) & (si < hr) & (sj >= 0) & (sj < wr)
    ij, si, sj = ij[ok], si[ok], sj[ok]
    inside = ref[si, sj]
    ij, si, sj = ij[inside], si[inside], sj[inside]
    return ij[:, 0] * wt + ij[:, 1], si * wr + sj, off


def local_shuffle_perm(h: int, w: int, window: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Permutation of the h*w token grid (flat, row-major) that shuffles tokens only inside non-overlapping
    window x window cells (edge cells are smaller).  perm[q] = the token placed at q.  window <= 1 = identity."""
    idx = torch.arange(h * w).reshape(h, w)
    if window <= 1:
        return idx.reshape(-1)
    out = idx.clone()
    for i0 in range(0, h, window):
        for j0 in range(0, w, window):
            cell = idx[i0:i0 + window, j0:j0 + window]
            flat = cell.reshape(-1)
            p = torch.randperm(flat.numel(), generator=generator)
            out[i0:i0 + window, j0:j0 + window] = flat[p].reshape(cell.shape)
    return out.reshape(-1)
