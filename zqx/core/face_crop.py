"""Face crop / paste geometry and colour matching for identity passes on a face crop (pure torch).

Crop: a square box of side max(face w, h) * (1 + 2 * padding) centred on the face, shifted to stay inside the image
(clamped to the image size), then resized so that its area is ~megapixels * 1e6 with both sides multiples of
`multiple` (16 for Qwen-Image-Edit 2511: VAE /8 and patch 2).  megapixels = 0: no resize; the box sides themselves are
rounded down to multiples of `multiple`, so a crop / paste round trip without edits is bitwise lossless.
Paste: out = orig + m * (edit - orig) inside the box with a linear border feather m, so an unedited crop is restored
exactly.  Colour match: per-channel mean / std of the edit matched to the original crop in CIE Lab (sRGB, D65).
"""
from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

import torch

_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]], dtype=torch.float64)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)
_D = 6.0 / 29.0


def crop_box(face_bbox: Sequence[float], height: int, width: int, padding: float, megapixels: float,
             multiple: int = 16) -> Dict[str, list]:
    if padding < 0 or megapixels < 0:
        raise ValueError("padding and megapixels must be >= 0")
    if height < multiple or width < multiple:
        raise ValueError(f"image smaller than {multiple} px")
    x0, y0, x1, y1 = (float(v) for v in face_bbox[:4])
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0, y1 - y0, 1.0) * (1.0 + 2.0 * padding)
    cw, ch = min(int(round(side)), width), min(int(round(side)), height)
    if megapixels == 0:
        cw, ch = max(multiple, cw // multiple * multiple), max(multiple, ch // multiple * multiple)
    cw, ch = max(cw, 1), max(ch, 1)
    bx = min(max(int(round(cx - cw / 2)), 0), width - cw)
    by = min(max(int(round(cy - ch / 2)), 0), height - ch)
    if megapixels > 0:
        s = math.sqrt(megapixels * 1e6 / (cw * ch))
        ow = max(multiple, int(round(cw * s / multiple)) * multiple)
        oh = max(multiple, int(round(ch * s / multiple)) * multiple)
    else:
        ow, oh = cw, ch
    return {"box": [bx, by, bx + cw, by + ch], "image_size": [int(height), int(width)], "out_size": [oh, ow],
            "face_bbox": [x0, y0, x1, y1], "padding": float(padding), "megapixels": float(megapixels)}


def feather_mask(h: int, w: int, feather: float) -> torch.Tensor:
    """(h, w) in [0, 1]: linear ramp over `feather` px from the box border inwards (0 = hard box)."""
    if feather <= 0:
        return torch.ones(h, w)
    i = torch.arange(h, dtype=torch.float32) + 0.5
    j = torch.arange(w, dtype=torch.float32) + 0.5
    di = torch.minimum(i, h - i + 0.0)
    dj = torch.minimum(j, w - j + 0.0)
    d = torch.minimum(di[:, None], dj[None, :])
    return (d / float(feather)).clamp(0.0, 1.0)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """(..., 3) sRGB in [0, 1] -> CIE Lab (D65)."""
    c = rgb.to(torch.float64).clamp(0.0, 1.0)
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _M.T) / _WHITE
    f = torch.where(xyz > _D ** 3, xyz.clamp_min(1e-12) ** (1.0 / 3.0), xyz / (3 * _D ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], dim=-1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    lab = lab.to(torch.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = torch.stack([fx, fy, fz], dim=-1)
    xyz = torch.where(f > _D, f ** 3, 3 * _D ** 2 * (f - 4.0 / 29.0)) * _WHITE
    lin = xyz @ torch.linalg.inv(_M).T
    lin = lin.clamp(0.0, 1.0)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


def match_lab_stats(edit: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per-channel mean / std of `edit` matched to `ref` in Lab; (..., H, W, 3) in [0, 1]."""
    le, lr = rgb_to_lab(edit), rgb_to_lab(ref)
    dims = tuple(range(le.ndim - 1))
    me, se = le.mean(dims), le.std(dims)
    mr, sr = lr.mean(dims), lr.std(dims)
    scale = torch.where(se > 1e-6, sr / se.clamp_min(1e-6), torch.ones_like(se))
    return lab_to_rgb((le - me) * scale + mr).to(edit.dtype)
