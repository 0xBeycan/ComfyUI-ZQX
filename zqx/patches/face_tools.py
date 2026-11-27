"""Face crop / paste for an identity pass on the face region (e.g. Qwen-Image-Edit 2511 on a ~1 MP face crop)."""
from __future__ import annotations

import torch

from ..core.face_crop import crop_box, feather_mask, match_lab_stats
from .scorers import largest_face


def _resize(img: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(B, H, W, C) -> (B, h, w, C); area for downscaling, bicubic for upscaling, identity if equal."""
    import comfy.utils
    if img.shape[1] == h and img.shape[2] == w:
        return img
    method = "area" if (h <= img.shape[1] and w <= img.shape[2]) else "bicubic"
    out = comfy.utils.common_upscale(img.movedim(-1, 1), w, h, method, "disabled").movedim(1, -1)
    return out.clamp(0.0, 1.0)


def crop_face(image: torch.Tensor, analyzer, padding: float, megapixels: float, multiple: int = 16):
    """image (1, H, W, C) -> (crop (1, oh, ow, C), crop_info)."""
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("ZQX Face Crop: expects a single image (batch 1)")
    f = largest_face(analyzer, image[0])
    if f is None:
        raise ValueError("ZQX Face Crop: no face found in the image")
    _, h, w, _ = image.shape
    info = crop_box([float(v) for v in f.bbox[:4]], h, w, padding, megapixels, multiple)
    x0, y0, x1, y1 = info["box"]
    crop = image[:, y0:y1, x0:x1, :]
    oh, ow = info["out_size"]
    return _resize(crop, oh, ow), info


def paste_face(image: torch.Tensor, edited: torch.Tensor, info: dict, feather: float, color_match: bool):
    """Paste `edited` (any size, resized to the crop box) back into `image`.  Returns (image, mask (1, H, W))."""
    if image.ndim != 4:
        raise ValueError("ZQX Face Paste: image must be (B, H, W, C)")
    if [int(image.shape[1]), int(image.shape[2])] != list(info["image_size"]):
        raise ValueError(f"ZQX Face Paste: image size {tuple(image.shape[1:3])} != CROP_INFO image size "
                         f"{tuple(info['image_size'])}")
    x0, y0, x1, y1 = info["box"]
    ch, cw = y1 - y0, x1 - x0
    e = _resize(edited[..., :3].to(image.dtype), ch, cw)
    if e.shape[0] != image.shape[0]:
        if e.shape[0] == 1:
            e = e.expand(image.shape[0], -1, -1, -1)
        else:
            raise ValueError("ZQX Face Paste: batch of the edited crop must be 1 or match the image")
    orig = image[:, y0:y1, x0:x1, :3]
    if color_match:
        e = torch.stack([match_lab_stats(e[i], orig[i]) for i in range(e.shape[0])])
    m = feather_mask(ch, cw, feather).to(image.device, image.dtype)
    out = image.clone()
    out[:, y0:y1, x0:x1, :3] = orig + m[None, :, :, None] * (e.to(image.device) - orig)
    full = torch.zeros((1, image.shape[1], image.shape[2]), dtype=torch.float32)
    full[0, y0:y1, x0:x1] = m.float().cpu()
    return out, full
