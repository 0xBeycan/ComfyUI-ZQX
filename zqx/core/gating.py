"""Spatial output gating of several LoRA branches (pure torch).

LoRAtorio (arXiv 2508.11624, Sec. 2.1-2.2): the conditional predictions of the base model and of each LoRA branch
are channel-averaged (H x W map), cut into d x d patches, compared patch-wise by cosine similarity to the base, and
a SoftMin over the LoRAs (low similarity -> high weight) gives per-patch weights Omega that mix the branch predictions;
the uncond prediction is re-centred: lambda * sum Omega u_i + (1 - lambda) u_base.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def patch_vectors(m: torch.Tensor, d: int) -> torch.Tensor:
    """(B, H, W) -> (B, P, d*d) non-overlapping d x d patches, row-major, zero-padded to a multiple of d."""
    b, h, w = m.shape
    ph, pw = (-h) % d, (-w) % d
    if ph or pw:
        m = F.pad(m, (0, pw, 0, ph))
    hh, ww = m.shape[1] // d, m.shape[2] // d
    return m.reshape(b, hh, d, ww, d).permute(0, 1, 3, 2, 4).reshape(b, hh * ww, d * d)


def patch_cosine(a: torch.Tensor, base: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """(B, P, k) x (B, P, k) -> (B, P) cosine similarity."""
    num = (a * base).sum(-1)
    den = a.norm(dim=-1) * base.norm(dim=-1)
    return num / den.clamp_min(eps)


def softmin(sims: torch.Tensor, tau: float) -> torch.Tensor:
    """SoftMin over dim 1 (branches): exp(-s/tau) / sum exp(-s/tau).  tau = inf -> uniform."""
    if tau <= 0 or math.isnan(tau):
        raise ValueError("tau must be > 0")
    if math.isinf(tau):
        return torch.full_like(sims, 1.0 / sims.shape[1])
    return torch.softmax(-sims / tau, dim=1)


def loratorio_tau(sigma: float, tau_scale: float, train_timesteps: int = 1000) -> float:
    """tau = 1 / ((T - t) * tau_scale) with T = train_timesteps and t = sigma * T (the model timestep of a flow
    model); infinite (uniform weights) at sigma = 1."""
    if tau_scale <= 0:
        raise ValueError("tau_scale must be > 0")
    g = (1.0 - float(sigma)) * train_timesteps * tau_scale
    return math.inf if g <= 0 else 1.0 / g


def upsample_patch_weights(w: torch.Tensor, d: int, h: int, w_: int) -> torch.Tensor:
    """(B, N, P) per-patch weights on an (ceil(h/d), ceil(w/d)) grid -> (B, N, h, w)."""
    b, n, p = w.shape
    hh, ww = -(-h // d), -(-w_ // d)
    if p != hh * ww:
        raise ValueError(f"{p} patches do not match a {hh} x {ww} grid")
    g = w.reshape(b, n, hh, ww).repeat_interleave(d, dim=2).repeat_interleave(d, dim=3)
    return g[:, :, :h, :w_]


def switch_index(step: int, n: int) -> int:
    """LoRA Switch (arXiv 2402.16843): one branch per step, cycling with the step index."""
    if n < 1:
        raise ValueError("no branches")
    return int(step) % n
