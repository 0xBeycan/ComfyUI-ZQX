"""Offline multi-LoRA merges that output an exact low-rank LoRA (pure torch).

NP-LoRA soft null-space merge (arXiv 2511.11051), per module / output slice:
    R = exact rank-concat of the realism LoRAs (strengths in B): B_R = [s1 B_1 | ...], A_R = [A_1; ...]
    V_R, V_C = top-k right singular vectors of dW_R, dW_C (thin QR of B and A^T + SVD of the r x r core;
               k = smallest rank holding `energy` of sum sigma^2)
    A_C' = A_C - c_C (A_C V_R) V_R^T,   c = mu / (1 + mu)
    A_R' = A_R - c_R (A_R V_C) V_C^T    (only if mu_real > 0; V_C of the *original* character)
    out  = [B_R | B_C] [A_R'; A_C']      (exact)
c = mu / (1 + mu) is the minimiser of ||A' - A||^2 + mu ||A' V||^2 (the component inside V shrinks by 1/(1+mu)).

SSR-Merge router (arXiv 2606.10617, official code github.com/nagara214/SSR-Merge, ssr_merge/core.py), per module:
    A_comb = [A_1; ...; A_K], B_comb = [B_1 ... B_K] (strengths and alpha/rank in B)
    for every calibration token x of task k:  z = A_comb x,  G += z z^T,  Q[k-block] += (A_k x) z^T
    R = (Q / N) (G / N + eps I)^-1   (solved in float64),   B~ = B_comb R,   A = A_comb
Like the official code, G and Q are normalised by the token count N before the ridge term, a module that only one
task touches is passed through unchanged, and a task only accumulates into modules it touches.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .lora_io import LoraFactors, concat_factors
from .lora_surgery import lora_svd, scale_factors


# ---------------------------------------------------------------------------------------------
# NP-LoRA
# ---------------------------------------------------------------------------------------------
def energy_rank(s: torch.Tensor, energy: float) -> int:
    """Smallest k with sum_{i<k} s_i^2 >= energy * sum s^2 (0 for a zero update)."""
    if not (0.0 < energy <= 1.0):
        raise ValueError("energy must be in (0, 1]")
    tot = float((s ** 2).sum())
    if tot <= 0:
        return 0
    c = torch.cumsum(s.to(torch.float64) ** 2, 0) / tot
    return min(int(torch.searchsorted(c, torch.tensor(energy - 1e-12, dtype=c.dtype)).item()) + 1, int(s.numel()))


def right_basis(f: LoraFactors, energy: float) -> Tuple[torch.Tensor, int]:
    """Top-k right singular vectors (in, k) of dW = scale * up @ down, without forming dW."""
    _, s, v = lora_svd(f)
    k = energy_rank(s, energy)
    return v[:, :k], k


def frob2(f: LoraFactors) -> float:
    u = f.up.to(torch.float64) * f.scale
    d = f.down.to(torch.float64)
    return float(torch.trace((u.T @ u) @ (d @ d.T)))


def energy_in_input_basis(f: LoraFactors, v: torch.Tensor) -> float:
    """||dW V V^T||_F^2 / ||dW||_F^2 for an orthonormal V (in, k)."""
    tot = frob2(f)
    if tot <= 0 or v.shape[1] == 0:
        return 0.0
    u = f.up.to(torch.float64) * f.scale
    av = f.down.to(torch.float64) @ v.to(torch.float64)
    return float(torch.trace((u.T @ u) @ (av @ av.T))) / tot


def soft_project_down(f: LoraFactors, v: torch.Tensor, c: float) -> LoraFactors:
    """dW (I - c V V^T) as factors: up' = scale * up, down' = down - c (down V) V^T."""
    d = f.down.to(torch.float64)
    vv = v.to(torch.float64)
    d2 = d - c * (d @ vv) @ vv.T if vv.shape[1] > 0 else d
    return LoraFactors((f.up.to(torch.float64) * f.scale).to(torch.float32), d2.to(torch.float32), 1.0,
                       list(f.source_keys))


def np_lora_module(char: LoraFactors, real: LoraFactors, mu_char: float, mu_real: float,
                   energy: float) -> Tuple[LoraFactors, dict]:
    if mu_char < 0 or mu_real < 0:
        raise ValueError("mu must be >= 0")
    v_r, k_r = right_basis(real, energy)
    e_before = energy_in_input_basis(char, v_r)
    c_c = mu_char / (1.0 + mu_char)
    char2 = soft_project_down(char, v_r, c_c)
    info = {"k_real": k_r, "char_energy_in_VR_before": e_before}
    real2 = real.folded(torch.float32)
    if mu_real > 0:
        v_c, k_c = right_basis(char, energy)
        info["k_char"] = k_c
        info["real_energy_in_VC_before"] = energy_in_input_basis(real, v_c)
        real2 = soft_project_down(real, v_c, mu_real / (1.0 + mu_real))
        info["real_energy_in_VC_after"] = energy_in_input_basis(real2, v_c)
    info["char_energy_in_VR_after"] = energy_in_input_basis(char2, v_r)
    out = concat_factors([(1.0, real2), (1.0, char2)])
    info["rank_out"] = out.rank
    return out, info


# ---------------------------------------------------------------------------------------------
# SSR-Merge
# ---------------------------------------------------------------------------------------------
class SSRUnit:
    """Statistics and router of one module (or one output slice of a fused module).

    parts: [(task_index, LoraFactors)] with the strength already folded into the factors' scale.
    """

    def __init__(self, parts: Sequence[Tuple[int, LoraFactors]]):
        if not parts:
            raise ValueError("SSR unit without LoRAs")
        tasks = [t for t, _ in parts]
        if len(set(tasks)) != len(tasks):
            raise ValueError("one task appears twice in an SSR unit")
        self.tasks = tasks
        self.parts = [(t, f.folded(torch.float32)) for t, f in parts]
        self.a_comb = torch.cat([f.down for _, f in self.parts], dim=0)           # (R, in)
        self.b_comb = torch.cat([f.up for _, f in self.parts], dim=1)             # (out, R) scale folded
        self.r_dims = [f.rank for _, f in self.parts]
        R = self.a_comb.shape[0]
        self.G = torch.zeros((R, R), dtype=torch.float64)
        self.Q = torch.zeros((R, R), dtype=torch.float64)
        self.count = 0
        self._a_dev = {}

    @property
    def passthrough(self) -> bool:
        return len(self.parts) == 1

    def block(self, task: int) -> Tuple[int, int]:
        i = self.tasks.index(task)
        start = sum(self.r_dims[:i])
        return start, start + self.r_dims[i]

    def accumulate(self, task: int, x: torch.Tensor):
        if task not in self.tasks or self.passthrough:
            return
        in_dim = self.a_comb.shape[1]
        if x.shape[-1] != in_dim:
            raise RuntimeError(f"SSR: input feature size {x.shape[-1]} != LoRA in_features {in_dim}")
        key = (x.device, )
        a = self._a_dev.get(key)
        if a is None:
            a = self.a_comb.to(device=x.device, dtype=torch.float32)
            self._a_dev[key] = a
        xx = x.detach().reshape(-1, in_dim).to(torch.float32)
        z = xx @ a.T                                   # (N, R)
        s, e = self.block(task)
        self.G += (z.T @ z).to("cpu", torch.float64)
        self.Q[s:e] += (z[:, s:e].T @ z).to("cpu", torch.float64)
        self.count += int(xx.shape[0])

    def solve(self, eps: float) -> Tuple[LoraFactors, dict]:
        if self.passthrough:
            _, f = self.parts[0]
            return f, {"passthrough": True}
        if self.count == 0:
            raise RuntimeError("SSR: module received no calibration activations")
        if eps < 0:
            raise ValueError("ridge_eps must be >= 0")
        n = float(self.count)
        g = self.G / n + eps * torch.eye(self.G.shape[0], dtype=torch.float64)
        q = self.Q / n
        r = torch.linalg.solve(g, q.T).T              # R = Q G^-1  (G symmetric)
        cond = float(torch.linalg.cond(g))
        b = self.b_comb.to(torch.float64) @ r
        out = LoraFactors(b.to(torch.float32), self.a_comb.clone(), 1.0)
        return out, {"passthrough": False, "cond": cond, "tokens": self.count, "rank": int(self.a_comb.shape[0])}


def ssr_batch_stats(a_list: Sequence[torch.Tensor], xs: Sequence[torch.Tensor]):
    """Reference (non-streaming) G, Q for tests: xs[k] = all tokens (N_k, in) of task k."""
    a = torch.cat(a_list, dim=0).to(torch.float64)
    G = torch.zeros((a.shape[0], a.shape[0]), dtype=torch.float64)
    Q = torch.zeros_like(G)
    off = 0
    for k, x in enumerate(xs):
        z = x.to(torch.float64) @ a.T
        r = a_list[k].shape[0]
        G += z.T @ z
        Q[off:off + r] += z[:, off:off + r].T @ z
        off += r
    return G, Q
