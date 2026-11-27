"""Phase 5: ZQX LoRA Output Gating (LoRAtorio / composite / switch)."""
import math

import pytest
import torch

from conftest import requires_comfy
from zqx.core import gating as G


def test_softmin_and_patches():
    sims = torch.tensor([[[0.9, 0.1], [0.5, 0.5], [0.2, 0.9]]])          # (B=1, N=3, P=2)
    w = G.softmin(sims, 0.1)
    assert torch.allclose(w.sum(1), torch.ones(1, 2))
    assert w[0, 2, 0] > w[0, 1, 0] > w[0, 0, 0]                           # lower similarity -> higher weight
    assert torch.equal(G.softmin(sims, math.inf), torch.full_like(sims, 1 / 3))
    m = torch.arange(30.0).reshape(1, 5, 6)
    pv = G.patch_vectors(m, 2)
    assert pv.shape == (1, 9, 4) and torch.equal(pv[0, 0], torch.tensor([0.0, 1, 6, 7]))
    assert torch.equal(pv[0, 6], torch.tensor([24.0, 25, 0, 0]))           # zero-padded last row
    up = G.upsample_patch_weights(torch.arange(9.0).reshape(1, 1, 9), 2, 5, 6)
    assert up.shape == (1, 1, 5, 6) and up[0, 0, 4, 5] == 8 and up[0, 0, 1, 1] == 0
    assert G.loratorio_tau(1.0, 10) == math.inf
    assert G.loratorio_tau(0.5, 10) == pytest.approx(1 / 5000) and G.loratorio_tau(0.2, 10) < G.loratorio_tau(0.5, 10)
    assert [G.switch_index(s, 3) for s in range(5)] == [0, 1, 2, 0, 1]


def _two_row_model(kind="zimage"):
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.bypass_lora import BypassRow, install_bypass_rows
    from zqx.patches.runtime_lora import load_lora_patches
    p = tm.z_image(2) if kind == "zimage" else tm.qwen_image(2)
    rows = []
    for name, seed in (("lora_a", 3), ("lora_b", 4)):
        pk, _ = load_lora_patches(p, lu.make_lora(kind, seed=seed, rank=4, scale=0.2))
        rows.append(BypassRow.make(name, pk, lambda s: 1.0))
    m, _ = install_bypass_rows(p, rows)
    ma, _ = install_bypass_rows(p, [rows[0]])
    mb, _ = install_bypass_rows(p, [rows[1]])
    return p, m, ma, mb


def _call(patcher, x, sigma, ctx, cou=None):
    import comfy.model_management as mm
    import tiny_models as tm
    mm.load_models_gpu([patcher])
    out = tm.direct_call(patcher, x, sigma, ctx, cond_or_uncond=cou)
    return out


@requires_comfy
def test_composite_mean_loratorio_formula_and_window():
    import comfy.model_management as mm
    import tiny_models as tm
    from zqx.patches.output_gating import install
    p, m, ma, mb = _two_row_model()
    x = tm.zimage_latent(8, 8)
    ctx = tm.zimage_cond(1)[0][0]
    va, vb, vbase = _call(ma, x, 0.6, ctx), _call(mb, x, 0.6, ctx), _call(p, x, 0.6, ctx)
    gc, pc, _ = install(m, "composite", 10.0, False, 1.0, 0.0, 0.5)
    out = _call(gc, x, 0.6, ctx)
    assert torch.allclose(out, 0.5 * (va + vb), atol=1e-5) and pc.forwards[-1] == 2
    gl, pl, _ = install(m, "loratorio", 10.0, False, 0.9, 0.3, 0.5)
    out = _call(gl, x, 0.6, ctx)
    w = pl.last_weights
    assert torch.allclose(w.sum(1), torch.ones_like(w[:, 0]), atol=1e-6) and pl.forwards[-1] == 3
    # independent recomputation of Omega and the mix (denoised = x - sigma * v is affine in v)
    v = [(x - o) / 0.6 for o in (va, vb)]
    vb0 = (x - vbase) / 0.6
    pb = G.patch_vectors(vb0.mean(1), 2)
    sims = torch.stack([G.patch_cosine(G.patch_vectors(t.mean(1), 2), pb) for t in v], 1)
    ww = G.upsample_patch_weights(G.softmin(sims, G.loratorio_tau(0.6, 10.0)), 2, 8, 8)
    exp = x - 0.6 * (ww[:, :1] * v[0] + ww[:, 1:] * v[1])
    assert torch.allclose(out, exp, atol=1e-4), (out - exp).abs().max()
    # outside the window: one forward, identical to the ungated model
    out = _call(gl, x, 0.95, ctx)
    assert pl.forwards[-1] == 1 and torch.equal(out, _call(m, x, 0.95, ctx))
    mm.unload_all_models()


@requires_comfy
def test_recentering_only_touches_uncond_chunks():
    import comfy.model_management as mm
    import tiny_models as tm
    from zqx.patches.output_gating import install
    p, m, ma, mb = _two_row_model("qwen")
    x = tm.qwen_latent(8, 8, batch=2)
    x[1] = x[0]
    ctx = torch.cat([tm.qwen_cond(1)[0][0], tm.qwen_cond(2)[0][0]])
    g1, _, _ = install(m, "composite", 10.0, False, 1.0, 0.0, 1.0)
    g5, _, _ = install(m, "composite", 10.0, False, 1.0, 0.0, 0.5)
    o1 = _call(g1, x, 0.6, ctx, [0, 1])
    o5 = _call(g5, x, 0.6, ctx, [0, 1])
    base = _call(p, x, 0.6, ctx, [0, 1])
    mm.unload_all_models()
    assert torch.equal(o1[0], o5[0]) and not torch.allclose(o1[1], o5[1])
    assert torch.allclose(o5[1], 0.5 * o1[1] + 0.5 * base[1], atol=1e-5)


@requires_comfy
def test_switch_cycles_and_face_bias():
    import comfy.model_management as mm
    import tiny_models as tm
    from zqx.patches.output_gating import install
    p, m, ma, mb = _two_row_model()
    g, patch, _ = install(m, "switch", 10.0, True, 1.0, 0.0, 0.5)
    tm.sample(g, tm.zimage_cond(1), tm.zimage_cond(2), torch.zeros(1, 16, 8, 8), steps=5)
    names = [b[0] for _, b in patch.branch_log]
    assert names == ["lora_a", "lora_b", "joint", "lora_a", "lora_b"] and all(f == 1 for f in patch.forwards)
    x = tm.zimage_latent(8, 8)
    ctx = tm.zimage_cond(1)[0][0]
    gf, _, _ = install(m, "composite", 10.0, False, 1.0, 0.0, 0.5, face_mask=torch.ones(64, 64), face_index=1)
    assert torch.allclose(_call(gf, x, 0.6, ctx), _call(mb, x, 0.6, ctx), atol=1e-5)
    mm.unload_all_models()
    with pytest.raises(ValueError, match="no ZQX bypass rows"):
        install(p, "composite", 10.0, False, 1.0, 0.0, 0.5)


@requires_comfy
def test_gating_wrapper_sits_outside_bypass_wrapper():
    import comfy.patcher_extension as pe
    import lora_utils as lu
    from zqx.patches.bypass_lora import WRAPPER_KEY as BK, BypassRow, install_bypass_rows
    from zqx.patches.output_gating import WRAPPER_KEY as GK, install
    from zqx.patches.runtime_lora import load_lora_patches
    p, m, _, _ = _two_row_model()
    g, _, _ = install(m, "loratorio", 10.0, False, 1.0, 0.0, 0.5)
    keys = list(g.wrappers[pe.WrappersMP.DIFFUSION_MODEL])
    assert keys.index(GK) == keys.index(BK) - 1
    assert GK not in m.wrappers[pe.WrappersMP.DIFFUSION_MODEL]             # incoming untouched
    pk, _ = load_lora_patches(p, lu.make_lora("zimage", seed=9))
    g2, _ = install_bypass_rows(g, [BypassRow.make("lora_c", pk, lambda s: 1.0)])
    keys = list(g2.wrappers[pe.WrappersMP.DIFFUSION_MODEL])
    assert keys.index(GK) < keys.index(BK)
    with pytest.raises(ValueError, match="already gated"):
        install(g, "loratorio", 10.0, False, 1.0, 0.0, 0.5)
