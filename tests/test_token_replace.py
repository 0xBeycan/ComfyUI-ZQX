"""Phase 6: ZQX Token Replace Reference."""
import pytest
import torch

from conftest import requires_comfy
from zqx.core import token_replace as TR


def test_local_shuffle_stays_inside_window():
    g = torch.Generator().manual_seed(1)
    h, w, win = 7, 8, 3
    perm = TR.local_shuffle_perm(h, w, win, g)
    assert sorted(perm.tolist()) == list(range(h * w))
    moved = 0
    for q, src in enumerate(perm.tolist()):
        assert (q // w) // win == (src // w) // win and (q % w) // win == (src % w) // win
        moved += q != src
    assert moved > 0
    assert torch.equal(TR.local_shuffle_perm(h, w, 0), torch.arange(h * w))
    assert torch.equal(TR.local_shuffle_perm(h, w, 3, torch.Generator().manual_seed(5)),
                       TR.local_shuffle_perm(h, w, 3, torch.Generator().manual_seed(5)))


def test_masks_and_translation_mapping():
    m = torch.zeros(16, 16)
    m[4:8, 4:8] = 1
    assert int(TR.morph_mask(m, 1).sum()) == 36 and int(TR.morph_mask(m, -1).sum()) == 4
    tok = TR.token_mask(m, 8, 8)
    assert tok.sum() == 4 and tok[2:4, 2:4].all()
    ref = torch.zeros(6, 6, dtype=torch.bool)
    ref[1:3, 1:3] = True
    tgt = torch.zeros(5, 7, dtype=torch.bool)
    tgt[2:4, 3:5] = True                                # ref shifted by (1, 2), different grid size
    t_idx, r_idx, off = TR.translation_mapping(tgt, ref)
    assert off == (1, 2) and t_idx.numel() == 4
    for t, r in zip(t_idx.tolist(), r_idx.tolist()):
        assert (t // 7 - 1, t % 7 - 2) == (r // 6, r % 6)
    with pytest.raises(ValueError, match="empty"):
        TR.centroid(torch.zeros(3, 3, dtype=torch.bool))


@requires_comfy
def test_only_masked_tokens_change_in_block_patch():
    import tiny_models as tm
    from zqx.adapters import get_adapter
    from zqx.patches import passes
    from zqx.patches.token_replace import TokenReplacePatch
    p = tm.z_image(2)
    mask = torch.zeros(64, 64)
    mask[16:48, 0:32] = 1
    patch = TokenReplacePatch(get_adapter(p), torch.zeros(1, 16, 8, 8), mask, None, 0.5, "all", 0, 0, "forward_noise", True)
    patch.mapping = patch.build_mapping(4, 4, 4, 4, 0.7)
    patch.n_ref = 16
    ref = torch.randn(2, 16, 256)
    patch.store = {1: ref}
    img = torch.randn(2, 16 + 16, 256)                  # 16 image tokens + 16 padding tokens
    patch.state = "inject"
    with passes.entry("enter", patch):
        out = patch.block_patch({"img": img, "txt": torch.zeros(2, 32, 256), "block_index": 1})["img"]
    t_idx, r_idx = patch.mapping
    changed = (out != img).any(-1).any(0)
    assert set(torch.nonzero(changed).flatten().tolist()) == set(t_idx.tolist())
    assert torch.equal(out[:, t_idx], ref[:, r_idx]) and patch.last_counts["replaced"] == t_idx.numel() == 4
    with passes.entry("enter", patch):                    # unselected / uncaptured block raises loudly
        with pytest.raises(Exception, match="not captured"):
            patch.block_patch({"img": img, "txt": torch.zeros(2, 32, 256), "block_index": 0})


def _setup(kind):
    import tiny_models as tm
    if kind == "qwen":
        return tm.qwen_image(2), tm.qwen_latent(8, 8, seed=7), tm.qwen_cond(1)[0][0]
    return tm.z_image(2), tm.zimage_latent(8, 8, seed=7), tm.zimage_cond(1)[0][0]


def _call(patcher, x, sigma, ctx):
    import comfy.model_management as mm
    import tiny_models as tm
    mm.load_models_gpu([patcher])
    return tm.direct_call(patcher, x, sigma, ctx)


@requires_comfy
@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_identity_reference_and_below_tau(kind):
    import comfy.model_management as mm
    from zqx.patches.token_replace import install
    p, lat, ctx = _setup(kind)
    raw = lat if kind == "zimage" else lat[:, :, 0]
    mask = torch.zeros(64, 64)
    mask[8:48, 16:56] = 1
    m, patch = install(p, ref_latent=raw, ref_mask=mask, target_mask=None, tau_sigma=0.5, blocks="all",
                       shuffle_window=0, mask_morph_px=0, ref_traj="forward_noise", ref_loras_off=True)
    # target input == the reference branch's input -> the replaced tokens are the target's own -> unchanged output
    x = patch.ref._ref_input(lat, 0.7)
    base = _call(p, x, 0.7, ctx)
    out = _call(m, x, 0.7, ctx)
    assert patch.calls_patched == 1 and patch.injected and torch.allclose(out, base, atol=1e-5)
    # a different target changes the output
    out2 = _call(m, lat, 0.7, ctx)
    assert not torch.allclose(out2, _call(p, lat, 0.7, ctx), atol=1e-4)
    # below tau: one forward, bitwise unchanged
    n = patch.calls_patched
    assert torch.equal(_call(m, lat, 0.5, ctx), _call(p, lat, 0.5, ctx)) and patch.calls_patched == n
    mm.unload_all_models()


@requires_comfy
def test_reference_branch_without_lora_rows():
    import comfy.model_management as mm
    import lora_utils as lu
    from zqx.patches.bypass_lora import BypassRow, install_bypass_rows
    from zqx.patches.runtime_lora import load_lora_patches
    from zqx.patches.token_replace import install
    p, lat, ctx = _setup("zimage")
    pk, _ = load_lora_patches(p, lu.make_lora("zimage", seed=3, scale=0.3))
    pl, _ = install_bypass_rows(p, [BypassRow.make("lora_a", pk, lambda s: 1.0)])
    mask = torch.ones(64, 64)
    kw = dict(ref_latent=lat, ref_mask=mask, target_mask=None, tau_sigma=0.5, blocks="0", shuffle_window=3,
              mask_morph_px=5, ref_traj="forward_noise")
    stores = {}
    for name, model, off in (("base", p, True), ("lora_off", pl, True), ("lora_on", pl, False)):
        m, patch = install(model, ref_loras_off=off, **kw)
        _call(m, lat, 0.8, ctx)
        stores[name] = patch.store[0]
        if model is pl:
            assert patch.ref_rows_active == (frozenset() if off else None)
    mm.unload_all_models()
    assert torch.equal(stores["base"], stores["lora_off"]) and not torch.allclose(stores["base"], stores["lora_on"])


@requires_comfy
def test_node_report_and_sampler(tmp_path):
    import comfy.model_management as mm
    import tiny_models as tm
    from zqx.nodes.attention_nodes import ZQXTokenReplaceReference
    p = tm.qwen_image(2)
    mask = torch.zeros(1, 64, 64)
    mask[:, 0:32, 0:32] = 1
    tgt = torch.zeros(1, 64, 64)
    tgt[:, 32:64, 32:64] = 1
    m, rep = ZQXTokenReplaceReference().apply(p, {"samples": tm.qwen_latent(8, 8)[:, :, 0]}, mask, 0.6, "all", 3, 0,
                                              "forward_noise", True, target_mask=tgt, seed=2)
    assert "4x4" in rep and "4 tokens inside ref_mask" in rep
    out = tm.sample(m, tm.qwen_cond(1), tm.qwen_cond(2), torch.zeros(1, 16, 1, 8, 8), steps=3, cfg=2.0)
    mm.unload_all_models()
    assert torch.isfinite(out).all()
