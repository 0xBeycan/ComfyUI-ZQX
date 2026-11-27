"""Phase 2: three-phase curve (pure) and the Scheduled LoRA (Bypass) nodes."""
import pytest
import torch

from conftest import requires_comfy
from zqx.core.schedule import three_phase_curve, three_phase_half_widths, validate_three_phase


# ----------------------------------------------------------------------------------------------------------------
# pure curve
# ----------------------------------------------------------------------------------------------------------------
def test_curve_hard_plateaus():
    f = lambda s: three_phase_curve(s, 0.4, 0.7, 1.0, 0.85, 0.35, 0.0)
    assert [f(s) for s in (1.0, 0.86, 0.85)] == [0.4, 0.4, 0.4]
    assert [f(s) for s in (0.849, 0.6, 0.351)] == [0.7, 0.7, 0.7]
    assert [f(s) for s in (0.35, 0.2, 0.0)] == [1.0, 1.0, 1.0]


def test_curve_ramps_centred_and_linear():
    f = lambda s: three_phase_curve(s, 0.0, 1.0, 3.0, 0.8, 0.4, 0.1)
    assert [f(s) for s in (0.85, 0.75, 0.45, 0.35)] == pytest.approx([0.0, 1.0, 1.0, 3.0], abs=1e-12)
    assert (f(0.9), f(0.6), f(0.3)) == (0.0, 1.0, 3.0)
    assert f(0.8) == pytest.approx(0.5) and f(0.4) == pytest.approx(2.0)       # mean of the two plateaus
    assert f(0.825) == pytest.approx(0.25) and f(0.375) == pytest.approx(2.5)  # linear inside the ramp
    assert three_phase_half_widths(0.8, 0.4, 0.1) == pytest.approx((0.05, 0.05))


def test_curve_clipping_no_overlap_inside_unit_interval():
    # boundaries 0.05 apart, blend 0.2 -> each half-width shrinks to 0.025 (ramps touch, never overlap)
    h_hi, h_lo = three_phase_half_widths(0.95, 0.9, 0.2)
    assert h_hi == pytest.approx(0.025) and h_lo == pytest.approx(0.025)
    assert 0.95 - h_hi >= 0.9 + h_lo - 1e-12
    # near the edges: the ramp may not leave [0, 1]
    h_hi, h_lo = three_phase_half_widths(0.98, 0.01, 0.2)
    assert h_hi == pytest.approx(0.02) and h_lo == pytest.approx(0.01)
    f = lambda s: three_phase_curve(s, 2.0, 1.0, -1.0, 0.98, 0.01, 0.2)
    assert f(1.0) == 2.0 and f(0.0) == -1.0 and f(0.98) == pytest.approx(1.5)
    # continuity on a fine grid (slope bounded by |delta| / width)
    grid = [i / 4000 for i in range(4001)]
    vals = [three_phase_curve(s, 2.0, 1.0, -1.0, 0.95, 0.9, 0.2) for s in grid]
    assert max(abs(a - b) for a, b in zip(vals, vals[1:])) < 0.03
    # boundary at 1.0: no room above, hard step there
    assert three_phase_half_widths(1.0, 0.5, 0.1)[0] == 0.0


def test_curve_invalid_boundaries_and_negatives():
    for args in ((0.35, 0.85, 0.0), (0.5, 0.5, 0.0), (1.2, 0.3, 0.0), (0.8, -0.1, 0.0), (0.8, 0.3, 0.25)):
        with pytest.raises(ValueError):
            validate_three_phase(*args)
    with pytest.raises(ValueError):
        three_phase_curve(0.5, 1, 1, 1, 0.3, 0.6, 0.0)
    f = lambda s: three_phase_curve(s, -0.5, -1.0, 0.25, 0.85, 0.35, 0.0)
    assert (f(0.9), f(0.5), f(0.1)) == (-0.5, -1.0, 0.25)


# ----------------------------------------------------------------------------------------------------------------
# through ComfyUI
# ----------------------------------------------------------------------------------------------------------------
def _setup(kind):
    import tiny_models as tm
    if kind == "qwen":
        return tm.qwen_image(2), tm.qwen_cond(1), tm.qwen_cond(2), tm.qwen_latent(8, 8), 2.0
    return tm.z_image(2), tm.zimage_cond(1), tm.zimage_cond(2), tm.zimage_latent(8, 8), 1.0


@requires_comfy
@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_equals_existing_scheduled_lora_with_block_weights(kind):
    import comfy.model_management as mm
    import lora_utils as lu
    import tiny_models as tm
    from zqx.adapters import get_adapter
    from zqx.patches.bypass_lora import INJECTION_KEY
    from zqx.patches.lora_schedules import scheduled_bypass, scheduled_entries
    from zqx.patches.runtime_lora import install_runtime_lora, load_lora_patches
    p, pos, neg, lat, cfg = _setup(kind)
    sd = lu.make_lora(kind, seed=3, rank=4, alpha=2.0)
    bw = "0:0.5, other:0.8"
    pk, _ = load_lora_patches(p, sd)
    entries, _ = scheduled_entries(get_adapter(p), pk, 0.9, 0.9, 1.0, 0.0, bw)
    m_rt, _ = install_runtime_lora(p, entries, "zqx_test_rt")
    m_bp, lines, info = scheduled_bypass(p, [("lora_a", sd, 0.9, 0.9, 0.9, 1.0)], 0.85, 0.35, 0.05, bw)
    assert info[0]["path"] == "bypass" and INJECTION_KEY in m_bp.injections     # block weights force bypass
    lat0 = torch.zeros_like(lat)
    ref = tm.sample(m_rt, pos, neg, lat0, steps=3, cfg=cfg)
    out = tm.sample(m_bp, pos, neg, lat0, steps=3, cfg=cfg)
    mm.unload_all_models()
    assert torch.allclose(out, ref, atol=2e-5), (out - ref).abs().max()


@requires_comfy
@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_constant_rows_use_add_patches_no_injection(kind):
    import comfy.model_management as mm
    import comfy.sd
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.bypass_lora import INJECTION_KEY
    from zqx.patches.lora_schedules import scheduled_bypass
    p, pos, neg, lat, cfg = _setup(kind)
    sd = lu.make_lora(kind, seed=3)
    m, lines, info = scheduled_bypass(p, [("lora_a", sd, 0.7, 0.7, 0.7, 1.0)], 0.85, 0.35, 0.05, "")
    assert info[0]["path"] == "merge" and INJECTION_KEY not in m.injections and len(m.patches) > 0
    assert len(p.patches) == 0                                           # incoming patcher untouched
    lat0 = torch.zeros_like(lat)
    ref = tm.sample(comfy.sd.load_lora_for_models(p, None, sd, 0.7, 0)[0], pos, neg, lat0, steps=3, cfg=cfg)
    out = tm.sample(m, pos, neg, lat0, steps=3, cfg=cfg)
    mm.unload_all_models()
    assert torch.equal(out, ref)
    # all-zero row: skipped, nothing installed
    m0, lines0, info0 = scheduled_bypass(p, [("lora_a", sd, 0.0, 0.0, 0.0, 0.5)], 0.85, 0.35, 0.05, "")
    assert info0[0]["path"] == "skipped" and m0 is p and "not applied" in lines0[0]
    if kind == "zimage":
        assert info[0]["offset_keys"] > 0 and f"({info[0]['offset_keys']} offset keys)" in lines[0]


@requires_comfy
def test_uncond_factor_only_on_uncond_chunks():
    import comfy.model_management as mm
    import comfy.sd
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.lora_schedules import scheduled_bypass
    p = tm.qwen_image(2)
    sd = lu.make_lora("qwen", seed=3)
    m, _, info = scheduled_bypass(p, [("lora_a", sd, 0.8, 0.8, 0.8, 0.5)], 0.85, 0.35, 0.0, "")
    assert info[0]["path"] == "bypass"
    x = tm.qwen_latent(8, 8, batch=2)
    ctx = torch.cat([tm.qwen_cond(1)[0][0], tm.qwen_cond(2)[0][0]])

    def run(patcher):
        mm.load_models_gpu([patcher])
        return tm.direct_call(patcher, x, 0.6, ctx, cond_or_uncond=[0, 1])
    out = run(m)
    full = run(comfy.sd.load_lora_for_models(p, None, sd, 0.8, 0)[0])
    half = run(comfy.sd.load_lora_for_models(p, None, sd, 0.4, 0)[0])
    mm.unload_all_models()
    assert torch.allclose(out[0], full[0], atol=1e-5) and torch.allclose(out[1], half[1], atol=1e-5)
    assert not torch.allclose(out[1], full[1], atol=1e-4)


@requires_comfy
def test_scales_follow_three_phase_curve_in_sampler():
    import comfy.model_management as mm
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.bypass_lora import engine_of
    from zqx.patches.lora_schedules import scheduled_bypass
    p, pos, neg, lat, cfg = _setup("zimage")
    sd = lu.make_lora("zimage", seed=3)
    m, _, _ = scheduled_bypass(p, [("lora_a", sd, 0.2, 0.6, 1.1, 1.0)], 0.8, 0.4, 0.1, "")
    eng = engine_of(m)
    log = []
    orig = eng.row_scales

    def spy(sigma, cou, b):
        r = orig(sigma, cou, b)
        log.append((sigma, r[eng.registry[0].uid]))
        return r
    eng.row_scales = spy
    tm.sample(m, pos, neg, torch.zeros_like(lat), steps=8, cfg=cfg)
    mm.unload_all_models()
    assert len({round(s, 6) for s, _ in log}) >= 6
    for s, v in log:
        assert v == pytest.approx(three_phase_curve(s, 0.2, 0.6, 1.1, 0.8, 0.4, 0.1), abs=1e-12)


@requires_comfy
def test_nodes_report_and_stack(tmp_path, monkeypatch):
    import comfy.model_management as mm
    import folder_paths
    import lora_utils as lu
    import tiny_models as tm
    from safetensors.torch import save_file
    from zqx.nodes.lora_nodes import ZQXScheduledLoRABypass, ZQXScheduledLoRAStackBypass
    from zqx.patches.bypass_lora import registry_of
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "loras", ([str(tmp_path)], {".safetensors"}))
    if hasattr(folder_paths, "filename_list_cache"):
        folder_paths.filename_list_cache.clear()
    for i in range(3):
        save_file(lu.make_lora("zimage", seed=10 + i, rank=3, alpha=3.0), str(tmp_path / f"l{i}.safetensors"))
    p, pos, neg, lat, cfg = _setup("zimage")
    m1, rep1 = ZQXScheduledLoRABypass().apply(p, "l0.safetensors", 0.4, 0.8, 1.0, 1.0, 0.85, 0.35, 0.05, "", False)
    assert "l0.safetensors: bypass;" in rep1 and "offset keys" in rep1 and "early 0.4 (sigma >= 0.85)" in rep1
    kw = {}
    for i, (n, e, mi, l, uf) in enumerate([("l1.safetensors", 0.5, 0.5, 0.5, 1.0), ("None", 1, 1, 1, 1),
                                           ("l2.safetensors", 1.0, 0.0, 0.0, 1.0), ("None", 1, 1, 1, 1)], start=1):
        kw.update({f"lora_{i}": n, f"strength_early_{i}": e, f"strength_mid_{i}": mi, f"strength_late_{i}": l,
                   f"uncond_factor_{i}": uf})
    m2, rep2 = ZQXScheduledLoRAStackBypass().apply(m1, 0.85, 0.35, 0.0, "", False, **kw)
    assert "l1.safetensors: merge;" in rep2 and "l2.safetensors: bypass;" in rep2
    assert [r.name for r in registry_of(m2)] == ["l0.safetensors", "l2.safetensors"]
    assert [r.name for r in registry_of(m1)] == ["l0.safetensors"]
    out = tm.sample(m2, pos, neg, torch.zeros_like(lat), steps=2, cfg=cfg)
    mm.unload_all_models()
    assert torch.isfinite(out).all()
    kw_none = {k: ("None" if k.startswith("lora_") else v) for k, v in kw.items()}
    with pytest.raises(ValueError, match="every slot is None"):
        ZQXScheduledLoRAStackBypass().apply(p, 0.85, 0.35, 0.0, "", False, **kw_none)
    with pytest.raises(ValueError, match="sigma_late_start"):
        ZQXScheduledLoRABypass().apply(p, "l0.safetensors", 0.4, 0.8, 1.0, 1.0, 0.3, 0.5, 0.05, "", False)
