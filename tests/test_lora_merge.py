"""Phase 3: NP-LoRA merge, SSR-Merge, LoRA Arithmetic norm_cap, LoRA Surgery DELLA."""
import math

import pytest
import torch

from conftest import requires_comfy
from zqx.core import lora_math as LM
from zqx.core import lora_surgery as LS
from zqx.core.lora_io import LoraFactors, concat_factors
from zqx.core.lora_merge import (SSRUnit, energy_in_input_basis, energy_rank, np_lora_module, right_basis,
                                 ssr_batch_stats)


def _f(out_d, in_d, r, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return LoraFactors(torch.randn(out_d, r, generator=g), torch.randn(r, in_d, generator=g), scale)


# ----------------------------------------------------------------------------------------------------------------
# NP-LoRA (pure)
# ----------------------------------------------------------------------------------------------------------------
def test_energy_rank():
    s = torch.tensor([3.0, 2.0, 1.0, 0.0])
    assert energy_rank(s, 1.0) == 3 and energy_rank(s, 9 / 14) == 1 and energy_rank(s, 0.65) == 2
    assert energy_rank(torch.zeros(3), 0.9) == 0


def test_np_mu_zero_is_plain_concat_and_large_mu_removes_projection():
    c, r = _f(12, 10, 3, 1, 0.5), concat_factors([(1.0, _f(12, 10, 2, 2)), (0.7, _f(12, 10, 2, 3))])
    out, info = np_lora_module(c, r, 0.0, 0.0, 0.9)
    assert torch.allclose(out.dense(), c.dense() + r.dense(), atol=1e-5)
    assert info["char_energy_in_VR_after"] == pytest.approx(info["char_energy_in_VR_before"], rel=1e-9)
    out, info = np_lora_module(c, r, 1e8, 0.0, 0.9)
    assert info["char_energy_in_VR_before"] > 0.05 and info["char_energy_in_VR_after"] < 1e-12
    # dense formula: dW_R + dW_C (I - c V V^T), V = top-k right singular vectors of dense dW_R
    for mu in (0.5, 3.0):
        out, info = np_lora_module(c, r, mu, 0.0, 0.9)
        _, s, vh = torch.linalg.svd(r.dense(), full_matrices=False)
        k = energy_rank(s, 0.9)
        v = vh[:k].T
        cc = mu / (1 + mu)
        exp = r.dense() + c.dense() @ (torch.eye(10, dtype=torch.float64) - cc * v @ v.T)
        assert info["k_real"] == k and info["rank_out"] == r.rank + c.rank
        assert torch.allclose(out.dense(), exp, atol=1e-5)


def test_np_mu_real_symmetric_step():
    c, r = _f(8, 9, 2, 4), _f(8, 9, 3, 5)
    out, info = np_lora_module(c, r, 0.0, 1e8, 0.95)
    v_c, k = right_basis(c, 0.95)
    assert info["k_char"] == k and info["real_energy_in_VC_after"] < 1e-12
    assert torch.allclose(out.dense(), c.dense() + r.dense() @ (torch.eye(9, dtype=torch.float64) - v_c @ v_c.T),
                          atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------
# SSR (pure)
# ----------------------------------------------------------------------------------------------------------------
def test_ssr_streaming_equals_batch_formula():
    fa, fb = _f(6, 5, 2, 1), _f(6, 5, 3, 2)
    unit = SSRUnit([(0, fa), (1, fb)])
    g = torch.Generator().manual_seed(9)
    xa = torch.randn(2, 7, 5, generator=g)
    xb = torch.randn(11, 5, generator=g)
    unit.accumulate(0, xa[0])
    unit.accumulate(0, xa[1])
    unit.accumulate(1, xb[:4])
    unit.accumulate(1, xb[4:])
    G, Q = ssr_batch_stats([fa.down, fb.down], [xa.reshape(-1, 5), xb])
    assert torch.allclose(unit.G, G, atol=1e-4) and torch.allclose(unit.Q, Q, atol=1e-4)
    assert unit.count == 25
    out, info = unit.solve(1e-3)
    n = 25.0
    R = (Q / n) @ torch.linalg.inv(G / n + 1e-3 * torch.eye(5, dtype=torch.float64))
    b = torch.cat([fa.up, fb.up], 1).double() @ R
    assert torch.allclose(out.up.double(), b, atol=1e-4) and torch.equal(out.down, unit.a_comb)
    assert info["cond"] > 1 and info["tokens"] == 25
    unit.accumulate(2, xb)              # a task that does not touch the unit
    assert unit.count == 25


def test_ssr_single_task_passthrough_and_identical_inputs_average():
    fa = _f(6, 5, 2, 1, 0.3)
    u1 = SSRUnit([(0, fa)])
    out, info = u1.solve(1e-4)
    assert info["passthrough"] and torch.allclose(out.dense(), fa.dense())
    with pytest.raises(RuntimeError, match="no calibration"):
        SSRUnit([(0, fa), (1, _f(6, 5, 2, 3))]).solve(1e-4)
    # same tokens for every task -> R = I / K -> the merge is the mean of the LoRAs (not the sum)
    fb = _f(6, 5, 2, 2)
    unit = SSRUnit([(0, fa), (1, fb)])
    x = torch.randn(200, 5, generator=torch.Generator().manual_seed(3))
    unit.accumulate(0, x)
    unit.accumulate(1, x)
    out, _ = unit.solve(1e-9)
    assert torch.allclose(out.dense(), 0.5 * (fa.dense() + fb.dense()), atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------
# norm_cap / DELLA (pure)
# ----------------------------------------------------------------------------------------------------------------
def test_norm_cap_op():
    f1, f2 = _f(7, 6, 2, 1, 0.1), _f(7, 6, 3, 2, 1.0)
    out, info = LM.op_norm_cap(f1, f2, 0.5)
    n1, n2 = float(f1.dense().norm()), float(f2.dense().norm())
    c = min(1.0, 0.5 * n1 / n2)
    assert c < 1 and info["norm_cap_scale"] == pytest.approx(c) and info["norm1"] == pytest.approx(n1)
    assert torch.allclose(out.dense(), f1.dense() + c * f2.dense(), atol=1e-6)
    assert float((out.dense() - f1.dense()).norm()) <= 0.5 * n1 + 1e-6
    out, info = LM.op_norm_cap(f1, f2, 1e6)          # already below the cap -> plain add
    assert info["norm_cap_scale"] == 1.0


def test_della_probabilities_unbiased_deterministic():
    f = _f(5, 4, 8, 1)
    up = f.folded().up
    p = LS.della_drop_probabilities(up, 0.5, 0.2)
    for i in range(5):
        order = torch.argsort(up[i].abs(), descending=True)
        assert p[i, order[0]] == pytest.approx(0.4) and p[i, order[-1]] == pytest.approx(0.4 + 0.2 * 7 / 8)
        assert torch.all(p[i, order[1:]] > p[i, order[:-1]])          # drop prob rises as magnitude falls
    g = torch.Generator().manual_seed(0)
    acc = torch.zeros(5, 4, dtype=torch.float64)
    n = 3000
    for _ in range(n):
        acc += LS.della_up(f, 0.5, 0.2, g).dense()
    assert torch.allclose(acc / n, f.dense(), atol=0.25 * float(f.dense().abs().max()))
    a = LS.della_up(f, 0.5, 0.2, torch.Generator().manual_seed(7)).dense()
    b = LS.della_up(f, 0.5, 0.2, torch.Generator().manual_seed(7)).dense()
    assert torch.equal(a, b)
    d = LS.dare_up(f, 0.3, torch.Generator().manual_seed(7)).dense()
    e = LS.della_up(f, 0.3, 0.0, torch.Generator().manual_seed(7)).dense()
    assert torch.allclose(d, e, atol=1e-6)                             # epsilon 0 == DARE
    with pytest.raises(ValueError):
        LS.della_up(f, 0.05, 0.2, g)


# ----------------------------------------------------------------------------------------------------------------
# through ComfyUI
# ----------------------------------------------------------------------------------------------------------------
def _roundtrip_delta(p, factors, tmp_path, name="out.safetensors"):
    """factors (model-key space) -> file -> comfy.lora.load_lora -> calculate_weight - W."""
    import comfy.lora
    import comfy.utils
    from safetensors.torch import save_file
    from zqx.core.lora_io import factors_to_state_dict
    fn = str(tmp_path / name)
    save_file(factors_to_state_dict(factors), fn)
    sd = comfy.utils.load_torch_file(fn)
    patches = comfy.lora.load_lora(sd, comfy.lora.model_lora_keys_unet(p.model, {}))
    assert len(patches) * 3 == len(sd)
    msd = p.model.state_dict()
    out = {}
    for k, v in patches.items():
        mk = k if isinstance(k, str) else k[0]
        w = msd[mk].to(torch.float32).clone()
        out[mk] = comfy.lora.calculate_weight([(1.0, v, 1.0, None, None)], w, mk) - msd[mk].float()
    return out


@requires_comfy
@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_np_merge_roundtrip_dense_and_skip(kind, tmp_path):
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.lora_arith import lora_to_slice_space
    from zqx.patches.lora_merge import np_lora_merge
    p = tm.qwen_image(2) if kind == "qwen" else tm.z_image(2)
    char = lu.make_lora(kind, seed=1, rank=4, alpha=2.0)
    r1 = lu.make_lora(kind, seed=2, rank=3)
    r2 = lu.make_lora(kind, seed=3, rank=2, only=lambda s: "mlp" not in s and "feed_forward" not in s)
    skip = "img_mlp" if kind == "qwen" else "feed_forward"
    res, info, _ = np_lora_merge(p, ("c", char, 0.9), [("r1", r1, 1.0), ("r2", r2, 0.5)], 0.5, 0.0, 0.9, skip)
    got = _roundtrip_delta(p, res, tmp_path)
    fc, _, _ = lora_to_slice_space(p, char)
    f1, _, _ = lora_to_slice_space(p, r1)
    f2, _, _ = lora_to_slice_space(p, r2)
    msd = p.model.state_dict()
    exp = {}
    for k in fc:
        mk, off = k
        dc = 0.9 * fc[k].dense()
        dr = f1[k].dense() + (0.5 * f2[k].dense() if k in f2 else 0)
        if skip in mk:
            d = dr + dc
        else:
            _, s, vh = torch.linalg.svd(dr, full_matrices=False)
            v = vh[: energy_rank(s, 0.9)].T
            d = dr + dc @ (torch.eye(dc.shape[1], dtype=torch.float64) - (0.5 / 1.5) * v @ v.T)
        full = exp.get(mk, torch.zeros(msd[mk].shape, dtype=torch.float64))
        if off is None:
            full = full + d
        else:
            full[off[1]:off[1] + off[2]] += d               # slices stay separate: no projection across q/k/v
        exp[mk] = full
    assert set(got) == set(exp)
    for mk in exp:
        assert torch.allclose(got[mk].double(), exp[mk], atol=2e-5), mk
    assert any(v["path"].startswith("skipped") for v in info.values())
    if kind == "zimage":
        assert any("qkv.weight[" in k for k in info)


@requires_comfy
def test_ssr_single_lora_reproduces_and_loads(tmp_path):
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.lora_arith import lora_to_model_space
    from zqx.patches.lora_merge import ssr_merge
    p = tm.z_image(2)
    sd = lu.make_lora("zimage", seed=1, rank=3, alpha=3.0)
    lat = {"samples": torch.zeros(1, 16, 8, 8)}
    res, info, fw = ssr_merge(p, [("a", sd, 0.8, tm.zimage_cond(1))], lat, 0.6, 1e-4)
    assert fw == [0] and all(v["passthrough"] for v in info.values())     # nothing to route: no calibration
    got = _roundtrip_delta(p, res, tmp_path)
    ref, _, _ = lora_to_model_space(p, sd)
    for mk, f in ref.items():
        assert torch.allclose(got[mk].double(), 0.8 * f.dense(), atol=1e-5)


@requires_comfy
@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_ssr_two_loras_calibrates_one_forward_each_and_loads(kind, tmp_path):
    import comfy.model_management as mm
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.lora_arith import lora_to_model_space
    from zqx.patches.lora_merge import ssr_merge
    p = tm.qwen_image(2) if kind == "qwen" else tm.z_image(2)
    cond = tm.qwen_cond if kind == "qwen" else tm.zimage_cond
    lat = {"samples": torch.zeros(1, 16, 1, 8, 8) if kind == "qwen" else torch.zeros(1, 16, 8, 8)}
    a = lu.make_lora(kind, seed=1, rank=3, scale=1e-3)
    b = lu.make_lora(kind, seed=2, rank=2, scale=1e-3)
    res, info, fw = ssr_merge(p, [("a", a, 1.0, cond(1)), ("b", b, 1.0, cond(1))], lat, 0.6, 1e-12)
    mm.unload_all_models()
    assert fw == [1, 1]
    routed = [v for v in info.values() if not v["passthrough"]]
    assert routed and all(v["tokens"] > 0 and math.isfinite(v["cond"]) for v in routed)
    got = _roundtrip_delta(p, res, tmp_path)
    fa, _, _ = lora_to_model_space(p, a)
    fb, _, _ = lora_to_model_space(p, b)
    # tiny LoRAs + the same prompt for both -> activations nearly identical -> the router gives the mean
    for mk in fa:
        exp = 0.5 * (fa[mk].dense() + fb[mk].dense())
        rel = float((got[mk].double() - exp).norm() / exp.norm())
        assert rel < 1e-2, (mk, rel)
    # different prompts -> not the mean anymore
    res2, _, _ = ssr_merge(p, [("a", a, 1.0, cond(1)), ("b", b, 1.0, cond(5, n_txt=4))], lat, 0.6, 1e-12)
    mm.unload_all_models()
    assert any(not torch.allclose(res2[k].dense(), res[k].dense(), atol=1e-7) for k in res)
    # module_filter: mlp-only routing, attention written as the plain sum
    res3, info3, _ = ssr_merge(p, [("a", a, 1.0, cond(1)), ("b", b, 1.0, cond(5, n_txt=4))], lat, 0.6, 1e-12, "mlp")
    mm.unload_all_models()
    attn = [k for k in info3 if (".attn." in k or ".attention." in k)]
    assert attn and all(info3[k].get("filtered_out") for k in attn)


@requires_comfy
def test_merge_nodes_and_tool_options(tmp_path, monkeypatch):
    import comfy.model_management as mm
    import folder_paths
    import lora_utils as lu
    import tiny_models as tm
    from safetensors.torch import save_file
    from zqx.nodes.lora_nodes import ZQXLoRAArithmetic, ZQXLoRASurgery, ZQXNPLoRAMerge, ZQXSSRMerge
    from zqx.patches.lora_arith import combine, lora_to_model_space, norm_cap_keys
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "loras", ([str(tmp_path)], {".safetensors"}))
    if hasattr(folder_paths, "filename_list_cache"):
        folder_paths.filename_list_cache.clear()
    for i in range(3):
        save_file(lu.make_lora("zimage", seed=10 + i, rank=3, alpha=3.0, scale=0.05 * (i + 1)),
                  str(tmp_path / f"l{i}.safetensors"))
    p = tm.z_image(2)
    kw = {"realism_lora_1": "l1.safetensors", "realism_strength_1": 1.0, "realism_lora_2": "l2.safetensors",
          "realism_strength_2": 0.5, "realism_lora_3": "None", "realism_strength_3": 1.0, "realism_lora_4": "None",
          "realism_strength_4": 1.0}
    out = ZQXNPLoRAMerge().run(p, "l0.safetensors", 1.0, 0.5, 0.0, 0.9, "adaLN_modulation", "np", "float32", **kw)
    rel, txt = out["result"]
    assert (tmp_path / rel).exists() and "char energy in V_R" in txt
    lat = {"samples": torch.zeros(1, 16, 8, 8)}
    out = ZQXSSRMerge().run(p, lat, 0.6, 1e-4, "all", "ssr", "float32", lora_1="l0.safetensors", strength_1=1.0,
                            conditioning_1=tm.zimage_cond(1), lora_2="l1.safetensors", strength_2=0.7,
                            conditioning_2=tm.zimage_cond(2), lora_3="None", strength_3=1.0, lora_4="None", strength_4=1.0)
    mm.unload_all_models()
    rel, txt = out["result"]
    assert (tmp_path / rel).exists() and "condition number" in txt and "[1, 1]" in txt
    with pytest.raises(ValueError, match="conditioning_2 is not connected"):
        ZQXSSRMerge().run(p, lat, 0.6, 1e-4, "all", "ssr", "float32", lora_1="l0.safetensors", strength_1=1.0,
                          conditioning_1=tm.zimage_cond(1), lora_2="l1.safetensors", strength_2=0.7, lora_3="None",
                          strength_3=1.0, lora_4="None", strength_4=1.0)
    # norm_cap through the arithmetic node (lora_2 = 6x larger) + scope top_density
    out = ZQXLoRAArithmetic().run(p, "l0.safetensors", "l2.safetensors", "norm_cap", 0.5, 1.0, 1.0, 0.2, 0.0, 64, 0,
                                  "nc", "float32")
    assert "norm_cap (all)" in out["result"][1] and (tmp_path / out["result"][0]).exists()
    out = ZQXLoRAArithmetic().run(p, "l0.safetensors", "l2.safetensors", "norm_cap", 0.5, 1.0, 1.0, 0.2, 0.0, 64, 0,
                                  "nc", "float32", norm_cap_scope="top_density")
    import comfy.utils
    f1, _, _ = lora_to_model_space(p, comfy.utils.load_torch_file(str(tmp_path / "l0.safetensors")))
    f2, _, _ = lora_to_model_space(p, comfy.utils.load_torch_file(str(tmp_path / "l2.safetensors")))
    keys = norm_cap_keys(f1, f2, "top_density", 0.2)
    assert len(keys) == math.ceil(0.2 * len(set(f1) & set(f2)))
    from zqx.patches.lora_arith import expected_dense
    res, info = combine(f1, f2, "norm_cap", 0.5, cap_keys=keys)
    for k in res:
        exp = expected_dense(f1[k], f2[k], "norm_cap", 0.5) if k in keys else f1[k].dense() + f2[k].dense()
        assert torch.allclose(res[k].dense(), exp, atol=1e-5)
    got = _roundtrip_delta(p, res, tmp_path, "nc.safetensors")
    for k in res:
        assert torch.allclose(got[k].double(), res[k].dense(), atol=1e-5)
    # DELLA in surgery: seeded, deterministic, different from DARE
    args = (p, "l0.safetensors", 1.0, "", "", 0, 1.0, 1.0, "top", 0.5, 3, "s", "float32")
    a = ZQXLoRASurgery().run(*args, drop_method="della", della_epsilon=0.2)["result"][0]
    b = ZQXLoRASurgery().run(*args, drop_method="della", della_epsilon=0.2)["result"][0]
    c = ZQXLoRASurgery().run(*args)["result"][0]
    la, lb, lc = (comfy.utils.load_torch_file(str(tmp_path / x)) for x in (a, b, c))
    assert all(torch.equal(la[k], lb[k]) for k in la)
    assert any(not torch.equal(la[k], lc[k]) for k in la)
