"""Phase 1: forward-bypass LoRA engine (zqx/patches/bypass_lora.py)."""
import types

import pytest
import torch

from conftest import requires_comfy

pytestmark = requires_comfy


# ----------------------------------------------------------------------------------------------------------------
# toy helpers
# ----------------------------------------------------------------------------------------------------------------
class Toy(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        import comfy.ops
        ops = comfy.ops.disable_weight_init
        self.lin = ops.Linear(8, 6, bias=True)
        self.qkv = ops.Linear(8, 24, bias=True)
        self.conv = ops.Conv2d(3, 5, kernel_size=3, padding=1, stride=1, bias=True)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)


def _patches(lora_sd, key_map):
    """comfy.lora.load_lora -> {model_key: [(adapter, offset, function)]} (the load_lora_patches format)."""
    import comfy.lora
    loaded = comfy.lora.load_lora(lora_sd, key_map, log_missing=False)
    out = {}
    for k, v in loaded.items():
        if isinstance(k, str):
            out.setdefault(k, []).append((v, None, None))
        else:
            out.setdefault(k[0], []).append((v, k[1], k[2] if len(k) > 2 else None))
    return out


def _lin_lora(name, out_d, in_d, rank=2, seed=1, alpha=None, scale=0.4):
    g = torch.Generator().manual_seed(seed)
    sd = {f"{name}.lora_up.weight": torch.randn(out_d, rank, generator=g) * scale,
          f"{name}.lora_down.weight": torch.randn(rank, in_d, generator=g) * scale}
    if alpha is not None:
        sd[f"{name}.alpha"] = torch.tensor(float(alpha))
    return sd


def _engine(toy, rows):
    from zqx.patches.bypass_lora import BypassEngine
    e = BypassEngine(None, toy, rows)
    e.inject(types.SimpleNamespace(model=toy))
    return e


def _row(name, patches, value=1.0, **kw):
    from zqx.patches.bypass_lora import BypassRow
    return BypassRow.make(name, patches, lambda s, v=value: v, **kw)


def _merged(weight, lst, strength, key):
    import comfy.lora
    w = weight.detach().clone().float()
    return comfy.lora.calculate_weight([(strength, v, 1.0, off, fn) for (v, off, fn) in lst], w, key,
                                       intermediate_dtype=torch.float32)


# ----------------------------------------------------------------------------------------------------------------
def test_constant_scale_equals_merged_linear_and_conv2d():
    toy = Toy()
    sd = _lin_lora("lin", 6, 8, alpha=1.0)
    g = torch.Generator().manual_seed(5)
    sd["conv.lora_down.weight"] = torch.randn(2, 3, 3, 3, generator=g) * 0.4   # LoCon: (rank, in, kh, kw)
    sd["conv.lora_up.weight"] = torch.randn(5, 2, 1, 1, generator=g) * 0.4
    pk = _patches(sd, {"lin": "lin.weight", "conv": "conv.weight"})
    x = torch.randn(2, 4, 8, generator=g)
    xi = torch.randn(2, 3, 7, 7, generator=g)
    ref_lin = torch.nn.functional.linear(x, _merged(toy.lin.weight, pk["lin.weight"], 0.7, "lin.weight"), toy.lin.bias)
    ref_conv = torch.nn.functional.conv2d(xi, _merged(toy.conv.weight, pk["conv.weight"], 0.7, "conv.weight"),
                                          toy.conv.bias, 1, 1)
    r = _row("a", pk)
    e = _engine(toy, [r])
    with e.published({r.uid: 0.7}):
        out_lin = toy.lin(x)
        out_conv = toy.conv(xi)
    assert torch.allclose(out_lin, ref_lin, atol=1e-5), (out_lin - ref_lin).abs().max()
    assert torch.allclose(out_conv, ref_conv, atol=1e-5), (out_conv - ref_conv).abs().max()
    # the module kept its own (fast) path: no weight functions were registered
    assert len(toy.lin.weight_function) == 0 and len(toy.conv.weight_function) == 0


def test_fused_qkv_offsets_touch_only_their_slice():
    toy = Toy()
    rows, pks = [], {}
    for j, n in enumerate("qkv"):
        sd = _lin_lora(n, 8, 8, seed=10 + j)
        pk = _patches(sd, {n: ("qkv.weight", (0, 8 * j, 8))})
        pks[n] = pk
        rows.append(_row(n, pk))
    x = torch.randn(3, 8, generator=torch.Generator().manual_seed(2))
    base = torch.nn.functional.linear(x, toy.qkv.weight, toy.qkv.bias)
    e = _engine(toy, rows)
    scales = {"q": 0.5, "k": -1.3, "v": 2.0}
    with e.published({r.uid: scales[r.name] for r in rows}):
        out = toy.qkv(x)
    # merged reference with all three slices
    w = toy.qkv.weight.detach().clone()
    import comfy.lora
    for n in "qkv":
        w = comfy.lora.calculate_weight([(scales[n], v, 1.0, off, fn) for (v, off, fn) in pks[n]["qkv.weight"]], w,
                                        "qkv.weight")
    ref = torch.nn.functional.linear(x, w, toy.qkv.bias)
    assert torch.allclose(out, ref, atol=1e-5)
    # only k active: q and v slices are bitwise the base output
    with e.published({r.uid: (scales["k"] if r.name == "k" else 0.0) for r in rows}):
        out_k = toy.qkv(x)
    assert torch.equal(out_k[:, :8], base[:, :8]) and torch.equal(out_k[:, 16:], base[:, 16:])
    assert not torch.allclose(out_k[:, 8:16], base[:, 8:16])
    assert e.row_stats(rows[0].uid) == {"modules": 1, "offset_keys": 1}


def test_scale_zero_skips_compute(monkeypatch):
    import comfy.weight_adapter.lora as wl
    toy = Toy()
    pk = _patches(_lin_lora("lin", 6, 8), {"lin": "lin.weight"})
    r = _row("a", pk)
    e = _engine(toy, [r])
    calls = []
    orig = wl.LoRAAdapter.h

    def spy(self, x, base):
        calls.append(1)
        return orig(self, x, base)
    monkeypatch.setattr(wl.LoRAAdapter, "h", spy)
    x = torch.randn(2, 8)
    with e.published({r.uid: 0.0}):
        out = toy.lin(x)
    assert calls == []
    assert torch.equal(out, torch.nn.functional.linear(x, toy.lin.weight, toy.lin.bias))
    with e.published({r.uid: torch.zeros(2)}):
        toy.lin(x)
    assert calls == []
    with e.published({r.uid: 1.0}):
        toy.lin(x)
    assert calls == [1]


def test_no_state_published_raises():
    toy = Toy()
    pk = _patches(_lin_lora("lin", 6, 8), {"lin": "lin.weight"})
    _engine(toy, [_row("a", pk)])
    with pytest.raises(RuntimeError, match="no scale state"):
        toy.lin(torch.randn(1, 8))


def test_per_batch_scale_vector_applies_per_chunk():
    toy = Toy()
    pk = _patches(_lin_lora("lin", 6, 8), {"lin": "lin.weight"})
    r = _row("a", pk, uncond_factor=0.5)
    e = _engine(toy, [r])
    sc = e.row_scales(0.7, [0, 1], 4)[r.uid]
    assert torch.equal(sc, torch.tensor([1.0, 1.0, 0.5, 0.5]))
    assert e.row_scales(0.7, [0, 0], 4)[r.uid] == 1.0        # equal factors -> scalar
    x = torch.randn(4, 3, 8, generator=torch.Generator().manual_seed(4))
    with e.published({r.uid: sc}):
        out = toy.lin(x)
    lst = pk["lin.weight"]
    for i, s in enumerate([1.0, 1.0, 0.5, 0.5]):
        ref = torch.nn.functional.linear(x[i], _merged(toy.lin.weight, lst, s, "lin.weight"), toy.lin.bias)
        assert torch.allclose(out[i], ref, atol=1e-5)
    with pytest.raises(RuntimeError, match="output batch"):
        with e.published({r.uid: sc}):
            toy.lin(x[:2])


def test_active_rows_override_and_capture():
    toy = Toy()
    pa = _patches(_lin_lora("lin", 6, 8, seed=1), {"lin": "lin.weight"})
    pb = _patches(_lin_lora("lin", 6, 8, seed=2), {"lin": "lin.weight"})
    ra, rb = _row("a", pa), _row("b", pb)
    e = _engine(toy, [ra, rb])
    x = torch.randn(2, 8)
    with e.published({ra.uid: 1.0, rb.uid: 1.0}):
        both = toy.lin(x)
        with e.active_rows([ra.uid]):
            only_a = toy.lin(x)
        with e.active_rows([]):
            none = toy.lin(x)
        rec = []
        with e.capture(lambda path, inp: rec.append((path, inp))):
            toy.lin(x)
        assert len(rec) == 1 and rec[0][0] == "lin" and rec[0][1] is x
        with pytest.raises(ValueError, match="unknown rows"):
            with e.active_rows(["nope"]):
                pass
    ref_a = torch.nn.functional.linear(x, _merged(toy.lin.weight, pa["lin.weight"], 1.0, "lin.weight"), toy.lin.bias)
    assert torch.allclose(only_a, ref_a, atol=1e-5)
    assert torch.equal(none, torch.nn.functional.linear(x, toy.lin.weight, toy.lin.bias))
    assert not torch.allclose(both, only_a)


def test_diff_patches_bias_and_weight(caplog):
    toy = Toy()
    g = torch.Generator().manual_seed(7)
    dw = torch.randn(6, 8, generator=g) * 0.1
    db = torch.randn(8, generator=g) * 0.1
    pk = {"lin.weight": [(("diff", (dw,)), None, None)], "qkv.bias": [(("diff", (db,)), (0, 8, 8), None)]}
    r = _row("d", pk)
    with caplog.at_level("WARNING"):
        e = _engine(toy, [r])
    assert sum("full weight-diff" in m for m in caplog.messages) == 1
    x = torch.randn(3, 8, generator=g)
    with e.published({r.uid: 0.6}):
        out_l = toy.lin(x)
        out_q = toy.qkv(x)
    assert torch.allclose(out_l, torch.nn.functional.linear(x, toy.lin.weight + 0.6 * dw, toy.lin.bias), atol=1e-6)
    b = toy.qkv.bias.detach().clone()
    b[8:16] += 0.6 * db
    assert torch.allclose(out_q, torch.nn.functional.linear(x, toy.qkv.weight, b), atol=1e-6)


def test_dora_and_function_keys_raise():
    toy = Toy()
    sd = _lin_lora("lin", 6, 8)
    sd["lin.dora_scale"] = torch.ones(6, 1)
    pk = _patches(sd, {"lin": "lin.weight"})
    with pytest.raises(ValueError, match="my_lora.safetensors is a DoRA"):
        _engine(toy, [_row("my_lora.safetensors", pk)])
    pk2 = _patches(_lin_lora("lin", 6, 8), {"lin": "lin.weight"})
    pk2 = {"lin.weight": [(v, off, (lambda w: w)) for (v, off, _) in pk2["lin.weight"]]}
    with pytest.raises(ValueError, match="key lin.weight carries a weight conversion function"):
        _engine(toy, [_row("f", pk2)])
    with pytest.raises(ValueError, match="'set' patch"):
        _engine(toy, [_row("s", {"lin.weight": [(("set", (torch.zeros(6, 8),)), None, None)]})])


def test_eject_restores_forward_by_identity():
    toy = Toy()
    orig_dict = {n: dict(m.__dict__) for n, m in toy.named_modules()}
    pk = _patches(_lin_lora("lin", 6, 8), {"lin": "lin.weight"})
    e = _engine(toy, [_row("a", pk)])
    assert "forward" in toy.lin.__dict__ and toy.lin.comfy_force_forward is True
    e.eject(types.SimpleNamespace(model=toy))
    e.eject(types.SimpleNamespace(model=toy))        # idempotent
    for n, m in toy.named_modules():
        assert set(m.__dict__) == set(orig_dict[n])
        assert all(m.__dict__[k] is orig_dict[n][k] for k in orig_dict[n])
    # a forward replaced by someone else is refused at inject time
    toy.lin.forward = lambda x: x
    with pytest.raises(RuntimeError, match="already replaced"):
        _engine(toy, [_row("a", pk)])


# ----------------------------------------------------------------------------------------------------------------
# real tiny models through the sampler
# ----------------------------------------------------------------------------------------------------------------
def _setup(kind):
    import tiny_models as tm
    if kind == "qwen":
        return tm.qwen_image(2), tm.qwen_cond(1), tm.qwen_cond(2), tm.qwen_latent(8, 8), 2.0
    return tm.z_image(2), tm.zimage_cond(1), tm.zimage_cond(2), tm.zimage_latent(8, 8), 1.0


def _const_rows(patcher, sd, value, name="lora_a"):
    from zqx.patches.bypass_lora import BypassRow
    from zqx.patches.runtime_lora import load_lora_patches
    pk, _ = load_lora_patches(patcher, sd)
    return BypassRow.make(name, pk, lambda s, v=value: v), pk


def _module_dicts(model):
    return {n: dict(m.__dict__) for n, m in model.named_modules()}


@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_bypass_equals_loraloader_through_sampler(kind):
    import comfy.model_management as mm
    import comfy.sd
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.bypass_lora import install_bypass_rows
    p, pos, neg, lat, cfg = _setup(kind)
    sd = lu.make_lora(kind, rank=4, seed=3, alpha=2.0)
    s = 0.8
    lat0 = torch.zeros_like(lat)
    ref = tm.sample(comfy.sd.load_lora_for_models(p, None, sd, s, 0)[0], pos, neg, lat0, steps=3, cfg=cfg)
    row, pk = _const_rows(p, sd, s)
    m, eng = install_bypass_rows(p, [row])
    if kind == "zimage":
        assert any(off is not None for lst in pk.values() for (_, off, _) in lst)   # fused qkv slices present
    out = tm.sample(m, pos, neg, lat0, steps=3, cfg=cfg)
    assert torch.allclose(out, ref, atol=2e-5), (out - ref).abs().max()
    # every bypassed module kept an empty weight_function list (quantized fast path stays eligible)
    for path in eng.plan:
        mod = m.get_model_object(path)
        assert len(mod.weight_function) == 0 and len(mod.bias_function) == 0
    assert eng.calls > 0
    mm.unload_all_models()


@pytest.mark.parametrize("kind", ["qwen", "zimage"])
def test_chain_installs_eject_and_registry_immutable(kind):
    import comfy.model_management as mm
    import comfy.patcher_extension as pe
    import lora_utils as lu
    import tiny_models as tm
    from zqx.patches.bypass_lora import INJECTION_KEY, WRAPPER_KEY, install_bypass_rows, registry_of
    p, pos, neg, lat, cfg = _setup(kind)
    mm.unload_all_models()
    before = _module_dicts(p.model)
    ra, _ = _const_rows(p, lu.make_lora(kind, seed=3), 0.7, "a")
    rb, _ = _const_rows(p, lu.make_lora(kind, seed=4), 0.4, "b")
    p1, e1 = install_bypass_rows(p, [ra])
    reg1 = registry_of(p1)
    p2, e2 = install_bypass_rows(p1, [rb])
    assert registry_of(p1) is reg1 and [r.name for r in reg1] == ["a"]          # incoming unchanged
    assert [r.name for r in registry_of(p2)] == ["a", "b"]
    assert registry_of(p) == ()
    assert list(p2.injections) == [INJECTION_KEY] and len(p2.get_injections(INJECTION_KEY)) == 1
    assert len(p2.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)) == 1
    lat0 = torch.zeros_like(lat)
    o1 = tm.sample(p1, pos, neg, lat0, steps=2, cfg=cfg)
    o2 = tm.sample(p2, pos, neg, lat0, steps=2, cfg=cfg)
    o1b = tm.sample(p1, pos, neg, lat0, steps=2, cfg=cfg)
    assert torch.equal(o1, o1b) and not torch.allclose(o1, o2)
    # install on a patcher that is currently loaded and injected (the clone inherits is_injected)
    assert e1.injected
    p3, e3 = install_bypass_rows(p1, [rb])
    o3 = tm.sample(p3, pos, neg, lat0, steps=2, cfg=cfg)
    assert torch.equal(o3, o2) and e3.injected and not e1.injected
    mm.unload_all_models()
    assert not e1.injected and not e2.injected
    after = _module_dicts(p.model)
    for n in before:   # (ModelPatcher.load adds weight_function etc.; only the two injected attributes matter)
        for k in ("forward", "comfy_force_forward"):
            assert (k in after[n]) == (k in before[n]), (n, k)
            if k in before[n]:
                assert after[n][k] is before[n][k]
    base = tm.sample(p, pos, neg, lat0, steps=2, cfg=cfg)
    mm.unload_all_models()
    assert not torch.allclose(base, o1)
