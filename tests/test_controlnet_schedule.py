"""Phase 4: ZQX ControlNet Schedule with fake core patch objects (same call conventions as
comfy_extras/nodes_model_patch.py: in-place add of control * strength; ZImageControlPatch pops "img")."""
import pytest
import torch

from conftest import requires_comfy


def _make_fake(name, pops_img):
    class Fake:
        def __init__(self, strength, control, sigma_range=(float("inf"), 0.0)):
            self.strength = strength
            self.control = control
            self.sigma_range = sigma_range
            self.calls = 0
            self.moved = []
            self.model_list = []

        def __call__(self, kwargs):
            sig = float(kwargs["transformer_options"]["sigmas"].flatten()[0])
            if not (self.sigma_range[1] <= sig <= self.sigma_range[0]):
                return kwargs
            self.calls += 1
            img = kwargs.pop("img") if pops_img else kwargs["img"]
            c = self.control[..., : img.shape[-2], :].to(img.dtype)
            img[:, : c.shape[-2]] += c * self.strength
            return kwargs

        def to(self, d):
            self.moved.append(d)
            return self

        def models(self):
            return list(self.model_list)

    Fake.__name__ = name
    Fake.__qualname__ = name
    Fake.__module__ = "comfy_extras.nodes_model_patch"
    return Fake


FakeZ = _make_fake("ZImageControlPatch", pops_img=True)
FakeD = _make_fake("DiffSynthCnetPatch", pops_img=False)


def _kw(sigma, img):
    return {"img": img, "transformer_options": {"sigmas": torch.tensor([sigma])}, "block_index": 0}


def test_strength_follows_curve_and_preserves_call_convention():
    from zqx.patches.controlnet_schedule import ScheduledControlPatch
    from zqx.core.schedule import linear_sigma_ramp
    g = torch.Generator().manual_seed(0)
    control = torch.randn(1, 6, 8, generator=g)
    for cls in (FakeZ, FakeD):
        inner = cls(0.8, control)
        w = ScheduledControlPatch(inner, 1.0, 0.25, 0.9, 0.5, 0.0)
        for sigma in (1.0, 0.9, 0.7, 0.5, 0.2):
            img = torch.randn(1, 6, 8, generator=g)
            before = img.clone()
            out = w(_kw(sigma, img))
            f = linear_sigma_ramp(sigma, 0.9, 0.5, 1.0, 0.25)
            assert torch.allclose(img, before + f * 0.8 * control, atol=1e-6)
            assert ("img" in out) == (cls is FakeD)        # the inner patch's return convention is kept
    # factor 1 / no cap -> the inner patch runs untouched; factor 0 -> skipped for that forward
    inner = FakeD(0.8, control)
    w = ScheduledControlPatch(inner, 1.0, 0.0, 0.9, 0.5, 0.0)
    img = torch.zeros(1, 6, 8)
    w(_kw(0.95, img))
    assert torch.equal(img, 0.8 * control) and inner.calls == 1
    img0 = torch.zeros(1, 6, 8)
    w(_kw(0.3, img0))
    assert torch.equal(img0, torch.zeros(1, 6, 8)) and inner.calls == 1
    # the patch's own sigma_range still applies inside the schedule
    inner = FakeD(1.0, control, sigma_range=(0.6, 0.0))
    w = ScheduledControlPatch(inner, 0.5, 0.5, 0.9, 0.5, 0.0)
    img = torch.zeros(1, 6, 8)
    w(_kw(0.8, img))
    assert torch.equal(img, torch.zeros(1, 6, 8))


def test_norm_cap_only_touches_tokens_over_the_limit():
    from zqx.patches.controlnet_schedule import ScheduledControlPatch
    before = torch.ones(1, 4, 3)
    control = torch.zeros(1, 4, 3)
    control[0, 0] = 10.0        # far over the limit
    control[0, 2] = 0.1         # under the limit
    w = ScheduledControlPatch(FakeD(1.0, control), 1.0, 1.0, 1.0, 0.0, 0.5)
    img = before.clone()
    w(_kw(0.5, img))
    d = img - before
    lim = 0.5 * before[0, 0].norm()
    assert torch.allclose(d[0, 0].norm(), lim, atol=1e-6)
    assert torch.allclose(d[0, 0] / d[0, 0].norm(), control[0, 0] / control[0, 0].norm(), atol=1e-6)   # direction kept
    assert torch.allclose(d[0, 2], control[0, 2], atol=1e-7) and torch.equal(img[0, 1], before[0, 1])
    assert w.capped_tokens == 1


@requires_comfy
def test_install_wraps_only_supported_and_keeps_incoming():
    import tiny_models as tm
    from zqx.patches.controlnet_schedule import ScheduledControlPatch, install
    p = tm.z_image(2)
    control = torch.randn(1, 16, 256)
    z = FakeZ(1.0, control)
    z.model_list = ["model_patch"]
    other = lambda kw: kw                       # noqa: E731  (some other patch)
    m0 = p.clone()
    m0.set_model_double_block_patch(other)
    m0.set_model_noise_refiner_patch(z)
    m0.set_model_double_block_patch(z)
    m0.set_model_double_block_patch(FakeD(0.5, control))
    m, rep = install(m0, 1.0, 0.0, 1.0, 0.0, 0.0)
    pt = m.model_options["transformer_options"]["patches"]
    assert pt["double_block"][0] is other
    assert isinstance(pt["double_block"][1], ScheduledControlPatch) and pt["double_block"][1] is pt["noise_refiner"][0]
    assert pt["double_block"][1].inner is z and isinstance(pt["double_block"][2], ScheduledControlPatch)
    assert rep["wrapped"] == {"ZImageControlPatch": 1, "DiffSynthCnetPatch": 1}
    inc = m0.model_options["transformer_options"]["patches"]
    assert inc["double_block"][1] is z and inc["noise_refiner"][0] is z         # incoming patcher unchanged
    # ComfyUI's device move / model listing go through the wrapper to the inner patch
    m.model_patches_to(torch.device("cpu"))
    assert z.moved and "model_patch" in m.model_patches_models()
    # a second schedule node leaves scheduled entries alone; nothing new to wrap -> error
    with pytest.raises(ValueError, match="already scheduled"):
        install(m, 1.0, 0.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="no supported model-patch ControlNet"):
        install(p, 1.0, 0.0, 1.0, 0.0, 0.0)


@requires_comfy
def test_schedule_inside_real_zimage_sampler():
    import comfy.model_management as mm
    import tiny_models as tm
    from zqx.core.schedule import linear_sigma_ramp
    from zqx.nodes.sampling_nodes import ZQXControlNetSchedule
    p = tm.z_image(2)
    pos, neg, lat = tm.zimage_cond(1), tm.zimage_cond(2), tm.zimage_latent(8, 8)
    control = torch.randn(1, 16, 256, generator=torch.Generator().manual_seed(5)) * 0.3
    z = FakeZ(0.7, control)
    m0 = p.clone()
    m0.set_model_noise_refiner_patch(z)
    m0.set_model_double_block_patch(z)
    lat0 = torch.zeros_like(lat)
    ref = tm.sample(m0, pos, neg, lat0, steps=4)
    m1, rep = ZQXControlNetSchedule().apply(m0, 1.0, 1.0, 0.9, 0.5, 0.0)
    assert "ZImageControlPatch x1" in rep
    assert torch.equal(tm.sample(m1, pos, neg, lat0, steps=4), ref)            # factor 1 everywhere: identical
    m2, _ = ZQXControlNetSchedule().apply(m0, 1.0, 0.0, 0.9, 0.5, 0.0)
    w = m2.model_options["transformer_options"]["patches"]["double_block"][0]
    w.log_enabled = True
    out = tm.sample(m2, pos, neg, lat0, steps=4)
    base = tm.sample(p, pos, neg, lat0, steps=4)
    mm.unload_all_models()
    assert not torch.allclose(out, ref) and not torch.allclose(out, base)
    assert w.log and all(f == pytest.approx(linear_sigma_ramp(s, 0.9, 0.5, 1.0, 0.0)) for s, f in w.log)
