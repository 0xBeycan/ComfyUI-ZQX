"""Phase 7: ZQX Face Crop / Face Paste / Scorer Gate on synthetic images."""
import types

import pytest
import torch

from conftest import requires_comfy
from fakes import FakeFaceAnalyzer
from zqx.core import face_crop as FC


def _scene(h=200, w=300, face=(140, 60)):
    """Smooth background + one bright spot ('face' for the fake analyzer: brightest 3x3 region)."""
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    img = torch.stack([0.3 + 0.2 * xx, 0.25 + 0.2 * yy, 0.4 + 0.1 * xx * yy], -1)
    x, y = face
    img[y - 1:y + 2, x - 1:x + 2] = 1.0
    return img[None]


def test_crop_box_geometry():
    info = FC.crop_box([100, 50, 140, 100], 600, 800, 0.5, 1.0)
    x0, y0, x1, y1 = info["box"]
    assert (x1 - x0) == (y1 - y0) == 100 and abs((x0 + x1) / 2 - 120) <= 1 and abs((y0 + y1) / 2 - 75) <= 1
    oh, ow = info["out_size"]
    assert oh % 16 == 0 and ow % 16 == 0 and abs(oh * ow - 1e6) / 1e6 < 0.05
    # near the border the box is shifted inside; larger than the image -> clamped
    info = FC.crop_box([0, 0, 30, 30], 100, 120, 1.0, 0.0)
    x0, y0, x1, y1 = info["box"]
    assert x0 == 0 and y0 == 0 and (x1 - x0) % 16 == 0 and (y1 - y0) % 16 == 0 and info["out_size"] == [y1 - y0, x1 - x0]
    info = FC.crop_box([10, 10, 90, 90], 64, 200, 2.0, 0.0)
    assert info["box"][3] - info["box"][1] == 64
    with pytest.raises(ValueError):
        FC.crop_box([0, 0, 1, 1], 10, 10, 0.5, 1.0)


def test_feather_and_lab():
    m = FC.feather_mask(10, 20, 4)
    assert m[5, 10] == 1.0 and m[0, 10] == pytest.approx(0.125) and m[0, 0] == pytest.approx(0.125)
    assert torch.all(m[:5, 10][1:] >= m[:5, 10][:-1])                    # ramps up inwards
    assert torch.equal(FC.feather_mask(3, 3, 0), torch.ones(3, 3))
    rgb = torch.rand(7, 9, 3, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(FC.lab_to_rgb(FC.rgb_to_lab(rgb)), rgb.double(), atol=1e-6)
    lab_w = FC.rgb_to_lab(torch.ones(3))
    assert lab_w[0] == pytest.approx(100.0, abs=1e-3) and abs(lab_w[1]) < 1e-2 and abs(lab_w[2]) < 1e-2
    ref = rgb * 0.5 + 0.25
    out = FC.match_lab_stats(rgb, ref)
    lo, lr = FC.rgb_to_lab(out), FC.rgb_to_lab(ref)
    assert torch.allclose(lo.mean((0, 1)), lr.mean((0, 1)), atol=0.5) and torch.allclose(lo.std((0, 1)), lr.std((0, 1)), atol=0.5)


@requires_comfy
def test_roundtrip_lossless_feather_blend_and_mapping():
    from zqx.patches.face_tools import crop_face, paste_face
    img = _scene()
    crop, info = crop_face(img, FakeFaceAnalyzer(), 4.0, 0.0)
    x0, y0, x1, y1 = info["box"]
    assert crop.shape[1:3] == (y1 - y0, x1 - x0) and torch.equal(crop, img[:, y0:y1, x0:x1])
    out, mask = paste_face(img, crop, info, 16, False)
    assert torch.equal(out, img)                                           # unedited -> bitwise lossless
    out, _ = paste_face(img, crop, info, 16, True)
    assert torch.allclose(out, img, atol=1e-4)                            # colour match of an unedited crop ~ identity
    # feather: edit = white -> centre fully replaced, border blended, outside untouched
    white = torch.ones_like(crop)
    out, mask = paste_face(img, white, info, 8, False)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    assert torch.allclose(out[0, cy, cx], torch.ones(3))
    m0 = float(mask[0, y0, cx])
    assert 0 < m0 < 1 and torch.allclose(out[0, y0, cx], img[0, y0, cx] + m0 * (1 - img[0, y0, cx]), atol=1e-6)
    keep = torch.ones_like(mask, dtype=torch.bool)
    keep[0, y0:y1, x0:x1] = False
    assert torch.equal(out[0][keep[0]], img[0][keep[0]]) and torch.all(mask[keep] == 0)
    # CROP_INFO maps crop pixel (i, j) to image pixel (y0 + i, x0 + j)
    marked = crop.clone()
    marked[0, 5, 7] = torch.tensor([0.0, 1.0, 0.0])
    out, _ = paste_face(img, marked, info, 0, False)
    assert torch.equal(out[0, y0 + 5, x0 + 7], torch.tensor([0.0, 1.0, 0.0]))
    assert int((out != img).any(-1).sum()) == 1
    with pytest.raises(ValueError, match="CROP_INFO image size"):
        paste_face(img[:, :100], crop, info, 0, False)


@requires_comfy
def test_resized_roundtrip_and_nodes(monkeypatch):
    import zqx.patches.scorers as S
    from zqx.nodes.scoring_nodes import ZQXScorerGate
    from zqx.nodes.tool_nodes import ZQXFaceCrop, ZQXFacePaste
    monkeypatch.setattr(S, "load_insightface", lambda name, provider, det_size=640: FakeFaceAnalyzer())
    img = _scene(240, 320)
    crop, info, rep = ZQXFaceCrop().crop(img, "buffalo_l", "CPU", 3.0, 0.05)
    oh, ow = info["out_size"]
    assert crop.shape[1:3] == (oh, ow) and oh % 16 == 0 and ow % 16 == 0 and "MP" in rep
    out, mask = ZQXFacePaste().paste(img, crop, info, 0, False)
    x0, y0, x1, y1 = info["box"]
    err = (out - img).abs()
    assert float(err.mean()) < 2e-3 and mask.shape == (1, 240, 320)       # resample up + down: close, not bitwise
    assert torch.equal(out[:, :y0], img[:, :y0])
    sc = types.SimpleNamespace(weights={"face_identity": 1.0},
                               metrics=lambda ims: {"face_identity": ims.mean((1, 2, 3))})
    cand = torch.cat([torch.ones(1, 8, 8, 3), torch.zeros(1, 8, 8, 3)])
    fb = torch.full((1, 8, 8, 3), 0.5)
    g, passed, txt = ZQXScorerGate().gate(cand, fb, sc, "face_identity", 0.5)
    assert torch.equal(g[0], cand[0]) and torch.equal(g[1], fb[0]) and passed is False and "FAIL" in txt
    with pytest.raises(ValueError, match="not produced"):
        ZQXScorerGate().gate(cand, fb, sc, "nope", 0.5)
