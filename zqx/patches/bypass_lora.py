"""Forward-bypass LoRA engine: out = f(x) + sum_i scale_i * h_i(x), with the base weight untouched.

Why not ModelPatcher.add_weight_wrapper (runtime_lora.py)?  comfy/ops.py treats a module with entries in
`weight_function` as "must cast": cast_bias_weight copies and dequantizes the weight and applies the function to
the dense weight on every forward, and MixedPrecisionOps only takes the quantized (int8 / fp8 / ...) matmul when
`len(self.weight_function) == 0`.  A runtime LoRA on an int8 ConvRot model therefore runs every patched layer as a
dense bf16 matmul with a freshly built dW.  This engine leaves `weight_function` empty: the module's own forward
(the quantized fast path) computes f(x), and the LoRA is added as a side branch computed by the adapter's own
`h()` (comfy/weight_adapter: LoRA, LoHa, LoKr), the same additive form core LoraLoaderBypass uses.

What core's bypass loader (comfy/sd.py::load_bypass_lora_for_models) does not cover and this engine adds:
  * output-side slices (offsets on dim 0), e.g. Z-Image to_q/to_k/to_v -> fused attention.qkv
    (comfy/utils.py::z_image_to_diffusers); core skips those keys;
  * several adapters per module (q/k/v slices, several LoRAs) through one forward wrapper;
  * per-row scales that change every call (sigma schedule, block weight, per-chunk cond/uncond factor);
  * an "active rows" override (other wrappers run the model with subsets of LoRAs) and an activation-capture
    hook (offline merges that need each module's input).

Lifecycle.  ModelPatcher.eject_model() ejects in *insertion order*, not in reverse, so two injections that wrap
the same module.forward cannot be unwound correctly.  Therefore one key is used for everything: every ZQX bypass
node reads the registry (immutable tuple of rows) from the incoming patcher, builds a NEW registry
(old rows + new rows), clones the patcher and *replaces* both the injection (INJECTION_KEY) and the sigma wrapper
(WRAPPER_KEY).  The incoming patcher (which another sampler may still use) is never modified.  Stacking with core
LoraLoaderBypass on the same module is unsupported: injecting over a forward someone else replaced raises.

Scale state.  The DIFFUSION_MODEL wrapper reads sigma and transformer_options["cond_or_uncond"], computes every
row's scale (a float, or a (B,) vector when chunks need different scales) and publishes it for the duration of the
call; a bypassed module that runs with no published state raises.
"""
from __future__ import annotations

import contextlib
import copy
import itertools
import logging
import math
import types
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..core.schedule import sigma_from_transformer_options
from . import passes

INJECTION_KEY = "zqx_bypass_lora"
WRAPPER_KEY = "zqx_bypass_lora"

_uid_counter = itertools.count()


def new_row_uid(name: str) -> str:
    return f"r{next(_uid_counter)}:{name}"


@dataclass(frozen=True)
class BypassRow:
    """One LoRA in the registry.

    patches: {model_key: ((adapter_or_patch, offset, function), ...)} as returned by runtime_lora.load_lora_patches.
    curve(sigma) -> scale before the block weight and the uncond factor.
    block_weights: {model_key: multiplier}; keys not listed use 1.0.
    uncond_factor: multiplies the scale on uncond chunks (cond_or_uncond == 1).
    """
    uid: str
    name: str
    patches: Mapping[str, tuple]
    curve: Callable[[float], float]
    block_weights: Mapping[str, float] = field(default_factory=dict)
    uncond_factor: float = 1.0
    meta: Mapping[str, object] = field(default_factory=dict)

    @staticmethod
    def make(name: str, patches_by_key, curve, block_weights=None, uncond_factor: float = 1.0, meta=None, uid=None):
        frozen = types.MappingProxyType({k: tuple(v) for k, v in patches_by_key.items()})
        bw = types.MappingProxyType(dict(block_weights or {}))
        if not math.isfinite(float(uncond_factor)):
            raise ValueError("ZQX bypass LoRA: non-finite uncond_factor")
        return BypassRow(uid=uid or new_row_uid(name), name=name, patches=frozen, curve=curve, block_weights=bw,
                         uncond_factor=float(uncond_factor), meta=types.MappingProxyType(dict(meta or {})))


# ------------------------------------------------------------------------------------------------------------------
# module plan
# ------------------------------------------------------------------------------------------------------------------
_DORA_INDEX = {"LoRAAdapter": 4, "LoHaAdapter": 7, "LoKrAdapter": 8}


def _module_path(model_key: str) -> Tuple[str, str]:
    for suf in (".weight", ".bias"):
        if model_key.endswith(suf):
            return model_key[: -len(suf)], suf[1:]
    raise ValueError(f"ZQX bypass LoRA: {model_key} is neither a .weight nor a .bias parameter")


def _module_info(module):
    from comfy.weight_adapter.bypass import get_module_type_info
    if not isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
        return None
    return get_module_type_info(module)


def _set_adapter_attrs(adapter, info):
    """The attributes BypassForwardHook.__init__ sets on an adapter before h() is used (comfy/weight_adapter/bypass.py)."""
    adapter.multiplier = 1.0          # the schedule scale is applied outside h()
    adapter.is_conv = info["is_conv"]
    adapter.conv_dim = info["conv_dim"]
    adapter.kernel_size = info["kernel_size"]
    adapter.in_channels = info["in_channels"]
    adapter.out_channels = info["out_channels"]
    if info["is_conv"]:
        adapter.kw_dict = {"stride": info["stride"], "padding": info["padding"], "dilation": info["dilation"],
                           "groups": info["groups"]}
    else:
        adapter.kw_dict = {}


def _check_additive_adapter(adapter, row_name, model_key):
    from comfy.weight_adapter.base import WeightAdapterBase
    cls = type(adapter)
    if cls.h is WeightAdapterBase.h or cls.g is not WeightAdapterBase.g or cls.bypass_forward is not WeightAdapterBase.bypass_forward:
        raise ValueError(f"ZQX bypass LoRA: {row_name}: {cls.__name__} at {model_key} has no additive bypass form "
                         "(h() not implemented, or an output transform g() / custom bypass_forward). Use the merge "
                         "path (LoraLoaderModelOnly) for this LoRA.")
    di = _DORA_INDEX.get(cls.__name__)
    ws = getattr(adapter, "weights", None)
    if di is not None and ws is not None and len(ws) > di and ws[di] is not None:
        raise ValueError(f"ZQX bypass LoRA: {row_name} is a DoRA LoRA (dora_scale at {model_key}); DoRA rescales "
                         "the merged weight per column and has no additive forward form. Not supported.")
    if cls.__name__ == "LoRAAdapter" and ws is not None and ws[5] is not None:
        raise ValueError(f"ZQX bypass LoRA: {row_name}: reshape_weight at {model_key} is not supported in bypass mode")


@dataclass
class _Entry:
    row: str                   # row uid
    row_name: str
    kind: str                  # "adapter" | "wdiff" | "bdiff"
    obj: object                # adapter (copy) or tensor
    offset: Optional[Tuple[int, int]]   # (start, length) on the output-feature axis, or None
    block_weight: float
    info: dict


def _diff_tensor(patch, row_name, model_key):
    if not (isinstance(patch, tuple) and len(patch) == 2 and isinstance(patch[1], tuple)):
        raise ValueError(f"ZQX bypass LoRA: {row_name}: unsupported patch {type(patch).__name__} at {model_key}")
    kind, v = patch
    if kind != "diff":
        raise ValueError(f"ZQX bypass LoRA: {row_name}: '{kind}' patch at {model_key} has no additive forward form")
    if len(v) > 1 and isinstance(v[1], dict) and v[1].get("pad_weight", False):
        raise ValueError(f"ZQX bypass LoRA: {row_name}: padded diff at {model_key} is not supported")
    return v[0]


def build_plan(root, registry: Sequence[BypassRow]) -> Dict[str, List[_Entry]]:
    """{module_path: [entries in registry order]}; validates every patch (raises with the key / LoRA name)."""
    from comfy.weight_adapter.base import WeightAdapterBase
    plan: Dict[str, List[_Entry]] = {}
    warned = set()
    for row in registry:
        n_wdiff = 0
        for mk, lst in row.patches.items():
            path, param = _module_path(mk)
            try:
                module = _get_module(root, path)
            except AttributeError:
                raise ValueError(f"ZQX bypass LoRA: {row.name}: no module {path} for {mk}")
            info = _module_info(module)
            if info is None:
                raise ValueError(f"ZQX bypass LoRA: {row.name}: {mk} belongs to a {type(module).__name__}; only Linear "
                                 "and Conv modules can be bypassed.")
            bw = float(row.block_weights.get(mk, 1.0))
            if not math.isfinite(bw):
                raise ValueError(f"ZQX bypass LoRA: non-finite block weight at {mk}")
            for (patch, offset, function) in lst:
                if function is not None:
                    raise ValueError(f"ZQX bypass LoRA: {row.name}: key {mk} carries a weight conversion function; "
                                     "not supported in bypass mode.")
                off = None
                if offset is not None:
                    if int(offset[0]) != 0:
                        raise ValueError(f"ZQX bypass LoRA: {row.name}: {mk} slices dim {offset[0]}; only output-side "
                                         "slices (dim 0) are supported.")
                    off = (int(offset[1]), int(offset[2]))
                if isinstance(patch, WeightAdapterBase):
                    if param != "weight":
                        raise ValueError(f"ZQX bypass LoRA: {row.name}: adapter on a bias ({mk}) is not supported")
                    _check_additive_adapter(patch, row.name, mk)
                    a = copy.copy(patch)
                    _set_adapter_attrs(a, info)
                    entry = _Entry(row.uid, row.name, "adapter", a, off, bw, info)
                else:
                    t = _diff_tensor(patch, row.name, mk)
                    if param == "weight":
                        n_wdiff += 1
                        entry = _Entry(row.uid, row.name, "wdiff", t, off, bw, info)
                    else:
                        entry = _Entry(row.uid, row.name, "bdiff", t, off, bw, info)
                plan.setdefault(path, []).append(entry)
        if n_wdiff and row.uid not in warned:
            warned.add(row.uid)
            logging.warning(f"ZQX bypass LoRA: {row.name} contains {n_wdiff} full weight-diff patches; bypass mode "
                            "computes them as an extra dense matmul per forward (F.linear(x, diff)).")
    return plan


def _get_module(root, path: str):
    m = root
    for part in path.split("."):
        m = getattr(m, part)
    return m


def _is_own_class_forward(module, f) -> bool:
    return getattr(f, "__self__", None) is module and getattr(f, "__func__", None) is type(module).forward


_FUNC = [None, None, F.linear, F.conv1d, F.conv2d, F.conv3d]


# ------------------------------------------------------------------------------------------------------------------
# engine
# ------------------------------------------------------------------------------------------------------------------
class BypassEngine:
    def __init__(self, adapter, root, registry: Sequence[BypassRow]):
        uids = [r.uid for r in registry]
        if len(set(uids)) != len(uids):
            raise ValueError("ZQX bypass LoRA: duplicate row ids in the registry")
        self.adapter = adapter
        self.registry: Tuple[BypassRow, ...] = tuple(registry)
        self.plan = build_plan(root, self.registry)
        self._scales: Optional[Dict[str, object]] = None
        self._active: Optional[frozenset] = None
        self._capture: Optional[Callable[[str, torch.Tensor], None]] = None
        self._injected: Dict[str, tuple] = {}
        self.calls = 0

    # -- reporting ---------------------------------------------------------------------------------------------
    def row(self, uid: str) -> BypassRow:
        for r in self.registry:
            if r.uid == uid:
                return r
        raise KeyError(uid)

    def row_stats(self, uid: str) -> dict:
        n_w, n_off = 0, 0
        for path, entries in self.plan.items():
            mine = [e for e in entries if e.row == uid]
            if mine:
                n_w += 1
                n_off += sum(1 for e in mine if e.offset is not None)
        return {"modules": n_w, "offset_keys": n_off}

    # -- state -------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def published(self, scales: Dict[str, object]):
        """Publish per-row scales (float or (B,) tensor) for the duration of the block."""
        missing = [r.uid for r in self.registry if r.uid not in scales]
        if missing:
            raise ValueError(f"ZQX bypass LoRA: no scale for rows {missing}")
        prev = self._scales
        self._scales = dict(scales)
        try:
            yield
        finally:
            self._scales = prev

    @contextlib.contextmanager
    def active_rows(self, uids: Optional[Iterable[str]]):
        """Run the block with only these rows active (None = all rows).  Used by other wrappers."""
        prev = self._active
        if uids is None:
            self._active = None
        else:
            s = frozenset(uids)
            unknown = s - {r.uid for r in self.registry}
            if unknown:
                raise ValueError(f"ZQX bypass LoRA: unknown rows {sorted(unknown)}")
            self._active = s
        try:
            yield
        finally:
            self._active = prev

    @contextlib.contextmanager
    def capture(self, recorder: Callable[[str, torch.Tensor], None]):
        """Every bypassed module passes (module_path, input x) to recorder while the block runs."""
        prev = self._capture
        self._capture = recorder
        try:
            yield
        finally:
            self._capture = prev

    def row_scales(self, sigma: float, cond_or_uncond, batch: int) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for r in self.registry:
            c = float(r.curve(sigma))
            if not math.isfinite(c):
                raise ValueError(f"ZQX bypass LoRA: non-finite scale for {r.name} at sigma {sigma}")
            if r.uncond_factor == 1.0 or c == 0.0:
                out[r.uid] = c
                continue
            if cond_or_uncond is None or len(cond_or_uncond) == 0:
                raise RuntimeError("ZQX bypass LoRA: uncond_factor != 1 needs transformer_options['cond_or_uncond']")
            if batch % len(cond_or_uncond) != 0:
                raise RuntimeError(f"ZQX bypass LoRA: batch {batch} is not a multiple of {len(cond_or_uncond)} chunks")
            facs = [r.uncond_factor if cu == 1 else 1.0 for cu in cond_or_uncond]
            if all(f == facs[0] for f in facs):
                out[r.uid] = c * facs[0]
            else:
                per = batch // len(cond_or_uncond)
                out[r.uid] = torch.tensor(facs, dtype=torch.float32).repeat_interleave(per) * c
        return out

    def sigma_wrapper(self, executor, *args, **kwargs):
        ad = self.adapter
        to = ad.get_transformer_options(args, kwargs)
        sigma = sigma_from_transformer_options(to)
        x = ad.get_x(args, kwargs)
        scales = self.row_scales(sigma, to.get("cond_or_uncond", None), int(x.shape[0]))
        with self.published(scales):
            self.calls += 1
            return passes.call(executor, args, kwargs)

    # -- inject / eject ----------------------------------------------------------------------------------------
    def _prepare(self, entries: List[_Entry], module) -> List[_Entry]:
        """Per-inject copies of the adapter tensors on the compute device (BypassForwardHook.inject's rule)."""
        import comfy.model_management
        device = comfy.model_management.get_torch_device()
        dtype = getattr(getattr(module, "weight", None), "dtype", None)
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            dtype = None
        out = []
        for e in entries:
            if e.kind == "adapter":
                a = copy.copy(e.obj)
                ws = a.weights
                if isinstance(ws, (list, tuple)):
                    moved = [w.to(device=device, dtype=dtype) if isinstance(w, torch.Tensor) and dtype is not None
                             else (w.to(device=device) if isinstance(w, torch.Tensor) else w) for w in ws]
                    a.weights = tuple(moved) if isinstance(ws, tuple) else moved
                obj = a
            else:
                obj = e.obj.to(device=device, dtype=dtype) if dtype is not None else e.obj.to(device=device)
            out.append(_Entry(e.row, e.row_name, e.kind, obj, e.offset, e.block_weight, e.info))
        return out

    def _make_forward(self, path: str, orig, entries: List[_Entry]):
        engine = self

        def forward(x, *args, **kwargs):
            out = orig(x, *args, **kwargs)
            scales = engine._scales
            if scales is None:
                raise RuntimeError(f"ZQX bypass LoRA: {path} ran outside a sampling call (no scale state published).")
            cap = engine._capture
            if cap is not None:
                cap(path, x)
            active = engine._active
            for e in entries:
                if active is not None and e.row not in active:
                    continue
                s = scales[e.row]
                if isinstance(s, torch.Tensor):
                    s = s * e.block_weight
                    if not bool(torch.any(s != 0)):
                        continue
                    if out.shape[0] != s.shape[0]:
                        raise RuntimeError(f"ZQX bypass LoRA: {path}: output batch {out.shape[0]} != scale vector "
                                           f"{s.shape[0]}; per-chunk scales need batch-first module inputs.")
                    s = s.to(device=out.device, dtype=out.dtype).view(-1, *([1] * (out.ndim - 1)))
                else:
                    s = s * e.block_weight
                    if s == 0.0:
                        continue
                info = e.info
                ch_dim = 1 if info["is_conv"] else out.ndim - 1
                tgt = out if e.offset is None else out.narrow(ch_dim, e.offset[0], e.offset[1])
                if e.kind == "adapter":
                    d = e.obj.h(x, tgt)
                elif e.kind == "wdiff":
                    w = e.obj.to(dtype=x.dtype)
                    if info["is_conv"]:
                        d = _FUNC[info["conv_dim"] + 2](x, w, None, info["stride"], info["padding"], info["dilation"],
                                                         info["groups"])
                    else:
                        d = F.linear(x, w)
                else:  # bdiff
                    b = e.obj.to(dtype=out.dtype)
                    d = b.view(-1, *([1] * info["conv_dim"])) if info["is_conv"] else b
                tgt.add_((d * s).to(out.dtype))
            return out

        forward.zqx_bypass_engine = self
        return forward

    def inject(self, model_patcher):
        if self._injected:
            return
        root = model_patcher.model
        done = {}
        try:
            for path, entries in self.plan.items():
                module = _get_module(root, path)
                had_fwd = "forward" in module.__dict__
                orig_fwd = module.__dict__.get("forward")
                if had_fwd and not _is_own_class_forward(module, orig_fwd):
                    raise RuntimeError(f"ZQX bypass LoRA: {path}.forward is already replaced by another patch (e.g. core "
                                       "LoraLoaderBypass). Stacking bypass injections on one module is unsupported.")
                had_ff = "comfy_force_forward" in module.__dict__
                orig_ff = module.__dict__.get("comfy_force_forward")
                live = self._prepare(entries, module)
                bound = module.forward
                module.forward = self._make_forward(path, bound, live)
                module.comfy_force_forward = True
                done[path] = (module, had_fwd, orig_fwd, had_ff, orig_ff)
        except BaseException:
            self._injected = done
            self.eject(model_patcher)
            raise
        self._injected = done

    def eject(self, model_patcher):
        foreign = []
        for path, (module, had_fwd, orig_fwd, had_ff, orig_ff) in self._injected.items():
            cur = module.__dict__.get("forward")
            if getattr(cur, "zqx_bypass_engine", None) is not self:
                foreign.append(path)
            if had_fwd:
                module.forward = orig_fwd
            else:
                module.__dict__.pop("forward", None)
            if had_ff:
                module.comfy_force_forward = orig_ff
            else:
                module.__dict__.pop("comfy_force_forward", None)
        self._injected = {}
        if foreign:
            raise RuntimeError(f"ZQX bypass LoRA: {len(foreign)} module forwards were replaced on top of the ZQX bypass "
                               f"(e.g. {foreign[0]}); stacking with core LoraLoaderBypass on the same module is unsupported.")

    @property
    def injected(self) -> bool:
        return bool(self._injected)


def _make_injection(engine: BypassEngine):
    from comfy.patcher_extension import PatcherInjection
    inj = PatcherInjection(inject=engine.inject, eject=engine.eject)
    inj.zqx_bypass_engine = engine
    return inj


# ------------------------------------------------------------------------------------------------------------------
# install / lookup
# ------------------------------------------------------------------------------------------------------------------
def engine_of(model_patcher) -> Optional[BypassEngine]:
    """The bypass engine carried by this patcher (None if it has no ZQX bypass rows)."""
    inj = model_patcher.get_injections(INJECTION_KEY)
    eng = None
    if inj:
        eng = getattr(inj[0], "zqx_bypass_engine", None)
    import comfy.patcher_extension as pe
    ws = model_patcher.get_wrappers(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    weng = None
    for w in ws:
        if isinstance(getattr(w, "__self__", None), BypassEngine):
            weng = w.__self__
    if (eng is None) != (weng is None) or (eng is not None and eng is not weng):
        raise RuntimeError("ZQX bypass LoRA: the patcher's bypass injection and sigma wrapper disagree "
                           "(modified by another node?)")
    return eng


def engine_from_transformer_options(to) -> Optional[BypassEngine]:
    """The engine whose sigma wrapper runs in this model call (what is actually active)."""
    import comfy.patcher_extension as pe
    ws = to.get("wrappers", {}).get(pe.WrappersMP.DIFFUSION_MODEL, {}).get(WRAPPER_KEY, [])
    for w in ws:
        e = getattr(w, "__self__", None)
        if isinstance(e, BypassEngine):
            return e
    return None


def registry_of(model_patcher) -> Tuple[BypassRow, ...]:
    e = engine_of(model_patcher)
    return () if e is None else e.registry


def install_bypass_rows(model_patcher, new_rows: Sequence[BypassRow]):
    """Clone the patcher; registry = incoming rows + new_rows; replace injection and wrapper.  Returns (patcher, engine)."""
    from ..adapters import get_adapter
    import comfy.patcher_extension as pe
    old = registry_of(model_patcher)
    m = model_patcher.clone()
    engine = BypassEngine(get_adapter(m), m.model, tuple(old) + tuple(new_rows))
    m.set_injections(INJECTION_KEY, [_make_injection(engine)])
    m.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, engine.sigma_wrapper)
    return m, engine


def patches_to_add_patches_dict(patches_by_key) -> dict:
    """load_lora_patches output -> the {key: patch} dict ModelPatcher.add_patches takes (offsets as tuple keys)."""
    out = {}
    for mk, lst in patches_by_key.items():
        for (v, offset, function) in lst:
            if offset is None and function is None:
                k = mk
            elif function is None:
                k = (mk, offset)
            else:
                k = (mk, offset, function)
            if k in out:
                raise ValueError(f"ZQX: duplicate patch key {k}")
            out[k] = v
    return out
