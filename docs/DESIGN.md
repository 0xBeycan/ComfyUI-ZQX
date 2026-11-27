# DESIGN

ComfyUI source read and tested against: **comfyanonymous/ComfyUI @ `8d534945ebd53cff61e8def81757c6a6c1b9cf2d`**
(2026-09-27).  All statements about ComfyUI internals below were checked in that source; line-level behaviour is pinned
by the tests in `tests/`.

## 1. Hook points (verified in code)

| Hook | Where (file) | What it gives | Verdict |
|---|---|---|---|
| `patches["attn1_patch"]` | `qwen_image/model.py::Attention.forward` | joint q/k/v (B,H,N,D) **after QK-norm, before RoPE**, `pe`, `img_slice=[txt, txt+img]` | Qwen only; the returned `attn_mask` is *not* used by the attention call (the additive mask is built before the patch), so it cannot add keys with a bias. Not used. |
| `transformer_options["optimized_attention_override"]` | `ldm/modules/attention.py::wrap_attn` | `(func, q, k, v, heads, mask, skip_reshape=True, transformer_options=…)` for **every** attention call, post-RoPE, after `AttentionTensorContainer`s are unwrapped | Works for Qwen **and** Z-Image (the only per-attention hook Z-Image has). **Used** for reference capture/inject; chains to a previously installed override. |
| `patches_replace["dit"]` (`("double_block", i)`) | `qwen_image/model.py::_forward` | whole-block replacement | Qwen only; NextDiT (Z-Image) has no `patches_replace` → core `SkipLayerGuidanceDiT` cannot work on Z-Image. Not used. |
| `patches["double_block"]` | both models (Qwen after each double block, Z-Image after each main layer with `img` = image part) | block output hidden states | **Used** by Activation Steering and Token Replace Reference (Qwen expects both `img` and `txt` back). |
| `patches["post_input"]`, `patches["noise_refiner"]` | both models | embeddings / refiner outputs | `noise_refiner`: **used** only by the ControlNet patch wrapper (below). |
| ControlNet patch wrapper (replaces list entries of `patches["noise_refiner"]` / `patches["double_block"]` on a clone) | `comfy_extras/nodes_model_patch.py::ZImageControlPatch` (same object in both lists, pops `img`, in-place add), `DiffSynthCnetPatch` (double_block, in-place add, returns `img`); `in_sigma_range` | the patch's call with `kwargs["img"]` | **Used** by ZQX ControlNet Schedule: calls the inner patch, rescales `img_after − img_before` by f(σ) (and the optional per-token cap), writes back in place; `to` / `models` / `cleanup` delegate to the inner patch. |
| PyTorch `register_forward_hook` on Linear modules | any | per-call module output | **Used** by Spatial LoRA, registered only for the duration of one model call and removed in `finally`. |
| `ModelPatcher.add_patches({key: ("diff", (tensor,))})` | `model_patcher.py`, `lora.py::calculate_weight` | dense weight delta | **Used** by UCE Text Edit. |
| `set_model_unet_function_wrapper` | `samplers.py::_calc_cond_batch` | wraps `apply_model` | single slot, conflicts with other nodes → not used |
| `WrappersMP.DIFFUSION_MODEL` | `QwenImageTransformer2DModel.forward`, `NextDiT.forward` | `(executor, x, timestep, context, …)`, composable, keyed | **Used** by every model-patch node (reference passes, CADS context corruption, sigma publication for runtime LoRA). |
| `ModelPatcher.add_weight_wrapper(key, fn)` | `model_patcher.py` (→ `m.weight_function`), `ops.py::cast_bias_weight` | function applied to the cast weight at every forward, after regular/low-vram LoRA patches | **Used** for sigma-scheduled / K-LoRA runtime LoRAs (no re-patching between steps). **Avoided** by the 0.3.0 bypass engine: a non-empty `weight_function` makes `cast_bias_weight` copy + dequantize the weight and disables MixedPrecisionOps' quantized matmul (`_use_quantized` requires `len(weight_function) == 0`), see §8.1. |
| `ModelPatcher.set_injections(key, [PatcherInjection])` + `module.forward` replacement + `comfy_force_forward` | `model_patcher.py::inject_model / eject_model`, `weight_adapter/bypass.py::BypassForwardHook`, `ops.py::linear_input_act` / `CombinedLinear.prepare` | runs at every load (`partially_load` injects on exit of `use_ejected`, also in `ModelPatcherDynamic`), ejected on detach / clone switch | **Used** by the bypass LoRA engine (key `zqx_bypass_lora`, one injection + one DIFFUSION_MODEL wrapper with the same key, replaced as a pair by every downstream ZQX bypass node).  `eject_model` ejects in **insertion order**, so two injections wrapping one forward cannot unwind; stacking with core `LoraLoaderBypass` on the same module is unsupported and raises. |
| native `ref_latents` / `ref_latents_method` (Qwen) | `qwen_image/model.py::_forward` | QIE reference tokens at frame index 1..n (`index`), `index_timestep_zero` (2511) doubles the timestep batch | used as the *oracle* of the reference-attention test; the reference patch coexists with it (keys exclude QIE tokens, frame offset skips past them) |
| `transformer_options["sigmas"]`, `["cond_or_uncond"]`, `["sample_sigmas"]`, `["block_index"]`, `["total_blocks"]` | `samplers.py`, both models | current sigma (unbatched), chunk layout (0 = cond, 1 = uncond), full run schedule, block counter | `sigmas`, `cond_or_uncond`, `block_index` used. `block_index` is set only in the **main** loops; the pack's wrappers delete it before calling the model so that Z-Image's refiner blocks (which run through the same attention function first) are recognised by its absence. |
| `PREDICT_NOISE` wrapper / `CFGGuider` subclass | `samplers.py` | per-step guidance | Sigma Split Guider subclasses `CFGGuider` (mirrors core `Guider_DualModel` for loading the second model). |
| NOISE object (`generate_noise(input_latent)`) | `comfy_extras/nodes_custom_sampler.py` | initial noise for SamplerCustomAdvanced | Low-Frequency Noise node. |

## 2. Model adapter layer (`zqx/adapters`)

One adapter per architecture; everything architecture-specific lives there.  `get_adapter()` matches the **exact**
diffusion-model class (subclasses such as `QwenImage21` are refused, since their token layout differs).

| | Qwen-Image / 2512 / Edit 2511 | Z-Image (Turbo / Base) |
|---|---|---|
| wrapper args | `(x, timestep, context, attention_mask, ref_latents, additional_t_cond, transformer_options)` | `(x, timesteps, context, num_tokens, attention_mask, **kw)` with `transformer_options` in kwargs |
| latent | 5-D (B,16,1,H,W) | 4-D (B,16,H,W) |
| joint sequence in main blocks | `[txt (context.shape[1]) │ target (h·w) │ QIE refs…]` | `[caption padded to 32 │ target (h·w) │ image padding to 32]`; refiners run first on caption-only / image-only sequences |
| target span | `[n_txt, n_txt + h·w)`, total length checked every call | `[N − (h·w + pad), N − pad)` (caption length only known in the call) |
| target RoPE ids | `(0, i − h//2, j − w//2)` (centred), QIE refs at frame 1..n | `(cap_len + 1, i, j)`, text at `(1..cap_len, 0, 0)`, pads at 0 |
| embedder | `pe_embedder` (EmbedND, axes (16,56,56), θ = 10000) | `rope_embedder` (EmbedND, axes (32,48,48), θ = 256) |
| block keys | `transformer_blocks.N.` (60) | `layers.N.` (30); `noise_refiner`/`context_refiner` → group `refiner` |
| unsupported → error | T > 1 latents, other Qwen variants | Omni/Ming reference paths (`ref_latents`, `ref_frames`, `siglip_feats`), `rope_options` with right/below offsets |

**RoPE offsets by rotation composition.**  ComfyUI stores RoPE as explicit 2×2 rotation matrices
(`flux/math.py::rope`) applied as `out = F[...,0]·x0 + F[...,1]·x1`.  Rotations compose additively in angle, so a
reference key captured post-RoPE at position p is moved to p + Δ by `R(Δ)·k`, with `R(Δ) = embedder(ids = Δ)` — the
model's own embedder, not a re-implementation.  Tested: `R(Δ)R(p)k = R(p+Δ)k` (float32 angle error ≤ 5e-5) and
`R(0) = I` exactly.

Offsets (`position_mode`): `frame` — Qwen: frame `1 + (#QIE refs)` (native QIE convention, never collides with QIE's own
refs); Z-Image: `cap_len + 2` (next free t, the Z-Image-Omni convention). `right`/`below` — first reference column/row
right after the target's last one (Qwen's centred grids are handled: Δw = (w_t − 1 − w_t//2) + w_r//2 + 1).  `same` —
Δ = 0 (FreeCus / Stable Flow convention; imprints the reference layout).

## 3. Timestep windows: sigma space

All windows are in **sigma of the model's own schedule** (for these flow models sigma == flow time t ∈ [0, 1],
t = 1 noise).  A window is active iff `sigma_end ≤ σ ≤ sigma_start`.  Reason: the two-pass workflow's img2img pass
starts at σ ≈ 0.5–0.9 (depends on denoise and shift).  A σ-window keeps its meaning in both passes ("layout steps" are
σ ≳ 0.75 whichever pass you are in); a fraction-of-steps window would silently re-map to other noise levels in the
second pass.  The current σ comes from `transformer_options["sigmas"]` (set by ComfyUI's sampler for every call); if
it is missing the nodes raise.  `ZQX Sigmas To Text` prints a schedule so windows can be chosen.  Reference: ZIT 8 steps
simple/shift 3 → 1.000, 0.955, 0.900, 0.833, 0.750, 0.643, 0.500, 0.300.

K-LoRA's step progress t/T is also expressed in sigma space (progress = 1 − σ) — a documented deviation from the
official step counter so that an img2img pass does not restart the schedule.

## 4. Nodes and their design

### 4.1 ZQX Reference Attention (`zqx/patches/reference_attention.py`)
Per model call inside the window a DIFFUSION_MODEL wrapper runs **two** passes through the same executor chain:

1. **capture** — the model runs on the reference latent (`process_latent_in`, then `noise_scaling(σ_ref, ε_fixed, ref)`
   and `calculate_input`, i.e. exactly how the sampler builds its inputs; batch-expanded to B with the *same* context,
   masks, QIE refs). The attention override stores post-RoPE K and V of the reference image tokens per selected block.
   `noised`: σ_ref = mult·σ, same timestep as the target when mult = 1.  `cached`: σ_ref = cache_sigma, computed once
   per sampling run and conditioning (content hash of the non-x/t arguments; cleared on ON_PRE_RUN / ON_CLEANUP).
2. **inject** — the real forward; in selected blocks the keys/values become `[K; R(Δ)K_ref·key_scale]`, `[V; V_ref]`
   and the additive mask gets `log(w · m_q · m_k)` on the reference columns (−inf where zero).  `m_q` is 0 for text,
   padding and QIE-reference queries, and the resized query mask on target image tokens (and 0 on uncond rows if
   `inject_uncond` is off).  `m_k` is the resized key mask × the per-step token-dropout mask.
   The attention itself is still the user's backend (`func`), called with the extended mask; `-inf` columns give exactly
   zero weight.

Guarantees (tests): the two passes see identical block sequences (else it raises); cond/uncond rows only see
references computed from their own conditioning (the capture pass is batched identically); weight 0 / out of window /
all-zero masks call the model once with untouched inputs (**bitwise** identical output); with position `frame`,
weight 1 and a 1-block Qwen model the result equals Qwen-Image-Edit's native `index` reference concatenation to 2e-5.
Only one reference patch per model (two would capture each other's passes) — use one composite reference.

Cost: `noised` = 2 forwards per step inside the window; memory for K/V of the reference tokens of all selected blocks
(Qwen, 1024² reference, 60 blocks, bf16: ≈ 3 GB per batch row — use a 512² reference or fewer blocks).  The extended
mask is (B, 1, N, N + N_ref) in the compute dtype.

StyleAligned's AdaIN on Q/K is intentionally not implemented (see RESEARCH §2.1).

### 4.2 ZQX Scheduled LoRA and ZQX K-LoRA (`runtime_lora.py`, `lora_schedules.py`)
LoRAs are parsed by ComfyUI's own `lora_convert` + `load_lora` with the model's key map (so alpha, DoRA, LoKr and
fused-qkv slices behave like LoraLoader).  Keys that ComfyUI would silently skip are an error unless
`allow_unmatched_keys`.  For every touched weight an `add_weight_wrapper` function returns
`W + Σ_i s_i(σ, block)·ΔW_i` using `comfy.lora.calculate_weight` in float32, cast back to the weight dtype.  A
DIFFUSION_MODEL wrapper publishes σ for the duration of each model call.  Tests: constant strength equals
`LoraLoaderModelOnly` through the real sampler (≤ 2e-5, both models, kohya/peft/transformer formats, txt2img and
img2img); strength 0 is bitwise identity; block weights equal a LoRA with those blocks removed.
K-LoRA: S_c, S_s = sums of the top-(r_c·r_s) |ΔW| of the exact dense deltas ComfyUI would add; γ = mean L1 ratio after
dropping ratios ≥ 3·mean (official `utils.py`); per layer and step exactly one LoRA is active.  Selection is
scale-invariant (γ absorbs global strength), the strengths set the applied magnitude.  For Z-Image the selection is made
on the fused `attention.qkv` delta (ComfyUI fuses q/k/v).

### 4.3 ZQX LoRA Arithmetic / Conflict Report (`lora_arith.py`, `core/lora_io.py`, `core/lora_math.py`)
Both LoRAs are mapped to **model-weight-key space** (ComfyUI key map; names ComfyUI cannot map, e.g. musubi Z-Image
`lora_unet_layers_N_attention_to_q`, are resolved by normalised names and reported; ambiguous normalised names are
dropped from that fallback).  Slices of fused weights are embedded exactly (zero-padded factors), several slices of one
weight are rank-concatenated.  Scales are folded (`s = alpha/rank`, or 1 without alpha — ComfyUI's convention).  All
exact modes produce exact low-rank factors; the output file uses ComfyUI's generic base keys
(`diffusion_model.<weight key>.lora_up/down.weight`) with `alpha = rank`.  Orthonormal bases use SVD of the *product*
(col(U·D) = U·col(D)), with a relative rank tolerance, so rank-deficient factors do not over-project.  Tests: every
mode's dense ΔW equals the dense formula; projections are idempotent and orthogonal; save → `load_torch_file` →
`comfy.lora.load_lora` → `calculate_weight` reproduces W + ΔW for both models.  Refused: DoRA, LoHa/LoKr, conv, `diff`
patches, unpaired keys, shape mismatches, unrecognised keys.

### 4.4 ZQX CADS (`core/cads.py`, `patches/cads.py`)
DIFFUSION_MODEL wrapper replacing `context` by the annealed embedding; t = σ; fresh noise per step, seeded by
(seed, σ); statistics per sample (identical to the reference code for batch 1, and never mixes cond/uncond rows).
`relative_noise` (default on, heuristic) multiplies s by std(y) because Qwen2.5-VL / Qwen3 hidden states are far from
unit variance; off = paper's absolute s.  `s = 0` or γ = 1 → the model is called unchanged (bitwise).

### 4.5 ZQX Low-Frequency Noise (`core/noise_init.py`)
Per frequency bin `F(out) = a·F(ε) + b·c·F(r)`, `b = √α·H`, `a = √(1 − α·H²)`, `c` = H²-weighted energy match per
(batch, channel) → unit variance also for soft filters, exact noise in the H = 0 band, exact `c·LPF(r)` for the ideal
filter at α = 1; α = 0 returns the noise tensor itself.  Filters = FreeInit's Gaussian / Butterworth / ideal on the
same normalised frequency grid.

### 4.6 ZQX Sigma Split Guider (`patches/guider.py`)
`CFGGuider` subclass: `cfg_early` for σ ≥ switch, `cfg_late` below; with cfg = 1 ComfyUI skips the uncond pass.
Optional `model_early` is prepared/loaded like core `Guider_DualModel` does (own model_options, wrappers, conds processed
by its own `extra_conds`).  Refuses a `model_early` that shares the base weights with `model` (ComfyUI patches weights
in place, so two LoRA variants of one checkpoint cannot be active in the same run → use Scheduled LoRA) and different
latent formats.

## 5. Additions in 0.2.0

### 5.1 Pass context (`zqx/patches/passes.py`)
Several patches launch extra forwards inside one model call: reference capture (other image), steering
towards/away (other prompt), PAG perturbed pass and LoRA-guidance base pass (same inputs, modified model).  Chaining
them showed three real failure modes (all reproduced by `tests/test_combo.py` before the fix):
* hooks of one patch acted inside another patch's extra pass (steering injected into the reference capture pass;
  reference capture recorded the PAG-perturbed pass);
* Z-Image's refiner blocks run before `block_index` is set, so a second forward launched by a wrapper saw the stale
  index of the previous forward and refiner attention calls were mistaken for main-block calls;
* PAG computed token spans from the key length after reference attention had appended keys.

Fix: every ZQX wrapper pushes `enter` / `foreign` / `variant` entries on a thread-local stack; capture hooks act only
in their own plain pass, injection hooks in plain and variant passes but never in another patch's foreign pass;
activation-level wrappers (reference attention, steering, PAG) stay passive inside any foreign pass whatever the
install order, while model-defining patches (runtime / spatial LoRA, LoRA guidance, CADS) keep acting so an extra
pass sees the same model; every launched forward clears the stale `block_index`; spans are taken from the query
length.  Spatial LoRA computes its token layout from the innermost entry (the forward actually running).

### 5.2 Spatial LoRA
LoRA factors come from ComfyUI's own `load_lora` (plain LoRA adapters only).  Each target Linear gets a forward hook
adding `w_token · s(σ) · scale · (x Aᵀ) Bᵀ` into the output (into the slice for fused Z-Image qkv).  Token weights per
input stream (adapter `stream_rules`): `image` (target tokens → mask, trailing QIE-ref / padding tokens →
other_weight), `text`, `joint` (Z-Image main layers and final layer: caption | image | padding), `nonspatial`
(modulation layers, 2-D inputs).  All-ones = LoraLoader (tested); all-zero installs no hook (bitwise identity).

### 5.3 LoRA guidance, DiT PAG, steering
* LoRA guidance toggles the runtime-LoRA weight functions (`enabled`) between two forwards and combines the model
  outputs linearly (the denoised output is affine in the model output, so the combination is exact on either).
* PAG: in the perturbed forward the override returns, for image-query rows, the query's own value vector (identity
  attention map); text rows keep normal attention.  Scale applies to cond rows before CFG.
* Steering: towards/away passes with the steering prompts (Qwen: `attention_mask` from the conditioning dict; Z-Image:
  `num_tokens` = prompt length), captured by the double-block hook, injected as `alpha · (h_t − h_a)` on image tokens.

### 5.4 UCE Text Edit
Closed form `W' = (λW + Σ v* cᵀ + Σ W c_k c_kᵀ)(λI + Σ c cᵀ + Σ c_k c_kᵀ)⁻¹` on the text input projection, with
`c` = the model's own RMS-normalised text-encoder output (the norm module is called, not re-implemented) and λ
relative to the mean squared norm of all input vectors (scale-free).  Written as a `diff` weight patch.

### 5.5 Matched reference positions
In `matched` mode no global Δ is used.  In each injected block the value vectors (which carry no RoPE) of the reference
and target image tokens are compared by cosine similarity over all heads; each reference token takes the position of
its best target token (threshold, optional mutual-nearest-neighbour check), its key is rotated by `R(p_t − p_r)`
built per token with the model's embedder, and unmatched tokens are masked.  Tested: with reference = target the
matching is the identity; with a reference that is the target shifted by one column every key lands exactly on the
shifted position.

### 5.6 Scoring, seed search, ablation scan, pose bank
* Scorers return named metrics + weights; seed search z-normalises every metric across the candidates before
  weighting (scale-free), the ablation scan uses raw weighted means (absolute changes matter there).
* Seed search decodes the sampler callback's x0 (`process_latent_out` → VAE) after `probe_steps`, then re-samples the
  kept seeds from scratch with the same noise (tested: identical to a normal run with that seed; a full-length probe's
  preview equals the decoded final sample).
* Ablation scan evaluates A / C / C′ with runtime LoRAs built from model-key-space factors (tested equal to ComfyUI's
  merged loading) and writes the cleaned factors in the generic key format.
* Pose bank: deterministic `random.Random(seed)` over the sorted candidate list after tag and aspect filtering.

### 5.7 Backwards compatibility
New inputs of existing nodes are optional (`match_threshold`, `match_mutual`), so workflows saved with 0.1.x still
validate.  Node ids are unchanged; only the menu categories moved from `ZQX Experimental` to `ZQX/...`.

## 6. Principles
* Pure math in `zqx/core` (no ComfyUI import), tested directly; glue in `zqx/patches`, UI in `zqx/nodes`.
* No hidden fallback: unsupported model / arguments / layouts raise with a message.  Explicit opt-outs are node inputs
  (`allow_unmatched_keys`).
* Disabled settings short-circuit to the unpatched call, so "off" is bitwise "off".

## 7. Known limitations
* Area / regional conditioning (`ConditioningSetArea`) crops the latent per cond; query masks then refer to the crop.
  Not supported deliberately; results would be undefined.
* Multi-GPU (`multigpu_clones`) calls the model from worker threads; the patches keep per-call state on the patch
  object and are not thread-safe.  Unsupported.
* `torch.compile` of the diffusion model bypasses Python-level wrappers in parts; untested.
* Reference attention requires one extra forward per in-window step (`noised`) and the memory noted above.
* Multi-pass nodes multiply compute when chained (each wrapper runs its passes around the inner ones; activation
  patches skip foreign passes, but e.g. LoRA guidance inside steering doubles steering's passes).
* Non-ZQX DIFFUSION_MODEL wrappers that launch several forwards do not clear a stale `block_index`; on Z-Image that
  could make refiner calls look like block calls to the ZQX attention hooks.

## 8. Additions in 0.3.0

ComfyUI source read for 0.3.0: **Comfy-Org/ComfyUI master @ `7c78b5641ab2d6cb7f7766a183a8a43a59de0a8b`** (v0.46.0,
2026-11-26); the test suite also passes against v0.37.0 (`79be670e`).

### 8.1 Forward-bypass LoRA engine (`zqx/patches/bypass_lora.py`)

**Why not `add_weight_wrapper` on quantized models.**  `comfy/ops.py::cast_bias_weight` copies the weight when the
module has `weight_function` entries, dequantizes a `QuantizedTensor` and applies every function to the dense weight,
on every forward.  `MixedPrecisionOps.Linear.forward` takes the quantized (int8 / fp8 / ConvRot) matmul only when
`len(self.weight_function) == 0 and len(self.bias_function) == 0`.  A runtime LoRA (`runtime_lora.py`, unchanged)
therefore turns every patched layer of an int8 model into a dense bf16 matmul with a freshly built ΔW.  Core hook
keyframes are not an alternative under Dynamic VRAM (`ModelPatcherDynamic.patch_hook_weight_to_device` raises
"Hooks not implemented in ModelPatcherDynamic").

**Mechanism.**  `out = f(x) + Σ_rows scale_row · h_row(x)`.  `f` is the module's own forward (quantized fast path,
`weight_function` stays empty); `h` is the adapter's own bypass component (`LoRAAdapter.h`, `LoHaAdapter.h`,
`LoKrAdapter.h`; the attributes `BypassForwardHook.__init__` sets are set on a per-registry copy, `multiplier = 1`, the
schedule scale is applied outside `h`).  One forward wrapper per module applies every row and slice:
* output-side slices (offset on dim 0, e.g. Z-Image `to_q/to_k/to_v` → `attention.qkv`, `comfy/utils.py::
  z_image_to_diffusers`): `out[..., start:start+len] += s·h(x)` (channel dim for convs).  Core
  `load_bypass_lora_for_models` skips such tuple keys ("not in model state_dict");
* `diff` patches: bias diff → `out += s·Δb` (sliced), weight diff → `out += s·F.linear(x, ΔW)` (one warning per LoRA);
* refused with the key / LoRA name: DoRA (`dora_scale`), weight-conversion functions, `set` patches, adapters without
  an additive form (OFT / BOFT transform the output with `g`, GLoRA overrides `bypass_forward`), `reshape_weight`,
  dim-1 slices, parameters of non-Linear/Conv modules.

Per row the scale is published by a DIFFUSION_MODEL wrapper built like `RuntimeLoraPatch.wrapper` (σ from
`sigma_from_transformer_options`, `cond_or_uncond`, batch size): a float, or a (B,) vector when chunks need different
scales (uncond factor); the module broadcasts it over the batch dimension (both models keep batch first; a mismatch
raises).  Scale 0 skips the row's compute.  Engine state also holds an **active-rows override** (other wrappers run the
model with a subset of rows) and an **activation-capture hook** (each bypassed module passes its input to a recorder).
A bypassed module that runs with no published state raises.  Adapter tensors are moved to
`get_torch_device()` once per inject (per-inject copies, dropped on eject; dtype rule of `BypassForwardHook.inject`).

**Lifecycle (the eject-order trap).**  `ModelPatcher.eject_model()` iterates `self.injections` in insertion order, not
in reverse.  Two injections that both replace `module.forward` therefore restore in the wrong order (the first restores
the original under the second's wrapper; the second then re-installs the first's wrapper).  The engine avoids it by
never stacking: every ZQX bypass node reads the registry (immutable tuple of rows) from the incoming patcher, builds a
**new** registry (old rows + new rows) and a new engine, clones the patcher and *replaces* both the injection
(`zqx_bypass_lora`) and the wrapper (`zqx_bypass_lora`).  The incoming patcher is never modified (two samplers can share
a chain).  Inject stores whether `forward` / `comfy_force_forward` were instance attributes and their exact objects;
eject restores them by identity (or deletes the instance attribute).  A module whose forward was already replaced by
someone else (e.g. core `LoraLoaderBypass` upstream) is refused at inject; one replaced on top of ours is reported at
eject.  **Stacking with core LoraLoaderBypass on the same module is unsupported.**  A clone of an injected patcher
inherits `is_injected = True`; eject of a never-injected engine is a no-op, so ComfyUI's `use_ejected` /
`partially_load` sequence re-injects correctly (tested).

### 8.2 Scheduled LoRA (Bypass) nodes (`lora_schedules.py::scheduled_bypass`, `core/schedule.py::three_phase_curve`)
Rows are loaded with `runtime_lora.load_lora_patches` (same key map, `convert_lora`, unmatched-key error).  The curve
is pure: hard plateaus for blend 0 (a boundary belongs to the outer plateau, like `linear_sigma_ramp`), otherwise
ramps of total width `blend` centred on each boundary; each half-width is `min(blend/2, room to [0, 1], half the gap)`
so the ramps stay centred, never overlap and never leave [0, 1].  A row is merged (`add_patches` with the loaded
patches, `patches_to_add_patches_dict` restores the tuple keys of offsets) when its three strengths are equal, the
parsed block weights are empty and `uncond_factor == 1`; otherwise it becomes a bypass row whose curve, per-key block
weights and uncond factor go into the registry.  Merge rows are added before the bypass install, so a node that only
merges creates no injection.

### 8.3 Offline merges (`core/lora_merge.py`, `patches/lora_merge.py`)
* **Key space.**  `lora_arith.lora_to_slice_space` maps each LoRA module to `(model_key, offset)` with the same key map
  (and normalised-name fallback) as `lora_to_model_space`, but keeps output slices of fused weights separate
  (Z-Image `to_q/to_k/to_v`).  All projections / routers are computed per slice, so nothing mixes q, k and v.
  `slices_to_model_space` embeds the slices into the fused weight (`lora_io.embed_slice`, exact zero padding) and
  rank-concatenates; files are written by `save_lora_file` (scale folded into up, alpha = rank).
* **NP-LoRA:** singular bases from `lora_surgery.lora_svd` (thin QR of B and Aᵀ + SVD of the r×r core).
* **SSR-Merge:** calibration uses the bypass engine on a clone (rows at their strengths) with the active-rows override
  (incoming rows stay on) and the capture hook; one Euler step over [calib_sigma, 0] at CFG 1 = exactly one model
  call (counted by the engine, reported).  Statistics stream into per-slice `SSRUnit`s (z in float32 on the compute
  device, G/Q accumulated in float64 on CPU); a slice with no activations raises (e.g. a LoRA module ComfyUI's key map
  cannot load, which therefore was not bypassed).  With identical activations for all K tasks R = I/K exactly (the
  merge becomes the mean), tested.
* **norm_cap:** Frobenius norms from the factors (tr((UᵀU)(DDᵀ))), exact rank-concat ΔW₁ + cΔW₂.
* **DELLA:** `lora_surgery.della_up` mirrors `dare_up` (drop on the up factor, unbiased, exactly low rank); ranks per
  row of the up factor (row-wise ranking is what the paper reports as better than layer-wise).

### 8.4 ControlNet Schedule (`patches/controlnet_schedule.py`)
Both core patch types add `control · self.strength` into the image hidden states in place, so the injected delta is
linear in the strength; scaling the delta by f(σ) is exactly a strength multiplier, without touching the shared inner
object (the incoming patcher keeps the original object; only the clone's lists hold the wrapper).  Writing back in
place (`img.copy_`) keeps both caller conventions (Z-Image's noise_refiner keeps its tensor when `img` is popped, the
double_block caller writes back only a returned `img`, and its `img` is a view of the joint sequence).  f = 1 without
cap calls the inner patch directly (bitwise identical, tested in the real Z-Image sampler); f = 0 skips the call for
that forward, which is what the patch itself does outside its own sigma_range (σ is constant within a forward, so
ZImageControlPatch's per-forward state machine is never cut in half).

### 8.5 LoRA Output Gating (`core/gating.py`, `patches/output_gating.py`)
The wrapper is inserted into the clone's DIFFUSION_MODEL wrapper dict directly **before** the bypass key (outer); a
downstream bypass node re-adds its key at the end, so the order survives chaining.  At call time it takes the engine
whose σ wrapper runs in this call (`engine_from_transformer_options`), groups its rows by LoRA name and runs each
branch with `engine.active_rows(...)`; branches other than the joint (= normal model) are pushed as `variant` passes,
so capture hooks of outer activation patches do not record them.  The combination works on the model output (velocity;
the denoised output is affine in it), in (B, C, H, W) via the adapter's `spatial` view (Qwen 5-D → 4-D).  Cosine
similarity per 2×2 patch of the channel mean = per model token (patch size 2), weights upsampled back by repetition.
Switch mode runs only the selected branch (+ base when the uncond chunk is re-centred).

### 8.6 Token Replace Reference (`core/token_replace.py`, `patches/token_replace.py`)
Same two-pass structure as Reference Attention / Steering: the reference branch is a `foreign` pass (other image) in
which the `double_block` patch records `img[:, :n_img_ref]` per selected block; the real forward replaces
`img[:, t_idx] = ref[:, perm[r_idx]]` (a new tensor is returned, like steering).  The reference input comes from
`ReferenceAttentionPatch._ref_input` (process_latent_in → noise_scaling(σ, ε_fixed) → calculate_input, batch-expanded,
same timestep tensor), so the two nodes noise the reference identically.  The engine's active-rows override switches
the bypass rows off around the reference pass only.  With target input == reference input the replacement is the
identity and the output equals the unpatched model (tested), i.e. the hidden-state capture lines up with the target.

### 8.7 Face crop / paste (`core/face_crop.py`, `patches/face_tools.py`)
Detection goes through `scorers.load_insightface` and `scorers.largest_face` (now shared with the Face scorer).  The
crop box is pure geometry; with `target_megapixels = 0` it is rounded to multiples of 16 and nothing is resampled, so
crop → paste is the identity (tested bitwise).  Paste writes `orig + m (edit − orig)`: zero edit ⇒ exact restore, and the
blend weight is exactly the returned mask.  Lab conversion is the standard sRGB → linear → XYZ (D65) → Lab chain in
float64 (round trip ≤ 1e-6).  The crop-info type is `ZQX_CROP_INFO` (not a bare `CROP_INFO`) so that it cannot be wired
to other packs' crop structures by accident.
