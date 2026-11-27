# ComfyUI-ZQX

An experimental, **training-free** ComfyUI node pack for **Z-Image Turbo**, **Qwen-Image 2512** and
**Qwen-Image-Edit 2511**.  Goal: **keep the identity** that comes from a character LoRA and/or a passport-style
reference while breaking the scene-level **"AI look"** (posed stance, looking at the camera, perfect smile,
clean/bokeh background, centred framing), and let **character and realism LoRAs coexist**.

All nodes are named `ZQX …` and live under the **ZQX** menu (`attention`, `lora`, `guidance`, `model-edit`,
`sampling`, `scoring`, `tools`).  Every node works in both passes of the
two-pass workflow (base pass → latent upscale → img2img with denoise < 1).  NAG is deliberately not included (reported
to break Z-Image Turbo).

> **Status:** the code is tested mathematically on CPU.  The tests use tiny random-weight models built from ComfyUI's
> *real* model classes, wrapped in the real `ModelPatcher` and driven through the real sampling path (209 tests).  The
> 0.2.0 pack was also run end-to-end on a live ComfyUI server (the 0.3.0 nodes were not).  **The visual effect on real
> models has not been verified**, and the 0.3.0 speed / quantized-path claims are unmeasured on GPU; that is the next
> step, on your side.  Details: [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md).

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/0xBeycan/ComfyUI-ZQX
# no extra dependencies (torch and safetensors ship with ComfyUI)
# optional, only for the Face scorer: pip install insightface onnxruntime-gpu  (+ models/insightface/models/buffalo_l)
```
Tested against ComfyUI master `7c78b5641ab2d6cb7f7766a183a8a43a59de0a8b` (v0.46.0, 2026-11-26) and v0.44.0; 0.2.0 was
tested against `8d534945ebd53cff61e8def81757c6a6c1b9cf2d` (2026-09-27).

## Nodes (summary)

All parameters, per-model starting values and risks: [`docs/NODES.md`](docs/NODES.md).

| Node | What it does | Source | ZIT start | Qwen 2512 start | Main risk |
|---|---|---|---|---|---|
| **ZQX Reference Attention** | In selected blocks, image tokens also attend to the K/V of the passport reference (log-bias weight, RoPE offset or pose-following `matched` placement, sigma window, block selection, face masks, token dropout) | reference-only, ConsiStory, StoryDiffusion, FreeCus, StyleAligned; on Qwen it matches QIE's own reference path exactly (tested) | weight 1, σ 0.90→0.30, `frame`, `noised`, ref_sigma_mult 0.9, dropout 0.4, face key_mask | weight 1, σ 0.85→0.20, `frame`, dropout 0.4 | copies the reference pose/lighting; 2× compute; memory |
| **ZQX Token Replace Reference** | Early steps: target image tokens inside a mask replaced by a noised reference branch's tokens (positions kept), local shuffle + mask morphology; chain Reference Attention for the late steps | Personalize Anything (2503.12590 §3.3–3.4) | tau σ 0.8, shuffle 3, morph 5 | same | copies reference pose / light inside the mask |
| **ZQX Scheduled LoRA** | LoRA strength varies with sigma and block (runtime, no re-patching) | heuristic; layout is decided in the first steps (2503.10637, 2404.07724) | character 0.4→1.0, realism 1.0→0.35, σ 0.90/0.75 | character 0.5→1.0, realism 1.0→0.4, σ 0.85/0.65 | face/body drift if the early character strength is too low |
| **ZQX Scheduled LoRA (Bypass)** / **Stack (Bypass)** | Three-phase (early / mid / late) sigma LoRA schedule with ramps, block weights and a CFG-split uncond factor, run as a forward side branch: quantized (int8 / ConvRot) layers keep their fast path, Dynamic VRAM works; constant rows are merged | first-order analogue of LoRAtorio's CFG re-centring (2508.11624 §2.2); ComfyUI bypass adapters | character 0.4 / 0.8 / 1.0, realism 1.0 / 0.6 / 0.35, σ 0.85 / 0.35 | same + uncond_factor 0.5 on the character | as Scheduled LoRA; unverified on GPU |
| **ZQX LoRA Output Gating** | Bypass LoRAs share the image per 2×2 patch: each LoRA runs alone, the one that changes a region most (vs. base) owns it; or mean / per-step switch; CFG re-centring | LoRAtorio (2508.11624), LoRA Composite / Switch (2402.16843) | loratorio, σ 1.0 → 0.5 | + λ 0.5 | (N+1)× compute in the window |
| **ZQX K-LoRA** | In every attention layer and step, *either* the character *or* the realism LoRA (top-K abs(ΔW) rule) | K-LoRA, CVPR 2025 (2502.18461) | α 1.5, β 0.5, `s` | same | untested on DiTs other than FLUX |
| **ZQX LoRA Arithmetic** | New LoRA from two LoRAs: add/negate/clean_col/clean_row/target_sub/knots_ties/ties_dense/norm_cap + report | task arithmetic, TIES, DARE, KnOTS, subspace projection | clean_col λ 0.5–1 | same | the realism subspace may also contain identity |
| **ZQX NP-LoRA Merge (soft)** | Character + 1–4 realism LoRAs → one LoRA; the character stops reading the realism LoRAs' input directions (soft null-space projection, exact low rank) | NP-LoRA (2511.11051) | μ 0.5, energy 0.9 | same | identity directions shared with realism |
| **ZQX SSR-Merge** | 1–4 LoRAs → one LoRA with a per-module least-squares router fitted on one calibration forward per LoRA (own prompt each) | SSR-Merge (2606.10617, official code) | calib σ 0.6, ridge 1e-4 | same | same-prompt LoRAs collapse to their mean |
| **ZQX LoRA Conflict Report** | Measures in which blocks the character and realism LoRAs conflict | LoRA paper §7 subspace similarity, TIES sign conflicts | — | — | — |
| **ZQX CADS** | Noises and rescales the text condition in the high-noise steps → breaks mode collapse | CADS, ICLR 2024 (2310.17347) | τ 0.80/1.00, s 0.10 | τ 0.60/0.90, s 0.20 | lower prompt adherence |
| **ZQX Low-Frequency Noise** | Low frequencies of the initial noise come from a real photo (composition/lighting prior), variance preserved | heuristic built on FreeInit (2312.07537) | strength 0.4, cutoff 0.1 | same | colour cast, silhouette copying |
| **ZQX Sigma Split Guider** | Different CFG in the early steps (anti-AI-look negative) and an optional different base model | guidance interval (2404.07724), Distilling Diversity (2503.10637) | switch 0.85, cfg 2.0→1.0 | switch 0.80, cfg 4.0→2.5 | burn-in with CFG > 1 on ZIT |
| **ZQX Spatial LoRA** | LoRA applied per token through a mask: e.g. realism everywhere except the face, character only on the face | LoRAShop (2505.23758) region-restricted LoRA | realism: face mask inverted, 0.8, nonspatial 0 | same | seams at hard mask edges; needs a known face region |
| **ZQX LoRA Guidance** | out = base + w·(LoRA − base) with a sigma schedule (base model decides layout, identity amplified late) | model-difference CFG, cf. autoguidance (2406.02507) | w 0.3→1.3 | w 0.5→1.3 | 2× compute; w > 1.5 burns |
| **ZQX Realism LoRA Ablation** | Finds (and removes) the blocks / singular directions of the realism LoRA that cost identity (ArcFace) but little realism (CLIP) → identity-safe realism LoRA | measurement protocol (heuristic) | 4–6 seeds, blocks+svd | same | many generations; one-at-a-time attribution |
| **ZQX LoRA Surgery** | Rewrite one LoRA: drop module kinds, block multipliers, rank / energy truncation, spectrum power, DARE / DELLA | Eckart–Young, DARE, B-LoRA | drop modulation, energy 0.9 | same | hypotheses to be measured |
| **ZQX LoRA Common Subspace** | Shared subspace of several LoRAs (e.g. several synthetic character LoRAs → shared "AI look"), or remove it from a target | Iso-CTS (2502.04959)-inspired | rank 2–4 | same | also contains generic "person" directions |
| **ZQX Seed Search** + **Scorers** | Probe many seeds for 1–2 steps, score the previews (face identity / head turn / off-centre via InsightFace, CLIP similarity, background sharpness), fully sample the best | first-step layout finding (2503.10637), Group Inference | 16–32 candidates, probe 1–2 | 8–16 candidates, probe 2–3 | compute; face detection on blurry previews |
| **ZQX ControlNet Schedule (model patch)** | σ-decaying strength (and an optional per-token norm cap) for core model-patch ControlNets (Z-Image Fun ControlNet Union, Qwen DiffSynth ControlNets) | heuristic; core start/end_percent is a hard window | 1.0 → 0.3, σ 0.9 / 0.5 | same | late steps lose pose control; norm cap untested |
| **ZQX Pose Bank** | Seeded pick of a pose/depth map from a folder of real candid photos (aspect + tag filter) for ControlNet | — | ControlNet strength 0.5–0.7 | same | donor body shape (depth); bank diversity |
| **ZQX Activation Steering** | Shift image hidden states by alpha·(h_towards − h_away) from two contrast prompts | ActAdd (2308.10248) | alpha 0.3–0.8, mid block, σ 1.0→0.7 | same | 3× compute in the window |
| **ZQX UCE Text Edit** | Closed-form edit of the text input projection: a concept prompt now means another one | UCE (2308.14761) | lam 0.5, strength 0.5 | same | small effect (the AI look is a default mode, not a word) |
| **ZQX Perturbed Attention Guidance (DiT)** | PAG for Qwen-Image and Z-Image (core PAG is UNet-only), works at CFG 1 | PAG (2403.17377) | scale 1.0, mid block | scale 0.5 (× cfg) | may increase the polished look |
| **ZQX Face Crop** / **Face Paste** / **Scorer Gate** | Identity pass on a ~1 MP face crop (QIE 2511, sides % 16), paste back with feather + Lab colour match, ArcFace gate | InsightFace (as the Face scorer) | padding 0.6, 1 MP, feather 32 | QIE 2511 on the crop | colour / light shift of the edit; seams |
| **ZQX Sigmas To Text** | Prints the sigmas of a schedule (for choosing windows) | — | — | — | — |
| **ZQX Block Spec (ablation)** | Builds block-list / block-weight strings for block ablations | Stable Flow / FreeFlux protocol | — | — | — |

**Timestep windows are in sigma space** (σ = t ∈ [0,1], 1 = noise).  The second (img2img) pass starts around
σ ≈ 0.5–0.9, so early (composition) windows do not fire there on their own, while identity windows do.  ZIT, 8 steps
(simple, shift 3): `1.000, 0.955, 0.900, 0.833, 0.750, 0.643, 0.500, 0.300`.

Already in ComfyUI core (not duplicated): `CFGOverride` (interval CFG), `TemporalScoreRescaling`, `APG`,
`CFGZeroStar`, `CFGNorm`, `TCFG`, `Mahiro`, `RescaleCFG`, `SkipLayerGuidanceDiT` (works only on Qwen; Z-Image has no
block-replacement hook) and hook-keyframed LoRAs.  Details: [`docs/RESEARCH.md`](docs/RESEARCH.md).

## Example workflows

`examples/` holds API-format workflows.  Open them in ComfyUI with *Workflow → Open* and change the file names to your
models:
* `zit_two_pass_api.json` — Z-Image Turbo: Scheduled LoRA ×2 → Reference Attention → CADS → pass 1
  SamplerCustomAdvanced (Low-Frequency Noise + Sigma Split Guider) → LatentUpscaleBy 1.5 → pass 2 KSampler denoise 0.45.
* `qwen2512_two_pass_api.json` — the same for Qwen-Image 2512.
* `lora_tools_api.json` — Conflict Report, LoRA Arithmetic, K-LoRA, Block Spec.
* `zit_posebank_seedsearch_api.json` — Pose Bank + Fun ControlNet, Seed Search (Face + Background scorers), pass 2 with
  Spatial LoRAs (character on the face, realism elsewhere).
* `zit_realism_ablation_api.json` — identity-safe realism LoRA scan.
* `zit_model_edits_api.json` — LoRA Guidance, Activation Steering, UCE, DiT PAG.
* `lora_file_tools_api.json` — LoRA Surgery, LoRA Common Subspace.
* `qie2511_face_identity_pass_api.json` — scene + passport → Face Crop → Qwen-Image-Edit 2511 (TextEncodeQwenImageEditPlus
  + ReferenceLatent) → Face Paste → low-denoise Z-Image refine → ArcFace Scorer Gate.  Head-swap LoRA versions differ in
  their input order; see NODES §26.

`python examples/build_examples.py` regenerates them.

## Test order (on real models, against the scene-level AI look)

Use fixed seeds (≥ 4) × 2–3 everyday-scene prompts, change **one variable** at a time, and keep your current workflow
as the baseline.  Evaluate identity similarity, an AI-look checklist (gaze, smile, pose, background, framing) and
texture.

1. **Scheduled LoRA** (cheapest, lowest risk): character early 0.4 / late 1.0; realism early 1.0 / late 0.35;
   σ 0.90/0.75.  Use the same model chain in both passes.  Then sweep the character's early strength from 0.2 to 0.6.
2. **Seed Search** with the Face (identity + head turn + off-centre) and Background Sharpness scorers — pass 1.  It
   *selects* against the AI look without touching the model.
3. **Realism LoRA Ablation** → use the resulting identity-safe realism LoRA in step 1 (at higher strength than before).
4. **Reference Attention** (frame or matched, σ 0.90→0.30, dropout 0.4, face key_mask) and lower the character LoRA's
   *late* strength in steps of 0.2 — identity then comes from the reference while the LoRA's baked-in mode weakens.
5. **Pose Bank + ControlNet** — pose and composition from real candid photos, pass 1.
6. **Spatial LoRA** in pass 2 — realism outside the face, character on the face.
7. **K-LoRA** or **LoRA Guidance** — alternatives to step 1; compare with the same seeds.
8. **Sigma Split Guider** (early anti-AI-look negative), **Activation Steering**, **CADS** — pass 1, one at a time.
9. **Conflict Report → LoRA Arithmetic / Surgery / Common Subspace**, then repeat step 1 with the generated LoRA.
10. **Low-Frequency Noise**, **DiT PAG**, **UCE** — last.

Fix the winning settings, then add the next lever.  Detailed plan:
[`docs/NODES.md`](docs/NODES.md#ab-test-plan).

## Documentation
* [`docs/RESEARCH.md`](docs/RESEARCH.md) — literature survey (2023–2026), method tables, ranking; detailed notes in
  `docs/research/`.
* [`docs/DESIGN.md`](docs/DESIGN.md) — ComfyUI hook points (verified in code), model adapter, sigma windows, design
  decisions.
* [`docs/NODES.md`](docs/NODES.md) — node reference.
* [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md) — test table and what could not be verified on CPU.

## Running the tests
```bash
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests/ -q
```
End-to-end: `tests/e2e/` (test-only stub nodes — **do not** copy them into a real ComfyUI install).

## License
MIT — see [`LICENSE`](LICENSE).
