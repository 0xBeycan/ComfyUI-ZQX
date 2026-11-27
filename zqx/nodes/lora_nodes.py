import json
import os

import torch

from ..adapters import get_adapter
from ..patches.lora_schedules import klora_entries, klora_switch_sigmas, scheduled_entries
from ..patches.runtime_lora import install_runtime_lora, load_lora_patches
from .common import CAT_LORA, sigma_input


def _lora_list():
    import folder_paths
    return folder_paths.get_filename_list("loras")


SAVE_DTYPES = ["float16", "bfloat16", "float32"]


def save_lora_file(factors, stem, save_dtype, meta):
    """Write factors (model-key space) to models/loras/zqx/<stem>_NNNN.safetensors; returns (path, relative name)."""
    import folder_paths
    from safetensors.torch import save_file
    from ..core.lora_io import factors_to_state_dict
    if not factors:
        raise ValueError("ZQX: the resulting LoRA is empty (every weight was dropped)")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[save_dtype]
    root = folder_paths.get_folder_paths("loras")[0]
    out_dir = os.path.join(root, "zqx")
    os.makedirs(out_dir, exist_ok=True)
    i = 0
    while True:
        fn = os.path.join(out_dir, f"{stem}_{i:04d}.safetensors")
        if not os.path.exists(fn):
            break
        i += 1
    meta = dict(meta)
    meta.setdefault("zqx_format", "ComfyUI generic keys (diffusion_model.<weight>), alpha = rank")
    save_file(factors_to_state_dict(factors, dtype), fn, metadata={k: str(v) for k, v in meta.items()})
    return fn, os.path.relpath(fn, root)


def write_report(lora_path, obj):
    with open(lora_path[:-len(".safetensors")] + "_report.json", "w") as f:
        json.dump(obj, f, indent=1, default=str)


def load_model_space(model, name):
    """Load a LoRA file and map it to model-weight-key space; refuses unmapped modules."""
    from ..patches.lora_arith import lora_to_model_space
    sd, path = _load_lora_file(name)
    f, via, un = lora_to_model_space(model, sd)
    if un:
        raise ValueError(f"ZQX: {name}: unmapped LoRA modules (refusing to drop them): {un[:10]}")
    return f, via, path


def _load_lora_file(name):
    import comfy.utils
    import folder_paths
    path = folder_paths.get_full_path_or_raise("loras", name)
    return comfy.utils.load_torch_file(path, safe_load=True), path


class ZQXScheduledLoRA:
    DESCRIPTION = ("Runtime (un-merged) LoRA whose strength follows a sigma schedule and per-block weights. "
                   "E.g. realism LoRA strong in the early (layout/pose) steps and weak later, character LoRA the "
                   "opposite - inside one sampler, without extra steps or re-patching.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (_lora_list(),),
            "strength_early": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                                         "tooltip": "Strength for sigma >= sigma_hi (first steps)."}),
            "strength_late": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01,
                                        "tooltip": "Strength for sigma <= sigma_lo (last steps)."}),
            "sigma_hi": sigma_input(0.8, "Upper edge of the linear ramp."),
            "sigma_lo": sigma_input(0.6, "Lower edge of the linear ramp (equal to sigma_hi = hard switch)."),
            "block_weights": ("STRING", {"default": "", "multiline": False,
                                         "tooltip": "Optional per-block multipliers, e.g. '0-19:1, 20-59:0.3, other:1, refiner:1'. Later entries override earlier ones."}),
            "allow_unmatched_keys": ("BOOLEAN", {"default": False,
                                                 "tooltip": "Ignore LoRA keys that do not map onto the model (LoraLoader silently skips them). Off = error."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, lora_name, strength_early, strength_late, sigma_hi, sigma_lo, block_weights, allow_unmatched_keys):
        sd, _ = _load_lora_file(lora_name)
        ad = get_adapter(model)
        pk, unmatched = load_lora_patches(model, sd, allow_unmatched=allow_unmatched_keys)
        entries, rep = scheduled_entries(ad, pk, strength_early, strength_late, sigma_hi, sigma_lo, block_weights)
        m, _ = install_runtime_lora(model, entries, "zqx_sched_lora_" + lora_name)
        lines = [f"{lora_name}: {len(pk)} model weights patched at runtime; strength {strength_early} (sigma>={sigma_hi}) -> "
                 f"{strength_late} (sigma<={sigma_lo})."]
        if unmatched:
            lines.append(f"IGNORED {len(unmatched)} unmatched LoRA keys (allow_unmatched_keys=True).")
        non1 = [(k, b, g, w) for k, b, g, w in rep if w != 1.0]
        if non1:
            lines.append(f"{len(non1)} weights with block multiplier != 1, e.g.: " +
                         ", ".join(f"{k}={w}" for k, b, g, w in non1[:6]))
        return (m, "\n".join(lines))


class ZQXKLoRA:
    DESCRIPTION = ("K-LoRA (Ouyang et al., CVPR 2025, arXiv:2502.18461): training-free fusion of a subject (character) "
                   "and a style (realism) LoRA. In every attention layer and step exactly one LoRA is active, chosen by "
                   "comparing the sums of their top-K |dW| entries with a timestep-dependent scale.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "character_lora": (_lora_list(),),
            "realism_lora": (_lora_list(),),
            "character_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01}),
            "realism_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01}),
            "alpha": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "S(t) = alpha * t/T + beta."}),
            "beta": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 10.0, "step": 0.01,
                               "tooltip": "Official: pattern 's' beta=0.5; pattern 's*' (FLUX) beta=0.85*alpha=1.275."}),
            "pattern": (["s", "s*"], {"default": "s"}),
            "scope": (["attention", "all_shared"], {"default": "attention",
                                                    "tooltip": "attention = q/k/v projections only (paper); all_shared = every layer both LoRAs touch."}),
            "other_layers": (["both", "character", "realism", "none"], {"default": "both",
                                                                        "tooltip": "What to apply on layers outside the K-LoRA selection."}),
            "allow_unmatched_keys": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, character_lora, realism_lora, character_strength, realism_strength, alpha, beta, pattern,
              scope, other_layers, allow_unmatched_keys):
        sdc, _ = _load_lora_file(character_lora)
        sds, _ = _load_lora_file(realism_lora)
        ad = get_adapter(model)
        pc, _ = load_lora_patches(model, sdc, allow_unmatched=allow_unmatched_keys)
        ps, _ = load_lora_patches(model, sds, allow_unmatched=allow_unmatched_keys)
        shapes = {k: tuple(v.shape) for k, v in model.model.state_dict().items()}
        entries, report, shared = klora_entries(ad, shapes, pc, ps, character_strength, realism_strength, alpha, beta,
                                                pattern, scope, other_layers)
        m, _ = install_runtime_lora(model, entries, "zqx_klora")
        sw = klora_switch_sigmas(report, alpha, beta, pattern)
        lines = [f"K-LoRA gamma = {report['gamma']:.4g}; {len(shared)} layers selected per step."]
        for sg in (1.0, 0.9, 0.75, 0.5, 0.25, 0.1):
            n_c = sum(1 for k in shared if any(abs(x - sg) < 5e-4 for x in sw[k]))
            lines.append(f"  sigma={sg:.2f}: character in {n_c}/{len(shared)} layers, realism in {len(shared) - n_c}")
        return (m, "\n".join(lines))


class ZQXLoRAArithmetic:
    DESCRIPTION = ("Weight-space LoRA arithmetic -> new .safetensors LoRA (saved to models/loras/zqx/) + report. "
                   "Modes: add, negate (task arithmetic), clean_col/clean_row (project the character LoRA off the second "
                   "LoRA's output/input subspace), target_sub (subtract only the part of LoRA2 inside LoRA1's subspace), "
                   "knots_ties (KnOTS-aligned TIES/DARE, exact low rank), ties_dense (dense TIES + truncated SVD), "
                   "norm_cap (lora_1 + lora_2 scaled per weight so that ||dW2|| <= lam * ||dW1||).")

    @classmethod
    def INPUT_TYPES(cls):
        from ..patches.lora_arith import MODES, NORM_CAP_SCOPES
        return {"required": {
            "model": ("MODEL", {"tooltip": "Only used for the key map / weight shapes (nothing is patched)."}),
            "lora_1": (_lora_list(), {"tooltip": "Usually the character LoRA."}),
            "lora_2": (_lora_list(), {"tooltip": "Realism LoRA today; an 'AI-look' LoRA in the future."}),
            "mode": (MODES, {"default": "clean_col"}),
            "lam": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "lambda of the operation."}),
            "w1": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "TIES weight of lora_1."}),
            "w2": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01, "tooltip": "TIES weight of lora_2."}),
            "density": ("FLOAT", {"default": 0.2, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "TIES top-k fraction kept (paper: 0.2)."}),
            "dare_drop": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "DARE drop rate before TIES (0 = off)."}),
            "svd_rank": ("INT", {"default": 64, "min": 1, "max": 1024, "tooltip": "Output rank for ties_dense."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "filename_prefix": ("STRING", {"default": "zqx_merge"}),
            "save_dtype": (SAVE_DTYPES, {"default": "float32"}),
        }, "optional": {
            "norm_cap_scope": (NORM_CAP_SCOPES, {"default": "all",
                                                 "tooltip": "norm_cap only: 'all' caps every shared weight; 'top_density' "
                                                            "caps only the `density` fraction of shared weights the Conflict "
                                                            "Report ranks most entangled (|cos| * E1in2)."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_file", "report")
    FUNCTION = "run"
    CATEGORY = CAT_LORA
    OUTPUT_NODE = True

    def run(self, model, lora_1, lora_2, mode, lam, w1, w2, density, dare_drop, svd_rank, seed, filename_prefix, save_dtype,
            norm_cap_scope="all"):
        from ..patches.lora_arith import combine, conflict_report, lora_to_model_space, norm_cap_keys

        sd1, p1 = _load_lora_file(lora_1)
        sd2, p2 = _load_lora_file(lora_2)
        f1, via1, un1 = lora_to_model_space(model, sd1)
        f2, via2, un2 = lora_to_model_space(model, sd2)
        if un1 or un2:
            raise ValueError(f"ZQX LoRA Arithmetic: unmapped LoRA modules (refusing to drop them): {(un1 + un2)[:10]}")
        cap_keys = norm_cap_keys(f1, f2, norm_cap_scope, density) if mode == "norm_cap" else None
        res, info = combine(f1, f2, mode, lam, w1, w2, density, svd_rank, dare_drop, seed, cap_keys=cap_keys)
        txt, js = conflict_report(get_adapter(model), f1, f2, density, dense=True)
        meta = {"zqx_mode": mode, "zqx_lam": str(lam), "zqx_w1": str(w1), "zqx_w2": str(w2), "zqx_density": str(density),
                "zqx_dare_drop": str(dare_drop), "zqx_seed": str(seed), "zqx_lora_1": os.path.basename(p1),
                "zqx_lora_2": os.path.basename(p2), "zqx_format": "ComfyUI generic keys (diffusion_model.<weight>), alpha = rank"}
        fn, rel = save_lora_file(res, f"{filename_prefix}_{mode}", save_dtype, meta)
        errs = [v.get("svd_rel_error") for v in info.values() if isinstance(v, dict) and "svd_rel_error" in v]
        head = [f"saved: {fn}", f"mode={mode} lam={lam} layers={len(res)} (lora_1 {len(f1)}, lora_2 {len(f2)})"]
        if via1 or via2:
            head.append(f"{len(via1) + len(via2)} modules mapped via normalised names (not loadable by ComfyUI's loader in their original naming).")
        if errs:
            head.append(f"ties_dense truncation: mean rel. Frobenius error {sum(errs) / len(errs):.4f}, max {max(errs):.4f}")
        if mode == "norm_cap":
            caps = [v["norm_cap_scale"] for v in info.values() if isinstance(v, dict) and "norm_cap_scale" in v]
            n_cut = sum(1 for c in caps if c < 1.0)
            head.append(f"norm_cap ({norm_cap_scope}): lora_2 scaled down on {n_cut}/{len(caps)} shared weights"
                        + (f", min scale {min(caps):.4f}" if caps else ""))
        write_report(fn, {"mode": mode, "info": info, "conflicts": js})
        return {"ui": {"text": ["\n".join(head)]}, "result": (rel, "\n".join(head) + "\n\n" + txt)}


class ZQXLoRAConflictReport:
    DESCRIPTION = ("Per-layer / per-block interference statistics between two LoRAs: cosine, subspace overlap, energy "
                   "of one inside the other's subspace, sign conflicts. Shows where the character and realism LoRAs fight.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_1": (_lora_list(),),
            "lora_2": (_lora_list(),),
            "top_density": ("FLOAT", {"default": 0.2, "min": 0.01, "max": 1.0, "step": 0.01}),
            "sign_stats": ("BOOLEAN", {"default": True, "tooltip": "Dense sign-conflict statistics (slower)."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    CATEGORY = CAT_LORA
    OUTPUT_NODE = True

    def run(self, model, lora_1, lora_2, top_density, sign_stats):
        from ..patches.lora_arith import conflict_report, lora_to_model_space
        sd1, _ = _load_lora_file(lora_1)
        sd2, _ = _load_lora_file(lora_2)
        f1, _, un1 = lora_to_model_space(model, sd1)
        f2, _, un2 = lora_to_model_space(model, sd2)
        txt, _ = conflict_report(get_adapter(model), f1, f2, top_density, dense=sign_stats)
        if un1 or un2:
            txt = f"WARNING: unmapped modules: {(un1 + un2)[:10]}\n" + txt
        return {"ui": {"text": [txt]}, "result": (txt,)}


class ZQXLoRASurgery:
    DESCRIPTION = ("Rewrite a single LoRA: per-block multipliers, drop module kinds (text stream, modulation, attention, "
                   "mlp, io), rank truncation (max rank / energy), spectrum power, DARE on the up factor. Writes a new "
                   "LoRA to models/loras/zqx/ + a JSON report.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Only used for the key map / weight shapes (nothing is patched)."}),
            "lora_name": (_lora_list(),),
            "strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01, "tooltip": "Baked-in global multiplier."}),
            "block_weights": ("STRING", {"default": "", "tooltip": "e.g. '0-9:0, 10-29:1, other:1'. 0 removes the weight from the file."}),
            "drop_kinds": ("STRING", {"default": "", "tooltip": "Comma list of module kinds to remove: text, modulation, attention, mlp, io, other."}),
            "max_rank": ("INT", {"default": 0, "min": 0, "max": 1024, "tooltip": "Keep at most this many singular directions per weight (0 = all)."}),
            "energy_keep": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Keep the smallest rank holding this fraction of the squared singular values."}),
            "spectrum_power": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 4.0, "step": 0.05, "tooltip": "sigma_i -> sigma_1 (sigma_i/sigma_1)^p. <1 flattens, >1 sharpens."}),
            "power_preserve": (["top", "frobenius"], {"default": "top"}),
            "dare_drop": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "DARE on the up factor (unbiased, stays low rank)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "filename_prefix": ("STRING", {"default": "zqx_surgery"}),
            "save_dtype": (SAVE_DTYPES, {"default": "float32"}),
        }, "optional": {
            "drop_method": (["dare", "della"], {"default": "dare",
                                                "tooltip": "dare: uniform drop rate dare_drop. della: DELLA MAGPRUNE (arXiv "
                                                           "2406.11617), per row the drop probability rises as the magnitude "
                                                           "rank falls (mean = dare_drop, spread = della_epsilon); survivors "
                                                           "rescaled by 1/(1-p_i)."}),
            "della_epsilon": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 0.98, "step": 0.01,
                                        "tooltip": "DELLA spread: p_i in [dare_drop - eps/2, dare_drop + eps/2). Needs "
                                                   "dare_drop - eps/2 >= 0. The paper gives no default."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_file", "report")
    FUNCTION = "run"
    CATEGORY = CAT_LORA
    OUTPUT_NODE = True

    def run(self, model, lora_name, strength, block_weights, drop_kinds, max_rank, energy_keep, spectrum_power,
            power_preserve, dare_drop, seed, filename_prefix, save_dtype, drop_method="dare", della_epsilon=0.1):
        from ..patches.lora_surgery import surgery
        ad = get_adapter(model)
        f, via, path = load_model_space(model, lora_name)
        res, rep = surgery(ad, f, block_weights, drop_kinds, strength, max_rank, energy_keep, spectrum_power,
                           power_preserve, dare_drop, seed, drop_method=drop_method, della_epsilon=della_epsilon)
        meta = {"zqx_op": "surgery", "zqx_source": os.path.basename(path), "zqx_block_weights": block_weights,
                "zqx_drop_kinds": drop_kinds, "zqx_strength": strength, "zqx_max_rank": max_rank,
                "zqx_energy_keep": energy_keep, "zqx_spectrum_power": spectrum_power, "zqx_dare_drop": dare_drop,
                "zqx_seed": seed}
        if drop_method != "dare":
            meta.update({"zqx_drop_method": drop_method, "zqx_della_epsilon": della_epsilon})
        fn, rel = save_lora_file(res, filename_prefix, save_dtype, meta)
        write_report(fn, rep)
        kinds = {}
        for k, info in rep["layers"].items():
            kinds.setdefault(info["kind"], [0, 0.0])
            kinds[info["kind"]][0] += 1
            kinds[info["kind"]][1] = max(kinds[info["kind"]][1], info["trunc_rel_error"])
        lines = [f"saved: {fn}", f"weights kept {len(res)}, dropped {len(rep['dropped'])}"]
        lines += [f"  {k}: {n} weights, max truncation error {e:.4f}" for k, (n, e) in sorted(kinds.items())]
        if via:
            lines.append(f"{len(via)} modules mapped via normalised names.")
        txt = "\n".join(lines)
        return {"ui": {"text": [txt]}, "result": (rel, txt)}


class ZQXLoRACommonSubspace:
    DESCRIPTION = ("Common subspace of 2-4 LoRAs (Iso-CTS-inspired, arXiv 2502.04959): per weight, the top-k left "
                   "singular vectors of the summed deltas. 'common' writes the shared component (e.g. the 'AI look' "
                   "shared by several character LoRAs made with the same pipeline); 'clean_target' removes that "
                   "subspace from a target LoRA.")

    @classmethod
    def INPUT_TYPES(cls):
        none = ["None"] + _lora_list()
        return {"required": {
            "model": ("MODEL",),
            "lora_1": (_lora_list(),),
            "lora_2": (_lora_list(),),
            "lora_3": (none, {"default": "None"}),
            "lora_4": (none, {"default": "None"}),
            "common_rank": ("INT", {"default": 4, "min": 1, "max": 256}),
            "mode": (["common", "clean_target"], {"default": "common"}),
            "target_lora": (none, {"default": "None", "tooltip": "Required for clean_target."}),
            "lam": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
            "filename_prefix": ("STRING", {"default": "zqx_common"}),
            "save_dtype": (SAVE_DTYPES, {"default": "float32"}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_file", "report")
    FUNCTION = "run"
    CATEGORY = CAT_LORA
    OUTPUT_NODE = True

    def run(self, model, lora_1, lora_2, lora_3, lora_4, common_rank, mode, target_lora, lam, filename_prefix, save_dtype):
        from ..patches.lora_surgery import common_subspace_merge
        names = [n for n in (lora_1, lora_2, lora_3, lora_4) if n != "None"]
        loras = [load_model_space(model, n)[0] for n in names]
        target = None
        if mode == "clean_target":
            if target_lora == "None":
                raise ValueError("ZQX LoRA Common Subspace: clean_target needs target_lora")
            target = load_model_space(model, target_lora)[0]
        res, rep = common_subspace_merge(get_adapter(model), loras, common_rank, mode, target, lam)
        fn, rel = save_lora_file(res, f"{filename_prefix}_{mode}", save_dtype,
                                 {"zqx_op": "common_subspace", "zqx_mode": mode, "zqx_sources": ",".join(names),
                                  "zqx_common_rank": common_rank, "zqx_target": target_lora, "zqx_lam": lam})
        write_report(fn, rep)
        lines = [f"saved: {fn}", f"shared weights: {rep['shared_weights']}"]
        lines += [f"  {k}: {v:.3f} of its energy lies in the common subspace" for k, v in rep["mean_energy_in_common"].items()]
        txt = "\n".join(lines)
        return {"ui": {"text": [txt]}, "result": (rel, txt)}


class ZQXSpatialLoRA:
    DESCRIPTION = ("Token-masked LoRA (LoRAShop-style, arXiv 2505.23758): the LoRA runs as a side branch whose output "
                   "is multiplied per token by a mask. E.g. realism LoRA on everything except the face (mask = face, "
                   "invert on) and character LoRA only on the face. All weights 1 = identical to LoraLoader.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (_lora_list(),),
            "strength_early": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            "strength_late": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            "sigma_hi": sigma_input(1.0, "Upper edge of the strength ramp."),
            "sigma_lo": sigma_input(0.0, "Lower edge of the strength ramp."),
            "invert_mask": ("BOOLEAN", {"default": False, "tooltip": "Apply the LoRA where the mask is 0."}),
            "text_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "LoRA weight on text tokens (Qwen text stream, Z-Image caption tokens)."}),
            "nonspatial_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                            "tooltip": "LoRA weight on modulation / timestep layers (they act on the whole image)."}),
            "other_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                       "tooltip": "LoRA weight on Qwen-Image-Edit reference tokens and Z-Image padding tokens."}),
            "allow_unmatched_keys": ("BOOLEAN", {"default": False}),
        }, "optional": {"mask": ("MASK", {"tooltip": "Region of the generated image (resized to the token grid). None = everywhere."})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, lora_name, strength_early, strength_late, sigma_hi, sigma_lo, invert_mask, text_weight,
              nonspatial_weight, other_weight, allow_unmatched_keys, mask=None):
        from ..patches.spatial_lora import install
        sd, _ = _load_lora_file(lora_name)
        m, _, _ = install(model, sd, allow_unmatched_keys, strength_early=strength_early, strength_late=strength_late,
                          sigma_hi=sigma_hi, sigma_lo=sigma_lo, mask=None if mask is None else mask.clone(),
                          invert=invert_mask, text_weight=text_weight, nonspatial_weight=nonspatial_weight,
                          other_weight=other_weight, key="zqx_spatial_lora_" + lora_name)
        return (m,)


class ZQXLoRAGuidance:
    DESCRIPTION = ("LoRA guidance (LoRA-CFG, heuristic): out = out_base + w * (out_lora - out_base) with a sigma "
                   "schedule for w. w=1 is the plain LoRA, w=0 the base model, w>1 amplifies the LoRA. E.g. character "
                   "LoRA with w 0.3 in the layout steps and 1.5 in the detail steps. Two forwards per step when w != 0, 1.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (_lora_list(),),
            "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": "LoRA strength in the 'with LoRA' pass."}),
            "w_early": ("FLOAT", {"default": 0.3, "min": -2.0, "max": 5.0, "step": 0.05, "tooltip": "w for sigma >= sigma_hi."}),
            "w_late": ("FLOAT", {"default": 1.5, "min": -2.0, "max": 5.0, "step": 0.05, "tooltip": "w for sigma <= sigma_lo."}),
            "sigma_hi": sigma_input(0.85, "Upper edge of the w ramp."),
            "sigma_lo": sigma_input(0.6, "Lower edge of the w ramp."),
            "allow_unmatched_keys": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, lora_name, strength, w_early, w_late, sigma_hi, sigma_lo, allow_unmatched_keys):
        from ..patches.guidance import install_lora_guidance
        sd, _ = _load_lora_file(lora_name)
        pk, _ = load_lora_patches(model, sd, allow_unmatched=allow_unmatched_keys)
        entries, _ = scheduled_entries(get_adapter(model), pk, strength, strength, 1.0, 0.0, "")
        m, _, _ = install_lora_guidance(model, entries, "zqx_lora_guidance_" + lora_name, w_early, w_late, sigma_hi, sigma_lo)
        return (m,)


_BYPASS_SIGMA_TIP = " Use ZQX Sigmas To Text to see where your schedule's steps fall."


def _strength_input(default, tip):
    return ("FLOAT", {"default": default, "min": -10.0, "max": 10.0, "step": 0.01, "tooltip": tip})


def _uncond_input():
    return ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05,
                      "tooltip": "Multiplies this LoRA's scale on the uncond chunk (cond_or_uncond == 1) only: a "
                                 "weight-space, first-order analogue of LoRAtorio's CFG re-centring (arXiv 2508.11624, "
                                 "sec. 2.2: u = lambda u_lora + (1 - lambda) u_base, lambda = 0.5 there; the exact "
                                 "output-space form is ZQX LoRA Output Gating's lambda_recenter). No effect at CFG = 1 "
                                 "(Z-Image Turbo), where ComfyUI runs no uncond pass."})


def _three_phase_node_inputs():
    return {
        "sigma_early_end": sigma_input(0.85, "Sigma >= this uses strength_early (layout / pose steps)." + _BYPASS_SIGMA_TIP),
        "sigma_late_start": sigma_input(0.35, "Sigma <= this uses strength_late (detail steps); must be < sigma_early_end."
                                        + _BYPASS_SIGMA_TIP),
        "blend": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.2, "step": 0.005,
                            "tooltip": "Total sigma width of the linear ramp centred on each boundary (0 = hard steps). "
                                       "Shrunk symmetrically so the ramps never overlap or leave [0, 1]."}),
        "block_weights": ("STRING", {"default": "", "multiline": False,
                                     "tooltip": "Optional per-block multipliers, same format as ZQX Scheduled LoRA, e.g. "
                                                "'0-19:1, 20-59:0.3, other:1, refiner:1'. Non-empty forces the bypass path."}),
        "allow_unmatched_keys": ("BOOLEAN", {"default": False,
                                             "tooltip": "Ignore LoRA keys that do not map onto the model (LoraLoader silently skips them). Off = error."}),
    }


_BYPASS_DESC_TAIL = (" The LoRA runs as a forward side branch (out = f(x) + scale * h(x)); the base weights are not "
                     "touched, so int8 / fp8 / ConvRot layers keep their quantized matmul and Dynamic VRAM works. A row "
                     "with equal strengths, empty block_weights and uncond_factor 1 is merged like LoraLoaderModelOnly "
                     "instead; rows with all strengths 0 are skipped. Chainable; do not stack with core LoraLoaderBypass "
                     "on the same layers.")


class ZQXScheduledLoRABypass:
    DESCRIPTION = ("Scheduled LoRA in three sigma phases (early / mid / late) with optional ramps, per-block weights and "
                   "a CFG-split uncond factor." + _BYPASS_DESC_TAIL)

    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "model": ("MODEL",),
            "lora_name": (_lora_list(),),
            "strength_early": _strength_input(1.0, "Strength for sigma >= sigma_early_end. Negative values allowed."),
            "strength_mid": _strength_input(1.0, "Strength between the two boundaries. Negative values allowed."),
            "strength_late": _strength_input(1.0, "Strength for sigma <= sigma_late_start. Negative values allowed."),
            "uncond_factor": _uncond_input(),
        }
        req.update(_three_phase_node_inputs())
        return {"required": req}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, lora_name, strength_early, strength_mid, strength_late, uncond_factor, sigma_early_end,
              sigma_late_start, blend, block_weights, allow_unmatched_keys):
        from ..patches.lora_schedules import scheduled_bypass
        sd, _ = _load_lora_file(lora_name)
        m, lines, _ = scheduled_bypass(model, [(lora_name, sd, strength_early, strength_mid, strength_late, uncond_factor)],
                                       sigma_early_end, sigma_late_start, blend, block_weights, allow_unmatched_keys)
        return (m, "\n".join(lines))


class ZQXScheduledLoRAStackBypass:
    DESCRIPTION = ("Up to four three-phase scheduled LoRAs (early / mid / late) in one node, sharing the sigma boundaries, "
                   "blend and block_weights." + _BYPASS_DESC_TAIL)

    @classmethod
    def INPUT_TYPES(cls):
        none = ["None"] + _lora_list()
        req = {"model": ("MODEL",)}
        for i in range(1, 5):
            req[f"lora_{i}"] = (none, {"default": "None", "tooltip": "LoRA of this slot; None = slot unused."})
            req[f"strength_early_{i}"] = _strength_input(1.0, "Strength for sigma >= sigma_early_end.")
            req[f"strength_mid_{i}"] = _strength_input(1.0, "Strength between the two boundaries.")
            req[f"strength_late_{i}"] = _strength_input(1.0, "Strength for sigma <= sigma_late_start.")
            req[f"uncond_factor_{i}"] = _uncond_input()
        req.update(_three_phase_node_inputs())
        return {"required": req}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, sigma_early_end, sigma_late_start, blend, block_weights, allow_unmatched_keys, **kw):
        from ..patches.lora_schedules import scheduled_bypass
        items = []
        for i in range(1, 5):
            name = kw[f"lora_{i}"]
            if name == "None":
                continue
            sd, _ = _load_lora_file(name)
            items.append((name, sd, kw[f"strength_early_{i}"], kw[f"strength_mid_{i}"], kw[f"strength_late_{i}"],
                          kw[f"uncond_factor_{i}"]))
        if not items:
            raise ValueError("ZQX Scheduled LoRA Stack (Bypass): every slot is None; select at least one LoRA.")
        m, lines, _ = scheduled_bypass(model, items, sigma_early_end, sigma_late_start, blend, block_weights,
                                       allow_unmatched_keys)
        return (m, "\n".join(lines))


class ZQXNPLoRAMerge:
    DESCRIPTION = ("NP-LoRA soft null-space merge (arXiv 2511.11051) of a character LoRA with 1-4 realism LoRAs -> new "
                   "LoRA in models/loras/zqx/. Per module the character LoRA's input factor is softly projected off the "
                   "realism LoRAs' top right-singular (input) directions, A_C' = A_C - mu/(1+mu) (A_C V_R) V_R^T, and the "
                   "result is the exact rank-concat [B_R | B_C][A_R; A_C']. Math per LoRA module (Z-Image q/k/v slices "
                   "separately).")

    @classmethod
    def INPUT_TYPES(cls):
        none = ["None"] + _lora_list()
        req = {
            "model": ("MODEL", {"tooltip": "Only used for the key map / weight shapes (nothing is patched)."}),
            "character_lora": (_lora_list(), {"tooltip": "LoRA whose input directions are cleaned."}),
            "character_strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01,
                                             "tooltip": "Baked into the output."}),
        }
        for i in range(1, 5):
            req[f"realism_lora_{i}"] = (none if i > 1 else _lora_list(),
                                        {"default": "None"} if i > 1 else {"tooltip": "Realism LoRA (slot 1 is required)."})
            req[f"realism_strength_{i}"] = ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01,
                                                      "tooltip": "Baked into the output."})
        req.update({
            "mu_char": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 100.0, "step": 0.05,
                                  "tooltip": "Projection strength on the character: the part of A_C inside V_R shrinks by "
                                             "1/(1+mu). 0 = plain sum, large = hard null-space projection."}),
            "mu_real": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.05,
                                  "tooltip": "Optional symmetric step: project the realism LoRAs off the character's V_C. "
                                             "0 = off."}),
            "energy": ("FLOAT", {"default": 0.9, "min": 0.01, "max": 1.0, "step": 0.01,
                                 "tooltip": "k per module = smallest number of singular directions holding this fraction "
                                            "of sum sigma^2."}),
            "skip_modules": ("STRING", {"default": "adaLN_modulation,img_mod,txt_mod",
                                        "tooltip": "Comma list of substrings; matching weights are copied untouched "
                                                   "(plain rank-concat)."}),
            "filename_prefix": ("STRING", {"default": "zqx_nplora"}),
            "save_dtype": (SAVE_DTYPES, {"default": "float32"}),
        })
        return {"required": req}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_file", "report")
    FUNCTION = "run"
    CATEGORY = CAT_LORA
    OUTPUT_NODE = True

    def run(self, model, character_lora, character_strength, mu_char, mu_real, energy, skip_modules, filename_prefix,
            save_dtype, **kw):
        from ..patches.lora_merge import np_lora_merge
        csd, cpath = _load_lora_file(character_lora)
        reals = []
        for i in range(1, 5):
            n = kw[f"realism_lora_{i}"]
            if n != "None":
                reals.append((n, _load_lora_file(n)[0], kw[f"realism_strength_{i}"]))
        res, info, n_via = np_lora_merge(model, (character_lora, csd, character_strength), reals, mu_char, mu_real,
                                         energy, skip_modules)
        meta = {"zqx_op": "np_lora", "zqx_character": os.path.basename(cpath), "zqx_character_strength": character_strength,
                "zqx_realism": ",".join(f"{n}@{s}" for n, _, s in reals), "zqx_mu_char": mu_char,
                "zqx_mu_real": mu_real, "zqx_energy": energy, "zqx_skip_modules": skip_modules}
        fn, rel = save_lora_file(res, filename_prefix, save_dtype, meta)
        write_report(fn, info)
        npm = {k: v for k, v in info.items() if v["path"] == "np"}
        lines = [f"saved: {fn}", f"weights written {len(res)}; NP-projected slices {len(npm)}, "
                 f"other: {len(info) - len(npm)} (character only / realism only / skipped)"]
        if npm:
            eb = sum(v["char_energy_in_VR_before"] for v in npm.values()) / len(npm)
            ea = sum(v["char_energy_in_VR_after"] for v in npm.values()) / len(npm)
            lines.append(f"mean character energy inside V_R: before {eb:.4f}, after {ea:.4f}")
        if n_via:
            lines.append(f"{n_via} modules mapped via normalised names.")
        lines.append("module: k_real | char energy in V_R before -> after | output rank")
        for k, v in info.items():
            if v["path"] == "np":
                extra = f" | k_char {v['k_char']}" if "k_char" in v else ""
                lines.append(f"  {k}: k {v['k_real']} | {v['char_energy_in_VR_before']:.4f} -> "
                             f"{v['char_energy_in_VR_after']:.4f} | rank {v['rank_out']}{extra}")
            else:
                lines.append(f"  {k}: {v['path']}")
        txt = "\n".join(lines)
        return {"ui": {"text": ["\n".join(lines[:3])]}, "result": (rel, txt)}


class ZQXSSRMerge:
    DESCRIPTION = ("SSR-Merge (arXiv 2606.10617, Subspace Signal Routing): merges 1-4 LoRAs into one by a per-module "
                   "least-squares router fitted on calibration activations. For each LoRA, one model forward at "
                   "calib_sigma with only that LoRA active and its own prompt; per module G = sum z z^T, Q_k = (A_k x) z^T "
                   "(z = A_comb x, streamed), R = Q (G + eps I)^-1, output lora_down = A_comb, lora_up = B_comb R. "
                   "Works best when each LoRA has its own prompt; with the same prompt for all, the router tends "
                   "towards the mean of the LoRAs.")

    @classmethod
    def INPUT_TYPES(cls):
        from ..patches.lora_merge import MODULE_FILTERS
        none = ["None"] + _lora_list()
        req = {
            "model": ("MODEL", {"tooltip": "Base model the LoRAs were trained on; LoRAs already on it stay active during "
                                           "calibration."}),
            "latent": ("LATENT", {"tooltip": "Calibration latent (size; batch 1). Its content is the x0 of the calibration "
                                             "input x = sigma * noise + (1 - sigma) * latent: an empty latent gives pure "
                                             "scaled noise, a VAE-encoded photo gives content-bearing activations."}),
        }
        for i in range(1, 5):
            req[f"lora_{i}"] = (none if i > 1 else _lora_list(), {"default": "None"} if i > 1 else {})
            req[f"strength_{i}"] = ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01,
                                              "tooltip": "Used in calibration and baked into the output."})
        req["conditioning_1"] = ("CONDITIONING", {"tooltip": "Calibration prompt of lora_1."})
        req.update({
            "calib_sigma": sigma_input(0.6, "Sigma of the single calibration forward per LoRA (ZQX Sigmas To Text shows "
                                            "your schedule)."),
            "ridge_eps": ("FLOAT", {"default": 1e-4, "min": 0.0, "max": 1.0, "step": 1e-5, "round": 1e-7,
                                    "tooltip": "Ridge term added to G / N (official default 1e-4)."}),
            "module_filter": (MODULE_FILTERS, {"default": "all",
                                               "tooltip": "Which modules get a router: all, attention only, or MLP only. "
                                                          "The others are written as the plain sum of the LoRAs."}),
            "filename_prefix": ("STRING", {"default": "zqx_ssr"}),
            "save_dtype": (SAVE_DTYPES, {"default": "float32"}),
        })
        opt = {f"conditioning_{i}": ("CONDITIONING", {"tooltip": f"Calibration prompt of lora_{i} (required when it is set)."})
               for i in range(2, 5)}
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_file", "report")
    FUNCTION = "run"
    CATEGORY = CAT_LORA
    OUTPUT_NODE = True

    def run(self, model, latent, calib_sigma, ridge_eps, module_filter, filename_prefix, save_dtype, **kw):
        from ..patches.lora_merge import ssr_merge
        items = []
        for i in range(1, 5):
            n = kw.get(f"lora_{i}", "None")
            if n == "None":
                continue
            cond = kw.get(f"conditioning_{i}", None)
            if cond is None:
                raise ValueError(f"ZQX SSR-Merge: lora_{i} is set but conditioning_{i} is not connected")
            items.append((n, _load_lora_file(n)[0], kw[f"strength_{i}"], cond))
        res, info, forwards = ssr_merge(model, items, latent, calib_sigma, ridge_eps, module_filter)
        meta = {"zqx_op": "ssr_merge", "zqx_sources": ",".join(f"{n}@{s}" for n, _, s, _ in items),
                "zqx_calib_sigma": calib_sigma, "zqx_ridge_eps": ridge_eps, "zqx_module_filter": module_filter}
        fn, rel = save_lora_file(res, filename_prefix, save_dtype, meta)
        write_report(fn, {"modules": info, "forwards_per_lora": forwards})
        routed = {k: v for k, v in info.items() if not v.get("passthrough")}
        lines = [f"saved: {fn}", f"weights written {len(res)}; routed slices {len(routed)}, passthrough "
                 f"{len(info) - len(routed)}; calibration forwards per LoRA: {forwards}"]
        if routed:
            conds = sorted(((v["cond"], k) for k, v in routed.items()), reverse=True)
            lines.append(f"condition number of G/N + eps I: max {conds[0][0]:.3g}, median {conds[len(conds) // 2][0]:.3g}")
            lines.append("module: condition number | tokens | rank")
            lines += [f"  {k}: {c:.3g} | {routed[k]['tokens']} | {routed[k]['rank']}" for c, k in conds]
        txt = "\n".join(lines)
        return {"ui": {"text": ["\n".join(lines[:3])]}, "result": (rel, txt)}


class ZQXLoRAOutputGating:
    DESCRIPTION = ("Multi-LoRA output gating (LoRAtorio, arXiv 2508.11624; LoRA Composite / Switch, arXiv 2402.16843) over "
                   "the bypass rows of the ZQX Scheduled LoRA (Bypass) nodes. Inside the sigma window each step runs the "
                   "base model and every LoRA alone (+ optionally all LoRAs together) and mixes the predictions per 2x2 "
                   "latent patch: loratorio = SoftMin of the cosine similarity to the base (the LoRA that changes a "
                   "region most owns it), composite = mean, switch = one LoRA per step. Cost: one forward per branch.")

    @classmethod
    def INPUT_TYPES(cls):
        from ..patches.output_gating import MODES
        return {"required": {
            "model": ("MODEL", {"tooltip": "Model carrying ZQX bypass rows (Scheduled LoRA (Bypass) / Stack (Bypass)). "
                                           "Rows are grouped per LoRA file; merged (constant) LoRAs stay on in every branch."}),
            "mode": (MODES, {"default": "loratorio"}),
            "tau_scale": ("FLOAT", {"default": 10.0, "min": 0.001, "max": 1000.0, "step": 0.1,
                                    "tooltip": "loratorio temperature tau = 1 / ((T - t) * tau_scale), T = 1000, t = sigma * "
                                               "1000 (paper: 10). Larger = sharper (closer to a hard argmin)."}),
            "include_joint": ("BOOLEAN", {"default": False, "tooltip": "Add a branch with all LoRAs on (one more forward)."}),
            "sigma_start": sigma_input(1.0, "Gating is active while sigma_end <= sigma <= sigma_start; outside, one normal "
                                            "forward with all LoRAs. ZQX Sigmas To Text shows your schedule."),
            "sigma_end": sigma_input(0.0, "Lower edge of the gating window."),
            "lambda_recenter": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                          "tooltip": "CFG > 1 only (uncond chunks): u = lambda * sum Omega u_i + (1 - lambda) * "
                                                     "u_base (LoRAtorio Eq. 7, lambda = 0.5). No effect at CFG = 1."}),
        }, "optional": {
            "face_bias": ("MASK", {"tooltip": "Optional region (e.g. the face) where the weights are blended towards the "
                                              "LoRA face_lora_index: Omega = (1 - m) Omega + m onehot. Not in switch mode."}),
            "face_lora_index": ("INT", {"default": 1, "min": 1, "max": 16,
                                        "tooltip": "Which LoRA (1 = first in the chain) face_bias favours."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CAT_LORA

    def apply(self, model, mode, tau_scale, include_joint, sigma_start, sigma_end, lambda_recenter, face_bias=None,
              face_lora_index=1):
        from ..patches.output_gating import install
        m, patch, groups = install(model, mode, tau_scale, include_joint, sigma_start, sigma_end, lambda_recenter,
                                   None if face_bias is None else face_bias.clone(), face_lora_index - 1)
        n = len(groups) + (1 if include_joint else 0)
        if mode == "loratorio":
            cost = f"{n + 1} forwards per model call in the window (base + {n} branches)"
        elif mode == "composite":
            cost = f"{n} forwards per model call in the window (+1 base on CFG > 1 calls when lambda_recenter < 1)"
        else:
            cost = "1 forward per model call in the window (+1 base on CFG > 1 calls when lambda_recenter < 1)"
        lines = [f"mode {mode}; {n} branches: " + ", ".join(g for g, _ in groups) + (", joint" if include_joint else ""),
                 f"cost: {cost}; outside sigma [{sigma_end:g}, {sigma_start:g}]: 1 forward"]
        if face_bias is not None:
            lines.append(f"face_bias favours {groups[face_lora_index - 1][0] if face_lora_index <= len(groups) else '?'}")
        return (m, "\n".join(lines))
