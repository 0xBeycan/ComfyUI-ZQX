from ..patches.reference_attention import CAPTURE_MODES, POSITION_MODES, RefAttnConfig, install
from .common import CAT_ATTENTION, sigma_input


class ZQXReferenceAttention:
    DESCRIPTION = ("Extended self-attention to a reference image (passport / identity reference) for Qwen-Image, "
                   "Qwen-Image-Edit and Z-Image. The target's image tokens attend to the reference's K/V "
                   "(captured by an extra forward pass on the reference), with a log-bias weight, RoPE offset, "
                   "sigma window, block selection and optional face masks.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "reference": ("LATENT", {"tooltip": "VAE-encoded reference image (batch 1). Any resolution."}),
                "weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01,
                                     "tooltip": "w in log(w) bias on reference logits. 1 = plain concatenation, 0 = off."}),
                "sigma_start": sigma_input(1.0, "High-noise edge of the window (active while sigma <= sigma_start)."),
                "sigma_end": sigma_input(0.0, "Low-noise edge of the window (active while sigma >= sigma_end)."),
                "blocks": ("STRING", {"default": "all", "tooltip": "Main blocks to inject into, e.g. 'all' or '0-19, 30-45'."}),
                "position_mode": (POSITION_MODES, {"default": "frame",
                                                   "tooltip": "RoPE placement of the reference: 'frame' = next frame index (like QIE refs), 'right'/'below' = next to the canvas, 'same' = overlapping positions, 'matched' = each reference token moved to the position of its most similar target token (FreeGraftor / CharaConsist style; follows the generated pose)."}),
                "capture_mode": (CAPTURE_MODES, {"default": "noised",
                                                 "tooltip": "'noised': reference noised to the current sigma each step (extra forward every step). 'cached': captured once at cache_sigma."}),
                "cache_sigma": sigma_input(0.0, "Noise level of the reference in 'cached' mode (0 = clean)."),
                "ref_sigma_mult": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                             "tooltip": "'noised' mode: reference noise = mult * sigma (FreeCus uses a less-noised reference, < 1)."}),
                "key_scale": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 3.0, "step": 0.01,
                                        "tooltip": "Multiply reference keys (FreeCus: 1.1)."}),
                "token_dropout": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.01,
                                            "tooltip": "Randomly drop this fraction of reference tokens each step (ConsiStory: 0.5) to avoid copying the reference layout."}),
                "inject_uncond": ("BOOLEAN", {"default": True,
                                              "tooltip": "Also inject into the uncond branch (CFG > 1). Off = the reference effect is amplified by CFG."}),
                "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "match_threshold": ("FLOAT", {"default": 0.5, "min": -1.0, "max": 1.0, "step": 0.01,
                                              "tooltip": "'matched' mode: minimum cosine similarity (value vectors) for a reference token to be placed at a target token's position."}),
                "match_mutual": ("BOOLEAN", {"default": True, "tooltip": "'matched' mode: keep only mutual nearest neighbours."}),
                "query_mask": ("MASK", {"tooltip": "Where in the generated image the reference may be attended to (e.g. face region). Resized to the token grid."}),
                "key_mask": ("MASK", {"tooltip": "Which part of the reference is visible (e.g. only the reference face)."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = CAT_ATTENTION

    def apply(self, model, reference, weight, sigma_start, sigma_end, blocks, position_mode, capture_mode, cache_sigma,
              ref_sigma_mult, key_scale, token_dropout, inject_uncond, noise_seed, match_threshold=0.5, match_mutual=True,
              query_mask=None, key_mask=None):
        ref = reference["samples"]
        if ref.shape[0] != 1:
            raise ValueError("ZQX Reference Attention: reference latent must have batch size 1")
        cfg = RefAttnConfig(ref_latent=ref.clone(), weight=weight, sigma_start=sigma_start, sigma_end=sigma_end,
                            blocks=blocks, position_mode=position_mode, capture_mode=capture_mode,
                            cache_sigma=cache_sigma, noise_seed=noise_seed, inject_uncond=inject_uncond,
                            ref_sigma_mult=ref_sigma_mult, key_scale=key_scale, token_dropout=token_dropout,
                            match_threshold=match_threshold, match_mutual=match_mutual,
                            query_mask=None if query_mask is None else query_mask.clone(),
                            key_mask=None if key_mask is None else key_mask.clone())
        m, _ = install(model, cfg)
        return (m,)


class ZQXTokenReplaceReference:
    DESCRIPTION = ("Token replacement from a reference image in the early steps (Personalize Anything, arXiv 2503.12590): "
                   "while sigma > tau_sigma, the target's image tokens inside target_mask are replaced, in the selected "
                   "blocks, by the hidden states of a reference branch (the reference latent noised to the same sigma) "
                   "inside ref_mask. Replaced tokens keep the target's positions (RoPE is applied inside attention). Below "
                   "tau_sigma nothing happens; chain ZQX Reference Attention for the later steps.")

    @classmethod
    def INPUT_TYPES(cls):
        from ..patches.token_replace import REF_TRAJ
        return {
            "required": {
                "model": ("MODEL",),
                "ref_latent": ("LATENT", {"tooltip": "VAE-encoded reference image (batch 1)."}),
                "ref_mask": ("MASK", {"tooltip": "Subject region in the reference image (resized to its token grid, area "
                                                 "average >= 0.5)."}),
                "tau_sigma": sigma_input(0.8, "Replace while sigma > tau_sigma (paper: the first 20 % of the steps). Scan "
                                              "it: ZQX Sigmas To Text shows your schedule."),
                "blocks": ("STRING", {"default": "all", "tooltip": "Main blocks whose output tokens are replaced, e.g. "
                                                                   "'all' or '0-19'."}),
                "shuffle_window": ("INT", {"default": 3, "min": 0, "max": 16,
                                           "tooltip": "Random local shuffle of the reference tokens inside non-overlapping "
                                                      "w x w token windows (paper: 3); 0 = off."}),
                "mask_morph_px": ("INT", {"default": 5, "min": -128, "max": 128,
                                          "tooltip": "Morphology on both masks in mask pixels before resizing to tokens: "
                                                     "> 0 dilates, < 0 erodes (paper: 5 px kernel), 0 = off."}),
                "ref_traj": (REF_TRAJ, {"default": "forward_noise",
                                        "tooltip": "forward_noise: x_ref(sigma) = (1 - sigma) x0_ref + sigma eps_ref with a "
                                                   "fixed eps_ref (the paper inverts the reference; not implemented)."}),
                "ref_loras_off": ("BOOLEAN", {"default": True,
                                              "tooltip": "Switch the ZQX bypass LoRA rows off in the reference branch "
                                                         "(merged LoRAs cannot be switched off)."}),
            },
            "optional": {
                "target_mask": ("MASK", {"tooltip": "Where the subject goes in the generated image. Empty = same as "
                                                    "ref_mask (same latent size needed). The reference region is moved by "
                                                    "the offset between the two mask centroids."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                 "tooltip": "Seed of eps_ref and of the shuffle."}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = CAT_ATTENTION

    def apply(self, model, ref_latent, ref_mask, tau_sigma, blocks, shuffle_window, mask_morph_px, ref_traj,
              ref_loras_off, target_mask=None, seed=0):
        from ..core.token_replace import token_mask
        from ..patches.token_replace import install as install_tr
        ref = ref_latent["samples"]
        m, patch = install_tr(model, ref_latent=ref.clone(), ref_mask=ref_mask.clone(),
                              target_mask=None if target_mask is None else target_mask.clone(), tau_sigma=tau_sigma,
                              blocks=blocks, shuffle_window=shuffle_window, mask_morph_px=mask_morph_px,
                              ref_traj=ref_traj, ref_loras_off=ref_loras_off, seed=seed)
        p = patch.adapter.patch_size
        hr, wr = -(-ref.shape[-2] // p), -(-ref.shape[-1] // p)
        n_ref = int(token_mask(patch.ref_mask, hr, wr).sum())
        lines = [f"reference token grid {hr}x{wr}, {n_ref} tokens inside ref_mask (after morphology {mask_morph_px} px)",
                 f"replace while sigma > {tau_sigma:g}; blocks {blocks}; shuffle window {shuffle_window}; "
                 f"ref LoRA rows {'off' if ref_loras_off else 'on'}; cost: 2 forwards per step above tau_sigma"]
        return (m, "\n".join(lines))
