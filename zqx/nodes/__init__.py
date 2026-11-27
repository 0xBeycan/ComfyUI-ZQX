from .attention_nodes import ZQXReferenceAttention, ZQXTokenReplaceReference
from .edit_nodes import ZQXActivationSteering, ZQXUCETextEdit
from .lora_nodes import (ZQXKLoRA, ZQXLoRAArithmetic, ZQXLoRACommonSubspace, ZQXLoRAConflictReport, ZQXLoRAGuidance,
                         ZQXLoRAOutputGating, ZQXLoRASurgery, ZQXNPLoRAMerge, ZQXScheduledLoRA, ZQXScheduledLoRABypass,
                         ZQXScheduledLoRAStackBypass, ZQXSpatialLoRA, ZQXSSRMerge)
from .sampling_nodes import (ZQXBlockSpec, ZQXCADS, ZQXControlNetSchedule, ZQXDiTPAG, ZQXLowFreqNoise,
                             ZQXSigmaSplitGuider, ZQXSigmasToText)
from .scoring_nodes import (ZQXRealismLoRAAblation, ZQXScorerBackgroundSharpness, ZQXScorerClipSimilarity,
                            ZQXScorerCombine, ZQXScorerFace, ZQXScorerGate, ZQXSeedSearch)
from .tool_nodes import ZQXFaceCrop, ZQXFacePaste, ZQXPoseBank

_NODES = [
    # attention / identity
    (ZQXReferenceAttention, "ZQX Reference Attention (identity)"),
    (ZQXTokenReplaceReference, "ZQX Token Replace Reference"),
    # LoRA
    (ZQXScheduledLoRA, "ZQX Scheduled LoRA (sigma / block)"),
    (ZQXScheduledLoRABypass, "ZQX Scheduled LoRA (Bypass)"),
    (ZQXScheduledLoRAStackBypass, "ZQX Scheduled LoRA Stack (Bypass)"),
    (ZQXSpatialLoRA, "ZQX Spatial LoRA (masked)"),
    (ZQXLoRAGuidance, "ZQX LoRA Guidance (LoRA-CFG)"),
    (ZQXLoRAOutputGating, "ZQX LoRA Output Gating"),
    (ZQXKLoRA, "ZQX K-LoRA (character + realism)"),
    (ZQXLoRAArithmetic, "ZQX LoRA Arithmetic"),
    (ZQXLoRASurgery, "ZQX LoRA Surgery"),
    (ZQXLoRACommonSubspace, "ZQX LoRA Common Subspace"),
    (ZQXNPLoRAMerge, "ZQX NP-LoRA Merge (soft)"),
    (ZQXSSRMerge, "ZQX SSR-Merge"),
    (ZQXLoRAConflictReport, "ZQX LoRA Conflict Report"),
    (ZQXRealismLoRAAblation, "ZQX Realism LoRA Ablation (identity-safe)"),
    # guidance / conditioning
    (ZQXCADS, "ZQX CADS (condition annealing)"),
    (ZQXSigmaSplitGuider, "ZQX Sigma Split Guider"),
    (ZQXDiTPAG, "ZQX Perturbed Attention Guidance (DiT)"),
    (ZQXActivationSteering, "ZQX Activation Steering"),
    (ZQXControlNetSchedule, "ZQX ControlNet Schedule (model patch)"),
    # model edit
    (ZQXUCETextEdit, "ZQX UCE Text Edit"),
    # sampling
    (ZQXLowFreqNoise, "ZQX Low-Frequency Noise"),
    (ZQXSeedSearch, "ZQX Seed Search (first-step scoring)"),
    # scoring
    (ZQXScorerFace, "ZQX Scorer: Face (InsightFace)"),
    (ZQXScorerClipSimilarity, "ZQX Scorer: CLIP Similarity"),
    (ZQXScorerBackgroundSharpness, "ZQX Scorer: Background Sharpness"),
    (ZQXScorerCombine, "ZQX Scorer: Combine"),
    (ZQXScorerGate, "ZQX Scorer Gate"),
    # tools
    (ZQXPoseBank, "ZQX Pose Bank"),
    (ZQXFaceCrop, "ZQX Face Crop"),
    (ZQXFacePaste, "ZQX Face Paste"),
    (ZQXSigmasToText, "ZQX Sigmas To Text"),
    (ZQXBlockSpec, "ZQX Block Spec (ablation)"),
]

NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _NODES}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: name for cls, name in _NODES}
