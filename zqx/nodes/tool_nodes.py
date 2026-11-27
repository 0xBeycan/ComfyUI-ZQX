import os

import numpy as np
import torch

from ..core.pose_bank import scan_bank, select
from .common import CAT_TOOLS


class ZQXPoseBank:
    DESCRIPTION = ("Pick a control image (OpenPose / DWPose skeleton, depth map...) from a folder bank by seed, "
                   "matching the output aspect ratio and optional tags (= sub-folder names, e.g. walking, sitting). "
                   "Feed it to a ControlNet so the pose/composition comes from real candid photos, not the model prior.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "bank_folder": ("STRING", {"default": "zqx_pose_bank", "tooltip": "Folder inside ComfyUI's input directory (or an absolute path)."}),
            "tags": ("STRING", {"default": "", "tooltip": "Comma list of sub-folders to draw from; empty = all."}),
            "width": ("INT", {"default": 832, "min": 16, "max": 16384, "step": 8}),
            "height": ("INT", {"default": 1216, "min": 16, "max": 16384, "step": 8}),
            "aspect_tolerance": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 10.0, "step": 0.01,
                                           "tooltip": "Allowed aspect-ratio factor deviation (0.15 = within 15%)."}),
            "resize": (["crop_to_size", "keep"], {"default": "crop_to_size"}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "INT")
    RETURN_NAMES = ("image", "filename", "candidates")
    FUNCTION = "pick"
    CATEGORY = CAT_TOOLS

    @classmethod
    def IS_CHANGED(cls, bank_folder, **kw):
        # re-run when files in the bank change (the choice itself is deterministic in the seed)
        root = cls._root(bank_folder)
        if not os.path.isdir(root):
            return ""
        return str([(p, os.path.getmtime(os.path.join(root, p))) for p, _ in scan_bank(root)])

    @staticmethod
    def _root(bank_folder):
        if os.path.isabs(bank_folder):
            return bank_folder
        import folder_paths
        return os.path.join(folder_paths.get_input_directory(), bank_folder)

    def pick(self, bank_folder, tags, width, height, aspect_tolerance, resize, seed):
        from PIL import Image
        root = self._root(bank_folder)
        tag_list = [t.strip() for t in tags.split(",") if t.strip()] or None
        entries = []
        for rel, tag in scan_bank(root):
            with Image.open(os.path.join(root, rel)) as im:
                w, h = im.size
            entries.append((rel, tag, w, h))
        rel, n = select(entries, seed, width, height, aspect_tolerance, tag_list)
        with Image.open(os.path.join(root, rel)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        img = torch.from_numpy(arr)[None]
        if resize == "crop_to_size":
            import comfy.utils
            img = comfy.utils.common_upscale(img.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        return (img, rel, n)


CROP_INFO = "ZQX_CROP_INFO"


class ZQXFaceCrop:
    DESCRIPTION = ("Detects the largest face (InsightFace, as the ZQX Face scorer), crops a square box around it with "
                   "padding and resizes it to ~target_megapixels with both sides multiples of 16 (Qwen-Image-Edit 2511). "
                   "Outputs the crop and a CROP_INFO dict for ZQX Face Paste.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Scene image (batch 1)."}),
            "model_name": (["buffalo_l", "antelopev2"], {"default": "buffalo_l",
                                                         "tooltip": "InsightFace pack in models/insightface/models/."}),
            "provider": (["CPU", "CUDA"], {"default": "CUDA"}),
            "padding": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 4.0, "step": 0.05,
                                  "tooltip": "Box side = max(face w, h) * (1 + 2 * padding); 0.6 includes hair and neck."}),
            "target_megapixels": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                                            "tooltip": "Area of the output crop (both sides multiples of 16). 0 = no "
                                                       "resize (the box itself is rounded to multiples of 16)."}),
        }}

    RETURN_TYPES = ("IMAGE", CROP_INFO, "STRING")
    RETURN_NAMES = ("crop", "crop_info", "report")
    FUNCTION = "crop"
    CATEGORY = CAT_TOOLS

    def crop(self, image, model_name, provider, padding, target_megapixels):
        from ..patches.face_tools import crop_face
        from ..patches.scorers import load_insightface
        app = load_insightface(model_name, provider)
        crop, info = crop_face(image[:1], app, padding, target_megapixels)
        x0, y0, x1, y1 = info["box"]
        oh, ow = info["out_size"]
        txt = (f"face bbox {[round(v, 1) for v in info['face_bbox']]}; crop box x {x0}-{x1}, y {y0}-{y1} "
               f"({x1 - x0}x{y1 - y0} px) -> {ow}x{oh} ({ow * oh / 1e6:.2f} MP)")
        return (crop, info, txt)


class ZQXFacePaste:
    DESCRIPTION = ("Pastes an edited face crop back into the full image with the CROP_INFO of ZQX Face Crop: resized to "
                   "the crop box, blended with a linear border feather, optional Lab mean/std colour match to the "
                   "original crop. An unedited crop is restored exactly.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The full image the crop came from."}),
            "edited": ("IMAGE", {"tooltip": "The edited crop (any size; resized to the crop box)."}),
            "crop_info": (CROP_INFO,),
            "feather": ("INT", {"default": 32, "min": 0, "max": 1024,
                                "tooltip": "Width in px of the linear blend at the crop border (0 = hard paste)."}),
            "color_match": ("BOOLEAN", {"default": True,
                                        "tooltip": "Match the per-channel mean / std of the edit to the original crop in "
                                                   "CIE Lab before blending."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "paste_mask")
    FUNCTION = "paste"
    CATEGORY = CAT_TOOLS

    def paste(self, image, edited, crop_info, feather, color_match):
        from ..patches.face_tools import paste_face
        return paste_face(image, edited, crop_info, feather, color_match)
