"""Static check of examples/*_api.json for the ZQX nodes: every required input given, no unknown input, combo
values valid (file-name combos excepted), links point to existing nodes.  (Core nodes are checked against a live
server by tests/e2e/validate_examples.py.)"""
import glob
import json
import os

import pytest

from conftest import requires_comfy

FILE_INPUTS = {"lora_name", "lora_1", "lora_2", "lora_3", "lora_4", "target_lora", "character_lora", "realism_lora",
               "realism_lora_1", "realism_lora_2", "realism_lora_3", "realism_lora_4"}


@requires_comfy
def test_examples_match_zqx_node_inputs(monkeypatch):
    import folder_paths
    from zqx.nodes import NODE_CLASS_MAPPINGS
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda kind: ["placeholder.safetensors"])
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")
    files = sorted(glob.glob(os.path.join(root, "*_api.json")))
    assert files
    seen = set()
    for fn in files:
        g = json.load(open(fn))
        for nid, node in g.items():
            for v in node["inputs"].values():
                if isinstance(v, list):
                    assert v[0] in g, (fn, nid, v)
            cls = NODE_CLASS_MAPPINGS.get(node["class_type"])
            if cls is None:
                continue
            seen.add(node["class_type"])
            spec = cls.INPUT_TYPES()
            req, opt = spec.get("required", {}), spec.get("optional", {})
            for k in req:
                assert k in node["inputs"], (fn, nid, "missing", k)
            for k, v in node["inputs"].items():
                s = req.get(k) or opt.get(k)
                assert s is not None, (fn, nid, "unknown input", k)
                if isinstance(s[0], list) and not isinstance(v, list) and k not in FILE_INPUTS:
                    assert v in s[0], (fn, nid, k, v)
    assert {"ZQXFaceCrop", "ZQXFacePaste", "ZQXScorerGate"} <= seen
