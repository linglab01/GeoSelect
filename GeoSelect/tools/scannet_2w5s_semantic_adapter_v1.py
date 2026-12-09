"""Independent K=5 ScanNet MM-FSS asset and runtime adapter."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tools import scannet_2w5s_contract_v1 as contract


def checkpoint_schema(checkpoint_path, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    try: payload = torch_module.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError: payload = torch_module.load(Path(checkpoint_path), map_location="cpu")
    contract.check(isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict),
                   "MM-FSS checkpoint must contain state_dict")
    clean = {(str(key)[7:] if str(key).startswith("module.") else str(key)): value
             for key, value in payload["state_dict"].items()}
    import re
    layers = sorted({int(match.group(1)) for key in clean
                     for match in [re.match(r"msf_layers\.(\d+)\.", key)] if match})
    def shape(key):
        contract.check(key in clean and hasattr(clean[key], "shape"), "missing checkpoint tensor: " + key)
        return list(map(int, clean[key].shape))
    return {"state_dict_key_count": len(clean), "msf_layer_count": len(layers),
        "msf_layer_indices": layers, "base_prototypes_shape": shape("base_prototypes"),
        "encoder_classifier_shape": shape("encoder.classifier.3.weight"),
        "few_shot_classifier_shape": shape("cls.3.weight")}


def validate_assets(fold, checkpoint, config, clip_path):
    assets = contract.fold_assets(fold)
    result = {"checkpoint": contract.validate_file(checkpoint, assets["mmfss_checkpoint_sha256"],
                                                    "S%d MM-FSS K5 checkpoint" % fold),
        "config": contract.validate_file(config, contract.MMFSS_CONFIG_SHA256, "MM-FSS ScanNet config"),
        "clip": contract.validate_file(clip_path, contract.CLIP_SHA256, "OpenAI CLIP ViT-B/32")}
    contract.check(Path(clip_path).name == contract.CLIP_FILENAME, "CLIP filename mismatch")
    contract.check(checkpoint_schema(checkpoint) == contract.MMFSS_SCHEMA, "MM-FSS K5 schema mismatch")
    return result


def validate_output(logits, prediction):
    logits = logits.detach().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits)
    prediction = prediction.detach().cpu().numpy() if hasattr(prediction, "detach") else np.asarray(prediction)
    contract.check(logits.shape == (4096, 3) and np.isfinite(logits).all(), "semantic logits shape/finite mismatch")
    contract.check(prediction.shape == (2, 2048) and prediction.dtype == np.int64 and
                   np.isin(prediction, (0, 1, 2)).all(), "semantic prediction contract mismatch")
    contract.check(np.array_equal(prediction.reshape(-1), logits.argmax(1)), "semantic argmax mismatch")
    return {"semantic_logits_sha256": contract.array_sha256(logits),
            "semantic_prediction_sha256": contract.array_sha256(prediction)}


class ScanNet2W5SSemanticExpert:
    def __init__(self, expert, fold, provenance):
        self.expert, self.fold, self.provenance = expert, fold, provenance

    @classmethod
    def from_checkpoint(cls, official_root, config_path, checkpoint_path, clip_path, fold):
        from models.mmse_phasea import MMFSSSemanticExpert
        provenance = validate_assets(fold, checkpoint_path, config_path, clip_path)
        expert = MMFSSSemanticExpert.from_checkpoint(
            official_root, config_path, checkpoint_path, n_way=2, k_shot=5, n_queries=1, cvfold=fold)
        contract.check(expert.data_name == "scannetv2", "MM-FSS config dataset mismatch")
        return cls(expert, fold, provenance)

    def __call__(self, xyz, rgb, class_ids, metadata):
        contract.check(metadata.get("fold") == self.fold and metadata.get("k_shot") == 5,
                       "semantic episode fold/K mismatch")
        class_ids = list(map(int, class_ids))
        contract.check(len(class_ids) == 2 and len(set(class_ids)) == 2 and
                       all(1 <= value <= 20 for value in class_ids), "invalid ScanNet semantic class pair")
        logits, features = self.expert(xyz, rgb, class_ids, metadata)
        prediction = logits.argmax(1).reshape(2, 2048).to(dtype=__import__("torch").int64)
        identity = validate_output(logits, prediction)
        return logits, prediction, features, identity
