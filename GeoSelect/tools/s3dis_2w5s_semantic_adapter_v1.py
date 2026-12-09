"""K=5 boundary around the existing official MM-FSS semantic expert."""
from __future__ import annotations

from pathlib import Path

from tools import s3dis_2w5s_contract_v1 as contract


def checkpoint_schema(checkpoint_path):
    import torch
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")
    state = payload["state_dict"]
    clean = {key.replace("module.", ""): value for key, value in state.items()}
    def shape(suffix):
        matches = [value for key, value in clean.items() if key.endswith(suffix)]
        contract.check(len(matches) == 1, "checkpoint schema key missing/ambiguous: " + suffix)
        return list(matches[0].shape)
    return {
        "base_prototypes_shape": shape("base_prototypes"),
        "encoder_classifier_shape": shape("encoder.classifier.3.weight"),
        "few_shot_classifier_shape": shape("cls.3.weight"),
        "state_dict_tensor_count": len(clean),
    }


def validate_checkpoint(fold, checkpoint_path):
    assets = contract.fold_assets(fold)
    digest = contract.validate_file(checkpoint_path, assets["mmfss_checkpoint_sha256"],
                                    "S%d MM-FSS checkpoint" % fold)
    contract.check(checkpoint_schema(checkpoint_path) == contract.MMFSS_SCHEMA,
                   "S%d MM-FSS checkpoint schema mismatch" % fold)
    return digest


class S3DIS2W5SSemanticExpert:
    def __init__(self, expert, fold, checkpoint_sha256, config_sha256):
        self.expert = expert
        self.fold = fold
        self.checkpoint_sha256 = checkpoint_sha256
        self.config_sha256 = config_sha256

    @classmethod
    def from_checkpoint(cls, official_root, config_path, checkpoint_path, fold):
        from models.mmse_phasea import MMFSSSemanticExpert
        checkpoint_digest = validate_checkpoint(fold, checkpoint_path)
        config_digest = contract.sha256(config_path)
        expert = MMFSSSemanticExpert.from_checkpoint(
            official_root, config_path, checkpoint_path,
            contract.N_WAY, contract.K_SHOT, contract.N_QUERIES, fold)
        return cls(expert, fold, checkpoint_digest, config_digest)

    def __call__(self, query_xyz, query_rgb, episode_class_ids, metadata):
        contract.check(metadata.get("fold") == self.fold, "semantic metadata fold mismatch")
        contract.check(metadata.get("n_way") == 2 and metadata.get("k_shot") == 5,
                       "semantic metadata is not 2-way 5-shot")
        logits, features = self.expert(query_xyz, query_rgb, episode_class_ids, metadata)
        contract.check(tuple(logits.shape) == (query_xyz.shape[0] * query_xyz.shape[1], 3),
                       "semantic logits must contain background plus two foreground classes")
        return logits, features

