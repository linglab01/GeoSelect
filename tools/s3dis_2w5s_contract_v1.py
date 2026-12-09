"""Frozen zero-transfer contract for S3DIS 2-way 5-shot A0--A3."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path


VERSION = "S3DIS_2W5S_A0_A3_V1"
DATASET = "s3dis"
N_WAY = 2
K_SHOT = 5
N_QUERIES = 1
POINTS = 2048
SEED = 51001
CLASS_PAIR_COUNT = 15
FORMAL_EPISODES_PER_PAIR = 100
SMOKE_EPISODES_PER_PAIR = 1
STAGE_MAPPING = {"A0": "P0", "A1": "P1", "A2": "P5", "A3": "P6"}

TAYLOR_CHECKPOINTS = {
    0: "/data/projects/TaylorSeg-semantic-v1/log_s3dis_SegPN/log_S0_N2_K5_0.707983/checkpoint.pt",
    1: "/data/projects/TaylorSeg-semantic-v1/log_s3dis_SegPN/log_S1_N2_K5_0.716181/checkpoint.pt",
}
TAYLOR_CHECKPOINT_SHA256 = {
    0: "77f1024eb5749186b1379d95d4da067d8fb310e9ea61fffd934d07dc273e4036",
    1: "dc17ef6fdead33a592e24cb8740836d5489908d1eca27d9d76fbe8488111a9fb",
}
MMFSS_CHECKPOINTS = {
    0: "/data/checkpoints/MMFSS/s30_2w5s.pth",
    1: "/data/checkpoints/MMFSS/s31_2w5s.pth",
}
MMFSS_CHECKPOINT_SHA256 = {
    0: "112bd8cce64872463e2857835163f635327abb12bbcd8dc7035fd76e166b0334",
    1: "660984068ab137288b48b1d46bbc58dcdb797469104945c7c77227571bff189c",
}
MMFSS_SCHEMA = {
    "base_prototypes_shape": [6, 192],
    "encoder_classifier_shape": [7, 192],
    "few_shot_classifier_shape": [3, 192],
    "state_dict_tensor_count": 372,
}
FROZEN_HGGR_CONFIG_SHA256 = "c07a13f41e0549b0502a2f0ac386e465563ee0767ba8abe041864ec8d85bf4fd"
FROZEN_GUSR_SCORE = "G_entropy_minus_S_entropy"
FROZEN_GUSR_THRESHOLD = 0.5264238119125366
FROZEN_GUSR_COMPARISON = "score >= threshold"


def check(condition, message):
    if not condition:
        raise RuntimeError("S3DIS_2W5S_STOP: " + message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def function_sha256(function):
    return hashlib.sha256(inspect.getsource(function).encode("utf-8")).hexdigest()


def source_identity():
    """Hash the canonical functions actually called by the K5 orchestration."""
    from models.mmse_gusr import apply_frozen_gusr, frozen_gusr_gate
    from models.mmse_phasea import MMFSSSemanticExpert
    from tools.run_scannet_geometry_formal9000_v1 import geometry
    from tools.run_scannet_hierarchical_formal9000_v1 import geometry_inputs, refine_cloud
    return {name: function_sha256(value) for name, value in (
        ("geometry", geometry), ("geometry_inputs", geometry_inputs),
        ("hierarchical_refine_cloud", refine_cloud),
        ("mmfss_semantic_forward", MMFSSSemanticExpert.__call__),
        ("frozen_gusr_gate", frozen_gusr_gate),
        ("apply_frozen_gusr", apply_frozen_gusr))}


def fold_assets(fold):
    check(type(fold) is int and fold in (0, 1), "fold must be 0 or 1")
    return {
        "taylor_checkpoint": TAYLOR_CHECKPOINTS[fold],
        "taylor_checkpoint_sha256": TAYLOR_CHECKPOINT_SHA256[fold],
        "mmfss_checkpoint": MMFSS_CHECKPOINTS[fold],
        "mmfss_checkpoint_sha256": MMFSS_CHECKPOINT_SHA256[fold],
    }


def validate_file(path, expected, label):
    path = Path(path).resolve()
    check(path.is_file(), "missing %s: %s" % (label, path))
    actual = sha256(path)
    check(actual == expected, "%s SHA256 mismatch" % label)
    return actual


def validate_episode_arrays(support, masks, query, labels, sampled_classes):
    import numpy as np
    support, masks, query, labels, sampled_classes = map(
        np.asarray, (support, masks, query, labels, sampled_classes))
    check(support.ndim == 4 and support.shape[:2] == (N_WAY, K_SHOT),
          "support must contain exactly five shots per class")
    check(support.shape[2] == POINTS, "support point count mismatch")
    check(masks.shape == (N_WAY, K_SHOT, POINTS), "support mask shape mismatch")
    check(query.ndim == 3 and query.shape[:2] == (N_WAY * N_QUERIES, POINTS),
          "query shape mismatch")
    check(labels.shape == (N_WAY * N_QUERIES, POINTS), "query label shape mismatch")
    check(sampled_classes.shape == (N_WAY,) and len(set(map(int, sampled_classes))) == N_WAY,
          "ordered sampled classes invalid")
    return True


def frozen_identity(hggr_config_path):
    from models import mmse_gusr
    from tools.laplacian_h_mnp_io import load_frozen_multiscale
    config = load_frozen_multiscale(Path(hggr_config_path))
    check(mmse_gusr.FROZEN_GUSR_SCORE == FROZEN_GUSR_SCORE,
          "GUSR score mismatch")
    check(mmse_gusr.FROZEN_GUSR_THRESHOLD == FROZEN_GUSR_THRESHOLD,
          "GUSR threshold mismatch")
    return {
        "hggr_frozen_config_sha256": FROZEN_HGGR_CONFIG_SHA256,
        "hggr_frozen_config_file_sha256": sha256(hggr_config_path),
        "hggr_frozen_config": config,
        "gusr_score": FROZEN_GUSR_SCORE,
        "gusr_threshold": FROZEN_GUSR_THRESHOLD,
        "gusr_comparison": FROZEN_GUSR_COMPARISON,
        "canonical_source_sha256": source_identity(),
    }
