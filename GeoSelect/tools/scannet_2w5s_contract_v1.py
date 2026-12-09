"""Strict zero-transfer ScanNet 2-way 5-shot A0--A3 contract."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from tools import scannet_formal9000_contract_v1 as metric_contract

VERSION = "SCANNET_2W5S_A0_A3_V1"
DATASET = "scannet"
MMFSS_DATASET = "scannetv2"
N_WAY, K_SHOT, N_QUERIES, POINTS = 2, 5, 1, 2048
CLASS_COUNT, CLASS_PAIR_COUNT, SEED = 10, 45, 52001
SMOKE_EPISODES_PER_PAIR, FORMAL_EPISODES_PER_PAIR = 1, 100
STAGE_MAPPING = {"A0": "P0", "A1": "P1", "A2": "P5", "A3": "P6"}

TAYLOR_CHECKPOINTS = {
    0: "/data/projects/TaylorSeg-semantic-v1/log_scannet_SegPN/log_S0_N2_K5_0.695481/checkpoint.pt",
    1: "/data/projects/TaylorSeg-semantic-v1/log_scannet_SegPN/log_S1_N2_K5_0.717165/checkpoint.pt",
}
TAYLOR_CHECKPOINT_SHA256 = {
    0: "b8ae7de03ea15e8917956b96cd768478f4fe275d8293d7852686a996ee0eff3f",
    1: "7cb1e6bcc3c94fb1847fbd7f0d575c2a1b2197560a272c55763d6fba3210b2e6",
}
MMFSS_CHECKPOINTS = {
    0: "/data/checkpoints/MMFSS/ScanNet/sc0_2w5s.pth",
    1: "/data/checkpoints/MMFSS/ScanNet/sc1_2w5s.pth",
}
MMFSS_CHECKPOINT_SHA256 = {
    0: "ce19e416676a2ac9b98057329afad1795ab36d6f5788b315911a793691e84250",
    1: "0c1c71cf8e672f6362a5ad05d7a3e4281b5e2017832d597590e61b9f70336b35",
}
MMFSS_CONFIG_SHA256 = "5dadd258de8da4fbb996bfb615375d62ac837e13316b04e0b1b419e0d187f494"
CLIP_FILENAME = "ViT-B-32.pt"
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
MMFSS_SCHEMA = {"state_dict_key_count": 422, "msf_layer_count": 4,
    "msf_layer_indices": [0, 1, 2, 3], "base_prototypes_shape": [10, 192],
    "encoder_classifier_shape": [11, 192], "few_shot_classifier_shape": [3, 192]}
HGGR_CONFIG_SHA256 = metric_contract.CONFIG_SHA256
GUSR_SCORE = "G_entropy_minus_S_entropy"
GUSR_THRESHOLD = 0.5264238119125366
GUSR_COMPARISON = "score >= threshold"
GUSR_DISAGREEMENT_REQUIRED = True


def check(condition, message):
    if not condition:
        raise RuntimeError("SCANNET_2W5S_STOP: " + message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def array_sha256(value):
    array = value.detach().cpu().contiguous().numpy() if hasattr(value, "detach") else np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii")); digest.update(np.asarray(array.shape, np.int64).tobytes())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def validate_file(path, expected, label):
    path = Path(path).resolve()
    check(path.is_file(), label + " missing")
    actual = sha256(path); check(actual == expected, label + " SHA256 mismatch")
    return {"path": str(path), "sha256": actual, "size": path.stat().st_size}


def fold_assets(fold):
    check(type(fold) is int and fold in (0, 1), "fold must be 0 or 1")
    return {"taylor_checkpoint": TAYLOR_CHECKPOINTS[fold],
        "taylor_checkpoint_sha256": TAYLOR_CHECKPOINT_SHA256[fold],
        "mmfss_checkpoint": MMFSS_CHECKPOINTS[fold],
        "mmfss_checkpoint_sha256": MMFSS_CHECKPOINT_SHA256[fold]}


def validate_episode_arrays(support, masks, query, labels, sampled):
    support, masks, query, labels, sampled = map(np.asarray, (support, masks, query, labels, sampled))
    check(support.shape == (2, 5, 2048, 9), "support must be [2,5,2048,9]")
    check(masks.shape == (2, 5, 2048), "support masks must be [2,5,2048]")
    check(query.shape == (2, 2048, 9) and labels.shape == (2, 2048), "query shape mismatch")
    check(sampled.shape == (2,) and len(set(map(int, sampled))) == 2 and
          all(1 <= int(value) <= 20 for value in sampled), "ordered ScanNet pair invalid")
    check(np.isfinite(support).all() and np.isfinite(query).all() and np.isin(masks, (0, 1)).all(),
          "episode inputs invalid")
    return True


def function_sha(function):
    return hashlib.sha256(inspect.getsource(function).encode("utf-8")).hexdigest()


def canonical_identity(frozen_config_path):
    from models import mmse_gusr
    from tools import scannet_hierarchical_formal9000_contract_v1 as hggr
    from tools.run_scannet_geometry_formal9000_v1 import geometry
    from tools.run_scannet_hierarchical_formal9000_v1 import geometry_inputs, region_structures, refine_cloud
    config = metric_contract.frozen_config(frozen_config_path)
    check(config["canonical_config_sha256"] == HGGR_CONFIG_SHA256, "HGGR config identity mismatch")
    check(mmse_gusr.FROZEN_GUSR_SCORE == GUSR_SCORE and
          mmse_gusr.FROZEN_GUSR_THRESHOLD == GUSR_THRESHOLD, "GUSR identity mismatch")
    return {"hggr_algorithm_identity": hggr.algorithm_identity(),
        "hggr_canonical_config_sha256": HGGR_CONFIG_SHA256,
        "hggr_source_config_file_sha256": sha256(frozen_config_path),
        "geometry_config": config,
        "gusr": {"score": GUSR_SCORE, "threshold": GUSR_THRESHOLD,
                 "comparison": GUSR_COMPARISON, "disagreement_required": True},
        "canonical_function_sha256": {name: function_sha(value) for name, value in (
            ("geometry", geometry), ("geometry_inputs", geometry_inputs),
            ("region_structures", region_structures), ("refine_cloud", refine_cloud),
            ("frozen_gusr_gate", mmse_gusr.frozen_gusr_gate),
            ("apply_frozen_gusr", mmse_gusr.apply_frozen_gusr))}}


def counts(prediction, target, sampled):
    return metric_contract.counts(prediction, target, sampled)


def metric(total, classes):
    return metric_contract.metric(total, classes)

