"""Fail-closed asset and episode identity contract for ScanNet MM-FSS."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from models.mmse_phasea import mmfss_text_indices


VERSION = "SCANNET_A3_MMFSS_SEMANTIC_ADAPTER_V1"
DATASET = "scannetv2"
EXPECTED_CONFIG_SHA256 = "5dadd258de8da4fbb996bfb615375d62ac837e13316b04e0b1b419e0d187f494"
EXPECTED_CLIP_FILENAME = "ViT-B-32.pt"
EXPECTED_CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_SOURCE_COMMIT = "a1d071733d7111c9c014f024669f959182114e33"
PROVENANCE_SCHEMA = "scannet_mmfss_checkpoint_provenance_v1"
MMFSS_MODEL_ZOO = {
    0: "https://drive.google.com/drive/u/1/folders/1rgLyb1Q6VoxgyQj_Eqfn4g-dcEeY-KYZ",
    1: "https://drive.google.com/drive/u/1/folders/1y_OVENsKy5RbeJ77CuwdJKXMbO_ZdtBx",
}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value):
    array = value.detach().cpu().contiguous().numpy() if hasattr(value, "detach") else np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def validate_asset(path, expected_sha256, label):
    path = Path(path).resolve()
    require(path.is_file(), label + " missing")
    require(isinstance(expected_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", expected_sha256),
            label + " expected SHA256 invalid")
    actual = sha256(path)
    require(actual == expected_sha256, label + " SHA256 mismatch")
    return {"path": str(path), "sha256": actual, "size": path.stat().st_size}


def validate_config(path):
    return validate_asset(path, EXPECTED_CONFIG_SHA256, "ScanNet MM-FSS config")


def default_clip_path():
    return Path.home() / ".cache" / "clip" / EXPECTED_CLIP_FILENAME


def validate_clip(path):
    path = Path(path).resolve()
    require(path == default_clip_path().resolve(),
            "CLIP path must be the exact default cache file consumed by clip.load")
    return dict(validate_asset(path, EXPECTED_CLIP_SHA256, "OpenAI CLIP ViT-B/32"),
                backbone="ViT-B/32", source_commit=CLIP_SOURCE_COMMIT)


def validate_checkpoint_provenance(path, checkpoint, fold):
    require(fold in (0, 1), "ScanNet MM-FSS fold must be 0 or 1")
    path, checkpoint = Path(path).resolve(), Path(checkpoint).resolve()
    require(path.is_file(), "ScanNet MM-FSS checkpoint provenance missing")
    value = json.loads(path.read_text("utf-8"))
    required = {"schema", "dataset", "fold", "n_way", "k_shot", "checkpoint_filename",
                "checkpoint_sha256", "training_data", "source", "source_url",
                "s3dis_training_overwrite"}
    require(set(value) >= required, "ScanNet MM-FSS checkpoint provenance fields missing")
    require(value["schema"] == PROVENANCE_SCHEMA and value["dataset"] == DATASET,
            "ScanNet MM-FSS checkpoint provenance schema/dataset mismatch")
    require(type(value["fold"]) is int and value["fold"] == fold and
            value["n_way"] == 2 and value["k_shot"] == 1,
            "ScanNet MM-FSS checkpoint task mismatch")
    require(value["checkpoint_filename"] == checkpoint.name,
            "ScanNet MM-FSS checkpoint filename mismatch")
    require(value["training_data"] == "ScanNet" and value["source"] == "official MM-FSS model zoo" and
            value["source_url"] == MMFSS_MODEL_ZOO[fold] and
            value["s3dis_training_overwrite"] is False,
            "ScanNet MM-FSS checkpoint source/training provenance mismatch")
    asset = validate_asset(checkpoint, value["checkpoint_sha256"], "ScanNet MM-FSS checkpoint")
    return {"manifest_path": str(path), "manifest_sha256": sha256(path),
            "metadata": value, "asset": asset}


def state_schema(state):
    require(isinstance(state, dict) and state, "MM-FSS state_dict must be a non-empty mapping")
    clean = {(str(key)[7:] if str(key).startswith("module.") else str(key)): value
             for key, value in state.items()}
    layers = sorted({int(match.group(1)) for key in clean
                     for match in [re.match(r"msf_layers\.(\d+)\.", key)] if match})
    def shape(key):
        require(key in clean and hasattr(clean[key], "shape"), "MM-FSS state tensor missing: " + key)
        return tuple(int(value) for value in clean[key].shape)
    result = {
        "state_dict_key_count": len(clean),
        "msf_layer_indices": layers,
        "msf_layer_count": len(layers),
        "base_prototypes_shape": shape("base_prototypes"),
        "encoder_classifier_shape": shape("encoder.classifier.3.weight"),
        "few_shot_classifier_shape": shape("cls.3.weight"),
    }
    require(layers == [0, 1, 2, 3], "ScanNet MM-FSS must contain exactly four MSF layers")
    require(result["base_prototypes_shape"] == (10, 192),
            "ScanNet MM-FSS base_prototypes shape mismatch")
    require(result["encoder_classifier_shape"] == (11, 192),
            "ScanNet MM-FSS base-class output shape mismatch")
    require(result["few_shot_classifier_shape"] == (3, 192),
            "ScanNet MM-FSS 2-way output shape mismatch")
    return result


def load_checkpoint_schema(checkpoint, torch_module):
    payload = torch_module.load(Path(checkpoint), map_location="cpu")
    require(isinstance(payload, dict) and isinstance(payload.get("state_dict"), dict),
            "MM-FSS checkpoint must contain state_dict")
    return state_schema(payload["state_dict"])


def scannet_text_indices(class_ids):
    result = mmfss_text_indices(class_ids, DATASET)
    require(np.array_equal(result, np.asarray(class_ids, dtype=np.int64) - 1),
            "ScanNet MM-FSS class mapping mismatch")
    return result


def episode_identity(row, query, sampled_classes, episode_number):
    query = np.asarray(query)
    sampled = [int(value) for value in sampled_classes]
    require(query.shape == (2, 2048, 9) and np.isfinite(query).all(),
            "ScanNet MM-FSS query must be finite [2,2048,9]")
    require(sampled == row.get("sampled_classes"), "ordered ScanNet class pair mismatch")
    require(len(sampled) == 2 and len(set(sampled)) == 2, "ScanNet class pair must be ordered and unique")
    text_indices = scannet_text_indices(sampled).tolist()
    xyz, rgb = query[..., :3], query[..., 3:6]
    return {
        "episode_number": int(episode_number),
        "file": row["file"],
        "h5_sha256": row["sha256"],
        "sampled_classes": sampled,
        "text_indices": text_indices,
        "query_sha256": array_sha256(query),
        "query_xyz_sha256": array_sha256(xyz),
        "query_rgb_sha256": array_sha256(rgb),
        "point_order_sha256": array_sha256(np.arange(query.shape[0] * query.shape[1], dtype=np.int64)
                                             .reshape(query.shape[:2])),
    }


def require_episode_identity(expected, actual):
    fields = ("episode_number", "file", "h5_sha256", "sampled_classes", "text_indices",
              "query_sha256", "query_xyz_sha256", "query_rgb_sha256", "point_order_sha256")
    require(all(expected.get(key) == actual.get(key) for key in fields),
            "ScanNet MM-FSS episode/query identity mismatch")


def load_a2_reference(root, fold, selected_rows, bank_inventory_sha256, class_names_sha256):
    root = Path(root).resolve()
    manifest_path, results_path = root / "run_manifest.json", root / "episode_results.jsonl"
    require(manifest_path.is_file() and results_path.is_file(), "Complete ScanNet A2 reference missing")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    require(manifest.get("status") == "complete" and manifest.get("dataset") == "scannet" and
            manifest.get("fold") == fold and manifest.get("stage") == "A2=P5",
            "ScanNet A2 reference identity mismatch")
    require(manifest.get("bank_inventory_sha256") == bank_inventory_sha256 and
            manifest.get("class_names_sha256") == class_names_sha256,
            "ScanNet A2 bank/taxonomy identity mismatch")
    require(manifest.get("episode_results_sha256") == sha256(results_path),
            "ScanNet A2 episode results SHA256 mismatch")
    records = [json.loads(line) for line in results_path.read_text("utf-8").splitlines()]
    by_file = {row.get("file"): row for row in records}
    require(len(by_file) == len(records), "Duplicate ScanNet A2 episode reference")
    selected = {}
    for row in selected_rows:
        reference = by_file.get(row["file"])
        require(reference is not None and reference.get("sha256") == row["sha256"] and
                reference.get("sampled_classes") == row["sampled_classes"],
                "ScanNet A2/H5 episode identity mismatch")
        prediction = reference.get("prediction_sha256", {}).get("A2")
        require(isinstance(prediction, str) and re.fullmatch(r"[0-9a-f]{64}", prediction),
                "ScanNet A2 prediction SHA256 missing")
        selected[row["file"]] = {
            "a2_episode_number": reference.get("episode_number"),
            "a2_prediction_sha256": prediction,
        }
    return selected, {"root": str(root), "manifest_sha256": sha256(manifest_path),
                      "episode_results_sha256": sha256(results_path)}


def validate_semantic_output(logits, prediction):
    logits_array = logits.detach().cpu().numpy() if hasattr(logits, "detach") else np.asarray(logits)
    prediction_array = (prediction.detach().cpu().numpy()
                        if hasattr(prediction, "detach") else np.asarray(prediction))
    require(logits_array.shape == (4096, 3) and np.isfinite(logits_array).all(),
            "ScanNet MM-FSS logits must be finite [4096,3]")
    require(prediction_array.shape == (2, 2048) and prediction_array.dtype == np.int64,
            "ScanNet MM-FSS prediction must be int64 [2,2048]")
    require(np.isin(prediction_array, (0, 1, 2)).all(),
            "ScanNet MM-FSS prediction must use episode-local labels 0/1/2")
    require(np.array_equal(prediction_array.reshape(-1), logits_array.argmax(1)),
            "ScanNet MM-FSS prediction/logit argmax mismatch")
    return {"semantic_logits_sha256": array_sha256(logits_array),
            "semantic_prediction_sha256": array_sha256(prediction_array),
            "semantic_logits_shape": list(logits_array.shape),
            "semantic_logits_dtype": str(logits_array.dtype),
            "semantic_prediction_shape": list(prediction_array.shape),
            "semantic_prediction_dtype": str(prediction_array.dtype),
            "semantic_label_space": "episode_local_0_1_2"}


def source_snapshot(repo=None, official_root=None):
    repo = Path(repo or Path(__file__).resolve().parents[1]).resolve()
    official = Path(official_root or repo.parent / "Multimodality-3D-Few-Shot-main").resolve()
    files = {
        "adapter": repo / "models/mmse_phasea.py",
        "contract": repo / "tools/scannet_mmfss_semantic_contract_v1.py",
        "runner": repo / "tools/run_scannet_mmfss_semantic_smoke_v1.py",
        "scannet_contract": repo / "tools/scannet_formal9000_contract_v1.py",
        "mmfss": official / "model/mm_fss.py",
        "mmfss_common": official / "model/common.py",
        "mmfss_backbone": official / "model/stratified_transformer.py",
        "mmfss_labels": official / "model/label_constants.py",
        "pointops": official / "lib/pointops2/functions/pointops.py",
    }
    require(all(path.is_file() for path in files.values()), "ScanNet MM-FSS frozen source missing")
    return {name: {"path": str(path), "sha256": sha256(path)} for name, path in files.items()}
