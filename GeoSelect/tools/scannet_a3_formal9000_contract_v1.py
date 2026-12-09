"""Fail-closed result and aggregation contract for ScanNet A3 Formal9000."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from tools.scannet_formal9000_contract_v1 import check, metric, object_sha, sha256


VERSION = "SCANNET_A3_FORMAL9000_V1"
STAGES = ("A0", "A1", "A2", "A3")
REFERENCE_MIOU = {
    0: {"A0": 0.6869447522949466, "A1": 0.6979431639367135,
        "A2": 0.7049463079385159},
    1: {"A0": 0.7028795170634756, "A1": 0.7121223927381714,
        "A2": 0.7187937507199714},
}
OVERALL_REFERENCE_MIOU = {
    "A0": 0.6949121346792111,
    "A1": 0.7050327783374424,
    "A2": 0.7118700293292436,
}
HEX64 = re.compile(r"[0-9a-f]{64}")


def _counts(value, label):
    result = np.asarray(value)
    check(result.shape == (3, 21) and result.dtype.kind in "iu" and
          bool((result >= 0).all()), label + " invalid sufficient counts")
    return result.astype(np.int64, copy=False)


def load_formal_reference(root, fold, rows, bank_sha, class_sha):
    """Load the complete frozen A2 result and bind every A0/A1/A2 episode."""
    root = Path(root).resolve()
    manifest_path = root / "run_manifest.json"
    results_path = root / "episode_results.jsonl"
    check(manifest_path.is_file() and results_path.is_file(),
          "Complete ScanNet A2 Formal9000 reference missing")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    check(manifest.get("status") == "complete" and manifest.get("dataset") == "scannet"
          and manifest.get("fold") == fold and manifest.get("stage") == "A2=P5"
          and manifest.get("episode_count") == 4500
          and manifest.get("episodes_per_pair") == 100,
          "ScanNet A2 Formal9000 reference protocol mismatch")
    check(manifest.get("bank_inventory_sha256") == bank_sha and
          manifest.get("class_names_sha256") == class_sha,
          "ScanNet A2 reference bank/taxonomy mismatch")
    check(manifest.get("episode_results_sha256") == sha256(results_path),
          "ScanNet A2 reference result SHA256 mismatch")
    saved = [json.loads(line) for line in results_path.read_text("utf-8").splitlines()]
    check(len(saved) == len(rows) == 4500 and
          [item.get("episode_number") for item in saved] == list(range(4500)),
          "ScanNet A2 reference missing/duplicate/reordered episode")
    references = {}
    for number, (row, reference) in enumerate(zip(rows, saved)):
        check(reference.get("file") == row["file"] and
              reference.get("sha256") == row["sha256"] and
              reference.get("sampled_classes") == row["sampled_classes"] and
              reference.get("episode_number") == number,
              "ScanNet A2 reference episode/H5/order identity mismatch")
        predictions = reference.get("prediction_sha256", {})
        check(all(isinstance(predictions.get(stage), str) and
                  HEX64.fullmatch(predictions[stage]) for stage in ("A0", "A1", "A2")),
              "ScanNet A2 reference prediction SHA256 missing")
        counts = {stage: _counts(reference.get(stage + "_counts"), stage).tolist()
                  for stage in ("A0", "A1", "A2")}
        references[row["file"]] = {
            "episode_number": number,
            "file": row["file"],
            "h5_sha256": row["sha256"],
            "sampled_classes": row["sampled_classes"],
            "prediction_sha256": {key: predictions[key] for key in ("A0", "A1", "A2")},
            "counts": counts,
        }
    assets = {
        "root": str(root),
        "manifest_sha256": sha256(manifest_path),
        "episode_results_sha256": sha256(results_path),
        "bank_inventory_sha256": bank_sha,
        "class_names_sha256": class_sha,
    }
    return references, assets


def verify_replay(record, reference):
    check(all(record.get(key) == reference.get(key) for key in
              ("episode_number", "file", "h5_sha256", "sampled_classes")),
          "A0/A1/A2 formal episode identity mismatch")
    for stage in ("A0", "A1", "A2"):
        check(record.get(stage + "_prediction_sha256") ==
              reference["prediction_sha256"][stage],
              stage + " exact prediction replay mismatch")
        check(record.get(stage + "_counts") == reference["counts"][stage],
              stage + " exact counts replay mismatch")
    return True


def prediction_sha256(prediction):
    value = np.asarray(prediction)
    check(value.shape == (2, 2048) and value.dtype.kind in "iu" and
          bool(np.isin(value, (0, 1, 2)).all()), "Invalid episode prediction")
    return object_sha(value.tolist())


def promoted_prediction_identity(a0, a1, a2, reference):
    """Check A0/A1 immediately and report whether promoted A2 needs fallback."""
    hashes = {"A0": prediction_sha256(a0), "A1": prediction_sha256(a1),
              "A2": prediction_sha256(a2)}
    check(hashes["A0"] == reference["prediction_sha256"]["A0"],
          "A0 exact prediction replay mismatch")
    check(hashes["A1"] == reference["prediction_sha256"]["A1"],
          "A1 exact prediction replay mismatch")
    return hashes, hashes["A2"] == reference["prediction_sha256"]["A2"]


def require_serial_prediction_identity(a0, a1, a2, reference):
    hashes = {"A0": prediction_sha256(a0), "A1": prediction_sha256(a1),
              "A2": prediction_sha256(a2)}
    check(all(hashes[stage] == reference["prediction_sha256"][stage]
              for stage in ("A0", "A1", "A2")),
          "Canonical serial fallback exact prediction replay mismatch")
    return hashes


def validate_sufficient_counts(value, label):
    result = _counts(value, label)
    check(result[0].sum() == result[1].sum() == 4096 and
          bool((result[2] <= result[0]).all()) and
          bool((result[2] <= result[1]).all()),
          label + " invalid per-episode sufficient counts")
    return result


def summarize(totals, classes, fold):
    metrics = {stage: metric(_counts(totals[stage], stage), classes)
               for stage in STAGES}
    for stage in ("A0", "A1", "A2"):
        check(metrics[stage]["miou"] == REFERENCE_MIOU[fold][stage],
              stage + " formal aggregate identity mismatch")
    values = {stage + "_miou": metrics[stage]["miou"] for stage in STAGES}
    values.update({
        "metrics": metrics,
        "delta_A1_A0_pp": (values["A1_miou"] - values["A0_miou"]) * 100.0,
        "delta_A2_A1_pp": (values["A2_miou"] - values["A1_miou"]) * 100.0,
        "delta_A3_A2_pp": (values["A3_miou"] - values["A2_miou"]) * 100.0,
        "delta_A2_A0_pp": (values["A2_miou"] - values["A0_miou"]) * 100.0,
        "delta_A3_A0_pp": (values["A3_miou"] - values["A0_miou"]) * 100.0,
    })
    return values


def pooled_summary(manifests):
    totals = pooled_counts(manifests)
    metrics = {stage: metric(totals[stage], list(range(1, 21))) for stage in STAGES}
    for stage in ("A0", "A1", "A2"):
        check(metrics[stage]["miou"] == OVERALL_REFERENCE_MIOU[stage],
              stage + " pooled formal identity mismatch")
    result = {stage + "_miou": metrics[stage]["miou"] for stage in STAGES}
    result.update({
        "metrics": metrics,
        "delta_A1_A0_pp": (result["A1_miou"] - result["A0_miou"]) * 100.0,
        "delta_A2_A1_pp": (result["A2_miou"] - result["A1_miou"]) * 100.0,
        "delta_A3_A2_pp": (result["A3_miou"] - result["A2_miou"]) * 100.0,
        "delta_A3_A0_pp": (result["A3_miou"] - result["A0_miou"]) * 100.0,
    })
    return result


def pooled_counts(manifests):
    check(len(manifests) == 2, "Pooled aggregate requires S0 and S1")
    return {stage: sum((np.asarray(item["metrics"][stage]["counts"], dtype=np.int64)
                        for item in manifests), np.zeros((3, 21), dtype=np.int64))
            for stage in STAGES}


def source_identity():
    path = Path(__file__).resolve()
    return {"formal_contract_sha256": sha256(path)}
