"""Fail-closed ScanNet A3 contract around the canonical frozen S3DIS GUSR."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from models import mmse_gusr
from tools import scannet_finalization_v1 as provenance
from tools.scannet_mmfss_semantic_contract_v1 import array_sha256, require, sha256


VERSION = "SCANNET_A3_FROZEN_GUSR_SMOKE_V1"
FROZEN_THRESHOLD = 0.5264238119125366
FROZEN_SCORE = "G_entropy_minus_S_entropy"
MMSE_GUSR_SOURCE = "models/mmse_gusr.py"
OBSERVABLE_SIGNALS_SOURCE = "tools/run_mmse_phasea5_separability_audit.py"
FROZEN_OBSERVABLE_SIGNALS_SOURCE_SHA256 = \
    "97c8a203159454bf07fbce5b23769c79a54722e6f647d6d57f1abb33cdb1e0b7"
FROZEN_FUNCTION_SHA256 = {
    "frozen_gusr_gate": "e841f1efd85cbaa588af358f5a2d6e10155e884e9d0b644bdc1c780ce66406d1",
    "apply_frozen_gusr": "ff9777e54819792528eb9483e336f7dd2a2590a708304d3b7d0c3ec058afd14d",
    "observable_signals": "99eba4757354aa602ff9c66b8f02532260bd1459e93196b27c8ed33cafee72e4",
}


def gusr_identity(repo=None):
    repo = Path(repo or Path(__file__).resolve().parents[1]).resolve()
    require(mmse_gusr.FROZEN_GUSR_THRESHOLD == FROZEN_THRESHOLD,
            "Frozen GUSR threshold mismatch")
    require(mmse_gusr.FROZEN_GUSR_SCORE == FROZEN_SCORE,
            "Frozen GUSR score mismatch")
    mmse_gusr_path = repo / MMSE_GUSR_SOURCE
    observable_path = repo / OBSERVABLE_SIGNALS_SOURCE
    require(mmse_gusr_path.is_file(), "Frozen GUSR source missing: " + MMSE_GUSR_SOURCE)
    require(observable_path.is_file() and
            sha256(observable_path) == FROZEN_OBSERVABLE_SIGNALS_SOURCE_SHA256,
            "Frozen observable_signals whole-file source identity mismatch")
    functions = {
        "frozen_gusr_gate": provenance.function_sha(
            mmse_gusr_path, "frozen_gusr_gate"),
        "apply_frozen_gusr": provenance.function_sha(
            mmse_gusr_path, "apply_frozen_gusr"),
        "observable_signals": provenance.function_sha(
            observable_path, "observable_signals"),
    }
    require(functions == FROZEN_FUNCTION_SHA256, "Frozen GUSR function identity mismatch")
    return {
        "mmse_gusr_file_provenance": {
            "path": MMSE_GUSR_SOURCE,
            "current_file_sha256": sha256(mmse_gusr_path),
            "historical_whole_file_snapshot_available": False,
            "historical_whole_file_sha256": None,
            "function_identity_verified": True,
            "provenance_limitation": (
                "The untracked historical whole-file identity is not provable; "
                "algorithm identity is established by the frozen function SHA256 gates."),
        },
        "observable_signals_file_provenance": {
            "path": OBSERVABLE_SIGNALS_SOURCE,
            "current_file_sha256": FROZEN_OBSERVABLE_SIGNALS_SOURCE_SHA256,
            "historical_whole_file_snapshot_available": True,
            "whole_file_identity_verified": True,
        },
        "function_sha256": functions,
        "function_identity_verified": True,
        "score": FROZEN_SCORE,
        "threshold": FROZEN_THRESHOLD,
        "threshold_comparison": ">=",
        "disagreement_required": True,
        "inputs": ["A2_prediction", "semantic_prediction", "A2_probability",
                   "semantic_logits"],
    }


def _prediction(value, label):
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    require(array.shape == (2, 2048) and array.dtype == np.int64,
            label + " must be int64 [2,2048]")
    require(np.isin(array, (0, 1, 2)).all(),
            label + " must use episode-local labels 0/1/2")
    return np.ascontiguousarray(array)


def _scores(geometry_probability, semantic_logits):
    gp = (geometry_probability.detach().cpu().numpy()
          if hasattr(geometry_probability, "detach") else np.asarray(geometry_probability))
    sl = semantic_logits.detach().cpu().numpy() if hasattr(semantic_logits, "detach") else np.asarray(semantic_logits)
    require(gp.shape == (2, 2048, 3) and sl.shape == (4096, 3),
            "GUSR probability/logit shape mismatch")
    require(np.isfinite(gp).all() and np.isfinite(sl).all(),
            "GUSR probability/logit contains NaN or Inf")
    require((gp >= 0).all() and np.allclose(gp.sum(2), 1.0, rtol=0.0, atol=1e-5),
            "A2 probability must be normalized")
    return np.ascontiguousarray(gp.reshape(-1, 3)), np.ascontiguousarray(sl)


def apply_frozen_a3(a2_prediction, semantic_prediction, geometry_probability,
                    semantic_logits, threshold=FROZEN_THRESHOLD):
    require(type(threshold) is float and threshold == FROZEN_THRESHOLD,
            "Frozen GUSR threshold mutation")
    a2 = _prediction(a2_prediction, "A2 prediction")
    semantic = _prediction(semantic_prediction, "Semantic prediction")
    gp, logits = _scores(geometry_probability, semantic_logits)
    require(np.array_equal(semantic.reshape(-1), logits.argmax(1)),
            "Semantic prediction/logit argmax mismatch")
    gate, signals = mmse_gusr.frozen_gusr_gate(
        a2.reshape(-1), semantic.reshape(-1), gp, logits)
    require(gate.shape == (4096,) and gate.dtype == np.bool_,
            "Frozen GUSR gate must be bool [4096]")
    a3 = mmse_gusr.apply_frozen_gusr(a2.reshape(-1), semantic.reshape(-1), gate)
    a3 = np.ascontiguousarray(a3.reshape(2, 2048))
    require(a3.dtype == np.int64 and np.isin(a3, (0, 1, 2)).all(),
            "A3 prediction must be int64 local labels")
    flat = a3.reshape(-1)
    require(np.array_equal(flat[~gate], a2.reshape(-1)[~gate]),
            "gate=False replacement identity failure")
    require(np.array_equal(flat[gate], semantic.reshape(-1)[gate]),
            "gate=True replacement identity failure")
    changed = a3 != a2
    total = int(a3.size)
    return a3, gate.reshape(2, 2048), {
        "a2_prediction_array_sha256": array_sha256(a2),
        "a2_probability_sha256": array_sha256(gp.reshape(2, 2048, 3)),
        "semantic_prediction_sha256": array_sha256(semantic),
        "gusr_gate_sha256": array_sha256(gate.reshape(2, 2048)),
        "a3_prediction_sha256": array_sha256(a3),
        "gate_dtype": str(gate.dtype),
        "gate_shape": [2, 2048],
        "gate_true_count": int(gate.sum()),
        "gate_ratio": float(gate.sum() / total),
        "changed_point_count": int(changed.sum()),
        "changed_point_ratio": float(changed.sum() / total),
        "gusr_score_sha256": array_sha256(signals[FROZEN_SCORE]),
    }


def combined_source_snapshot(official_root):
    from tools import scannet_hierarchical_formal9000_contract_v1 as a2_contract
    from tools import scannet_mmfss_semantic_contract_v1 as semantic_contract
    repo = Path(__file__).resolve().parents[1]
    return {
        "a2": a2_contract.source_snapshot(),
        "semantic": semantic_contract.source_snapshot(official_root=official_root),
        "gusr": gusr_identity(repo),
        "a3_contract": sha256(repo / "tools/scannet_a3_gusr_contract_v1.py"),
        "a3_runner": sha256(repo / "tools/run_scannet_a3_gusr_smoke_v1.py"),
    }
