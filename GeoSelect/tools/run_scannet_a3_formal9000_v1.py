"""Run frozen ScanNet A0->A1->A2->A3 on both fixed Formal9000 folds.

A3=P6 copies P5 and replaces a point by the MMFSS prediction exactly where
the frozen GUSR gate is true. Ground truth is opened only after all four
predictions and the gate are final, and is used only for sufficient counts.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import scannet_a2_deterministic_runtime_v1 as deterministic_runtime
DETERMINISTIC_ENVIRONMENT_CONTRACT = deterministic_runtime.prepare_environment()
from models.mmse_phasea import MMFSSSemanticExpert
from tools import run_scannet_geometry_formal9000_v1 as original
from tools import run_scannet_hierarchical_formal9000_v1 as a2_runner
from tools import scannet_a3_formal9000_contract_v1 as formal
from tools import scannet_a3_gusr_contract_v1 as a3_contract
from tools import scannet_hierarchical_formal9000_contract_v1 as a2_contract
from tools import scannet_mmfss_semantic_contract_v1 as semantic_contract
from tools.run_scannet_a3_gusr_smoke_v1 import a2_probability
from tools.scannet_formal9000_contract_v1 import (
    CHECKPOINTS, SEED, check, counts, frozen_config, inventory, object_sha, sha256,
    test_classes)


FOLD_ASSETS = {
    0: {
        "episode_bank": Path("/data/outputs/TaylorSeg/scannet_formal9000_baseline_seed52001/S0/dataset/blocks_bs1_s1/segpn_eval_S_0_N_2_K_1_test_episodes_100_pts_2048"),
        "taylor_checkpoint": Path("/data/projects/TaylorSeg-semantic-v1/log_scannet_SegPN/log_S0_N2_K1_0.687756/checkpoint.pt"),
        "semantic_checkpoint": Path("/data/checkpoints/MMFSS/ScanNet/sc0_2w1s.pth"),
        "checkpoint_provenance": Path("/data/checkpoints/MMFSS/ScanNet/sc0_2w1s.provenance.json"),
        "a2_reference_root": Path("/data/outputs/TaylorSeg/scannet_hierarchical_formal9000_seed52001_v1/S0"),
        "semantic_checkpoint_sha256": "2b73a4b5a82a7985a248480676a512bf86a3686cbeaae4a86fddfd109cfeefdb",
    },
    1: {
        "episode_bank": Path("/data/outputs/TaylorSeg/scannet_formal9000_baseline_seed52001/S1/dataset/blocks_bs1_s1/segpn_eval_S_1_N_2_K_1_test_episodes_100_pts_2048"),
        "taylor_checkpoint": Path("/data/projects/TaylorSeg-semantic-v1/log_scannet_SegPN/log_S1_N2_K1_0.705236/checkpoint.pt"),
        "semantic_checkpoint": Path("/data/checkpoints/MMFSS/ScanNet/sc1_2w1s.pth"),
        "checkpoint_provenance": Path("/data/checkpoints/MMFSS/ScanNet/sc1_2w1s.provenance.json"),
        "a2_reference_root": Path("/data/outputs/TaylorSeg/scannet_hierarchical_formal9000_seed52001_v1/S1"),
        "semantic_checkpoint_sha256": "1d4e1b9ac6db36330ffd2c10aa20513247e9965e4c07c168850e36f1dd50bb8d",
    },
}
DEFAULT_RECEIPT = Path("/data/outputs/TaylorSeg/scannet_cache_w2_formal_promotion_seed52001_v1/formal_execution_equivalence_receipt.json")
DEFAULT_OUTPUT = Path("/data/outputs/TaylorSeg/scannet_a3_formal9000_seed52001_v1")
DEFAULT_A2_DETERMINISM_AUDIT = Path(
    "/data/outputs/TaylorSeg/scannet_a2_episode2084_deterministic_runtime_audit_v1")
LEGACY_FORMAL_SOURCE_IDENTITY = {
    "runner_sha256": "26372458e2489d184619ab9fe89d05c0916432142d31480043ca6d62c6c752ee",
    "formal_contract_sha256": "18e6919dd9eda48bfc64a8a72248adfe5259686d3eb1aefde92de957ac0f7ded",
}
PRE_SCOPE_FORMAL_SOURCE_IDENTITY = {
    "runner_sha256": "ec96814582a05c5ab4632a8b7e4d2692f6be33b6cf0f8cf4918d405cea35e87d",
    "formal_contract_sha256": "88d9aba2141b994a18498759c27ccfd6f611f580c71d21af7aea08fa93be45e1",
}
PRE_DETERMINISTIC_A2_SOURCE_SHA256 = {
    "models/laplacian_h_mnp_hierarchical_graph.py":
        "569c37311b6dba36fbf3b607f06684db2103d202cdcaae61c53e52a49c6411de",
    "models/laplacian_h2_mnp_meso_region.py":
        "914ee96220a348ba960bf9640220af354ed6ee65ff60a3a1944ac74cdb0627b4",
    "models/laplacian_h3_geometry_hypergraph.py":
        "93dd98727620b242d449be6332531d92906723b335166554c3c299a57790cd97",
}
PRE_DETERMINISTIC_A2_CONTRACT_SHA256 = (
    "1d7de219154ade32536f8d940a4ab8edbe8d794eb2e78aa166ad9377687043b1")
HEX64 = re.compile(r"[0-9a-f]{64}")
CANONICAL_FALLBACK_BACKEND = {
    "execution_backend": "serial", "cpu_workers": 1, "a1_topology_cache": "off"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n", "utf-8")


def resolve_fold_assets(args):
    check(args.fold in FOLD_ASSETS, "Only ScanNet folds 0/1 are allowed")
    for name in ("episode_bank", "taylor_checkpoint", "semantic_checkpoint",
                 "checkpoint_provenance", "a2_reference_root"):
        if getattr(args, name) is None:
            setattr(args, name, FOLD_ASSETS[args.fold][name])
    if args.output is None:
        args.output = DEFAULT_OUTPUT / ("S%d" % args.fold)
    if getattr(args, "a2_determinism_audit", None) is None:
        args.a2_determinism_audit = DEFAULT_A2_DETERMINISM_AUDIT
    return args


def validate_formal_args(args):
    check(args.fold in (0, 1) and args.seed == SEED and args.episodes_per_pair == 100,
          "A3 Formal is frozen to folds 0/1, seed52001 and 100 episodes per pair")
    check(args.execution_backend == "parallel" and args.cpu_workers == 2 and
          args.a1_topology_cache == "episode",
          "A3 Formal requires promoted parallel/w2/episode-cache backend")
    check(args.equivalence_receipt is not None,
          "A3 Formal requires a promotion equivalence receipt")
    return True


def verify_formal_receipt(promotion, path, fold, workers, inflight, algorithms,
                          config, bank_sha, class_sha, runtime, sources):
    """Intentionally call both public receipt gates and return the file SHA."""
    check(path is not None and Path(path).is_file(),
          "A3 Formal requires a valid promotion equivalence receipt")
    promotion.verify_receipt(json.loads(Path(path).read_text("utf-8")))
    return promotion.require_formal_receipt(
        path, fold, workers, inflight, algorithms, config, bank_sha, class_sha,
        runtime, sources)


def historical_receipt_algorithm_identity(current):
    """Rebuild the exact pre-deterministic identity bound by the old receipt."""
    value = json.loads(json.dumps(current))
    sources = value.get("hierarchical_sources", {})
    check(set(PRE_DETERMINISTIC_A2_SOURCE_SHA256) <= set(sources),
          "Current A2 identity lacks deterministic source bindings")
    transitions = {}
    for name, old_sha in PRE_DETERMINISTIC_A2_SOURCE_SHA256.items():
        new_sha = a2_contract.FROZEN_SOURCES[name]
        check(sources[name] == new_sha and old_sha != new_sha,
              "Unexpected deterministic A2 source transition: " + name)
        transitions[name] = {"receipt_source_sha256": old_sha,
                             "deterministic_source_sha256": new_sha}
        sources[name] = old_sha
    return value, transitions


def historical_combined_source_identity(current):
    """Rebuild only the exact A2 source snapshot that predates V1-V3."""
    value = json.loads(json.dumps(current))
    sources = value.get("a2", {})
    for name, old_sha in PRE_DETERMINISTIC_A2_SOURCE_SHA256.items():
        check(name in sources, "Combined source identity lacks " + name)
        sources[name] = old_sha
    contract_name = "tools/scannet_hierarchical_formal9000_contract_v1.py"
    check(contract_name in sources, "Combined source identity lacks A2 contract")
    sources[contract_name] = PRE_DETERMINISTIC_A2_CONTRACT_SHA256
    return value


def validate_deterministic_promotion_audit(path, current_a2_identity):
    """Require the five-run episode2084 proof for the deterministic A2 sources."""
    root = Path(path).resolve()
    summary_path = root / "summary.json" if root.is_dir() else root
    root = summary_path.parent
    runs_path = root / "runs.jsonl"
    check(summary_path.is_file() and runs_path.is_file(),
          "Deterministic A2 promotion validation is missing")
    summary = json.loads(summary_path.read_text("utf-8"))
    run_count = summary.get("run_count")
    historical_sha = summary.get("historical_A2_sha256")
    check(summary.get("dataset") == "scannet" and summary.get("fold") == 1 and
          summary.get("episode_number") == 2084 and type(run_count) is int and
          run_count >= 5 and
          summary.get("execution_backend") == "serial" and
          summary.get("cpu_workers") == 1 and
          summary.get("a1_topology_cache") == "off" and
          summary.get("query_gt_read") is False,
          "Deterministic A2 promotion audit protocol mismatch")
    check(summary.get("deterministic_success") is True and
          summary.get("unique_A0_sha_count") == 1 and
          summary.get("unique_A1_sha_count") == 1 and
          summary.get("unique_A2_sha_count") == 1 and
          historical_sha ==
              "4060bb4aa9c250286c25306ee2d5e51cf185a0c1e3044be7dfcec0d2d0fbf23a" and
          summary.get("A2_sha_frequency") == {historical_sha: run_count} and
          summary.get("historical_A2_sha_run_indices") == list(range(run_count)),
          "Deterministic A2 promotion exact replay proof failed")
    check(summary.get("A2_algorithm_identity") == current_a2_identity and
          summary.get("deterministic_bincount_backends") ==
              deterministic_runtime.DETERMINISTIC_BINCOUNT_BACKENDS,
          "Deterministic A2 promotion source/backend identity mismatch")
    contract = summary.get("deterministic_runtime_contract", {})
    scopes = contract.get("a2_scope_records")
    check(contract.get("scope") == "A2_P5_refinement_only" and
          isinstance(scopes, list) and len(scopes) == run_count and
          all(item.get("restore_verified") is True for item in scopes),
          "Deterministic A2 scope restoration proof failed")
    check(summary.get("runs_jsonl_sha256") == sha256(runs_path),
          "Deterministic A2 audit runs SHA256 mismatch")
    rows = [json.loads(line) for line in runs_path.read_text("utf-8").splitlines()]
    check(len(rows) == run_count and
          [row.get("run_index") for row in rows] == list(range(run_count)) and
          all(row.get("A2_prediction_sha256") == historical_sha for row in rows),
          "Deterministic A2 audit run identity mismatch")
    return {
        "status": "validated", "root": str(root), "summary_sha256": sha256(summary_path),
        "runs_jsonl_sha256": sha256(runs_path), "run_count": run_count,
        "episode_number": 2084, "historical_A2_sha256": historical_sha,
        "A0_historical_exact": True, "A1_historical_exact": True,
        "A2_historical_exact": True, "scope_restore_verified": True,
    }


def metric_counts_after_predictions(path, predictions, sampled):
    """The only query-GT read in this runner; predictions must already be final."""
    import h5py
    check(set(predictions) == set(formal.STAGES), "All predictions must precede GT read")
    with h5py.File(path, "r") as h5:
        target = np.asarray(h5["query_labels"])
    check(target.shape == (2, 2048), "Target shape mismatch")
    return {stage: counts(predictions[stage], target, sampled) for stage in formal.STAGES}


def exact_or_serial_fallback(a0, promoted_a1, promoted_p5, reference, serial_replay):
    """Select exact promoted P5 or recompute this episode on canonical serial/off."""
    promoted_a2 = promoted_p5.argmax(2).cpu().numpy().astype(np.int64, copy=False)
    a0_array = a0.cpu().numpy().astype(np.int64, copy=False)
    a1_array = promoted_a1.cpu().numpy().astype(np.int64, copy=False)
    hashes, a2_exact = formal.promoted_prediction_identity(
        a0_array, a1_array, promoted_a2, reference)
    if a2_exact:
        return ({"A0": a0_array, "A1": a1_array, "A2": promoted_a2},
                promoted_p5, hashes, "promoted")
    serial_a1, serial_p5 = serial_replay()
    serial_a1_array = serial_a1.cpu().numpy().astype(np.int64, copy=False)
    serial_a2 = serial_p5.argmax(2).cpu().numpy().astype(np.int64, copy=False)
    hashes = formal.require_serial_prediction_identity(
        a0_array, serial_a1_array, serial_a2, reference)
    return ({"A0": a0_array, "A1": serial_a1_array, "A2": serial_a2},
            serial_p5, hashes, "serial_exact_fallback")


def apply_a3_from_selected_p5(predictions, semantic_prediction, selected_p5,
                              semantic_logits):
    """Bind GUSR explicitly to the P5 selected by the exact replay guard."""
    return a3_contract.apply_frozen_a3(
        predictions["A2"], semantic_prediction, selected_p5, semantic_logits)


def _json_normalized(value):
    """Match JSON representation without changing any schema value or field."""
    if isinstance(value, dict):
        return {key: _json_normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_normalized(item) for item in value]
    return value


def validate_resume_preflight(saved, expected, current_formal_source):
    check(isinstance(saved, dict), "Resume preflight must be a JSON object")
    deterministic_fields = {
        "a2_deterministic_scope", "deterministic_runtime_contract",
        "deterministic_bincount_backends", "deterministic_promotion_validation"}
    historical_a2 = (historical_receipt_algorithm_identity(
        expected["A2_algorithm_identity"])[0]
        if "A2_algorithm_identity" in expected else None)
    historical_sources = (historical_combined_source_identity(
        expected["source_sha256"])
        if "source_sha256" in expected else None)
    for key, value in expected.items():
        if key != "formal_source_sha256":
            actual = saved.get(key)
            if key == "checkpoint_schema":
                actual, value = _json_normalized(actual), _json_normalized(value)
            if key in deterministic_fields and key not in saved:
                continue
            if key == "A2_algorithm_identity":
                check(actual in (value, historical_a2),
                      "Resume preflight mismatch: " + key)
                continue
            if key == "source_sha256":
                check(actual in (value, historical_sources),
                      "Resume preflight mismatch: " + key)
                continue
            if key == "execution" and actual != value:
                legacy = dict(value)
                for field in (
                        "a2_deterministic_scope", "deterministic_bincount_backends",
                        "deterministic_source_transitions",
                        "deterministic_promotion_validation"):
                    legacy.pop(field, None)
                check(actual == legacy, "Resume preflight mismatch: " + key)
                continue
            check(actual == value, "Resume preflight mismatch: " + key)
    check(saved.get("formal_source_sha256") in
          (LEGACY_FORMAL_SOURCE_IDENTITY, PRE_SCOPE_FORMAL_SOURCE_IDENTITY,
           current_formal_source),
          "Resume formal runner/contract source identity mismatch")
    return True


def rebuild_resume_state(results_path, selected, references, provenance):
    """Validate a contiguous prefix and rebuild every cumulative sufficient statistic."""
    rows = []
    text = Path(results_path).read_text("utf-8")
    for line in text.splitlines():
        check(line.strip(), "Blank resume episode row")
        rows.append(json.loads(line))
    check(len(rows) < 4500, "Resume requires an incomplete episode prefix")
    totals = {stage: np.zeros((3, 21), dtype=np.int64) for stage in formal.STAGES}
    promoted = 0
    fallback_numbers = []
    for number, record in enumerate(rows):
        expected_row = selected[number]
        check(record.get("episode_number") == number and
              record.get("file") == expected_row["file"] and
              record.get("h5_sha256") == expected_row["sha256"] and
              record.get("sampled_classes") == expected_row["sampled_classes"],
              "Resume prefix continuity/H5/order identity mismatch")
        formal.verify_replay(record, references[record["file"]])
        check(all(isinstance(record.get(key), str) and HEX64.fullmatch(record[key])
                  for key in ("query_sha256", "query_xyz_sha256", "query_rgb_sha256",
                              "point_order_sha256", "A3_prediction_sha256",
                              "A3_prediction_array_sha256", "a2_prediction_array_sha256",
                              "A2_probability_sha256", "semantic_logits_sha256",
                              "semantic_prediction_sha256", "gusr_gate_sha256",
                              "gusr_score_sha256")),
              "Resume A3/semantic/GUSR identity field invalid")
        check(record.get("semantic_logits_shape") == [4096, 3] and
              record.get("semantic_prediction_shape") == [2, 2048] and
              str(record.get("semantic_logits_dtype", "")).startswith("float") and
              record.get("semantic_prediction_dtype") == "int64" and
              record.get("semantic_label_space") == "episode_local_0_1_2" and
              record.get("gate_shape") == [2, 2048] and
              record.get("gate_dtype") == "bool",
              "Resume semantic/GUSR output schema invalid")
        check(record.get("text_indices") ==
              [value - 1 for value in record["sampled_classes"]],
              "Resume ScanNet semantic class mapping mismatch")
        check(record.get("checkpoint_sha256") == provenance["checkpoint_sha256"] and
              record.get("semantic_checkpoint_sha256") == provenance["semantic_checkpoint_sha256"] and
              record.get("config_sha256") == provenance["config_sha256"] and
              record.get("CLIP_sha256") == provenance["CLIP_sha256"] and
              record.get("receipt_sha256") == provenance["receipt_sha256"],
              "Resume episode asset provenance mismatch")
        gate_true = record.get("gate_true_count")
        changed = record.get("changed_point_count")
        check(type(gate_true) is int and type(changed) is int and
              0 <= changed <= gate_true <= 4096 and
              record.get("gate_ratio") == gate_true / 4096 and
              record.get("changed_point_ratio") == changed / 4096,
              "Resume GUSR/replacement counts invalid")
        path = record.get("execution_path", "promoted")
        check(path in ("promoted", "serial_exact_fallback"),
              "Resume execution path invalid")
        if path == "promoted":
            promoted += 1
        else:
            fallback_numbers.append(number)
        for stage in formal.STAGES:
            totals[stage] += formal.validate_sufficient_counts(
                record[stage + "_counts"], stage)
    return {
        "rows": rows, "next_episode": len(rows), "totals": totals,
        "gate_true": sum(row["gate_true_count"] for row in rows),
        "gate_total": len(rows) * 4096,
        "changed_points": sum(row["changed_point_count"] for row in rows),
        "promoted_episode_count": promoted,
        "serial_fallback_episode_numbers": fallback_numbers,
    }


def normalize_legacy_execution_paths(results_path):
    """Add provenance to legacy prefix rows without recomputing or reordering them."""
    path = Path(results_path)
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if all("execution_path" in row for row in rows):
        return
    temporary = path.with_name(path.name + ".resume-normalize")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            row.setdefault("execution_path", "promoted")
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def remaining_episode_jobs(selected, start_episode):
    check(type(start_episode) is int and 0 <= start_episode <= len(selected),
          "Invalid resume episode offset")
    for local_job_index, row in enumerate(selected[start_episode:]):
        yield local_job_index, start_episode + local_job_index, row


def global_episode_from_context(local_job_index, context, start_episode):
    global_episode_number = context.get("episode_number")
    check(type(local_job_index) is int and local_job_index >= 0 and
          global_episode_number == start_episode + local_job_index,
          "Global episode order is not contiguous")
    return global_episode_number


def account_execution_path(execution_path, global_episode_number,
                           promoted_episode_count, fallback_episode_numbers):
    if execution_path == "promoted":
        return promoted_episode_count + 1
    check(execution_path == "serial_exact_fallback",
          "Invalid episode execution path")
    fallback_episode_numbers.append(global_episode_number)
    return promoted_episode_count


def require_official_episode_number(record, global_episode_number):
    check(record.get("episode_number") == global_episode_number,
          "Official result must use global episode number")
    return record


def run(args):
    resolve_fold_assets(args)
    validate_formal_args(args)
    check(all(getattr(args, name) is not None for name in (
        "episode_bank", "taylor_checkpoint", "semantic_checkpoint",
        "checkpoint_provenance", "a2_reference_root", "official_root", "config",
        "clip_weight", "frozen_config", "class_names", "equivalence_receipt",
        "a2_determinism_audit", "output")),
        "All frozen A3 Formal assets are required")
    check(str(args.device).startswith("cuda"), "A3 Formal requires CUDA")

    from tools import scannet_parallel_execution_v1 as execution
    from tools import scannet_a1_topology_cache_v3 as topology_cache
    from tools import scannet_cache_w2_formal_promotion_v1 as promotion
    backend, workers, inflight = execution.options(args)
    cache_mode = topology_cache.validate_options(args)
    check((backend, workers, cache_mode) == ("parallel", 2, "episode"),
          "Promoted backend tuple mismatch")
    execution.protect_output(args.output, [args.episode_bank, args.taylor_checkpoint,
        args.semantic_checkpoint, args.checkpoint_provenance, args.a2_reference_root,
        args.config, args.clip_weight, args.frozen_config, args.class_names,
        args.equivalence_receipt, args.a2_determinism_audit])

    bank, output = args.episode_bank.resolve(), args.output.resolve()
    staging = output.with_name(output.name + ".staging")
    check(bank.is_dir() and not output.exists() and
          (staging.is_dir() if args.resume_staging else not staging.exists()),
          "Missing bank, existing output, or invalid A3 Formal staging state")
    check(bank.name == "segpn_eval_S_%d_N_2_K_1_test_episodes_100_pts_2048" % args.fold,
          "Wrong fold Formal9000 bank")
    check(sha256(args.taylor_checkpoint) == CHECKPOINTS[args.fold],
          "TaylorSeg checkpoint SHA256 mismatch")
    check(sha256(args.semantic_checkpoint) ==
          FOLD_ASSETS[args.fold]["semantic_checkpoint_sha256"],
          "ScanNet MMFSS checkpoint frozen SHA256 mismatch")

    semantic_provenance = semantic_contract.validate_checkpoint_provenance(
        args.checkpoint_provenance, args.semantic_checkpoint, args.fold)
    config_asset = semantic_contract.validate_config(args.config)
    clip_asset = semantic_contract.validate_clip(args.clip_weight)
    classes = test_classes(args.class_names, args.fold)
    class_sha = sha256(args.class_names)
    all_rows, selected = inventory(bank, classes, 100)
    check(len(all_rows) == len(selected) == 4500 and
          [row["episode_index_within_pair"] for row in selected].count(0) == 45,
          "A3 Formal requires 4500 rows, 45 pairs and 100 episodes per pair")
    bank_sha = object_sha(all_rows)
    references, reference_assets = formal.load_formal_reference(
        args.a2_reference_root, args.fold, selected, bank_sha, class_sha)
    geometry_config = frozen_config(args.frozen_config)

    import h5py
    import torch
    from models import laplacian_normal_plane_geometry_audit as normal
    from models import laplacian_shot_refinement as refinement
    from tools.run_paired_laplacian_shot_evaluation import (
        configure_model, load_checkpoint, resolve_checkpoint_fold, snapshot_state,
        state_equal)
    geometry_config.update(
        candidate_knn=normal.CANDIDATE_K, normal_scales=list(normal.AUDIT_SCALES),
        output_neighbors=normal.OUTPUT_NEIGHBORS, normal_epsilon=normal.EPSILON,
        max_iter=refinement.OFFICIAL_MAX_ITER,
        relative_tolerance=refinement.OFFICIAL_RELATIVE_TOLERANCE,
        unary="negative_native_logits", graph_scope="per_query_cloud")
    execution_before = execution.execution_sources()
    a2_identity = a2_contract.algorithm_identity()
    deterministic_environment_contract = dict(DETERMINISTIC_ENVIRONMENT_CONTRACT)
    deterministic_environment_contract["source_sha256"] = sha256(
        Path(deterministic_runtime.__file__))
    receipt_a2_identity, deterministic_source_transitions = (
        historical_receipt_algorithm_identity(a2_identity))
    deterministic_promotion = validate_deterministic_promotion_audit(
        args.a2_determinism_audit, a2_identity)
    gusr_identity = a3_contract.gusr_identity()
    combined_before = a3_contract.combined_source_snapshot(args.official_root)
    formal_source_before = {
        "runner_sha256": sha256(Path(__file__)), **formal.source_identity()}
    torch.cuda.set_device(torch.device(args.device))
    runtime = execution.runtime_identity(torch, args.device)

    receipt_sha = verify_formal_receipt(
        promotion,
        args.equivalence_receipt, args.fold, workers, inflight, receipt_a2_identity,
        geometry_config, bank_sha, class_sha, runtime, execution_before)

    metadata, model = load_checkpoint(args.taylor_checkpoint)
    resolve_checkpoint_fold(metadata, args.fold, args.fold)
    configure_model(model)
    model.to(args.device)
    model_before = snapshot_state(model)
    checkpoint_schema = semantic_contract.load_checkpoint_schema(
        args.semantic_checkpoint, torch)
    semantic = MMFSSSemanticExpert.from_checkpoint(
        args.official_root, args.config, args.semantic_checkpoint, 2, 1, 1, args.fold)
    check(semantic.data_name == "scannetv2", "Semantic expert schema mismatch")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    execution_metadata = {
        "execution_backend": backend, "cpu_workers": workers,
        "max_inflight": inflight, "a1_topology_cache": cache_mode,
        "parallel_backend_version": execution.VERSION,
        "algorithm_changed": False,
        "parallel_boundary": "CPU micro/meso topology only; canonical GPU refinement unchanged",
        "execution_source_sha256": execution_before,
        "runtime_identity": runtime,
        "equivalence_receipt_path": str(args.equivalence_receipt.resolve()),
        "equivalence_receipt_sha256": receipt_sha,
        "promoted_backend": {"execution_backend": "parallel", "cpu_workers": 2,
                             "a1_topology_cache": "episode"},
        "a2_deterministic_scope": True,
        "deterministic_bincount_backends":
            dict(deterministic_runtime.DETERMINISTIC_BINCOUNT_BACKENDS),
        "deterministic_source_transitions": deterministic_source_transitions,
        "deterministic_promotion_validation": deterministic_promotion,
    }
    preflight = {
        "version": formal.VERSION, "dataset": "scannet", "fold": args.fold,
        "seed": SEED, "episode_count": 4500, "class_pair_count": 45,
        "episodes_per_pair": 100, "stage": "A3=P6", "parameter_tuning": False,
        "query_gt_used_for_algorithm": False, "query_gt_used_for_metric": True,
        "checkpoint_sha256": CHECKPOINTS[args.fold],
        "semantic_checkpoint": semantic_provenance,
        "checkpoint_schema": checkpoint_schema, "config": config_asset,
        "clip": clip_asset, "class_names_sha256": class_sha,
        "bank_inventory_sha256": bank_sha, "A2_reference": reference_assets,
        "geometry_config": geometry_config, "A2_algorithm_identity": a2_identity,
        "GUSR_identity": gusr_identity, "source_sha256": combined_before,
        "formal_source_sha256": formal_source_before, "execution": execution_metadata,
        "formal_receipt_verified": True,
        "a2_deterministic_scope": True,
        "deterministic_runtime_contract": deterministic_environment_contract,
        "deterministic_bincount_backends":
            dict(deterministic_runtime.DETERMINISTIC_BINCOUNT_BACKENDS),
        "deterministic_promotion_validation": deterministic_promotion,
    }
    preflight_path = staging / "preflight_provenance.json"
    results_path = staging / "episode_results.jsonl"
    if args.resume_staging:
        check(preflight_path.is_file() and results_path.is_file(),
              "Resume staging is missing preflight or episode results")
        saved_preflight = json.loads(preflight_path.read_text("utf-8"))
        validate_resume_preflight(saved_preflight, preflight, formal_source_before)
    else:
        staging.mkdir(parents=True)
        write_json(preflight_path, preflight)
    preflight_sha = sha256(preflight_path)

    resume_provenance = {
        "checkpoint_sha256": CHECKPOINTS[args.fold],
        "semantic_checkpoint_sha256": semantic_provenance["asset"]["sha256"],
        "config_sha256": config_asset["sha256"], "CLIP_sha256": clip_asset["sha256"],
        "receipt_sha256": receipt_sha,
    }
    if args.resume_staging:
        resume = rebuild_resume_state(
            results_path, selected, references, resume_provenance)
        failure_path = staging / "execution_failure.json"
        if failure_path.is_file():
            failure = json.loads(failure_path.read_text("utf-8"))
            check(failure.get("status") == "failed" and
                  failure.get("failing_episode_number") == resume["next_episode"],
                  "Resume failure marker/prefix mismatch")
    else:
        resume = {
            "rows": [], "next_episode": 0,
            "totals": {stage: np.zeros((3, 21), dtype=np.int64)
                       for stage in formal.STAGES},
            "gate_true": 0, "gate_total": 0, "changed_points": 0,
            "promoted_episode_count": 0,
            "serial_fallback_episode_numbers": [],
        }
    start_episode = resume["next_episode"]
    totals = resume["totals"]
    gate_true = resume["gate_true"]
    gate_total = resume["gate_total"]
    changed_points = resume["changed_points"]
    promoted_episode_count = resume["promoted_episode_count"]
    serial_fallback_numbers = resume["serial_fallback_episode_numbers"]
    deterministic_scope_records = []

    cache_statistics = {"hits": 0, "misses": 0, "episodes": 0}
    active = [None]

    def produce():
        for local_job_index, episode_number, row in remaining_episode_jobs(
                selected, start_episode):
            active[0] = episode_number
            path = bank / row["file"]
            check(sha256(path) == row["sha256"], "H5 changed before A3 inference")
            with h5py.File(path, "r") as h5:
                support = np.asarray(h5["support_ptclouds"])
                masks = np.asarray(h5["support_masks"])
                query = np.asarray(h5["query_ptclouds"])
                sampled = np.asarray(h5["sampled_classes"]).tolist()
            check(support.shape == (2, 1, 2048, 9) and masks.shape == (2, 1, 2048)
                  and query.shape == (2, 2048, 9) and sampled == row["sampled_classes"],
                  "Invalid Formal episode shape/classes")
            check(np.isfinite(support).all() and np.isfinite(query).all() and
                  np.isin(masks, (0, 1)).all(), "Invalid Formal episode values")
            identity = semantic_contract.episode_identity(row, query, sampled, episode_number)
            sx = torch.from_numpy(support).transpose(2, 3).contiguous().to(args.device)
            sy = torch.from_numpy(masks).to(args.device)
            qx = torch.from_numpy(query).transpose(1, 2).contiguous().to(args.device)
            dummy_y = torch.zeros((2, 2048), dtype=torch.long, device=args.device)
            with torch.no_grad():
                check(not deterministic_runtime.is_enabled(),
                      "A0/A1 entered A2 deterministic scope")
                model.last_laplacian_shot_cache = None
                raw, _ = model(sx, sy, qx, dummy_y, sampled_classes=sampled)
                captured = model.last_laplacian_shot_cache
                check(captured is not None and torch.equal(captured["raw_logits"], raw),
                      "TaylorSeg capture identity failure")
                a0 = raw.softmax(-1).argmax(-1)
                xyz = torch.from_numpy(query[..., :3]).to(args.device)
                cache = topology_cache.EpisodeTopologyCache(
                    dict(row, episode_number=episode_number), query[..., :3],
                    geometry_config)
                with cache:
                    a1 = original.geometry(raw, captured["query_features"], xyz)
                    probability, graph = a2_runner.geometry_inputs(
                        raw, captured["query_features"], xyz)
                cache_statistics["hits"] += cache.hits
                cache_statistics["misses"] += cache.misses
                cache_statistics["episodes"] += 1
                check(torch.equal(probability.argmax(2), a1),
                      "A1 probability adapter identity failure")
                reference = references[row["file"]]
                a0_sha = formal.prediction_sha256(
                    a0.cpu().numpy().astype(np.int64, copy=False))
                a1_sha = formal.prediction_sha256(
                    a1.cpu().numpy().astype(np.int64, copy=False))
                check(a0_sha == reference["prediction_sha256"]["A0"],
                      "A0 exact prediction replay mismatch before A2 scope")
                check(a1_sha == reference["prediction_sha256"]["A1"],
                      "A1 exact prediction replay mismatch before A2 scope")
                check(not deterministic_runtime.is_enabled(),
                      "A0/A1 leaked into A2 deterministic scope")
            payload = execution.prepare_topology(graph)
            yield local_job_index, payload, {
                "episode_number": episode_number,
                "row": row, "path": path, "identity": identity, "sampled": sampled,
                "query": query, "a0": a0, "a1": a1, "probability": probability,
                "graph": graph, "xyz": xyz, "raw": raw,
                "query_features": captured["query_features"],
            }

    pool = execution.OrderedPool(workers, inflight)
    jobs = pool.map(produce())
    started = time.monotonic()
    try:
        with results_path.open("a" if args.resume_staging else "w", encoding="utf-8") as stream:
            for local_job_index, context, structures in jobs:
                episode_number = global_episode_from_context(
                    local_job_index, context, start_episode)
                active[0] = episode_number
                episode_scope_records = []
                with torch.no_grad():
                    with deterministic_runtime.a2_scope() as scope_record:
                        episode_scope_records.append(scope_record)
                        deterministic_scope_records.append(scope_record)
                        promoted_p5 = a2_probability(
                            context["probability"], context["graph"],
                            context["xyz"], structures)
                check(scope_record["restore_verified"] is True and
                      not deterministic_runtime.is_enabled(),
                      "Promoted A2 deterministic scope was not restored")

                def serial_replay():
                    with torch.no_grad():
                        check(not deterministic_runtime.is_enabled(),
                              "Serial A1 entered A2 deterministic scope")
                        serial_a1 = original.geometry(
                            context["raw"], context["query_features"], context["xyz"])
                        serial_probability, serial_graph = a2_runner.geometry_inputs(
                            context["raw"], context["query_features"], context["xyz"])
                        with deterministic_runtime.a2_scope() as serial_scope:
                            episode_scope_records.append(serial_scope)
                            deterministic_scope_records.append(serial_scope)
                            serial_p5 = a2_probability(
                                serial_probability, serial_graph, context["xyz"],
                                structures=None)
                    check(serial_scope["restore_verified"] is True and
                          not deterministic_runtime.is_enabled(),
                          "Serial fallback A2 deterministic scope was not restored")
                    return serial_a1, serial_p5

                predictions, p5, prediction_hashes, execution_path = exact_or_serial_fallback(
                    context["a0"], context["a1"], promoted_p5,
                    references[context["row"]["file"]], serial_replay)
                # Semantic/GUSR begins only after A0/A1/A2 exact prediction identity.
                with torch.no_grad():
                    sem_logits, _ = semantic(
                        torch.from_numpy(np.ascontiguousarray(context["query"][..., :3])),
                        torch.from_numpy(np.ascontiguousarray(context["query"][..., 3:6])),
                        context["sampled"],
                        {"episode_id": "ScanNet/S%d/%d" % (args.fold, episode_number),
                         "fold": args.fold, "class_ids": context["sampled"],
                         "support_query_identity": context["identity"]["query_sha256"]})
                    sem_prediction = sem_logits.argmax(1).reshape(2, 2048)
                semantic_array = sem_prediction.cpu().numpy().astype(np.int64, copy=False)
                a3, gate, gusr = apply_a3_from_selected_p5(
                    predictions, semantic_array, p5, sem_logits)
                predictions["A3"] = a3
                semantic_output = semantic_contract.validate_semantic_output(
                    sem_logits, semantic_array)

                # Algorithm outputs and GUSR gate are final before this metric-only GT read.
                episode_counts = metric_counts_after_predictions(
                    context["path"], predictions, context["sampled"])
                record = dict(context["identity"])
                record.update({stage + "_prediction_sha256": prediction_hashes[stage]
                               for stage in ("A0", "A1", "A2")})
                record["A3_prediction_sha256"] = formal.prediction_sha256(predictions["A3"])
                record.update({stage + "_counts": episode_counts[stage].tolist()
                               for stage in formal.STAGES})
                record.update(semantic_output)
                record.update(gusr)
                record["A2_probability_sha256"] = gusr["a2_probability_sha256"]
                record["A3_prediction_array_sha256"] = gusr["a3_prediction_sha256"]
                record["checkpoint_sha256"] = CHECKPOINTS[args.fold]
                record["semantic_checkpoint_sha256"] = semantic_provenance["asset"]["sha256"]
                record["config_sha256"] = config_asset["sha256"]
                record["CLIP_sha256"] = clip_asset["sha256"]
                record["receipt_sha256"] = receipt_sha
                record["execution_path"] = execution_path
                record["a2_deterministic_scope"] = True
                record["a2_deterministic_scope_count"] = len(episode_scope_records)
                record["scope_restore_verified"] = all(
                    item["restore_verified"] for item in episode_scope_records)
                require_official_episode_number(record, episode_number)
                formal.verify_replay(record, references[record["file"]])
                for stage in formal.STAGES:
                    totals[stage] += episode_counts[stage]
                gate_true += gusr["gate_true_count"]
                changed_points += gusr["changed_point_count"]
                gate_total += int(gate.size)
                promoted_episode_count = account_execution_path(
                    execution_path, episode_number, promoted_episode_count,
                    serial_fallback_numbers)
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                check(sha256(context["path"]) == context["row"]["sha256"],
                      "H5 changed during A3 Formal")
                if (episode_number + 1) % args.log_interval == 0:
                    print("episodes=%d/4500 fold=S%d elapsed=%.1fs" %
                          (episode_number + 1, args.fold, time.monotonic() - started),
                          flush=True)
    except Exception as error:
        execution.failure(staging, active[0], error)
        raise
    finally:
        jobs.close()

    remaining = 4500 - start_episode
    check(cache_statistics == {"hits": 2 * remaining, "misses": 2 * remaining,
                               "episodes": remaining},
          "A1 episode cache lifecycle/statistics mismatch")
    check(gate_total == 4500 * 2 * 2048, "A3 point coverage mismatch")
    check(source_before_equal(combined_before, formal_source_before, args),
          "A3 Formal source mutation")
    check(execution.execution_sources() == execution_before and
          a2_contract.algorithm_identity() == a2_identity and
          a3_contract.gusr_identity() == gusr_identity and
          sha256(Path(deterministic_runtime.__file__)) ==
              deterministic_environment_contract["source_sha256"],
          "Execution/A2/GUSR identity mutation")
    check(state_equal(model_before, snapshot_state(model)), "TaylorSeg model state mutation")
    check(sha256(args.taylor_checkpoint) == CHECKPOINTS[args.fold] and
          sha256(args.semantic_checkpoint) == FOLD_ASSETS[args.fold]["semantic_checkpoint_sha256"]
          and sha256(args.equivalence_receipt) == receipt_sha,
          "Checkpoint/receipt mutation")
    check(sha256(args.checkpoint_provenance) == semantic_provenance["manifest_sha256"]
          and sha256(args.config) == config_asset["sha256"]
          and sha256(args.clip_weight) == clip_asset["sha256"]
          and sha256(args.class_names) == class_sha
          and frozen_config(args.frozen_config)["source_config_sha256"] ==
              geometry_config["source_config_sha256"],
          "Semantic/config/CLIP/taxonomy/frozen-config mutation")
    check({path.name for path in bank.glob("*.h5")} ==
          {row["file"] for row in all_rows} and
          all(sha256(bank / row["file"]) == row["sha256"] for row in all_rows),
          "Formal H5 bank mutation")
    check(sha256(Path(reference_assets["root"]) / "run_manifest.json") ==
          reference_assets["manifest_sha256"] and
          sha256(Path(reference_assets["root"]) / "episode_results.jsonl") ==
          reference_assets["episode_results_sha256"], "A2 reference mutation")
    check(validate_deterministic_promotion_audit(
              args.a2_determinism_audit, a2_identity) == deterministic_promotion,
          "Deterministic A2 promotion validation mutation")
    check(sha256(staging / "preflight_provenance.json") == preflight_sha,
          "Preflight provenance mutation")
    normalize_legacy_execution_paths(results_path)
    final_rows = [json.loads(line) for line in results_path.read_text("utf-8").splitlines()]
    check(len(final_rows) == 4500 and
          [row.get("episode_number") for row in final_rows] == list(range(4500)) and
          all(row.get("execution_path") in
              ("promoted", "serial_exact_fallback") for row in final_rows),
          "Final episode result coverage/order/execution provenance mismatch")
    check(promoted_episode_count + len(serial_fallback_numbers) == 4500 and
          serial_fallback_numbers == sorted(set(serial_fallback_numbers)),
          "Final promoted/fallback accounting mismatch")
    scope_restore_verified = (
        bool(deterministic_scope_records) and
        all(item.get("restore_verified") is True
            for item in deterministic_scope_records) and
        not deterministic_runtime.is_enabled())
    check(scope_restore_verified,
          "Formal A2 deterministic scope restoration failure")
    runtime_contract = dict(deterministic_environment_contract)
    runtime_contract.update(
        scope_count=len(deterministic_scope_records),
        continuation_start_episode=start_episode,
        all_scope_restores_verified=scope_restore_verified)

    measured = formal.summarize(totals, classes, args.fold)
    summary = {
        "version": formal.VERSION, "status": "complete", "dataset": "scannet",
        "fold": args.fold, "seed": SEED, "stage": "A3=P6",
        "episode_count": 4500, "class_pair_count": 45, "episodes_per_pair": 100,
        "test_classes": classes,
        **measured,
        "gate_true_points": gate_true, "gate_total_points": gate_total,
        "gate_ratio": float(gate_true / gate_total),
        "changed_points": changed_points,
        "changed_ratio": float(changed_points / gate_total),
        "A0_identity_verified": True, "A1_identity_verified": True,
        "A2_identity_verified": True, "semantic_identity_verified": True,
        "gusr_identity_verified": True, "p6_replacement_identity_verified": True,
        "formal_receipt_verified": True, "parameter_tuning": False,
        "query_gt_used_for_algorithm": False, "query_gt_used_for_metric": True,
        "promoted_episode_count": promoted_episode_count,
        "serial_fallback_episode_count": len(serial_fallback_numbers),
        "serial_fallback_episode_numbers": serial_fallback_numbers,
        "a2_deterministic_scope": True,
        "deterministic_runtime_contract": runtime_contract,
        "deterministic_bincount_backends":
            dict(deterministic_runtime.DETERMINISTIC_BINCOUNT_BACKENDS),
        "scope_restore_verified": scope_restore_verified,
        "deterministic_promotion_validation": deterministic_promotion,
    }
    write_json(staging / "bank_inventory.json", all_rows)
    write_json(staging / "summary.json", summary)
    manifest = dict(
        summary, checkpoint_sha256=CHECKPOINTS[args.fold],
        semantic_checkpoint_sha256=semantic_provenance["asset"]["sha256"],
        semantic_checkpoint_provenance=semantic_provenance,
        config_sha256=config_asset["sha256"], CLIP_sha256=clip_asset["sha256"],
        class_names_sha256=class_sha, bank_inventory_sha256=bank_sha,
        A2_reference=reference_assets, A2_algorithm_identity=a2_identity,
        GUSR_identity=gusr_identity, geometry_config=geometry_config,
        source_sha256=combined_before, formal_source_sha256=formal_source_before,
        execution=execution_metadata, **execution_metadata,
        a1_cache_statistics={"hits": 9000, "misses": 9000, "episodes": 4500},
        continuation_cache_statistics=cache_statistics, inputs_unchanged=True,
        episode_resampling=False,
        resume_staging=bool(args.resume_staging),
        resumed_prefix_episode_count=start_episode,
        promoted_backend_default="cache+w2", exact_replay_guard=True,
        canonical_serial_fallback=True,
        canonical_serial_fallback_backend=CANONICAL_FALLBACK_BACKEND,
        metric="TaylorSeg global foreground sufficient counts; denominator + 0.001",
        preflight_provenance_sha256=preflight_sha,
        episode_results_sha256=sha256(staging / "episode_results.jsonl"),
        summary_sha256=sha256(staging / "summary.json"))
    write_json(staging / "run_manifest.json", manifest)
    check(sha256(staging / "summary.json") == manifest["summary_sha256"] and
          sha256(staging / "episode_results.jsonl") == manifest["episode_results_sha256"] and
          object_sha(json.loads((staging / "bank_inventory.json").read_text("utf-8"))) == bank_sha,
          "A3 Formal report hash mismatch")
    check(not output.exists(), "Output appeared during run")
    failure_path = staging / "execution_failure.json"
    if failure_path.exists():
        failure_path.unlink()
    os.replace(staging, output)


def source_before_equal(combined_before, formal_before, args):
    current = {"runner_sha256": sha256(Path(__file__)), **formal.source_identity()}
    return (combined_before == a3_contract.combined_source_snapshot(args.official_root)
            and formal_before == current)


def aggregate(root):
    root = Path(root).resolve()
    output = root / "overall_summary.json"
    check(not output.exists(), "Aggregate output exists")
    manifests = []
    manifest_hashes = {}
    for fold in (0, 1):
        fold_root = root / ("S%d" % fold)
        path = fold_root / "run_manifest.json"
        check(path.is_file(), "Complete A3 Formal fold missing")
        manifest_hashes["S%d" % fold] = sha256(path)
        value = json.loads(path.read_text("utf-8"))
        check(value.get("version") == formal.VERSION and value.get("status") == "complete"
              and value.get("dataset") == "scannet" and value.get("fold") == fold
              and value.get("episode_count") == 4500
              and value.get("episodes_per_pair") == 100
              and value.get("stage") == "A3=P6",
              "Invalid A3 Formal fold manifest")
        for name, key in (("summary.json", "summary_sha256"),
                          ("episode_results.jsonl", "episode_results_sha256")):
            check(sha256(fold_root / name) == value[key], "Fold output mutation: " + name)
        saved_summary = json.loads((fold_root / "summary.json").read_text("utf-8"))
        check(all(value.get(key) == item for key, item in saved_summary.items()),
              "Fold summary/manifest mismatch")
        check(all(value.get(key) is True for key in (
            "A0_identity_verified", "A1_identity_verified", "A2_identity_verified",
            "semantic_identity_verified", "gusr_identity_verified",
            "p6_replacement_identity_verified", "formal_receipt_verified")),
            "Incomplete A3 Formal identity gate")
        manifests.append(value)
    fold_classes = [set(value["test_classes"]) for value in manifests]
    check(len(fold_classes[0]) == len(fold_classes[1]) == 10 and
          fold_classes[0].isdisjoint(fold_classes[1]) and
          fold_classes[0] | fold_classes[1] == set(range(1, 21)),
          "Two-fold taxonomy identity mismatch")
    check(manifests[0]["geometry_config"] == manifests[1]["geometry_config"] and
          manifests[0]["A2_algorithm_identity"] == manifests[1]["A2_algorithm_identity"] and
          manifests[0]["GUSR_identity"] == manifests[1]["GUSR_identity"] and
          manifests[0]["class_names_sha256"] == manifests[1]["class_names_sha256"],
          "Two-fold algorithm/config/source identity mismatch")
    pooled = formal.pooled_summary(manifests)
    summary = {
        "version": formal.VERSION, "status": "complete", "dataset": "scannet",
        "seed": SEED, "stage": "A3=P6", "episode_count": 9000,
        "aggregation": "Pooled counts over 20 disjoint global foreground classes",
        **pooled,
        "source_fold_manifests": manifest_hashes,
    }
    check(all(sha256(root / name / "run_manifest.json") == digest
              for name, digest in manifest_hashes.items()),
          "Fold manifest changed during aggregation")
    temporary = root / "overall_summary.json.staging"
    check(not temporary.exists(), "Aggregate staging exists")
    write_json(temporary, summary)
    os.replace(temporary, output)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--episodes-per-pair", type=int, choices=(100,), default=100)
    parser.add_argument("--episode-bank", type=Path)
    parser.add_argument("--taylor-checkpoint", type=Path)
    parser.add_argument("--semantic-checkpoint", type=Path)
    parser.add_argument("--checkpoint-provenance", type=Path)
    parser.add_argument("--a2-reference-root", type=Path)
    parser.add_argument("--official-root", type=Path,
                        default=Path("/data/projects/Multimodality-3D-Few-Shot-main"))
    parser.add_argument("--config", type=Path, default=Path(
        "/data/projects/Multimodality-3D-Few-Shot-main/config/scannetv2_COSeg_fs.yaml"))
    parser.add_argument("--clip-weight", type=Path,
                        default=semantic_contract.default_clip_path())
    parser.add_argument("--class-names", type=Path,
                        default=Path("datasets/ScanNet/meta/scannet_classnames.txt"))
    parser.add_argument("--frozen-config", type=Path, default=Path(
        "/data/outputs/TaylorSeg/laplacian_multiscale_dev_selection_dualseed/final/frozen_multiscale_config.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execution-backend", choices=("parallel",), default="parallel")
    parser.add_argument("--cpu-workers", type=int, choices=(2,), default=2)
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--a1-topology-cache", choices=("episode",), default="episode")
    parser.add_argument("--equivalence-receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--a2-determinism-audit", type=Path,
                        default=DEFAULT_A2_DETERMINISM_AUDIT)
    parser.add_argument("--resume-staging", action="store_true",
                        help="Validate and append to an existing OUTPUT.staging prefix")
    parser.add_argument("--log-interval", type=int, default=45)
    parser.add_argument("--aggregate", type=Path)
    parser.set_defaults(benchmark_episodes=None, formal_promotion_validation=False)
    return parser


def main():
    try:
        args = build_parser().parse_args()
        check(args.log_interval > 0, "log interval must be positive")
        if args.aggregate:
            check(args.fold is None and args.output is None and not args.resume_staging,
                  "Aggregate is a separate operation")
            aggregate(args.aggregate)
        else:
            check(args.fold is not None, "--fold is required unless --aggregate is used")
            run(args)
        return 0
    except Exception as error:
        print("SCANNET_A3_FORMAL9000_STOP: " + str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
