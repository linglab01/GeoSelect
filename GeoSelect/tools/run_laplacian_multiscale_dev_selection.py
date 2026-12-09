"""Sequential fixed 5+5+5 dual-seed development selection."""

import argparse
import hashlib
import json
import math
import shutil
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from models.laplacian_shot_multiscale_dual_graph import (
    ALPHA_VALUES,
    BETA_VALUES,
    ExclusiveRingMultiscaleDualGraph,
)
from tools.build_laplacian_multiscale_development_cache_v2 import (
    cache_manifest_hash,
)
from tools.build_laplacian_multiscale_graph_sidecar import (
    cache_snapshot,
    graph_sha256,
    load_development_coordinate_cache_v2,
)
from tools.run_paired_laplacian_shot_evaluation import (
    compute_episode_miou,
    current_commit,
    file_sha256,
    write_json,
)


BANK_IDENTITIES = ((0, 31001), (0, 31002), (1, 31001), (1, 31002))


def build_parser():
    parser = argparse.ArgumentParser()
    for fold, seed in BANK_IDENTITIES:
        parser.add_argument(
            "--cache_dir_s%d_seed%d" % (fold, seed),
            type=Path, required=True,
        )
        parser.add_argument(
            "--sidecar_dir_s%d_seed%d" % (fold, seed),
            type=Path, required=True,
        )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_sidecars(path, cache_manifest, records):
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "evaluation_role": "development",
        "cvfold": cache_manifest["cvfold"],
        "bank_seed": cache_manifest["bank_seed"],
        "parent_cache_manifest_sha256": cache_manifest["manifest_sha256"],
        "parent_episode_file_count": 750,
        "graph_scope": "per_query_cloud",
        "semantic_knn_candidate_count": 9,
        "geometry_knn_candidate_count": 9,
        "neighbors_after_self_removal": 8,
        "local_rank_slice": [0, 2],
        "middle_rank_slice": [2, 8],
        "normalized_xyz_used": False,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError("sidecar contract mismatch for %s" % key)
    if manifest.get("manifest_sha256") != cache_manifest_hash(manifest):
        raise RuntimeError("sidecar manifest SHA256 mismatch")
    files = sorted(path.glob("episode_*.pt"))
    if len(files) != len(records):
        raise RuntimeError("sidecar episode count mismatch")
    sidecars = []
    for index, (file_path, parent) in enumerate(zip(files, records)):
        value = _torch_load(file_path)
        tensors = [
            value["semantic_neighbor_rank8"],
            value["geometry_neighbor_rank8"],
            value["semantic_neighbor_distance_rank8"],
            value["geometry_neighbor_distance_rank8"],
        ]
        expected_hash = graph_sha256(
            parent["batch_sha256_v2"], index, tensors
        )
        if (
            value["episode_index"] != index
            or value["parent_batch_sha256_v2"] != parent["batch_sha256_v2"]
            or value["graph_sha256"] != expected_hash
        ):
            raise RuntimeError("sidecar episode parent/hash mismatch")
        sidecars.append(value)
    return manifest, sidecars


def load_bank(cache_dir, sidecar_dir, expected_fold, expected_seed):
    manifest, records = load_development_coordinate_cache_v2(cache_dir)
    if (
        manifest["cvfold"] != expected_fold
        or manifest["bank_seed"] != expected_seed
    ):
        raise RuntimeError("cache fold/bank_seed identity mismatch")
    side_manifest, sidecars = load_sidecars(
        sidecar_dir, manifest, records
    )
    return {
        "cache_path": cache_dir,
        "sidecar_path": sidecar_dir,
        "manifest": manifest,
        "records": records,
        "sidecar_manifest": side_manifest,
        "sidecars": sidecars,
    }


def validate_bank_set(banks):
    if len(banks) != 4:
        raise RuntimeError("selector requires exactly four fixed banks")
    identities = {
        (bank["manifest"]["cvfold"], bank["manifest"]["bank_seed"])
        for bank in banks
    }
    if identities != set(BANK_IDENTITIES):
        raise RuntimeError("four-bank identity gate failed")
    manifest_hashes = [
        bank["manifest"]["manifest_sha256"] for bank in banks
    ]
    if len(set(manifest_hashes)) != 4:
        raise RuntimeError("cache manifest hashes must be unique")
    for fold in (0, 1):
        same_fold = [
            bank["manifest"] for bank in banks
            if bank["manifest"]["cvfold"] == fold
        ]
        for key in (
            "checkpoint_sha256", "checkpoint_iteration", "base_classes",
            "novel_classes", "class_pairs", "tensor_schema",
        ):
            if same_fold[0][key] != same_fold[1][key]:
                raise RuntimeError("same-fold cache mismatch for %s" % key)
        if (
            same_fold[0]["source_episode_bank_manifest_sha256"]
            == same_fold[1]["source_episode_bank_manifest_sha256"]
        ):
            raise RuntimeError("dual seeds must use distinct source banks")


def episode_config_miou(record, sidecar, device, mode, alpha_s, alpha_g,
                        beta):
    started = time.perf_counter()
    logits = record["raw_logits"].to(device)
    target = record["query_y"].to(device)
    native_unary = -logits
    predictions = []
    converged = []
    iterations = 0
    finite = 1.0
    core = ExclusiveRingMultiscaleDualGraph()
    for cloud in range(logits.shape[0]):
        semantic = sidecar["semantic_neighbor_rank8"][cloud].to(device)
        geometry = sidecar["geometry_neighbor_rank8"][cloud].to(device)
        if mode == "semantic":
            result = core.semantic(native_unary[cloud], semantic, alpha_s)
        elif mode == "geometry":
            result = core.geometry(native_unary[cloud], geometry, alpha_g)
        else:
            result = core.dual(
                native_unary[cloud], semantic, geometry,
                alpha_s, alpha_g, beta,
            )
        predictions.append(result[1])
        converged.append(result[2]["converged"])
        iterations += result[2]["iteration_count"]
        finite = min(finite, result[2]["output_finite_ratio"])
    prediction = torch.stack(predictions)
    runtime = time.perf_counter() - started
    if finite != 1.0:
        raise RuntimeError("candidate produced non-finite output")
    return {
        "miou": compute_episode_miou(
            prediction, target, logits.shape[2]
        ),
        "converged": all(converged),
        "prediction": prediction,
        "iteration_count": iterations,
        "output_finite_ratio": finite,
        "runtime_seconds": runtime,
    }


def cell_macro_statistics(rows):
    if len(rows) != 3000:
        raise RuntimeError("each candidate must produce exactly 3000 rows")
    cells = {}
    for row in rows:
        key = (row["fold"], str(row["class_pair_id"]))
        cells.setdefault(key, []).append(row)
    if len(cells) != 30:
        raise RuntimeError("selection requires exactly 30 fold-pair cells")
    cell_rows = []
    for (fold, pair), values in sorted(cells.items()):
        if len(values) != 100:
            raise RuntimeError("each fold-pair cell must contain 100 episodes")
        seeds = Counter(row["bank_seed"] for row in values)
        if seeds != Counter({31001: 50, 31002: 50}):
            raise RuntimeError("each cell must contain 50 episodes per seed")
        if len({row["episode_seed"] for row in values}) != 100:
            raise RuntimeError("episode seeds must be unique within each cell")
        if len({row["class_pair_index"] for row in values}) != 1:
            raise RuntimeError("class_pair_index differs within one cell")
        deltas = [row["delta_miou"] for row in values]
        deviation = float(np.std(deltas, ddof=1))
        cell_rows.append({
            "fold": fold,
            "class_pair_id": pair,
            "class_pair_index": values[0]["class_pair_index"],
            "episode_count": 100,
            "bank_seeds": [31001, 31002],
            "mean_delta_miou": float(np.mean(deltas)),
            "median_delta_miou": float(np.median(deltas)),
            "sample_std": deviation,
            "standard_error": deviation / 10.0,
            "positive_episode_count": sum(value > 0 for value in deltas),
            "negative_episode_count": sum(value < 0 for value in deltas),
            "convergence_rate": float(np.mean([
                row["converged"] for row in values
            ])),
            "runtime_seconds_total": sum(
                row["runtime_seconds"] for row in values
            ),
            "runtime_seconds_mean": float(np.mean([
                row["runtime_seconds"] for row in values
            ])),
            "mean_iteration_count": float(np.mean([
                row["iteration_count"] for row in values
            ])),
            "output_finite_ratio": float(np.mean([
                row["output_finite_ratio"] for row in values
            ])),
        })
    cell_means = [row["mean_delta_miou"] for row in cell_rows]
    deviation = statistics.stdev(cell_means)
    return {
        "candidate_episode_count": len(rows),
        "cell_count": 30,
        "episodes_per_cell": 100,
        "macro_mean": statistics.mean(cell_means),
        "cell_sample_std": deviation,
        "cell_standard_error": deviation / math.sqrt(30),
        "cell_results": cell_rows,
    }


def selection_details(candidate_results, kind):
    best = max(candidate_results, key=lambda row: row["macro_mean"])
    threshold = best["macro_mean"] - best["cell_standard_error"]
    eligible = [
        row for row in candidate_results if row["macro_mean"] >= threshold
    ]
    if kind == "alpha":
        selected = max(eligible, key=lambda row: row["value"])
        reason = "one-SE; largest alpha"
    else:
        selected = min(
            eligible,
            key=lambda row: (
                abs(row["value"] - 0.5),
                0 if row["value"] == 0.5 else 1,
                -row["value"],
            ),
        )
        reason = "one-SE; nearest 0.5, exact 0.5, then larger beta"
    return {
        "raw_best_candidate": best["value"],
        "one_se_threshold": threshold,
        "eligible_candidates": [row["value"] for row in eligible],
        "selected_candidate": selected["value"],
        "tie_break_reason": reason,
    }


def select_alpha(candidate_results):
    details = selection_details(candidate_results, "alpha")
    return (
        details["selected_candidate"], details["one_se_threshold"],
        details["tie_break_reason"],
    )


def select_beta(candidate_results):
    details = selection_details(candidate_results, "beta")
    return (
        details["selected_candidate"], details["one_se_threshold"],
        details["tie_break_reason"],
    )


def evaluate_stage(banks, values, mode, alpha_s, alpha_g, beta, device):
    results = []
    local_cache = {}
    for value in values:
        rows = []
        for bank in banks:
            manifest = bank["manifest"]
            for record, sidecar in zip(bank["records"], bank["sidecars"]):
                if (
                    record["cvfold"] != manifest["cvfold"]
                    or record["bank_seed"] != manifest["bank_seed"]
                ):
                    raise RuntimeError("record fold/seed differs from manifest")
                kwargs = {
                    "alpha_s": value if mode == "semantic" else alpha_s,
                    "alpha_g": value if mode == "geometry" else alpha_g,
                    "beta": value if mode == "dual" else beta,
                }
                candidate = episode_config_miou(
                    record, sidecar, device, mode, **kwargs
                )
                local_key = (
                    record["cvfold"], record["bank_seed"],
                    record["episode_index"], mode,
                )
                if local_key not in local_cache:
                    local_cache[local_key] = episode_config_miou(
                        record, sidecar, device, mode, 1.0, 1.0, 0.5
                    )
                local = local_cache[local_key]
                rows.append({
                    "fold": record["cvfold"],
                    "bank_seed": record["bank_seed"],
                    "class_pair_index": record["class_pair_index"],
                    "class_pair_id": record["class_pair_id"],
                    "episode_seed": record["episode_seed"],
                    "episode_index_within_pair":
                        record["episode_index_within_pair"],
                    "global_episode_index": record["global_episode_index"],
                    "delta_miou": candidate["miou"] - local["miou"],
                    "converged": candidate["converged"],
                    "iteration_count": candidate["iteration_count"],
                    "output_finite_ratio":
                        candidate["output_finite_ratio"],
                    "runtime_seconds":
                        candidate["runtime_seconds"] + local["runtime_seconds"],
                })
        stats = cell_macro_statistics(rows)
        stats.update({"value": value, "rows": rows})
        results.append(stats)
    if len(results) != 5:
        raise RuntimeError("each stage must evaluate exactly five candidates")
    return results


def run(args):
    output = args.output_dir.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("selector output and staging must not exist")
    input_paths = []
    for fold, seed in BANK_IDENTITIES:
        cache_path = getattr(args, "cache_dir_s%d_seed%d" % (fold, seed))
        sidecar_path = getattr(args, "sidecar_dir_s%d_seed%d" % (fold, seed))
        input_paths.extend((cache_path, sidecar_path))
    for path in input_paths:
        resolved = path.resolve()
        if output == resolved or resolved in output.parents:
            raise RuntimeError("selector output must be outside all inputs")
    snapshots = {
        str(path.resolve()): cache_snapshot(path) for path in input_paths
    }
    banks = []
    for fold, seed in BANK_IDENTITIES:
        cache_path = getattr(args, "cache_dir_s%d_seed%d" % (fold, seed))
        sidecar_path = getattr(args, "sidecar_dir_s%d_seed%d" % (fold, seed))
        banks.append(load_bank(cache_path, sidecar_path, fold, seed))
    validate_bank_set(banks)
    staging.mkdir(parents=True)
    try:
        device = torch.device(args.device)
        stage_a = evaluate_stage(
            banks, ALPHA_VALUES, "semantic", 1.0, 1.0, 1.0, device
        )
        details_a = selection_details(stage_a, "alpha")
        alpha_s = details_a["selected_candidate"]
        stage_b = evaluate_stage(
            banks, ALPHA_VALUES, "geometry", alpha_s, 1.0, 0.0, device
        )
        details_b = selection_details(stage_b, "alpha")
        alpha_g = details_b["selected_candidate"]
        stage_c = evaluate_stage(
            banks, BETA_VALUES, "dual", alpha_s, alpha_g, 0.5, device
        )
        details_c = selection_details(stage_c, "beta")
        beta = details_c["selected_candidate"]
        cache_paths = [bank["cache_path"] for bank in banks]
        sidecar_paths = [bank["sidecar_path"] for bank in banks]
        config = {
            "selected_alpha_s": alpha_s,
            "selected_alpha_g": alpha_g,
            "selected_beta": beta,
            "alpha_candidate_set": list(ALPHA_VALUES),
            "beta_candidate_set": list(BETA_VALUES),
            "stage_count": 3,
            "total_candidate_count": 15,
            "total_episode_count": 3000,
            "fold_pair_cell_count": 30,
            "episodes_per_cell": 100,
            "development_seeds": [31001, 31002],
            "selection_rule": "30 dual-seed cells with fixed one-SE ties",
            "one_se_thresholds": [
                details_a["one_se_threshold"],
                details_b["one_se_threshold"],
                details_c["one_se_threshold"],
            ],
            "tie_break_reasons": [
                details_a["tie_break_reason"],
                details_b["tie_break_reason"],
                details_c["tie_break_reason"],
            ],
            "raw_best_candidates": [
                details_a["raw_best_candidate"],
                details_b["raw_best_candidate"],
                details_c["raw_best_candidate"],
            ],
            "eligible_candidates": [
                details_a["eligible_candidates"],
                details_b["eligible_candidates"],
                details_c["eligible_candidates"],
            ],
            "development_cache_paths":
                [str(path.resolve()) for path in cache_paths],
            "development_cache_manifest_sha256": [
                bank["manifest"]["manifest_sha256"] for bank in banks
            ],
            "development_cache_manifest_file_sha256": [
                file_sha256(path / "manifest.json") for path in cache_paths
            ],
            "sidecar_paths":
                [str(path.resolve()) for path in sidecar_paths],
            "sidecar_manifest_sha256": [
                bank["sidecar_manifest"]["manifest_sha256"] for bank in banks
            ],
            "sidecar_manifest_file_sha256": [
                file_sha256(path / "manifest.json") for path in sidecar_paths
            ],
            "fold_checkpoint_sha256": {
                str(fold): next(
                    bank["manifest"]["checkpoint_sha256"] for bank in banks
                    if bank["manifest"]["cvfold"] == fold
                ) for fold in (0, 1)
            },
            "fold_checkpoint_iteration": {
                str(fold): next(
                    bank["manifest"]["checkpoint_iteration"] for bank in banks
                    if bank["manifest"]["cvfold"] == fold
                ) for fold in (0, 1)
            },
            "code_commit": current_commit(),
            "selection_timestamp": datetime.utcnow().isoformat() + "Z",
            "candidate_results": {
                "stage_a": stage_a, "stage_b": stage_b, "stage_c": stage_c,
            },
        }
        config["frozen_config_sha256"] = hashlib.sha256(
            json.dumps(config, sort_keys=True).encode("utf-8")
        ).hexdigest()
        write_json(staging / "frozen_multiscale_config.json", config)
        for path in input_paths:
            if cache_snapshot(path) != snapshots[str(path.resolve())]:
                raise RuntimeError("selector input changed")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
