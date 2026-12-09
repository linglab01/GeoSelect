"""Frozen gated-centroid support development V2 evaluation."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from models.laplacian_support_gated_centroid_message import CENTER_STRENGTH
from tools.run_laplacian_support_anchor_dev_selection import (
    BANK_IDENTITIES, add_hash, argument_path, canonical_bytes,
    cell_statistics, compute_miou, graph_prediction, load_frozen_multiscale,
    snapshot, stable_hash,
)


BRANCHES = ("A", "DF", "GCO", "GCS", "GCDFA", "GCDFS")
ENDPOINTS = {
    "GCDFA_minus_DF": ("GCDFA", "DF"),
    "GCDFA_minus_GCDFS": ("GCDFA", "GCDFS"),
    "GCO_minus_A": ("GCO", "A"),
    "GCO_minus_GCS": ("GCO", "GCS"),
    "GCDFA_minus_A": ("GCDFA", "A"),
    "GCDFA_minus_GCO": ("GCDFA", "GCO"),
    "GCDFS_minus_DF": ("GCDFS", "DF"),
}


def build_parser():
    parser = argparse.ArgumentParser()
    for fold, seed in BANK_IDENTITIES:
        suffix = "s%d_seed%d" % (fold, seed)
        parser.add_argument("--cache_v3_%s" % suffix, type=Path, required=True)
        parser.add_argument(
            "--multiscale_graph_sidecar_%s" % suffix,
            type=Path, required=True,
        )
    parser.add_argument("--frozen_multiscale_config", type=Path, required=True)
    parser.add_argument("--alignment_audit_dir", type=Path, required=True)
    parser.add_argument("--v1_selected_result_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def validate_stable_json(path, hash_key="content_sha256"):
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get(hash_key) != stable_hash(value, hash_key):
        raise RuntimeError("stable JSON SHA256 mismatch: %s" % path.name)
    return value


def validate_alignment_audit(directory):
    summary = validate_stable_json(directory / "alignment_summary.json")
    cells = validate_stable_json(directory / "alignment_cell_results.json")
    metadata = validate_stable_json(directory / "metadata.json")
    episode_path = directory / "alignment_episode_results.jsonl"
    episode_count = sum(1 for line in episode_path.open(
        "r", encoding="utf-8"
    ) if line.strip())
    flags = summary["v2_gate"]
    required = (
        "alignment_supports_v2", "selected_better_than_fps8",
        "selected_label_control_positive",
        "selected_overall_better_than_chance",
        "selected_s0_better_than_chance",
        "selected_s1_better_than_chance",
    )
    if (
        summary["center_one_se_selection"]["selected_center_method"]
        != "centroid"
        or not all(flags.get(name) is True for name in required)
        or episode_count != 3000
        or cells.get("cell_count") != 30
        or metadata.get("evaluation_role") != "development"
        or metadata.get("input_unchanged") is not True
        or metadata.get("model_constructed") is not False
        or metadata.get("checkpoint_loaded") is not False
        or metadata.get("dataloader_used") is not False
    ):
        raise RuntimeError("alignment audit V2 gate failed")
    return summary


def validate_v1(directory):
    frozen = validate_stable_json(
        directory / "frozen_support_anchor_config.json",
        "frozen_config_sha256",
    )
    controls = validate_stable_json(
        directory / "selected_controls_summary.json"
    )
    episode_path = directory / "selected_episode_results.jsonl"
    rows = [
        json.loads(line) for line in episode_path.open("r", encoding="utf-8")
        if line.strip()
    ]
    if (
        frozen.get("selected_anchor_strength") != CENTER_STRENGTH
        or controls["success_flags"].get("proceed_to_confirmatory") is not False
        or len(rows) != 3000
    ):
        raise RuntimeError("V1 read-only comparison protocol mismatch")
    return {
        (row["fold"], row["bank_seed"], row["episode_index"]):
            row["branch_miou"]["DFA"]
        for row in rows
    }


def load_bank_v2(cache_dir, graph_dir, fold, seed):
    from tools.build_laplacian_multiscale_graph_sidecar import (
        load_development_coordinate_cache_v2,
    )
    from tools.run_laplacian_multiscale_dev_selection import load_sidecars
    from tools.validate_laplacian_support_development_cache_v3 import (
        validate_cache_v3,
    )
    validate_cache_v3(cache_dir)
    manifest = json.loads(
        (cache_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        manifest["evaluation_role"] != "development"
        or manifest["cvfold"] != fold or manifest["bank_seed"] != seed
        or manifest["episode_count"] != 750
    ):
        raise RuntimeError("V2 bank fold/seed/role mismatch")
    parent_dir = Path(manifest["parent_cache_v2_path"])
    parent_manifest, parents = load_development_coordinate_cache_v2(parent_dir)
    if parent_manifest["manifest_sha256"] != manifest[
            "parent_cache_manifest_sha256"]:
        raise RuntimeError("Cache V3 parent v2 manifest mismatch")
    graph_manifest, graphs = load_sidecars(graph_dir, parent_manifest, parents)
    records = [
        torch_load(cache_dir / ("episode_%06d.pt" % index))
        for index in range(750)
    ]
    for record, graph in zip(records, graphs):
        if graph["parent_batch_sha256_v2"] != record[
                "parent_batch_sha256_v2"]:
            raise RuntimeError("graph/Cache V3 parent batch mismatch")
    return {
        "identity": (fold, seed), "records": records, "graphs": graphs,
        "manifest": manifest, "graph_manifest": graph_manifest,
        "paths": {"cache_v3": str(cache_dir.resolve()),
                  "graph_sidecar": str(graph_dir.resolve())},
    }


def simple_branch(logits, static_message, strength):
    import torch
    started = time.perf_counter()
    probabilities = torch.softmax(logits + strength * static_message, dim=2)
    return probabilities.argmax(2), {
        "converged": True, "iteration_count": 1,
        "runtime_seconds": time.perf_counter() - started,
        "output_finite_ratio":
            float(probabilities.isfinite().float().mean().cpu()),
    }


def endpoint_statistics(rows, endpoint):
    values = []
    for row in rows:
        values.append({
            "fold": row["fold"], "bank_seed": row["bank_seed"],
            "class_pair_id": row["class_pair_id"],
            "class_pair_index": row["class_pair_index"],
            "episode_seed": row["episode_seed"],
            "delta_miou": row["endpoint_delta"][endpoint],
        })
    return cell_statistics(values)


def branch_statistics(rows, branch):
    values = []
    for row in rows:
        values.append({
            "fold": row["fold"], "bank_seed": row["bank_seed"],
            "class_pair_id": row["class_pair_id"],
            "class_pair_index": row["class_pair_index"],
            "episode_seed": row["episode_seed"],
            "delta_miou": row["branch_miou"][branch],
        })
    return cell_statistics(values)


def v2_branch_inference_summary(rows):
    result = {}
    for branch in BRANCHES:
        details = [row["statistics"][branch] for row in rows]
        result[branch] = {
            "convergence_rate": float(np.mean([
                value["converged"] for value in details
            ])),
            "mean_iteration_count": float(np.mean([
                value["iteration_count"] for value in details
            ])),
            "runtime_seconds_total": float(np.sum([
                value["runtime_seconds"] for value in details
            ])),
            "runtime_seconds_mean": float(np.mean([
                value["runtime_seconds"] for value in details
            ])),
            "output_finite_ratio": float(np.mean([
                value["output_finite_ratio"] for value in details
            ])),
        }
    return result


def current_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run(args):
    import torch
    from models.laplacian_support_gated_centroid_message import (
        centroid_message, gate_centroid_message, shuffled_gated_message,
        support_centroids,
    )
    output = args.output_dir.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("final output and staging must not exist")
    paths = [
        args.frozen_multiscale_config, args.alignment_audit_dir,
        args.v1_selected_result_dir,
    ]
    triples = []
    for fold, seed in BANK_IDENTITIES:
        cache = argument_path(args, "cache_v3", fold, seed)
        graph = argument_path(args, "multiscale_graph_sidecar", fold, seed)
        paths.extend((cache, graph))
        triples.append((fold, seed, cache, graph))
    before = {str(path.resolve()): snapshot(path) for path in paths}
    frozen = load_frozen_multiscale(args.frozen_multiscale_config)
    alignment = validate_alignment_audit(args.alignment_audit_dir)
    v1_miou = validate_v1(args.v1_selected_result_dir)
    banks = [
        load_bank_v2(cache, graph, fold, seed)
        for fold, seed, cache, graph in triples
    ]
    if sum(len(bank["records"]) for bank in banks) != 3000:
        raise RuntimeError("V2 requires 3000 development episodes")
    staging.mkdir(parents=True)
    try:
        device, rows = torch.device(args.device), []
        for bank in banks:
            fold, seed = bank["identity"]
            for record, graph in zip(bank["records"], bank["graphs"]):
                logits = record["raw_logits"].to(device)
                zero = torch.zeros_like(logits)
                predictions, statistics = {}, {}
                predictions["A"], statistics["A"] = simple_branch(
                    logits, zero, 0.0
                )
                predictions["DF"], statistics["DF"] = graph_prediction(
                    logits, graph, zero, 0.0, device
                )
                centroids = support_centroids(
                    record["support_features"],
                    record["support_episode_labels"],
                )
                center = centroid_message(
                    record["query_features"].to(device), centroids
                )
                gated, foreground_gate = gate_centroid_message(
                    center, predictions["DF"]
                )
                shuffled = shuffled_gated_message(gated)
                predictions["GCO"], statistics["GCO"] = simple_branch(
                    logits, gated, CENTER_STRENGTH
                )
                predictions["GCS"], statistics["GCS"] = simple_branch(
                    logits, shuffled, CENTER_STRENGTH
                )
                predictions["GCDFA"], statistics["GCDFA"] = graph_prediction(
                    logits, graph, gated, CENTER_STRENGTH, device
                )
                predictions["GCDFS"], statistics["GCDFS"] = graph_prediction(
                    logits, graph, shuffled, CENTER_STRENGTH, device
                )
                zero_gated, _ = graph_prediction(
                    logits, graph, gated, 0.0, device
                )
                zero_shuffled, _ = graph_prediction(
                    logits, graph, shuffled, 0.0, device
                )
                identity = (
                    torch.equal(zero_gated, predictions["DF"])
                    and torch.equal(zero_shuffled, predictions["DF"])
                )
                if not identity:
                    raise RuntimeError("lambda=0 GCDFA/GCDFS identity failure")
                # Labels are touched after all messages/predictions/gate exist.
                target = record["query_y"].to(device)
                metrics = {
                    name: compute_miou(
                        predictions[name], target, logits.shape[2]
                    ) for name in BRANCHES
                }
                endpoints = {
                    name: metrics[left] - metrics[right]
                    for name, (left, right) in ENDPOINTS.items()
                }
                key = (fold, seed, record["episode_index"])
                endpoints["GCDFA_minus_V1_DFA"] = (
                    metrics["GCDFA"] - v1_miou[key]
                )
                rows.append(add_hash({
                    "fold": fold, "bank_seed": seed,
                    "episode_index": record["episode_index"],
                    "class_pair_id": str(record["class_pair_id"]),
                    "class_pair_index": record["class_pair_index"],
                    "episode_seed": record["episode_seed"],
                    "branch_miou": metrics, "endpoint_delta": endpoints,
                    "foreground_gate_ratio":
                        float(foreground_gate.float().mean().cpu()),
                    "lambda_zero_identity": identity,
                    "statistics": statistics,
                }, "row_sha256"))
        endpoint_names = tuple(ENDPOINTS) + ("GCDFA_minus_V1_DFA",)
        endpoints = {
            name: endpoint_statistics(rows, name) for name in endpoint_names
        }
        branches = {
            name: branch_statistics(rows, name) for name in BRANCHES
        }
        primary = endpoints["GCDFA_minus_DF"]
        control = endpoints["GCDFA_minus_GCDFS"]
        finite = min(
            value["output_finite_ratio"]
            for row in rows for value in row["statistics"].values()
        )
        flags = {
            "primary_positive": primary["macro_mean"] > 0,
            "s0_direction_positive":
                primary["fold_macro_mean"]["S0"] > 0,
            "s1_direction_positive":
                primary["fold_macro_mean"]["S1"] > 0,
            "label_control_positive": control["macro_mean"] > 0,
            "label_control_s0_positive":
                control["fold_macro_mean"]["S0"] > 0,
            "label_control_s1_positive":
                control["fold_macro_mean"]["S1"] > 0,
            "lambda_zero_identity_all_pass":
                all(row["lambda_zero_identity"] for row in rows),
        }
        flags["fold_direction_consistent"] = (
            flags["s0_direction_positive"] and flags["s1_direction_positive"]
        )
        after = {str(path.resolve()): snapshot(path) for path in paths}
        unchanged = before == after
        flags["proceed_to_new_confirmatory"] = (
            all(flags.values()) and finite == 1.0 and unchanged
        )
        inputs = [{
            "identity": list(bank["identity"]), "paths": bank["paths"],
            "cache_v3_manifest_sha256": bank["manifest"]["manifest_sha256"],
            "graph_manifest_sha256":
                bank["graph_manifest"]["manifest_sha256"],
        } for bank in banks]
        summary = add_hash({
            "centroid_protocol":
                "normalize points, mean foreground, renormalize",
            "df_gate_protocol": "DF_prediction != 0",
            "center_strength": CENTER_STRENGTH,
            "frozen_multiscale": {
                "alpha_s": frozen["selected_alpha_s"],
                "alpha_g": frozen["selected_alpha_g"],
                "beta": frozen["selected_beta"],
            },
            "branch_miou": branches, "endpoints": endpoints,
            "development_gate": flags, "output_finite_ratio": finite,
            "branch_inference_statistics":
                v2_branch_inference_summary(rows),
            "alignment_audit_path": str(args.alignment_audit_dir.resolve()),
            "alignment_audit_summary_sha256":
                alignment["content_sha256"],
            "v1_result_path": str(args.v1_selected_result_dir.resolve()),
            "v1_result_file_sha256": {
                name: file_sha256(args.v1_selected_result_dir / name)
                for name in (
                    "frozen_support_anchor_config.json",
                    "selected_controls_summary.json",
                    "selected_episode_results.jsonl",
                )
            },
            "input_banks": inputs, "code_commit": current_commit(),
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        })
        cells = add_hash({
            "cell_count": 30,
            "endpoint_cells": {
                name: value["cell_results"] for name, value in endpoints.items()
            },
            "branch_cells": {
                name: value["cell_results"] for name, value in branches.items()
            },
        })
        metadata = add_hash({
            "evaluation_role": "development", "episode_count": 3000,
            "input_unchanged": unchanged,
            "model_constructed": False, "checkpoint_loaded": False,
            "dataloader_used": False, "forward_used": False,
            "training_used": False,
        })
        if not unchanged:
            raise RuntimeError("V2 modified an input")
        write_json(staging / "gated_centroid_v2_summary.json", summary)
        write_json(staging / "gated_centroid_v2_cell_results.json", cells)
        write_json(staging / "metadata.json", metadata)
        with (staging / "gated_centroid_v2_episode_results.jsonl").open(
                "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(canonical_bytes(row).decode("utf-8") + "\n")
        os.replace(str(staging), str(output))
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
