"""Three-stage dual-seed development selection for support anchor messages."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np


BANK_IDENTITIES = ((0, 31001), (0, 31002), (1, 31001), (1, 31002))
ANCHOR_COUNT_CANDIDATES = (8, 16, 32, 64)
TOP_K_CANDIDATES = (1, 2, 4, 8)
STRENGTH_CANDIDATES = (0.125, 0.25, 0.5, 0.75, 1.0)
FROZEN_MULTISCALE_SHA256 = (
    "c07a13f41e0549b0502a2f0ac386e465563ee0767ba8abe041864ec8d85bf4fd"
)
FROZEN_MULTISCALE = {
    "selected_alpha_s": 0.0, "selected_alpha_g": 0.25,
    "selected_beta": 0.5, "development_seeds": [31001, 31002],
    "total_episode_count": 3000, "fold_pair_cell_count": 30,
    "episodes_per_cell": 100,
}
BRANCHES = ("A", "DF", "AO", "AS", "DFA", "DFS")
ENDPOINTS = {
    "DFA_minus_DF": ("DFA", "DF"),
    "AO_minus_A": ("AO", "A"),
    "DFA_minus_A": ("DFA", "A"),
    "DFA_minus_AO": ("DFA", "AO"),
    "DFA_minus_DFS": ("DFA", "DFS"),
    "AO_minus_AS": ("AO", "AS"),
    "DFS_minus_DF": ("DFS", "DF"),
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
        parser.add_argument(
            "--support_anchor_sidecar_%s" % suffix,
            type=Path, required=True,
        )
    parser.add_argument("--frozen_multiscale_config", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def stable_hash(value, key="content_sha256"):
    clean = dict(value)
    clean.pop(key, None)
    return hashlib.sha256(canonical_bytes(clean)).hexdigest()


def add_hash(value, key="content_sha256"):
    value[key] = stable_hash(value, key)
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(path):
    path = Path(path)
    if path.is_file():
        stat = path.stat()
        return {path.name: (stat.st_size, stat.st_mtime_ns, file_sha256(path))}
    return {
        item.relative_to(path).as_posix(): (
            item.stat().st_size, item.stat().st_mtime_ns
        )
        for item in sorted(value for value in path.rglob("*") if value.is_file())
    }


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_frozen_multiscale(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    stored = config.get("frozen_config_sha256")
    unhashed = dict(config)
    unhashed.pop("frozen_config_sha256", None)
    actual = hashlib.sha256(
        json.dumps(unhashed, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if stored != actual or stored != FROZEN_MULTISCALE_SHA256:
        raise RuntimeError("frozen multiscale config SHA256 mismatch")
    for key, value in FROZEN_MULTISCALE.items():
        if config.get(key) != value:
            raise RuntimeError("frozen multiscale mismatch for %s" % key)
    return config


def argument_path(args, prefix, fold, seed):
    return getattr(args, "%s_s%d_seed%d" % (prefix, fold, seed))


def load_bank(cache_v3_dir, graph_dir, anchor_dir, fold, seed):
    from tools.build_laplacian_multiscale_graph_sidecar import (
        load_development_coordinate_cache_v2,
    )
    from tools.run_laplacian_multiscale_dev_selection import load_sidecars
    from tools.validate_laplacian_support_anchor_sidecar import (
        validate_sidecar,
    )
    from tools.validate_laplacian_support_development_cache_v3 import (
        validate_cache_v3,
    )
    validate_cache_v3(cache_v3_dir)
    validate_sidecar(cache_v3_dir, anchor_dir)
    manifest = json.loads(
        (cache_v3_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        manifest["cvfold"] != fold or manifest["bank_seed"] != seed
        or manifest["evaluation_role"] != "development"
        or manifest["episode_count"] != 750
    ):
        raise RuntimeError("cache v3 fold/seed/role mismatch")
    parent_v2 = Path(manifest["parent_cache_v2_path"])
    parent_manifest, parent_records = load_development_coordinate_cache_v2(
        parent_v2
    )
    if parent_manifest["manifest_sha256"] != manifest[
            "parent_cache_manifest_sha256"]:
        raise RuntimeError("cache v3 parent v2 manifest mismatch")
    graph_manifest, graphs = load_sidecars(
        graph_dir, parent_manifest, parent_records
    )
    records = [
        torch_load(cache_v3_dir / ("episode_%06d.pt" % index))
        for index in range(750)
    ]
    anchors = [
        torch_load(anchor_dir / ("episode_%06d.pt" % index))
        for index in range(750)
    ]
    for index, (record, graph, anchor) in enumerate(
            zip(records, graphs, anchors)):
        if (
            record["episode_index"] != index
            or graph["parent_batch_sha256_v2"]
            != record["parent_batch_sha256_v2"]
            or anchor["parent_batch_sha256_v3"] != record["batch_sha256_v3"]
        ):
            raise RuntimeError("bank episode parent identity mismatch")
    return {
        "identity": (fold, seed), "manifest": manifest,
        "graph_manifest": graph_manifest,
        "anchor_manifest": json.loads(
            (anchor_dir / "manifest.json").read_text(encoding="utf-8")
        ),
        "records": records, "graphs": graphs, "anchors": anchors,
        "paths": {
            "cache_v3": str(cache_v3_dir.resolve()),
            "multiscale_graph_sidecar": str(graph_dir.resolve()),
            "support_anchor_sidecar": str(anchor_dir.resolve()),
        },
    }


def validate_bank_set(banks):
    if {bank["identity"] for bank in banks} != set(BANK_IDENTITIES):
        raise RuntimeError("four fixed fold/seed banks are required")
    if sum(len(bank["records"]) for bank in banks) != 3000:
        raise RuntimeError("four banks must contain 3000 episodes")


def compute_miou(prediction, target, class_count):
    values = []
    for label in range(class_count):
        pred, truth = prediction == label, target == label
        union = int((pred | truth).sum())
        if union:
            values.append(float((pred & truth).sum()) / union)
    return float(np.mean(values)) if values else 0.0


def graph_prediction(logits, graph, static_message, strength, device):
    import torch
    from models.laplacian_shot_multiscale_dual_graph import (
        ExclusiveRingMultiscaleDualGraph,
    )
    started = time.perf_counter()
    core, predictions, converged = (
        ExclusiveRingMultiscaleDualGraph(), [], []
    )
    iterations, finite = 0, 1.0
    adjusted_logits = logits + strength * static_message
    for cloud in range(logits.shape[0]):
        result = core.dual(
            -adjusted_logits[cloud],
            graph["semantic_neighbor_rank8"][cloud].to(device),
            graph["geometry_neighbor_rank8"][cloud].to(device),
            0.0, 0.25, 0.5,
        )
        predictions.append(result[1])
        converged.append(result[2]["converged"])
        iterations += result[2]["iteration_count"]
        finite = min(finite, result[2]["output_finite_ratio"])
    return torch.stack(predictions), {
        "converged": all(converged), "iteration_count": iterations,
        "runtime_seconds": time.perf_counter() - started,
        "output_finite_ratio": finite,
    }


def candidate_episode(record, graph, anchor, config, device, df_cache=None):
    import torch
    from models.laplacian_support_anchor_message import support_anchor_message
    logits = record["raw_logits"].to(device)
    message = support_anchor_message(
        record["query_features"].to(device),
        anchor["anchor_features_normalized"].to(device),
        config["anchor_count"], config["top_k"],
    )
    if df_cache is None:
        df_prediction, df_stats = graph_prediction(
            logits, graph, torch.zeros_like(message), 0.0, device
        )
    else:
        df_prediction, df_stats = df_cache
    dfa_prediction, stats = graph_prediction(
        logits, graph, message, config["anchor_strength"], device
    )
    # Labels are accessed only after every prediction has been generated.
    target = record["query_y"].to(device)
    df_miou = compute_miou(df_prediction, target, logits.shape[2])
    dfa_miou = compute_miou(dfa_prediction, target, logits.shape[2])
    return dfa_miou - df_miou, (df_prediction, df_stats), stats


def cell_statistics(rows):
    if len(rows) != 3000:
        raise RuntimeError("candidate requires 3000 paired episodes")
    groups = {}
    for row in rows:
        groups.setdefault((row["fold"], row["class_pair_id"]), []).append(row)
    if len(groups) != 30:
        raise RuntimeError("candidate requires 30 fold-pair cells")
    cells = []
    for (fold, pair), values in sorted(groups.items()):
        if (
            len(values) != 100
            or Counter(row["bank_seed"] for row in values)
            != Counter({31001: 50, 31002: 50})
        ):
            raise RuntimeError("each cell requires 50 episodes per seed")
        deltas = np.asarray([row["delta_miou"] for row in values])
        cell = {
            "fold": fold, "class_pair_id": pair, "episode_count": 100,
            "mean_delta_miou": float(deltas.mean()),
        }
        if "runtime_seconds" in values[0]:
            cell.update({
                "convergence_rate": float(np.mean([
                    row["converged"] for row in values
                ])),
                "mean_iteration_count": float(np.mean([
                    row["iteration_count"] for row in values
                ])),
                "runtime_seconds_total": float(np.sum([
                    row["runtime_seconds"] for row in values
                ])),
                "output_finite_ratio": float(np.mean([
                    row["output_finite_ratio"] for row in values
                ])),
            })
        cells.append(cell)
    means = np.asarray([row["mean_delta_miou"] for row in cells])
    fold_means = {
        "S%d" % fold: float(np.mean([
            row["mean_delta_miou"] for row in cells if row["fold"] == fold
        ])) for fold in (0, 1)
    }
    result = {
        "episode_count": 3000, "cell_count": 30,
        "macro_mean": float(np.mean(list(fold_means.values()))),
        "cell_macro_mean": float(means.mean()),
        "cell_sample_std": float(means.std(ddof=1)),
        "cell_standard_error": float(means.std(ddof=1) / math.sqrt(30)),
        "fold_macro_mean": fold_means, "cell_results": cells,
    }
    if "runtime_seconds" in rows[0]:
        result["inference_statistics"] = {
            "convergence_rate": float(np.mean([
                row["converged"] for row in rows
            ])),
            "mean_iteration_count": float(np.mean([
                row["iteration_count"] for row in rows
            ])),
            "runtime_seconds_total": float(np.sum([
                row["runtime_seconds"] for row in rows
            ])),
            "runtime_seconds_mean": float(np.mean([
                row["runtime_seconds"] for row in rows
            ])),
            "output_finite_ratio": float(np.mean([
                row["output_finite_ratio"] for row in rows
            ])),
        }
    return result


def one_se_select(results, parameter):
    best = max(results, key=lambda row: row["macro_mean"])
    threshold = best["macro_mean"] - best["cell_standard_error"]
    eligible = [row for row in results if row["macro_mean"] >= threshold]
    selected = min(eligible, key=lambda row: row[parameter])
    return {
        "raw_best": best[parameter], "best_mean": best["macro_mean"],
        "best_SE": best["cell_standard_error"],
        "one_SE_threshold": threshold,
        "eligible_candidates": [row[parameter] for row in eligible],
        "selected_candidate": selected[parameter],
        "tie_break_reason": "one-SE; smallest %s" % parameter,
    }


def evaluate_candidate(banks, config, device, df_cache):
    rows = []
    for bank in banks:
        fold, seed = bank["identity"]
        for record, graph, anchor in zip(
                bank["records"], bank["graphs"], bank["anchors"]):
            key = (fold, seed, record["episode_index"])
            delta, baseline, stats = candidate_episode(
                record, graph, anchor, config, device, df_cache.get(key)
            )
            df_cache[key] = baseline
            rows.append({
                "fold": fold, "bank_seed": seed,
                "class_pair_id": str(record["class_pair_id"]),
                "class_pair_index": record["class_pair_index"],
                "episode_seed": record["episode_seed"],
                "delta_miou": delta, **stats,
            })
    result = cell_statistics(rows)
    result.update(config)
    return result


def run_controls(banks, config, device, df_cache):
    import torch
    from models.laplacian_support_anchor_message import (
        shuffled_anchor_message, support_anchor_message,
    )
    rows = []
    for bank in banks:
        fold, seed = bank["identity"]
        for record, graph, anchor in zip(
                bank["records"], bank["graphs"], bank["anchors"]):
            logits = record["raw_logits"].to(device)
            message = support_anchor_message(
                record["query_features"].to(device),
                anchor["anchor_features_normalized"].to(device),
                config["anchor_count"], config["top_k"],
            )
            shuffled = shuffled_anchor_message(message)
            predictions, stats = {}, {}
            started = time.perf_counter()
            native_probabilities = torch.softmax(logits, 2)
            predictions["A"] = native_probabilities.argmax(2)
            stats["A"] = {
                "converged": True, "iteration_count": 0,
                "runtime_seconds": time.perf_counter() - started,
                "output_finite_ratio": float(
                    native_probabilities.isfinite().float().mean().cpu()
                ),
            }
            predictions["DF"], stats["DF"] = df_cache[
                (fold, seed, record["episode_index"])
            ]
            for name, static, strength in (
                ("AO", message, config["anchor_strength"]),
                ("AS", shuffled, config["anchor_strength"]),
            ):
                started = time.perf_counter()
                probabilities = torch.softmax(logits + strength * static, 2)
                predictions[name] = probabilities.argmax(2)
                stats[name] = {
                    "converged": True, "iteration_count": 1,
                    "runtime_seconds": time.perf_counter() - started,
                    "output_finite_ratio":
                        float(probabilities.isfinite().float().mean().cpu()),
                }
            predictions["DFA"], stats["DFA"] = graph_prediction(
                logits, graph, message, config["anchor_strength"], device
            )
            predictions["DFS"], stats["DFS"] = graph_prediction(
                logits, graph, shuffled, config["anchor_strength"], device
            )
            zero_dfa, _ = graph_prediction(
                logits, graph, message, 0.0, device
            )
            zero_dfs, _ = graph_prediction(
                logits, graph, shuffled, 0.0, device
            )
            if (
                not torch.equal(zero_dfa, predictions["DF"])
                or not torch.equal(zero_dfs, predictions["DF"])
            ):
                raise RuntimeError("lambda=0 DFA/DFS identity failure")
            target = record["query_y"].to(device)
            metrics = {
                name: compute_miou(predictions[name], target, logits.shape[2])
                for name in BRANCHES
            }
            endpoints = {
                name: metrics[left] - metrics[right]
                for name, (left, right) in ENDPOINTS.items()
            }
            rows.append(add_hash({
                "fold": fold, "bank_seed": seed,
                "episode_index": record["episode_index"],
                "class_pair_id": str(record["class_pair_id"]),
                "class_pair_index": record["class_pair_index"],
                "episode_seed": record["episode_seed"],
                "branch_miou": metrics, "endpoint_delta": endpoints,
                "statistics": stats,
                "lambda_zero_identity": True,
            }, "row_sha256"))
    return rows


def endpoint_summary(rows, endpoint):
    copied = [{
        "fold": row["fold"], "bank_seed": row["bank_seed"],
        "class_pair_id": row["class_pair_id"],
        "class_pair_index": row["class_pair_index"],
        "episode_seed": row["episode_seed"],
        "delta_miou": row["endpoint_delta"][endpoint],
    } for row in rows]
    return cell_statistics(copied)


def branch_inference_summary(rows):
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
    output = args.output_dir.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("final output and staging must not exist")
    input_paths = [args.frozen_multiscale_config]
    bank_paths = []
    for fold, seed in BANK_IDENTITIES:
        cache = argument_path(args, "cache_v3", fold, seed)
        graph = argument_path(args, "multiscale_graph_sidecar", fold, seed)
        anchor = argument_path(args, "support_anchor_sidecar", fold, seed)
        input_paths.extend((cache, graph, anchor))
        bank_paths.append((fold, seed, cache, graph, anchor))
    before = {str(path.resolve()): snapshot(path) for path in input_paths}
    banks = []
    for fold, seed, cache, graph, anchor in bank_paths:
        banks.append(load_bank(cache, graph, anchor, fold, seed))
    validate_bank_set(banks)
    frozen = load_frozen_multiscale(args.frozen_multiscale_config)
    staging.mkdir(parents=True)
    try:
        device, df_cache = torch.device(args.device), {}
        stage_a = [
            evaluate_candidate(banks, {
                "anchor_count": value, "top_k": 1,
                "anchor_strength": 0.5,
            }, device, df_cache) for value in ANCHOR_COUNT_CANDIDATES
        ]
        choice_a = one_se_select(stage_a, "anchor_count")
        stage_b = [
            evaluate_candidate(banks, {
                "anchor_count": choice_a["selected_candidate"],
                "top_k": value, "anchor_strength": 0.5,
            }, device, df_cache) for value in TOP_K_CANDIDATES
            if value <= choice_a["selected_candidate"]
        ]
        choice_b = one_se_select(stage_b, "top_k")
        stage_c = [
            evaluate_candidate(banks, {
                "anchor_count": choice_a["selected_candidate"],
                "top_k": choice_b["selected_candidate"],
                "anchor_strength": value,
            }, device, df_cache) for value in STRENGTH_CANDIDATES
        ]
        choice_c = one_se_select(stage_c, "anchor_strength")
        selected = {
            "anchor_count": choice_a["selected_candidate"],
            "top_k": choice_b["selected_candidate"],
            "anchor_strength": choice_c["selected_candidate"],
        }
        rows = run_controls(banks, selected, device, df_cache)
        endpoints = {
            name: endpoint_summary(rows, name) for name in ENDPOINTS
        }
        primary, label = (
            endpoints["DFA_minus_DF"], endpoints["DFA_minus_DFS"]
        )
        finite = min(
            detail["output_finite_ratio"]
            for row in rows for detail in row["statistics"].values()
        )
        flags = {
            "primary_positive": primary["macro_mean"] > 0,
            "s0_direction_positive":
                primary["fold_macro_mean"]["S0"] > 0,
            "s1_direction_positive":
                primary["fold_macro_mean"]["S1"] > 0,
            "label_control_positive": label["macro_mean"] > 0,
        }
        flags["fold_direction_consistent"] = (
            flags["s0_direction_positive"] and flags["s1_direction_positive"]
        )
        flags["lambda_zero_identity_all_pass"] = all(
            row["lambda_zero_identity"] for row in rows
        )
        after = {str(path.resolve()): snapshot(path) for path in input_paths}
        unchanged = before == after
        flags["proceed_to_confirmatory"] = (
            flags["primary_positive"] and flags["fold_direction_consistent"]
            and flags["label_control_positive"]
            and flags["lambda_zero_identity_all_pass"]
            and finite == 1.0 and unchanged
        )
        bank_metadata = [{
            "identity": list(bank["identity"]), "paths": bank["paths"],
            "cache_v3_manifest_sha256": bank["manifest"]["manifest_sha256"],
            "graph_manifest_sha256":
                bank["graph_manifest"]["manifest_sha256"],
            "anchor_manifest_sha256":
                bank["anchor_manifest"]["manifest_sha256"],
        } for bank in banks]
        frozen_output = add_hash({
            "selected_anchor_count": selected["anchor_count"],
            "selected_top_k": selected["top_k"],
            "selected_anchor_strength": selected["anchor_strength"],
            "selected_alpha_s": frozen["selected_alpha_s"],
            "selected_alpha_g": frozen["selected_alpha_g"],
            "selected_beta": frozen["selected_beta"],
            "candidate_count": 13,
            "candidate_results": {
                "stage_a": stage_a, "stage_b": stage_b, "stage_c": stage_c,
            },
            "one_se": {
                "stage_a": choice_a, "stage_b": choice_b, "stage_c": choice_c,
            },
            "inputs": bank_metadata,
            "frozen_multiscale_config_path":
                str(args.frozen_multiscale_config.resolve()),
            "frozen_multiscale_config_sha256": FROZEN_MULTISCALE_SHA256,
            "code_commit": current_commit(),
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        }, "frozen_config_sha256")
        controls = add_hash({
            "branches": list(BRANCHES), "endpoints": endpoints,
            "success_flags": flags, "output_finite_ratio": finite,
            "branch_inference_statistics": branch_inference_summary(rows),
        })
        cells = add_hash({
            "cell_count": 30,
            "primary_cells": primary["cell_results"],
            "endpoint_cells": {
                name: value["cell_results"] for name, value in endpoints.items()
            },
        })
        metadata = add_hash({
            "evaluation_role": "development",
            "input_banks": bank_metadata,
            "input_unchanged": unchanged,
            "candidate_protocol": {"stage_counts": [4, 4, 5], "total": 13},
            "model_constructed": False, "checkpoint_loaded": False,
            "dataloader_used": False, "forward_used": False,
        })
        if not unchanged:
            raise RuntimeError("selector modified an input")
        write_json(staging / "frozen_support_anchor_config.json", frozen_output)
        write_json(staging / "selected_controls_summary.json", controls)
        write_json(staging / "selected_cell_results.json", cells)
        write_json(staging / "metadata.json", metadata)
        with (staging / "selected_episode_results.jsonl").open(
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
