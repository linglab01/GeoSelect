"""A/B/C evaluation and persistent cache for LaplacianShot core adaptation.

A is the unchanged TaylorSeg prediction, B is squared-Euclidean unary only,
and C adds the fixed LaplacianShot graph update.  This remains an
APP-conditioned core inference adaptation, not the complete official pipeline.
"""

import argparse
import ast
import hashlib
import json
import math
import random
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.laplacian_shot_refinement import (
    GRAPH_SCOPE,
    OFFICIAL_KNN,
    OFFICIAL_LAMBDA,
    OFFICIAL_MAX_ITER,
    LaplacianShotCoreRefinement,
    build_official_knn_affinity,
    laplacian_bound_update,
    pairwise_squared_euclidean,
)


CACHE_FORMAT_VERSION = 1
CACHE_KEYS = (
    "raw_logits",
    "query_features",
    "app_prototypes",
    "query_y",
    "sampled_classes",
    "episode_index",
    "batch_sha256",
)
IMPROVEMENT_FLAGS = (
    "use_dynamic_taylor",
    "use_semantic_residual",
    "use_query_refinement",
    "use_qge_bpa",
    "use_pap_sr",
    "use_dpa_rectification",
    "use_gct_query_enhancement",
    "use_pointmlp_gam",
    "use_point_transformer_local",
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint_fold", type=int, choices=(0, 1))
    parser.add_argument("--data_path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cvfold", type=int, default=0)
    parser.add_argument("--n_way", type=int, default=2)
    parser.add_argument("--k_shot", type=int, default=1)
    parser.add_argument("--n_queries", type=int, default=1)
    parser.add_argument("--n_test_episodes", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--control_mode",
        choices=("none", "baseline_vs_laplacian_disabled"),
        default="none",
    )
    parser.add_argument(
        "--cache_mode", choices=("none", "write", "read"), default="none"
    )
    parser.add_argument("--cache_dir", type=Path)
    parser.add_argument("--pc_npts", type=int, default=2048)
    parser.add_argument("--pc_attribs", default="xyzrgbXYZ")
    parser.add_argument("--way_pcratio", default="[0.05, 0.05]")
    parser.add_argument("--way_pcnum", default="[100, 100]")
    return parser


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_checkpoint(path):
    checkpoint = _torch_load(path)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("checkpoint must be a dictionary containing model")
    return checkpoint, checkpoint["model"]


def _value_fold(value):
    if isinstance(value, dict):
        for key in ("cvfold", "fold", "checkpoint_fold"):
            if key in value:
                return int(value[key])
    for key in ("cvfold", "fold", "checkpoint_fold"):
        if hasattr(value, key):
            return int(getattr(value, key))
    return None


def resolve_checkpoint_fold(checkpoint, explicit_fold, evaluation_fold):
    candidates = [
        _value_fold(checkpoint),
        _value_fold(checkpoint.get("args")) if isinstance(checkpoint, dict)
        else None,
        explicit_fold,
    ]
    known = [value for value in candidates if value is not None]
    if not known:
        raise RuntimeError(
            "checkpoint fold is unavailable; provide --checkpoint_fold"
        )
    if len(set(known)) != 1:
        raise RuntimeError("checkpoint fold metadata is internally inconsistent")
    if known[0] != evaluation_fold:
        raise RuntimeError(
            "checkpoint fold %d does not match evaluation fold %d"
            % (known[0], evaluation_fold)
        )
    return known[0]


def configure_model(model):
    for name in IMPROVEMENT_FLAGS:
        setattr(model, name, False)
    model.capture_laplacian_shot_inputs = True
    model.last_laplacian_shot_cache = None
    model.use_laplacian_shot = False
    model.eval()


def snapshot_state(model):
    return {
        "parameters": {
            name: value.detach().cpu().clone()
            for name, value in model.named_parameters()
        },
        "buffers": {
            name: value.detach().cpu().clone()
            for name, value in model.named_buffers()
        },
    }


def state_equal(before, after):
    return all(
        before[group].keys() == after[group].keys()
        and all(
            torch.equal(before[group][name], after[group][name])
            for name in before[group]
        )
        for group in ("parameters", "buffers")
    )


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def batch_sha256(data, sampled_classes):
    digest = hashlib.sha256()
    for tensor in data:
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    sampled = np.asarray(sampled_classes)
    digest.update(sampled.tobytes())
    return digest.hexdigest()


def compute_episode_miou(prediction, target, class_count):
    prediction = prediction.reshape(-1)
    target = target.reshape(-1)
    values = []
    for class_index in range(1, class_count):
        predicted = prediction == class_index
        actual = target == class_index
        intersection = (predicted & actual).sum().item()
        union = (predicted | actual).sum().item()
        values.append(intersection / (union + 0.001))
    return float(np.mean(values))


def _run_graph_with_shared_unary(features, unary, refiner):
    """Run C from the exact tensor already used by B."""
    indices = build_official_knn_affinity(features)
    assignment, iterations, converged, delta = laplacian_bound_update(
        unary, indices
    )
    refiner.graph_build_count += 1
    refiner.refinement_call_count += 1
    stats = {
        "iteration_count": iterations,
        "converged": converged,
        "final_convergence_delta": float(delta),
        "graph_edge_count": int(indices.numel()),
        "probability_sum_error_max": float(
            (assignment.sum(1) - 1.0).abs().max().cpu()
        ),
        "output_finite_ratio": float(
            assignment.isfinite().float().mean().cpu()
        ),
    }
    refiner.last_statistics = dict(stats)
    return assignment, assignment.argmax(1), stats


def evaluate_abc_tensors(
    raw_logits, query_features, app_prototypes, query_y,
    sampled_classes, episode_index, digest, refiner, enabled=True
):
    """Evaluate A/B/C from one immutable episode tensor set."""
    if raw_logits.ndim != 3 or query_features.ndim != 3:
        raise RuntimeError("raw logits and query features must be rank 3")
    if app_prototypes.ndim != 3 or query_y.ndim != 2:
        raise RuntimeError("APP prototypes/query_y ranks are invalid")
    bq, points, class_count = raw_logits.shape
    if query_features.shape[:2] != (bq, points):
        raise RuntimeError("query feature shape does not match raw logits")
    if app_prototypes.shape[:2] != (bq, class_count):
        raise RuntimeError("APP prototype shape does not match raw logits")
    if query_y.shape != (bq, points):
        raise RuntimeError("query_y shape does not match raw logits")
    calls_before = refiner.refinement_call_count
    graphs_before = refiner.graph_build_count
    baseline_prediction = raw_logits.argmax(2)
    unary_predictions = []
    laplacian_predictions = []
    rows = []
    unary_started = time.perf_counter()
    unary_tensors = [
        pairwise_squared_euclidean(
            query_features[index], app_prototypes[index]
        )
        for index in range(bq)
    ]
    unary_probabilities = [
        torch.softmax(-unary, dim=1) for unary in unary_tensors
    ]
    unary_predictions = [
        probability.argmax(1) for probability in unary_probabilities
    ]
    runtime_unary = time.perf_counter() - unary_started
    graph_started = time.perf_counter()
    if enabled:
        for index in range(bq):
            _, prediction, stats = _run_graph_with_shared_unary(
                query_features[index], unary_tensors[index], refiner
            )
            laplacian_predictions.append(prediction)
            rows.append(stats)
    else:
        unary_predictions = [
            baseline_prediction[index] for index in range(bq)
        ]
        laplacian_predictions = list(unary_predictions)
    runtime_graph = time.perf_counter() - graph_started
    unary_prediction = torch.stack(unary_predictions)
    laplacian_prediction = torch.stack(laplacian_predictions)
    baseline_miou = compute_episode_miou(
        baseline_prediction, query_y, class_count
    )
    unary_miou = compute_episode_miou(
        unary_prediction, query_y, class_count
    )
    laplacian_miou = compute_episode_miou(
        laplacian_prediction, query_y, class_count
    )
    baseline_accuracy = float(
        (baseline_prediction == query_y).float().mean().cpu()
    )
    unary_accuracy = float(
        (unary_prediction == query_y).float().mean().cpu()
    )
    laplacian_accuracy = float(
        (laplacian_prediction == query_y).float().mean().cpu()
    )
    metric_delta = unary_miou - baseline_miou
    graph_delta = laplacian_miou - unary_miou
    total_delta = laplacian_miou - baseline_miou
    identity_error = abs(total_delta - (metric_delta + graph_delta))
    if identity_error > 1e-12:
        raise RuntimeError("A/B/C contribution identity exceeded 1e-12")
    iterations = sum(row["iteration_count"] for row in rows)
    total_runtime = runtime_unary + runtime_graph
    return {
        "episode_index": int(episode_index),
        "sampled_classes": torch.as_tensor(
            sampled_classes
        ).reshape(-1).cpu().tolist(),
        "batch_sha256": str(digest),
        "baseline_miou": baseline_miou,
        "baseline_accuracy": baseline_accuracy,
        "unary_only_miou": unary_miou,
        "unary_only_accuracy": unary_accuracy,
        "laplacian_miou": laplacian_miou,
        "laplacian_accuracy": laplacian_accuracy,
        "metric_minus_baseline_miou": metric_delta,
        "graph_minus_metric_miou": graph_delta,
        "laplacian_minus_baseline_miou": total_delta,
        "contribution_identity_error": identity_error,
        "metric_minus_baseline_accuracy":
            unary_accuracy - baseline_accuracy,
        "graph_minus_metric_accuracy":
            laplacian_accuracy - unary_accuracy,
        "laplacian_minus_baseline_accuracy":
            laplacian_accuracy - baseline_accuracy,
        "unary_vs_baseline_change_ratio": float(
            (unary_prediction != baseline_prediction).float().mean().cpu()
        ),
        "laplacian_vs_unary_change_ratio": float(
            (laplacian_prediction != unary_prediction).float().mean().cpu()
        ),
        "laplacian_vs_baseline_change_ratio": float(
            (laplacian_prediction != baseline_prediction).float().mean().cpu()
        ),
        "prediction_change_ratio": float(
            (laplacian_prediction != baseline_prediction).float().mean().cpu()
        ),
        "query_cloud_count": bq,
        "points_per_query_cloud": points,
        "class_count": class_count,
        "refinement_call_delta":
            refiner.refinement_call_count - calls_before,
        "graph_build_delta": refiner.graph_build_count - graphs_before,
        "total_iteration_count": iterations,
        "mean_iteration_count": iterations / len(rows) if rows else 0.0,
        "convergence_count": sum(row["converged"] for row in rows),
        "probability_sum_error_max": (
            max(row["probability_sum_error_max"] for row in rows)
            if rows else 0.0
        ),
        "output_finite_ratio": (
            float(np.mean([row["output_finite_ratio"] for row in rows]))
            if rows else 1.0
        ),
        "runtime_unary_seconds": runtime_unary,
        "runtime_graph_seconds": runtime_graph,
        "runtime_total_seconds": total_runtime,
    }


def canonicalize_episode_record(
    cache, query_y, sampled_classes, episode_index, digest
):
    """Create the sole CPU truth consumed by cache write and cache replay."""
    record = {
        "raw_logits": cache["raw_logits"].detach().to(
            device="cpu", non_blocking=False
        ).contiguous(),
        "query_features": cache["query_features"].detach().to(
            device="cpu", non_blocking=False
        ).contiguous(),
        "app_prototypes": cache["app_prototypes"].detach().to(
            device="cpu", non_blocking=False
        ).contiguous(),
        "query_y": query_y.detach().to(
            device="cpu", non_blocking=False
        ).contiguous(),
        "sampled_classes": torch.as_tensor(sampled_classes).detach().to(
            device="cpu", non_blocking=False
        ).contiguous(),
        "episode_index": int(episode_index),
        "batch_sha256": str(digest),
    }
    return record


def make_cache_record(cache, query_y, sampled_classes, episode_index, digest):
    """Backward-compatible name for canonicalize_episode_record."""
    return canonicalize_episode_record(
        cache, query_y, sampled_classes, episode_index, digest
    )


def write_cache_episode(cache_dir, record):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / ("episode_%06d.pt" % record["episode_index"])
    torch.save(record, path)
    return path


def evaluate_cached_episode(record, device, refiner, enabled=True):
    """Restore one canonical CPU record and evaluate A/B/C on one path."""
    raw_logits = record["raw_logits"].to(
        device=device, non_blocking=False
    ).contiguous()
    query_features = record["query_features"].to(
        device=device, non_blocking=False
    ).contiguous()
    app_prototypes = record["app_prototypes"].to(
        device=device, non_blocking=False
    ).contiguous()
    query_y = record["query_y"].to(
        device=device, non_blocking=False
    ).contiguous()
    return evaluate_abc_tensors(
        raw_logits, query_features, app_prototypes, query_y,
        record["sampled_classes"], record["episode_index"],
        record["batch_sha256"], refiner, enabled=enabled,
    )


def evaluate_one_episode(
    model, refiner, data, sampled_classes, device, episode_index,
    enabled=True, cache_dir=None
):
    batch = [value.to(device) for value in data]
    digest = batch_sha256(data, sampled_classes)
    with torch.no_grad():
        raw_logits, loss = model(*batch, sampled_classes=sampled_classes)
    cache = getattr(model, "last_laplacian_shot_cache", None)
    if cache is None:
        raise RuntimeError("current forward did not produce capture cache")
    if cache["raw_logits"].data_ptr() != raw_logits.data_ptr():
        raise RuntimeError("cache does not belong to the current raw output")
    record = canonicalize_episode_record(
        cache, batch[3], sampled_classes, episode_index, digest
    )
    if cache_dir is not None:
        # Persist first, then replay metrics from this exact canonical object.
        write_cache_episode(cache_dir, record)
        row = evaluate_cached_episode(
            record, device, refiner, enabled=enabled
        )
    else:
        # cache_mode=none retains the ordinary online single-forward path.
        row = evaluate_abc_tensors(
            cache["raw_logits"], cache["query_features"],
            cache["app_prototypes"], batch[3], record["sampled_classes"],
            episode_index, digest, refiner, enabled=enabled,
        )
    row["baseline_loss"] = float(loss.detach().cpu())
    model.last_laplacian_shot_cache = None
    return row


def _delta_summary(rows, key, prefix):
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    count = len(values)
    standard_deviation = float(values.std(ddof=1)) if count > 1 else 0.0
    half_width = 1.96 * standard_deviation / math.sqrt(count)
    mean = float(values.mean())
    return {
        prefix + "_mean_delta_miou": mean,
        prefix + "_median_delta_miou": float(np.median(values)),
        prefix + "_std_delta_miou": standard_deviation,
        prefix + "_ci95_low_miou": mean - half_width,
        prefix + "_ci95_high_miou": mean + half_width,
        prefix + "_positive_episode_count": int((values > 0).sum()),
        prefix + "_negative_episode_count": int((values < 0).sum()),
        prefix + "_zero_episode_count": int((values == 0).sum()),
        prefix + "_best_delta_miou": float(values.max()),
        prefix + "_worst_delta_miou": float(values.min()),
    }


def primary_gain_source(metric_positive, graph_positive):
    if metric_positive and graph_positive:
        return "mixed"
    if metric_positive:
        return "metric"
    if graph_positive:
        return "graph"
    return "neither"


def summarize(rows, refiner, cache_mode="none", cache_dir=None):
    metric = _delta_summary(
        rows, "metric_minus_baseline_miou", "metric"
    )
    graph = _delta_summary(rows, "graph_minus_metric_miou", "graph")
    total = _delta_summary(
        rows, "laplacian_minus_baseline_miou", "total"
    )
    calls = sum(row["refinement_call_delta"] for row in rows)
    converged = sum(row["convergence_count"] for row in rows)
    iterations = sum(row["total_iteration_count"] for row in rows)
    result = {
        "episode_count": len(rows),
        "baseline_mean_miou": float(np.mean([
            row["baseline_miou"] for row in rows
        ])),
        "baseline_mean_accuracy": float(np.mean([
            row["baseline_accuracy"] for row in rows
        ])),
        "unary_only_mean_miou": float(np.mean([
            row["unary_only_miou"] for row in rows
        ])),
        "unary_only_mean_accuracy": float(np.mean([
            row["unary_only_accuracy"] for row in rows
        ])),
        "laplacian_mean_miou": float(np.mean([
            row["laplacian_miou"] for row in rows
        ])),
        "laplacian_mean_accuracy": float(np.mean([
            row["laplacian_accuracy"] for row in rows
        ])),
        "contribution_identity_error_max": max(
            row["contribution_identity_error"] for row in rows
        ),
        "mean_unary_vs_baseline_change_ratio": float(np.mean([
            row["unary_vs_baseline_change_ratio"] for row in rows
        ])),
        "mean_laplacian_vs_unary_change_ratio": float(np.mean([
            row["laplacian_vs_unary_change_ratio"] for row in rows
        ])),
        "mean_laplacian_vs_baseline_change_ratio": float(np.mean([
            row["laplacian_vs_baseline_change_ratio"] for row in rows
        ])),
        "mean_prediction_change_ratio": float(np.mean([
            row["prediction_change_ratio"] for row in rows
        ])),
        "total_refinement_calls": refiner.refinement_call_count,
        "total_graph_builds": refiner.graph_build_count,
        "convergence_rate": converged / calls if calls else 0.0,
        "mean_iteration_count": iterations / calls if calls else 0.0,
        "runtime_unary_seconds_total": sum(
            row["runtime_unary_seconds"] for row in rows
        ),
        "runtime_graph_seconds_total": sum(
            row["runtime_graph_seconds"] for row in rows
        ),
        "runtime_total_seconds": sum(
            row["runtime_total_seconds"] for row in rows
        ),
        "cache_mode": cache_mode,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "cache_episode_count": len(rows) if cache_mode in ("write", "read")
        else 0,
        "graph_scope": GRAPH_SCOPE,
        "official_lambda": OFFICIAL_LAMBDA,
        "official_knn": OFFICIAL_KNN,
        "official_max_iter": OFFICIAL_MAX_ITER,
        "protrec": False,
        "tune": False,
    }
    result.update(metric)
    result.update(graph)
    result.update(total)
    result.update({
        "mean_delta_miou": total["total_mean_delta_miou"],
        "median_delta_miou": total["total_median_delta_miou"],
        "positive_episode_count":
            total["total_positive_episode_count"],
        "negative_episode_count":
            total["total_negative_episode_count"],
        "zero_episode_count": total["total_zero_episode_count"],
        "best_delta_miou": total["total_best_delta_miou"],
        "worst_delta_miou": total["total_worst_delta_miou"],
    })
    metric_positive = metric["metric_ci95_low_miou"] > 0
    graph_positive = graph["graph_ci95_low_miou"] > 0
    result.update({
        "metric_contribution_significant_positive": metric_positive,
        "graph_contribution_significant_positive": graph_positive,
        "total_contribution_significant_positive":
            total["total_ci95_low_miou"] > 0,
        "primary_gain_source":
            primary_gain_source(metric_positive, graph_positive),
    })
    return result


def tensor_schema(record):
    semantics = {
        "raw_logits": "[query_cloud, point, class]",
        "query_features": "[query_cloud, point, feature]",
        "app_prototypes": "[query_cloud, class, feature]",
        "query_y": "[query_cloud, point]",
        "sampled_classes": "[foreground_class]",
    }
    return [
        {
            "name": name,
            "dtype": str(record[name].dtype),
            "expected_rank": record[name].ndim,
            "shape_semantics": semantics[name],
        }
        for name in semantics
    ]


def current_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_manifest(args, checkpoint_fold, checkpoint_hash, first_record):
    return {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "task": "LaplacianShot A/B/C Ablation for TaylorSeg",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_filename": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_fold": checkpoint_fold,
        "data_path": str(Path(args.data_path).resolve()),
        "cvfold": args.cvfold,
        "n_way": args.n_way,
        "k_shot": args.k_shot,
        "n_queries": args.n_queries,
        "n_test_episodes": args.n_test_episodes,
        "seed": args.seed,
        "pc_npts": args.pc_npts,
        "pc_attribs": args.pc_attribs,
        "graph_scope": GRAPH_SCOPE,
        "feature_dim": first_record["query_features"].shape[2],
        "class_count": first_record["raw_logits"].shape[2],
        "official_lambda": OFFICIAL_LAMBDA,
        "official_knn": OFFICIAL_KNN,
        "official_max_iter": OFFICIAL_MAX_ITER,
        "protrec": False,
        "tune": False,
        "episode_file_count": args.n_test_episodes,
        "created_by_commit": current_commit(),
        "tensor_schema": tensor_schema(first_record),
    }


def validate_manifest(manifest, args):
    required = {
        "cache_format_version", "task", "checkpoint_path",
        "checkpoint_filename", "checkpoint_sha256", "checkpoint_fold",
        "data_path", "cvfold", "n_way", "k_shot", "n_queries",
        "n_test_episodes", "seed", "pc_npts", "pc_attribs",
        "graph_scope", "feature_dim", "class_count",
        "official_lambda", "official_knn", "official_max_iter",
        "protrec", "tune", "episode_file_count", "created_by_commit",
        "tensor_schema",
    }
    missing = sorted(required - set(manifest))
    if missing:
        raise RuntimeError("cache manifest missing fields: %s" % missing)
    expected = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "cvfold": args.cvfold,
        "n_way": args.n_way,
        "k_shot": args.k_shot,
        "n_queries": args.n_queries,
        "n_test_episodes": args.n_test_episodes,
        "seed": args.seed,
        "pc_npts": args.pc_npts,
        "pc_attribs": args.pc_attribs,
        "graph_scope": GRAPH_SCOPE,
        "official_lambda": OFFICIAL_LAMBDA,
        "official_knn": OFFICIAL_KNN,
        "official_max_iter": OFFICIAL_MAX_ITER,
        "protrec": False,
        "tune": False,
    }
    if args.checkpoint_fold is not None:
        expected["checkpoint_fold"] = args.checkpoint_fold
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(
                "cache protocol mismatch for %s: %r != %r"
                % (key, manifest.get(key), value)
            )
    if manifest["checkpoint_fold"] != manifest["cvfold"]:
        raise RuntimeError("cached checkpoint fold does not match evaluation fold")
    schema_names = {
        item.get("name") for item in manifest["tensor_schema"]
        if isinstance(item, dict)
    }
    expected_schema_names = {
        "raw_logits", "query_features", "app_prototypes", "query_y",
        "sampled_classes",
    }
    if schema_names != expected_schema_names:
        raise RuntimeError("cache tensor_schema is incomplete or invalid")
    if args.data_path is not None:
        if str(Path(args.data_path).resolve()) != manifest["data_path"]:
            raise RuntimeError("cache protocol mismatch for data_path")
    if args.checkpoint is not None:
        if file_sha256(args.checkpoint) != manifest["checkpoint_sha256"]:
            raise RuntimeError("cache checkpoint SHA256 mismatch")


def load_cache_records(cache_dir, manifest):
    expected_count = manifest["episode_file_count"]
    files = sorted(cache_dir.glob("episode_*.pt"))
    if len(files) != expected_count:
        raise RuntimeError(
            "cache episode file count mismatch: %d != %d"
            % (len(files), expected_count)
        )
    records = []
    schema = {
        item["name"]: item for item in manifest["tensor_schema"]
    }
    for index, path in enumerate(files):
        expected_name = "episode_%06d.pt" % index
        if path.name != expected_name:
            raise RuntimeError("cache episode numbering is not continuous")
        record = _torch_load(path)
        missing = set(CACHE_KEYS) - set(record)
        if missing:
            raise RuntimeError(
                "cache episode %d missing keys: %s" % (index, sorted(missing))
            )
        if record["episode_index"] != index:
            raise RuntimeError("cache episode_index mismatch at %d" % index)
        if not record["batch_sha256"]:
            raise RuntimeError("cache batch_sha256 is empty at %d" % index)
        tensor_ranks = {
            "raw_logits": 3, "query_features": 3, "app_prototypes": 3,
            "query_y": 2, "sampled_classes": 1,
        }
        for name, rank in tensor_ranks.items():
            value = record[name]
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
                raise RuntimeError(
                    "cache tensor %s at %d must be a CPU tensor"
                    % (name, index)
                )
            if value.ndim != rank:
                raise RuntimeError(
                    "cache tensor %s rank mismatch at %d" % (name, index)
                )
            if str(value.dtype) != schema[name]["dtype"]:
                raise RuntimeError(
                    "cache tensor %s dtype mismatch at %d" % (name, index)
                )
            if rank != schema[name]["expected_rank"]:
                raise RuntimeError(
                    "cache schema rank mismatch for %s" % name
                )
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(
                    "cache tensor %s contains non-finite values at %d"
                    % (name, index)
                )
        logits = record["raw_logits"]
        features = record["query_features"]
        prototypes = record["app_prototypes"]
        query_y = record["query_y"]
        if features.shape[:2] != logits.shape[:2]:
            raise RuntimeError("cached query shape mismatch at %d" % index)
        if prototypes.shape[:2] != (
            logits.shape[0], manifest["class_count"]
        ):
            raise RuntimeError("cached class shape mismatch at %d" % index)
        if query_y.shape != logits.shape[:2]:
            raise RuntimeError("cached label shape mismatch at %d" % index)
        if features.shape[2] != manifest["feature_dim"]:
            raise RuntimeError("cached feature_dim mismatch at %d" % index)
        if logits.shape[2] != manifest["class_count"]:
            raise RuntimeError("cached class_count mismatch at %d" % index)
        if logits.shape[1] != manifest["pc_npts"]:
            raise RuntimeError("cached point count mismatch at %d" % index)
        records.append(record)
    return records


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_results(output_dir, rows, summary):
    with (output_dir / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    write_json(output_dir / "summary.json", summary)


def run_read_mode(args):
    if args.cache_dir is None:
        raise RuntimeError("--cache_dir is required for cache_mode=read")
    manifest_path = args.cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("cache manifest does not exist: %s" % manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, args)
    records = load_cache_records(args.cache_dir, manifest)
    refiner = LaplacianShotCoreRefinement()
    device = torch.device(args.device)
    rows = [
        evaluate_cached_episode(record, device, refiner, enabled=True)
        for record in records
    ]
    summary = summarize(rows, refiner, "read", args.cache_dir)
    metadata = dict(manifest)
    metadata.update({
        "cache_mode": "read",
        "model_constructor_call_count": 0,
        "model_forward_call_count": 0,
        "dataloader_construction_count": 0,
        "cache_metric_source": "canonical_cpu_record",
        "cache_metric_source_detail":
            "read metrics replay the exact persisted CPU record",
        "legacy_delta_fields": "laplacian_minus_baseline",
        "prediction_change_ratio_alias":
            "laplacian_vs_baseline_change_ratio",
    })
    write_json(args.output_dir / "metadata.json", metadata)
    write_results(args.output_dir, rows, summary)
    return 0


def _test_episode_cache_path(args, per_combination):
    name = (
        "segpn_eval_S_%d_N_%d_K_%d_test_episodes_%d_pts_%d"
        % (
            args.cvfold, args.n_way, args.k_shot, per_combination,
            args.pc_npts,
        )
    )
    return Path(args.data_path) / name


def run_forward_mode(args):
    if args.checkpoint is None or args.data_path is None:
        raise RuntimeError(
            "--checkpoint and --data_path are required outside read mode"
        )
    if args.cache_mode == "write" and args.cache_dir is None:
        raise RuntimeError("--cache_dir is required for cache_mode=write")
    if args.cache_mode == "write" and args.cache_dir.exists():
        stale_files = list(args.cache_dir.glob("episode_*.pt"))
        if stale_files or (args.cache_dir / "manifest.json").exists():
            raise RuntimeError(
                "cache_dir already contains a manifest or episode files"
            )
    checkpoint, model = load_checkpoint(args.checkpoint)
    checkpoint_fold = resolve_checkpoint_fold(
        checkpoint, args.checkpoint_fold, args.cvfold
    )
    configure_model(model)
    device = torch.device(args.device)
    model.to(device)
    refiner = LaplacianShotCoreRefinement()
    from dataloaders.loader import MyTestDataset, batch_task_collate

    combinations = math.comb(6, args.n_way)
    per_combination = math.ceil(args.n_test_episodes / combinations)
    dataset_cache = _test_episode_cache_path(args, per_combination)
    if not dataset_cache.is_dir():
        raise RuntimeError(
            "fixed episode dataset cache is missing; refusing to construct: %s"
            % dataset_cache
        )
    dataset = MyTestDataset(
        "segpn", args.data_path, "s3dis", cvfold=args.cvfold,
        num_episode_per_comb=per_combination, n_way=args.n_way,
        k_shot=args.k_shot, n_queries=args.n_queries,
        num_point=args.pc_npts, pc_attribs=args.pc_attribs,
        way_ratio=ast.literal_eval(args.way_pcratio),
        way_num=ast.literal_eval(args.way_pcnum), mode="test",
    )
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=batch_task_collate,
    )
    enabled = args.control_mode == "none"
    episode_limit = args.n_test_episodes if enabled else min(
        args.n_test_episodes, 4
    )
    state_before = snapshot_state(model)
    rows = []
    first_record = None
    for episode_index, (data, sampled_classes) in enumerate(loader):
        if episode_index >= episode_limit:
            break
        cache_target = args.cache_dir if args.cache_mode == "write" else None
        row = evaluate_one_episode(
            model, refiner, data, sampled_classes, device, episode_index,
            enabled=enabled, cache_dir=cache_target,
        )
        rows.append(row)
        if cache_target is not None and first_record is None:
            first_record = _torch_load(
                cache_target / "episode_000000.pt"
            )
    if len(rows) != episode_limit:
        raise RuntimeError("fixed episode dataset contains too few episodes")
    unchanged = state_equal(state_before, snapshot_state(model))
    summary = summarize(rows, refiner, args.cache_mode, args.cache_dir)
    summary["model_state_unchanged"] = unchanged
    summary["control_mode"] = args.control_mode
    metadata = {
        "task": "LaplacianShot A/B/C Ablation for TaylorSeg",
        "checkpoint_path": str(args.checkpoint.resolve()),
        "checkpoint_fold": checkpoint_fold,
        "evaluation_fold": args.cvfold,
        "single_model_forward_per_episode": True,
        "shared_unary_between_b_and_c": True,
        "graph_scope": GRAPH_SCOPE,
        "official_lambda": OFFICIAL_LAMBDA,
        "official_knn": OFFICIAL_KNN,
        "official_max_iter": OFFICIAL_MAX_ITER,
        "protrec": False,
        "tune": False,
        "cache_mode": args.cache_mode,
        "cache_dir": str(args.cache_dir) if args.cache_dir else None,
        "cache_metric_source": (
            "canonical_cpu_record"
            if args.cache_mode == "write" else "online_forward_tensors"
        ),
        "cache_metric_source_detail": (
            "write metrics are replayed from the exact record written to disk"
            if args.cache_mode == "write"
            else "cache_mode=none uses the online single-forward tensors"
        ),
        "legacy_delta_fields": "laplacian_minus_baseline",
        "prediction_change_ratio_alias":
            "laplacian_vs_baseline_change_ratio",
        "improvements_enabled": [],
    }
    write_json(args.output_dir / "metadata.json", metadata)
    if args.cache_mode == "write":
        manifest = build_manifest(
            args, checkpoint_fold, file_sha256(args.checkpoint), first_record
        )
        manifest["episode_file_count"] = episode_limit
        manifest["n_test_episodes"] = episode_limit
        write_json(args.cache_dir / "manifest.json", manifest)
    if not unchanged:
        raise RuntimeError("model parameters or buffers changed during evaluation")
    if not enabled:
        checks = {
            "refinement_call_count_zero":
                refiner.refinement_call_count == 0,
            "graph_build_count_zero": refiner.graph_build_count == 0,
            "prediction_exact": all(
                row["prediction_change_ratio"] == 0.0 for row in rows
            ),
            "miou_exact": all(
                row["baseline_miou"] == row["laplacian_miou"]
                for row in rows
            ),
            "model_state_unchanged": unchanged,
        }
        diagnostic = {
            "engineering_equivalence_control": True,
            "formal_accuracy_evaluation": False,
            "checks": checks,
            "status": "PASS" if all(checks.values()) else "FAILED",
        }
        write_json(args.output_dir / "control_diagnostic.json", diagnostic)
        write_results(args.output_dir, rows, summary)
        return 0 if diagnostic["status"] == "PASS" else 1
    write_results(args.output_dir, rows, summary)
    return 0


def run(args):
    if args.n_test_episodes < 1:
        raise ValueError("n_test_episodes must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.cache_mode == "read":
        return run_read_mode(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    return run_forward_mode(args)


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
