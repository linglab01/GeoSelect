"""Dual-fold, frozen-parameter confirmatory LaplacianShot evaluator."""

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np


CONFIRMATORY_SEED = 41001
EPISODES_PER_FOLD = 1500
CELLS_PER_FOLD = 15
EPISODES_PER_CELL = 100
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 20260804
FROZEN_CONFIG_SHA256 = (
    "c07a13f41e0549b0502a2f0ac386e465563ee0767ba8abe041864ec8d85bf4fd"
)
FROZEN_VALUES = {
    "selected_alpha_s": 0.0,
    "selected_alpha_g": 0.25,
    "selected_beta": 0.5,
    "total_candidate_count": 15,
    "total_episode_count": 3000,
    "fold_pair_cell_count": 30,
    "episodes_per_cell": 100,
    "development_seeds": [31001, 31002],
}
BRANCHES = ("A", "SL", "SF", "GL", "GF", "DL", "DF")
ENDPOINTS = {
    "DF_minus_DL": ("DF", "DL"),
    "SF_minus_SL": ("SF", "SL"),
    "GF_minus_GL": ("GF", "GL"),
    "DL_minus_A": ("DL", "A"),
    "DF_minus_A": ("DF", "A"),
    "DF_minus_SF": ("DF", "SF"),
    "DF_minus_GF": ("DF", "GF"),
}


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir_s0", type=Path, required=True)
    parser.add_argument("--sidecar_dir_s0", type=Path, required=True)
    parser.add_argument("--cache_dir_s1", type=Path, required=True)
    parser.add_argument("--sidecar_dir_s1", type=Path, required=True)
    parser.add_argument("--frozen_config", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value, hash_key="content_sha256"):
    clean = dict(value)
    clean.pop(hash_key, None)
    return hashlib.sha256(canonical_bytes(clean)).hexdigest()


def add_stable_hash(value, hash_key="content_sha256"):
    value[hash_key] = object_sha256(value, hash_key)
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_snapshot(path):
    path = path.resolve()
    files = [path] if path.is_file() else sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    rows = []
    for item in files:
        stat = item.stat()
        rows.append({
            "path": item.name if path.is_file() else item.relative_to(path).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": file_sha256(item),
        })
    return hashlib.sha256(canonical_bytes(rows)).hexdigest()


def load_frozen_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    stored = config.get("frozen_config_sha256")
    unhashed = dict(config)
    unhashed.pop("frozen_config_sha256", None)
    # Match the selector's published serialization contract exactly.
    actual = hashlib.sha256(
        json.dumps(unhashed, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if stored != actual or stored != FROZEN_CONFIG_SHA256:
        raise RuntimeError("frozen config SHA256 mismatch")
    for key, expected in FROZEN_VALUES.items():
        if config.get(key) != expected:
            raise RuntimeError("frozen config mismatch for %s" % key)
    return config


def validate_manifest(manifest, fold):
    expected = {
        "evaluation_role": "confirmatory",
        "confirmatory_seed": CONFIRMATORY_SEED,
        "cvfold": fold,
        "episode_count": EPISODES_PER_FOLD,
        "class_pair_count": CELLS_PER_FOLD,
        "episodes_per_pair": EPISODES_PER_CELL,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError("fold %d manifest mismatch for %s" % (fold, key))


def validate_inputs(cache_dir, sidecar_dir, fold):
    from tools.validate_laplacian_multiscale_confirmatory_cache_v2 import (
        validate_cache,
    )
    from tools.validate_laplacian_multiscale_confirmatory_graph_sidecar import (
        validate_sidecar,
    )
    validate_cache(cache_dir)
    validate_sidecar(cache_dir, sidecar_dir)
    cache = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    side = json.loads((sidecar_dir / "manifest.json").read_text(encoding="utf-8"))
    validate_manifest(cache, fold)
    validate_manifest(side, fold)
    if side.get("parent_cache_manifest_sha256") != cache["manifest_sha256"]:
        raise RuntimeError("sidecar parent cache hash mismatch")
    return cache, side


def validate_fold_set(folds):
    if set(folds) != {0, 1}:
        raise RuntimeError("confirmatory folds must be exactly {0,1}")
    cache_hashes = {item["cache"]["manifest_sha256"] for item in folds.values()}
    side_hashes = {item["sidecar"]["manifest_sha256"] for item in folds.values()}
    if len(cache_hashes) != 2 or len(side_hashes) != 2:
        raise RuntimeError("fold cache/sidecar manifest hashes must be distinct")
    for fold, item in folds.items():
        manifest = item["cache"]
        if (
            manifest["checkpoint_fold"] != fold
            or not manifest.get("checkpoint_sha256")
            or not isinstance(manifest.get("checkpoint_iteration"), int)
        ):
            raise RuntimeError("fold checkpoint identity mismatch")


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def compute_miou(prediction, target, class_count):
    values = []
    for label in range(class_count):
        pred = prediction == label
        truth = target == label
        union = int((pred | truth).sum())
        if union:
            values.append(float((pred & truth).sum()) / union)
    return float(np.mean(values)) if values else 0.0


def graph_prediction(logits, sidecar, device, mode, alpha_s, alpha_g, beta):
    import torch
    from models.laplacian_shot_multiscale_dual_graph import (
        ExclusiveRingMultiscaleDualGraph,
    )
    started = time.perf_counter()
    core = ExclusiveRingMultiscaleDualGraph()
    predictions, converged = [], []
    iterations, finite = 0, 1.0
    native_unary = -logits
    for cloud in range(logits.shape[0]):
        semantic = sidecar["semantic_neighbor_rank8"][cloud].to(device)
        geometry = sidecar["geometry_neighbor_rank8"][cloud].to(device)
        if mode == "semantic":
            result = core.semantic(native_unary[cloud], semantic, alpha_s)
        elif mode == "geometry":
            result = core.geometry(native_unary[cloud], geometry, alpha_g)
        else:
            result = core.dual(
                native_unary[cloud], semantic, geometry, alpha_s, alpha_g, beta
            )
        predictions.append(result[1])
        converged.append(result[2]["converged"])
        iterations += result[2]["iteration_count"]
        finite = min(finite, result[2]["output_finite_ratio"])
    return torch.stack(predictions), {
        "converged": all(converged),
        "iteration_count": iterations,
        "runtime_seconds": time.perf_counter() - started,
        "output_finite_ratio": finite,
    }


def evaluate_episode(record, sidecar, fold, device):
    import torch
    logits = record["raw_logits"].to(device)
    if not bool(logits.isfinite().all()):
        raise RuntimeError("native logits are non-finite")
    predictions = {"A": logits.argmax(2)}
    stats = {
        "A": {
            "converged": True, "iteration_count": 0,
            "runtime_seconds": 0.0, "output_finite_ratio": 1.0,
        }
    }
    specifications = (
        ("SL", "semantic", 1.0, 1.0, 0.5),
        ("SF", "semantic", 0.0, 1.0, 0.5),
        ("GL", "geometry", 1.0, 1.0, 0.5),
        ("GF", "geometry", 1.0, 0.25, 0.5),
        ("DL", "dual", 1.0, 1.0, 0.5),
        ("DF", "dual", 0.0, 0.25, 0.5),
    )
    for name, mode, alpha_s, alpha_g, beta in specifications:
        predictions[name], stats[name] = graph_prediction(
            logits, sidecar, device, mode, alpha_s, alpha_g, beta
        )
    native_identity = bool(torch.equal((-logits).argmin(2), predictions["A"]))
    legal_native = bool(
        (predictions["A"] >= 0).all()
        and (predictions["A"] < logits.shape[2]).all()
    )
    # Labels are deliberately touched only after every prediction exists.
    target = record["query_y"].to(device)
    branch_miou = {
        name: compute_miou(predictions[name], target, logits.shape[2])
        for name in BRANCHES
    }
    endpoints = {
        name: branch_miou[left] - branch_miou[right]
        for name, (left, right) in ENDPOINTS.items()
    }
    row = {
        "fold": fold,
        "global_episode_index": record["global_episode_index"],
        "class_pair_index": record["class_pair_index"],
        "class_pair_id": str(record["class_pair_id"]),
        "episode_index_within_pair": record["episode_index_within_pair"],
        "confirmatory_seed": record["confirmatory_seed"],
        "episode_seed": record["episode_seed"],
        "branch_miou": branch_miou,
        "endpoint_delta": endpoints,
        "convergence": {name: stats[name]["converged"] for name in BRANCHES},
        "iteration_counts": {
            name: stats[name]["iteration_count"] for name in BRANCHES
        },
        "finite_ratio": {
            name: stats[name]["output_finite_ratio"] for name in BRANCHES
        },
        "runtime_seconds": {
            name: stats[name]["runtime_seconds"] for name in BRANCHES
        },
        "native_baseline_identity": native_identity,
        "native_prediction_legal": legal_native,
    }
    if not native_identity or not legal_native:
        raise RuntimeError("native baseline identity/legality failure")
    return add_stable_hash(row, "row_sha256")


def build_cells(rows):
    grouped = {}
    for row in rows:
        key = (row["fold"], row["class_pair_id"])
        grouped.setdefault(key, []).append(row)
    if len(rows) != 3000 or len(grouped) != 30:
        raise RuntimeError("confirmatory result must contain 3000 episodes/30 cells")
    cells = []
    for (fold, pair_id), values in sorted(grouped.items()):
        if len(values) != EPISODES_PER_CELL:
            raise RuntimeError("each fold-pair cell must contain 100 episodes")
        indices = {value["episode_index_within_pair"] for value in values}
        seeds = {value["episode_seed"] for value in values}
        pair_indices = {value["class_pair_index"] for value in values}
        if (
            indices != set(range(EPISODES_PER_CELL))
            or len(seeds) != EPISODES_PER_CELL
            or len(pair_indices) != 1
            or {value["confirmatory_seed"] for value in values}
            != {CONFIRMATORY_SEED}
        ):
            raise RuntimeError("fold-pair identity coverage mismatch")
        cell = {
            "fold": fold, "class_pair_id": pair_id,
            "class_pair_index": next(iter(pair_indices)),
            "episode_count": len(values),
            "branch_mean_miou": {
                name: float(np.mean([row["branch_miou"][name] for row in values]))
                for name in BRANCHES
            },
            "endpoint_mean_delta": {
                name: float(np.mean([
                    row["endpoint_delta"][name] for row in values
                ])) for name in ENDPOINTS
            },
        }
        cells.append(add_stable_hash(cell))
    if any(sum(cell["fold"] == fold for cell in cells) != 15 for fold in (0, 1)):
        raise RuntimeError("each fold must contain 15 cells")
    return cells


def two_level_bootstrap(rows, endpoint, repetitions=BOOTSTRAP_REPETITIONS,
                        seed=BOOTSTRAP_SEED):
    groups = {}
    for row in rows:
        groups.setdefault((row["fold"], row["class_pair_id"]), []).append(
            row["endpoint_delta"][endpoint]
        )
    if len(groups) != 30 or any(len(value) != 100 for value in groups.values()):
        raise RuntimeError("bootstrap requires 30 complete 100-episode cells")
    rng = np.random.RandomState(seed)
    samples = np.empty(repetitions, dtype=np.float64)
    for repetition in range(repetitions):
        fold_means = []
        for fold in (0, 1):
            keys = sorted(key for key in groups if key[0] == fold)
            selected = rng.randint(0, 15, size=15)
            selected_means = []
            for index in selected:
                values = np.asarray(groups[keys[index]], dtype=np.float64)
                selected_means.append(float(np.mean(
                    values[rng.randint(0, 100, size=100)]
                )))
            fold_means.append(float(np.mean(selected_means)))
        samples[repetition] = float(np.mean(fold_means))
    return {
        "repetitions": repetitions,
        "seed": seed,
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
    }


def endpoint_summary(rows, cells, endpoint):
    values = np.asarray(
        [row["endpoint_delta"][endpoint] for row in rows], dtype=np.float64
    )
    cell_values = np.asarray(
        [cell["endpoint_mean_delta"][endpoint] for cell in cells],
        dtype=np.float64,
    )
    folds = {
        "S%d" % fold: float(np.mean([
            cell["endpoint_mean_delta"][endpoint]
            for cell in cells if cell["fold"] == fold
        ])) for fold in (0, 1)
    }
    return {
        "episode_mean_delta": float(values.mean()),
        "episode_median_delta": float(np.median(values)),
        "episode_sample_std": float(values.std(ddof=1)),
        "positive_episode_count": int((values > 0).sum()),
        "negative_episode_count": int((values < 0).sum()),
        "zero_episode_count": int((values == 0).sum()),
        "fold_mean_delta": folds,
        "primary_fold_macro_mean": float(np.mean(list(folds.values()))),
        "cell_macro_mean_delta": float(cell_values.mean()),
        "cell_sample_std": float(cell_values.std(ddof=1)),
        "cell_standard_error": float(
            cell_values.std(ddof=1) / math.sqrt(len(cell_values))
        ),
        "bootstrap": two_level_bootstrap(rows, endpoint),
    }


def branch_summary(rows, cells):
    result = {}
    for name in BRANCHES:
        fold_means = {
            "S%d" % fold: float(np.mean([
                cell["branch_mean_miou"][name]
                for cell in cells if cell["fold"] == fold
            ])) for fold in (0, 1)
        }
        result[name] = {
            "S0_miou": fold_means["S0"],
            "S1_miou": fold_means["S1"],
            "overall_miou": float(np.mean(list(fold_means.values()))),
        }
    return result


def inference_summary(rows):
    result = {}
    for branch in BRANCHES:
        convergence = [row["convergence"][branch] for row in rows]
        iterations = [row["iteration_counts"][branch] for row in rows]
        runtimes = [row["runtime_seconds"][branch] for row in rows]
        finite = [row["finite_ratio"][branch] for row in rows]
        result[branch] = {
            "convergence_rate": float(np.mean(convergence)),
            "mean_iteration_count": float(np.mean(iterations)),
            "runtime_seconds_total": float(np.sum(runtimes)),
            "runtime_seconds_mean": float(np.mean(runtimes)),
            "output_finite_ratio": float(np.mean(finite)),
        }
    return result


def current_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run(args):
    output = args.output_dir.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("final output or staging path already exists")
    inputs = {
        "cache_s0": args.cache_dir_s0,
        "sidecar_s0": args.sidecar_dir_s0,
        "cache_s1": args.cache_dir_s1,
        "sidecar_s1": args.sidecar_dir_s1,
        "frozen_config": args.frozen_config,
    }
    before = {name: input_snapshot(path) for name, path in inputs.items()}
    staging.mkdir(parents=True)
    try:
        config = load_frozen_config(args.frozen_config)
        folds = {}
        for fold, cache_dir, sidecar_dir in (
            (0, args.cache_dir_s0, args.sidecar_dir_s0),
            (1, args.cache_dir_s1, args.sidecar_dir_s1),
        ):
            cache, side = validate_inputs(cache_dir, sidecar_dir, fold)
            folds[fold] = {"cache": cache, "sidecar": side}
        validate_fold_set(folds)
        rows = []
        import torch
        device = torch.device(args.device)
        for fold, cache_dir, sidecar_dir in (
            (0, args.cache_dir_s0, args.sidecar_dir_s0),
            (1, args.cache_dir_s1, args.sidecar_dir_s1),
        ):
            cache_files = sorted(cache_dir.glob("episode_*.pt"))
            side_files = sorted(sidecar_dir.glob("episode_*.pt"))
            for cache_path, side_path in zip(cache_files, side_files):
                rows.append(evaluate_episode(
                    torch_load(cache_path), torch_load(side_path), fold, device
                ))
        cells = build_cells(rows)
        endpoints = {
            name: endpoint_summary(rows, cells, name) for name in ENDPOINTS
        }
        inference = inference_summary(rows)
        primary = endpoints["DF_minus_DL"]
        after = {name: input_snapshot(path) for name, path in inputs.items()}
        unchanged = before == after
        finite_ratio = min(
            detail["output_finite_ratio"] for detail in inference.values()
        )
        native_identity = all(
            row["native_baseline_identity"] and row["native_prediction_legal"]
            for row in rows
        )
        flags = {
            "primary_significant_positive":
                primary["bootstrap"]["ci95_low"] > 0,
            "s0_direction_positive":
                primary["fold_mean_delta"]["S0"] > 0,
            "s1_direction_positive":
                primary["fold_mean_delta"]["S1"] > 0,
        }
        flags["fold_direction_consistent"] = (
            flags["s0_direction_positive"] and flags["s1_direction_positive"]
        )
        flags["confirmatory_success"] = (
            flags["primary_significant_positive"]
            and flags["fold_direction_consistent"]
            and finite_ratio == 1.0 and native_identity and unchanged
        )
        summary = add_stable_hash({
            "branch_miou": branch_summary(rows, cells),
            "primary_endpoint": {"name": "DF_minus_DL", **primary},
            "secondary_endpoints": {
                name: endpoints[name] for name in ENDPOINTS
                if name != "DF_minus_DL"
            },
            "success_flags": flags,
            "frozen_parameters": {
                "alpha_s": config["selected_alpha_s"],
                "alpha_g": config["selected_alpha_g"],
                "beta": config["selected_beta"],
            },
            "input_hashes": before,
            "inference_statistics": inference,
            "output_finite_ratio": finite_ratio,
            "native_baseline_identity_all_pass": native_identity,
        })
        cell_document = add_stable_hash({
            "cell_count": 30, "cells": cells,
        })
        metadata = add_stable_hash({
            "evaluation_role": "confirmatory",
            "confirmatory_seed": CONFIRMATORY_SEED,
            "frozen_config_path": str(args.frozen_config.resolve()),
            "frozen_config_sha256": FROZEN_CONFIG_SHA256,
            "cache_paths": {
                "S%d" % fold: str(path.resolve()) for fold, path in (
                    (0, args.cache_dir_s0), (1, args.cache_dir_s1))
            },
            "cache_manifest_hashes": {
                "S%d" % fold: folds[fold]["cache"]["manifest_sha256"]
                for fold in (0, 1)
            },
            "sidecar_paths": {
                "S%d" % fold: str(path.resolve()) for fold, path in (
                    (0, args.sidecar_dir_s0), (1, args.sidecar_dir_s1))
            },
            "sidecar_manifest_hashes": {
                "S%d" % fold: folds[fold]["sidecar"]["manifest_sha256"]
                for fold in (0, 1)
            },
            "checkpoint_hashes": {
                "S%d" % fold: folds[fold]["cache"]["checkpoint_sha256"]
                for fold in (0, 1)
            },
            "checkpoint_iterations": {
                "S%d" % fold: folds[fold]["cache"]["checkpoint_iteration"]
                for fold in (0, 1)
            },
            "graph_protocol": {
                "branches": list(BRANCHES),
                "primary_endpoint": "DF_minus_DL",
                "secondary_endpoints": list(ENDPOINTS)[1:],
                "native_unary": "-raw_logits",
            },
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
            "code_commit": current_commit(),
            "run_timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
            "config_override_allowed": False,
            "cache_sidecar_unchanged": unchanged,
            "input_snapshots_before": before,
            "input_snapshots_after": after,
        })
        if not unchanged:
            raise RuntimeError("confirmatory inputs changed during evaluation")
        with (staging / "episodes.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(canonical_bytes(row).decode("utf-8") + "\n")
        write_json(staging / "cells.json", cell_document)
        write_json(staging / "summary.json", summary)
        write_json(staging / "metadata.json", metadata)
        os.replace(str(staging), str(output))
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
