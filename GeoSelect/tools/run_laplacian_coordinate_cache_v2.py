"""Build a coordinate-aligned canonical cache v2 from a trusted v1 cache."""

import argparse
import ast
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tools.run_paired_laplacian_shot_evaluation import (
    CACHE_FORMAT_VERSION,
    batch_sha256,
    configure_model,
    file_sha256,
    load_cache_records,
    load_checkpoint,
    snapshot_state,
    state_equal,
    tensor_schema,
    write_json,
)


CACHE_FORMAT_VERSION_V2 = 2
EXPECTED_EPISODE_COUNT = 1500
EXPECTED_PC_ATTRIBS = "xyzrgbXYZ"
RAW_XYZ_CHANNEL_INDICES = (0, 1, 2)
NORMALIZED_XYZ_CHANNEL_INDICES = (6, 7, 8)
PARENT_KEYS = (
    "raw_logits",
    "query_features",
    "app_prototypes",
    "query_y",
    "sampled_classes",
    "episode_index",
    "batch_sha256",
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_cache_v1", type=Path, required=True)
    parser.add_argument("--output_cache_v2", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def tree_snapshot(root):
    root = Path(root)
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    }


def extract_query_coordinates(query_x, pc_npts, pc_attribs):
    if pc_attribs != EXPECTED_PC_ATTRIBS:
        raise RuntimeError("pc_attribs must be exactly xyzrgbXYZ")
    if query_x.ndim != 3:
        raise RuntimeError("formal query_x must have shape [Bq,9,N]")
    if query_x.shape[1] != 9 or query_x.shape[2] != pc_npts:
        raise RuntimeError("formal query_x shape does not match [Bq,9,N]")
    raw = query_x[:, 0:3, :].transpose(1, 2).detach().to(
        "cpu", non_blocking=False
    ).contiguous()
    normalized = query_x[:, 6:9, :].transpose(1, 2).detach().to(
        "cpu", non_blocking=False
    ).contiguous()
    expected = (query_x.shape[0], pc_npts, 3)
    if raw.shape != expected or normalized.shape != expected:
        raise RuntimeError("coordinate extraction produced an invalid shape")
    if raw.dtype != query_x.dtype or normalized.dtype != query_x.dtype:
        raise RuntimeError("coordinate extraction changed dtype")
    if not bool(raw.isfinite().all()) or not bool(normalized.isfinite().all()):
        raise RuntimeError("formal query coordinates contain non-finite values")
    return raw, normalized


def _hash_tensor(digest, value):
    array = value.detach().cpu().contiguous().numpy()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def coordinate_sha256(raw, normalized):
    digest = hashlib.sha256()
    _hash_tensor(digest, raw)
    _hash_tensor(digest, normalized)
    return digest.hexdigest()


def batch_sha256_v2(parent_batch_sha256, coordinate_hash, episode_index,
                    sampled_classes):
    digest = hashlib.sha256()
    digest.update(str(parent_batch_sha256).encode("ascii"))
    digest.update(str(coordinate_hash).encode("ascii"))
    digest.update(str(int(episode_index)).encode("ascii"))
    _hash_tensor(digest, torch.as_tensor(sampled_classes))
    return digest.hexdigest()


def tensor_difference(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return math.inf, math.inf
    difference = (actual.detach().cpu() - expected.detach().cpu()).to(
        torch.float64
    )
    max_absolute = float(difference.abs().max()) if difference.numel() else 0.0
    denominator = expected.detach().cpu().to(torch.float64).norm()
    relative_l2 = float(
        difference.norm() / denominator.clamp_min(1e-30)
    )
    return max_absolute, relative_l2


def require_exact(episode_index, name, expected, actual):
    if isinstance(expected, torch.Tensor):
        exact = (
            isinstance(actual, torch.Tensor)
            and torch.equal(expected.detach().cpu(), actual.detach().cpu())
        )
        if exact:
            return
        actual_shape = list(actual.shape) if isinstance(actual, torch.Tensor) else None
        actual_dtype = str(actual.dtype) if isinstance(actual, torch.Tensor) else None
        max_diff, relative_l2 = (
            tensor_difference(expected, actual)
            if isinstance(actual, torch.Tensor) else (math.inf, math.inf)
        )
        raise RuntimeError(
            "episode %d %s mismatch: expected_shape=%s actual_shape=%s "
            "expected_dtype=%s actual_dtype=%s max_abs_diff=%s relative_l2=%s"
            % (
                episode_index, name, list(expected.shape), actual_shape,
                expected.dtype, actual_dtype, max_diff, relative_l2,
            )
        )
    if expected != actual:
        raise RuntimeError(
            "episode %d %s mismatch: %r != %r"
            % (episode_index, name, expected, actual)
        )


def build_v2_record(parent, raw, normalized):
    result = {key: parent[key] for key in PARENT_KEYS}
    result["query_xyz_raw"] = raw
    result["query_xyz_normalized"] = normalized
    result["coordinate_sha256"] = coordinate_sha256(raw, normalized)
    result["batch_sha256_v2"] = batch_sha256_v2(
        parent["batch_sha256"],
        result["coordinate_sha256"],
        parent["episode_index"],
        parent["sampled_classes"],
    )
    return result


def _dataset_cache_path(manifest):
    combinations = math.comb(6, manifest["n_way"])
    per_combination = math.ceil(
        manifest["n_test_episodes"] / combinations
    )
    name = (
        "segpn_eval_S_%d_N_%d_K_%d_test_episodes_%d_pts_%d"
        % (
            manifest["cvfold"], manifest["n_way"], manifest["k_shot"],
            per_combination, manifest["pc_npts"],
        )
    )
    return Path(manifest["data_path"]) / name, per_combination


def validate_parent_manifest(manifest):
    required = {
        "checkpoint_path", "checkpoint_filename", "checkpoint_sha256",
        "checkpoint_fold", "data_path", "cvfold", "seed", "n_way",
        "k_shot", "n_queries", "n_test_episodes", "pc_npts",
        "pc_attribs", "official_knn", "official_lambda",
        "official_max_iter", "class_count", "feature_dim", "graph_scope",
        "tune", "protrec", "episode_file_count", "tensor_schema",
    }
    missing = required - set(manifest)
    if missing:
        raise RuntimeError("parent manifest missing fields: %s" % sorted(missing))
    if manifest.get("cache_format_version") != CACHE_FORMAT_VERSION:
        raise RuntimeError("source cache must have format version 1")
    if manifest["pc_attribs"] != EXPECTED_PC_ATTRIBS:
        raise RuntimeError("parent pc_attribs is not xyzrgbXYZ")
    if (
        manifest["n_test_episodes"] != EXPECTED_EPISODE_COUNT
        or manifest["episode_file_count"] != EXPECTED_EPISODE_COUNT
    ):
        raise RuntimeError("parent cache must contain exactly 1500 episodes")
    if manifest["checkpoint_fold"] != manifest["cvfold"]:
        raise RuntimeError("parent checkpoint/evaluation folds differ")


def _v2_tensor_schema(record):
    result = tensor_schema(record)
    for name, semantics in (
        ("query_xyz_raw", "[query_cloud, point, raw_xyz]"),
        ("query_xyz_normalized", "[query_cloud, point, normalized_XYZ]"),
    ):
        value = record[name]
        result.append({
            "name": name,
            "dtype": str(value.dtype),
            "expected_rank": value.ndim,
            "shape_semantics": semantics,
        })
    return result


def build_v2_manifest(parent, source_cache, parent_manifest_hash, first_record):
    result = dict(parent)
    result.update({
        "cache_format_version": CACHE_FORMAT_VERSION_V2,
        "parent_cache_format_version": CACHE_FORMAT_VERSION,
        "parent_cache_path": str(source_cache.resolve()),
        "parent_manifest_sha256": parent_manifest_hash,
        "parent_episode_file_count": parent["episode_file_count"],
        "coordinate_source": "formal_query_input_before_model_forward",
        "coordinate_alignment":
            "strict_torch_equal_against_parent_v1_forward_outputs",
        "coordinate_point_order":
            "identical_to_raw_logits_query_features_query_y",
        "raw_xyz_channel_indices": list(RAW_XYZ_CHANNEL_INDICES),
        "normalized_xyz_channel_indices":
            list(NORMALIZED_XYZ_CHANNEL_INDICES),
        "query_xyz_raw_shape_semantics": "[Bq,N,3]",
        "query_xyz_normalized_shape_semantics": "[Bq,N,3]",
        "model_forward_per_episode": 1,
        "training_enabled": False,
        "optimizer_enabled": False,
        "backward_enabled": False,
        "episode_regeneration_enabled": False,
        "source_tensor_copy_policy":
            "copy_parent_v1_tensors_without_replacement",
        "tensor_schema": _v2_tensor_schema(first_record),
    })
    return result


def validate_completed_staging(staging, manifest, records):
    files = sorted(staging.glob("episode_*.pt"))
    if len(files) != EXPECTED_EPISODE_COUNT:
        raise RuntimeError("v2 episode file count is not 1500")
    indices = [record["episode_index"] for record in records]
    if indices != list(range(EXPECTED_EPISODE_COUNT)):
        raise RuntimeError("v2 episode indices are not continuous 0...1499")
    if manifest["cache_format_version"] != CACHE_FORMAT_VERSION_V2:
        raise RuntimeError("v2 manifest format version is invalid")
    if len(manifest["tensor_schema"]) != 7:
        raise RuntimeError("v2 tensor schema must describe seven tensors")
    for index, path in enumerate(files):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("v2 episode filenames are not continuous")


def _state_group_unchanged(reference, now, group):
    return (
        reference[group].keys() == now[group].keys()
        and all(
            torch.equal(reference[group][name], now[group][name])
            for name in reference[group]
        )
    )


def run(args):
    started = time.perf_counter()
    output = args.output_cache_v2.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists():
        raise RuntimeError("output_cache_v2 must not already exist")
    if staging.exists():
        raise RuntimeError("staging directory already exists: %s" % staging)
    source = args.source_cache_v1.resolve()
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("source v1 manifest does not exist")
    parent = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_parent_manifest(parent)
    source_before = tree_snapshot(source)
    records = load_cache_records(source, parent)
    if [item["episode_index"] for item in records] != list(
        range(EXPECTED_EPISODE_COUNT)
    ):
        raise RuntimeError("parent episode indices are not continuous 0...1499")
    dataset_path, per_combination = _dataset_cache_path(parent)
    if not dataset_path.is_dir():
        raise RuntimeError(
            "fixed episode dataset is missing; refusing regeneration: %s"
            % dataset_path
        )
    dataset_before = tree_snapshot(dataset_path)
    checkpoint_path = Path(parent["checkpoint_path"])
    if not checkpoint_path.is_file():
        raise RuntimeError("parent checkpoint does not exist")
    if file_sha256(checkpoint_path) != parent["checkpoint_sha256"]:
        raise RuntimeError("parent checkpoint SHA256 mismatch")
    _, model = load_checkpoint(checkpoint_path)
    configure_model(model)
    device = torch.device(args.device)
    model.to(device)
    model.eval()
    initial_state = snapshot_state(model)
    from dataloaders.loader import MyTestDataset, batch_task_collate

    dataset = MyTestDataset(
        "segpn", parent["data_path"], "s3dis",
        cvfold=parent["cvfold"],
        num_episode_per_comb=per_combination,
        n_way=parent["n_way"],
        k_shot=parent["k_shot"],
        n_queries=parent["n_queries"],
        num_point=parent["pc_npts"],
        pc_attribs=parent["pc_attribs"],
        way_ratio=ast.literal_eval("[0.05, 0.05]"),
        way_num=ast.literal_eval("[100, 100]"),
        mode="test",
    )
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=batch_task_collate,
    )
    if len(dataset) != EXPECTED_EPISODE_COUNT:
        raise RuntimeError("fixed dataset must contain exactly 1500 episodes")
    staging.mkdir(parents=True)
    checks = []
    forward_count = 0
    raw_min = math.inf
    raw_max = -math.inf
    normalized_min = math.inf
    normalized_max = -math.inf
    first_v2_record = None
    try:
        with (staging / "alignment_checks.jsonl").open(
            "w", encoding="utf-8"
        ) as check_stream:
            for episode_index, (data, sampled_classes) in enumerate(loader):
                if episode_index >= EXPECTED_EPISODE_COUNT:
                    raise RuntimeError("fixed dataset contains extra episodes")
                parent_record = records[episode_index]
                require_exact(
                    episode_index, "episode_index",
                    parent_record["episode_index"], episode_index,
                )
                formal_query_x = data[2]
                raw, normalized = extract_query_coordinates(
                    formal_query_x, parent["pc_npts"], parent["pc_attribs"]
                )
                digest = batch_sha256(data, sampled_classes)
                require_exact(
                    episode_index, "batch_sha256",
                    parent_record["batch_sha256"], digest,
                )
                batch = [value.to(device) for value in data]
                with torch.no_grad():
                    fresh_logits, _ = model(
                        *batch, sampled_classes=sampled_classes
                    )
                forward_count += 1
                capture = getattr(model, "last_laplacian_shot_cache", None)
                if capture is None:
                    raise RuntimeError(
                        "episode %d forward produced no capture" % episode_index
                    )
                fresh = {
                    "raw_logits": fresh_logits,
                    "query_features": capture["query_features"],
                    "app_prototypes": capture["app_prototypes"],
                    "query_y": batch[3],
                    "sampled_classes": torch.as_tensor(sampled_classes),
                }
                for name in (
                    "raw_logits", "query_features", "app_prototypes",
                    "query_y", "sampled_classes",
                ):
                    require_exact(
                        episode_index, name, parent_record[name], fresh[name]
                    )
                current_state = snapshot_state(model)
                parameter_unchanged = _state_group_unchanged(
                    initial_state, current_state, "parameters"
                )
                buffer_unchanged = _state_group_unchanged(
                    initial_state, current_state, "buffers"
                )
                if not parameter_unchanged or not buffer_unchanged:
                    raise RuntimeError(
                        "model state changed at episode %d" % episode_index
                    )
                record = build_v2_record(parent_record, raw, normalized)
                if first_v2_record is None:
                    first_v2_record = record
                torch.save(
                    record, staging / ("episode_%06d.pt" % episode_index)
                )
                row = {
                    "episode_index": episode_index,
                    "parent_batch_sha256": parent_record["batch_sha256"],
                    "coordinate_sha256": record["coordinate_sha256"],
                    "batch_sha256_v2": record["batch_sha256_v2"],
                    "raw_logits_exact": True,
                    "query_features_exact": True,
                    "app_prototypes_exact": True,
                    "query_y_exact": True,
                    "sampled_classes_exact": True,
                    "raw_xyz_finite": bool(raw.isfinite().all()),
                    "normalized_xyz_finite":
                        bool(normalized.isfinite().all()),
                    "raw_xyz_shape": list(raw.shape),
                    "normalized_xyz_shape": list(normalized.shape),
                    "model_forward_count_delta": 1,
                    "parameter_state_unchanged": parameter_unchanged,
                    "buffer_state_unchanged": buffer_unchanged,
                }
                checks.append(row)
                check_stream.write(json.dumps(row) + "\n")
                raw_min = min(raw_min, float(raw.min()))
                raw_max = max(raw_max, float(raw.max()))
                normalized_min = min(
                    normalized_min, float(normalized.min())
                )
                normalized_max = max(
                    normalized_max, float(normalized.max())
                )
                model.last_laplacian_shot_cache = None
        if len(checks) != EXPECTED_EPISODE_COUNT:
            raise RuntimeError("processed episode count is not 1500")
        parent_manifest_hash = file_sha256(manifest_path)
        v2_manifest = build_v2_manifest(
            parent, source, parent_manifest_hash, first_v2_record
        )
        write_json(staging / "manifest.json", v2_manifest)
        validate_completed_staging(staging, v2_manifest, records)
        source_unchanged = tree_snapshot(source) == source_before
        dataset_unchanged = tree_snapshot(dataset_path) == dataset_before
        final_state = snapshot_state(model)
        parameters_unchanged = all(
            torch.equal(initial_state["parameters"][name], value)
            for name, value in final_state["parameters"].items()
        )
        buffers_unchanged = all(
            torch.equal(initial_state["buffers"][name], value)
            for name, value in final_state["buffers"].items()
        )
        success = (
            source_unchanged and dataset_unchanged
            and parameters_unchanged and buffers_unchanged
            and forward_count == EXPECTED_EPISODE_COUNT
        )
        if not success:
            raise RuntimeError("final immutability verification failed")
        runtime = time.perf_counter() - started
        output_size = sum(
            path.stat().st_size
            for path in staging.rglob("*") if path.is_file()
        )
        write_json(staging / "creation_summary.json", {
            "status": "success",
            "episode_count": len(checks),
            "parent_alignment_pass_count": len(checks),
            "coordinate_finite_pass_count": sum(
                row["raw_xyz_finite"] and row["normalized_xyz_finite"]
                for row in checks
            ),
            "exact_tensor_match_pass_count": len(checks),
            "total_model_forward_count": forward_count,
            "expected_model_forward_count": EXPECTED_EPISODE_COUNT,
            "source_cache_unchanged": source_unchanged,
            "episode_dataset_unchanged": dataset_unchanged,
            "model_parameters_unchanged": parameters_unchanged,
            "model_buffers_unchanged": buffers_unchanged,
            "raw_xyz_global_min": raw_min,
            "raw_xyz_global_max": raw_max,
            "normalized_xyz_global_min": normalized_min,
            "normalized_xyz_global_max": normalized_max,
            "output_size_bytes": output_size,
            "runtime_seconds_total": runtime,
            "runtime_seconds_mean": runtime / len(checks),
        })
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
