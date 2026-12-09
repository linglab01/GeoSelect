"""Build coordinate-aligned canonical cache v2 from a development bank."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import torch

from tools.build_laplacian_multiscale_development_episodes import (
    file_sha256,
    manifest_hash,
    tree_snapshot,
)
from tools.run_laplacian_coordinate_cache_v2 import (
    extract_query_coordinates,
)
from tools.run_paired_laplacian_shot_evaluation import (
    configure_model,
    load_checkpoint,
    snapshot_state,
    state_equal,
)
from tools.validate_laplacian_multiscale_development_episodes import (
    validate_bank,
)


CHECKPOINT_PROTOCOL = {
    0: {
        "sha256":
            "bc99bd8f662f6be8f430e33542cc3fb3b716786fa3b9d24fc661006a43600b37",
        "iteration": 2000,
    },
    1: {
        "sha256":
            "b651b784328179eb1c58e17cb60d343390513ab2d3b0d7d12e61b693409603ce",
        "iteration": 20000,
    },
}
EXPECTED_EPISODES = 750


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint_fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output_cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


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


def development_batch_sha256_v2(record):
    digest = hashlib.sha256()
    for key in (
        "source_episode_sha256", "source_metadata_sha256",
        "source_bank_manifest_sha256", "coordinate_sha256",
        "class_pair_id", "evaluation_role",
    ):
        digest.update(str(record[key]).encode("utf-8"))
    for key in (
        "episode_index", "global_episode_index", "class_pair_index",
        "episode_index_within_pair", "bank_seed", "episode_seed", "cvfold",
    ):
        digest.update(str(int(record[key])).encode("ascii"))
    for key in (
        "raw_logits", "query_features", "app_prototypes", "query_y",
        "sampled_classes", "query_xyz_raw", "query_xyz_normalized",
    ):
        _hash_tensor(digest, record[key])
    return digest.hexdigest()


def load_development_episode(path, metadata_path):
    with h5py.File(str(path), "r") as stream:
        support_x = torch.from_numpy(stream["support_ptclouds"][:]).transpose(2, 3)
        support_y = torch.from_numpy(stream["support_masks"][:])
        query_x = torch.from_numpy(stream["query_ptclouds"][:]).transpose(1, 2)
        query_y = torch.from_numpy(stream["query_labels"][:])
        sampled_classes = torch.from_numpy(stream["sampled_classes"][:])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return (
        [support_x, support_y, query_x, query_y],
        sampled_classes,
        metadata,
    )


def validate_checkpoint(path, fold):
    protocol = CHECKPOINT_PROTOCOL[fold]
    digest = file_sha256(path)
    if digest != protocol["sha256"]:
        raise RuntimeError("checkpoint SHA256 does not match fixed fold protocol")
    checkpoint, model = load_checkpoint(path)
    for key in ("model", "iteration", "IoU"):
        if key not in checkpoint:
            raise RuntimeError("checkpoint missing required key: %s" % key)
    if int(checkpoint["iteration"]) != protocol["iteration"]:
        raise RuntimeError("checkpoint iteration mismatch")
    return checkpoint, model, digest


def canonical_cpu(value):
    result = value.detach().to("cpu", non_blocking=False).contiguous()
    if not bool(result.isfinite().all()):
        raise RuntimeError("canonical tensor is non-finite")
    return result


def build_record(cache, returned_logits, query_y, sampled_classes, raw,
                 normalized, metadata, hashes):
    cached_logits = cache["raw_logits"]
    if not torch.equal(returned_logits, cached_logits):
        raise RuntimeError("returned raw_logits differ from captured raw_logits")
    result = {
        "raw_logits": canonical_cpu(cached_logits),
        "query_features": canonical_cpu(cache["query_features"]),
        "app_prototypes": canonical_cpu(cache["app_prototypes"]),
        "query_y": canonical_cpu(query_y),
        "sampled_classes": canonical_cpu(sampled_classes),
        "query_xyz_raw": canonical_cpu(raw),
        "query_xyz_normalized": canonical_cpu(normalized),
    }
    for key in (
        "global_episode_index", "class_pair_index", "class_pair_id",
        "episode_index_within_pair", "bank_seed", "episode_seed", "cvfold",
        "evaluation_role",
    ):
        result[key] = metadata[key]
    result["episode_index"] = metadata["global_episode_index"]
    result.update(hashes)
    result["coordinate_sha256"] = coordinate_sha256(raw, normalized)
    result["batch_sha256_v2"] = development_batch_sha256_v2(result)
    return result


def cache_manifest_hash(manifest):
    value = dict(manifest)
    value.pop("manifest_sha256", None)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode("utf-8")
    ).hexdigest()


def tensor_schema(record):
    semantics = {
        "raw_logits": "[Bq,N,K]",
        "query_features": "[Bq,N,128]",
        "app_prototypes": "[Bq,K,128]",
        "query_y": "[Bq,N]",
        "sampled_classes": "[2]",
        "query_xyz_raw": "[Bq,N,3]",
        "query_xyz_normalized": "[Bq,N,3]",
    }
    return [
        {
            "name": key, "rank": record[key].ndim,
            "dtype": str(record[key].dtype),
            "shape_semantics": value,
        }
        for key, value in semantics.items()
    ]


def run(args):
    episode_dir = args.episode_dir.resolve()
    output = args.output_cache.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("final output and staging must not exist")
    validation = validate_bank(episode_dir)
    if validation["episode_count"] != EXPECTED_EPISODES:
        raise RuntimeError("development source must contain 750 episodes")
    source_manifest_path = episode_dir / "manifest.json"
    source_manifest = json.loads(
        source_manifest_path.read_text(encoding="utf-8")
    )
    if (
        source_manifest["evaluation_role"] != "development"
        or source_manifest["bank_seed"] not in (31001, 31002, 32001, 32002)
        or source_manifest["cvfold"] != args.checkpoint_fold
    ):
        raise RuntimeError("development role/seed/fold protocol mismatch")
    if manifest_hash(source_manifest) != source_manifest["manifest_sha256"]:
        raise RuntimeError("source bank manifest hash mismatch")
    source_before = tree_snapshot(episode_dir)
    checkpoint_before = (
        args.checkpoint.stat().st_size, args.checkpoint.stat().st_mtime_ns
    )
    checkpoint, model, checkpoint_digest = validate_checkpoint(
        args.checkpoint, args.checkpoint_fold
    )
    configure_model(model)
    model.eval()
    device = torch.device(args.device)
    model.to(device)
    state_before = snapshot_state(model)
    source_manifest_digest = file_sha256(source_manifest_path)
    hash_rows = {
        row["file"]: row for row in source_manifest["all_episode_hashes"]
    }
    records = []
    cache_file_hashes = []
    staging.mkdir(parents=True)
    try:
        for index in range(EXPECTED_EPISODES):
            filename = "episode_%06d.h5" % index
            episode_path = episode_dir / filename
            metadata_path = episode_dir / (filename + ".metadata.json")
            batch, sampled_classes, metadata = load_development_episode(
                episode_path, metadata_path
            )
            query_x = batch[2]
            raw, normalized = extract_query_coordinates(
                query_x, 2048, "xyzrgbXYZ"
            )
            device_batch = [value.to(device) for value in batch]
            with torch.no_grad():
                returned_logits, _ = model(
                    *device_batch,
                    sampled_classes=sampled_classes.cpu().numpy(),
                )
            cache = getattr(model, "last_laplacian_shot_cache", None)
            if cache is None:
                raise RuntimeError("forward did not produce capture cache")
            record = build_record(
                cache, returned_logits, device_batch[3], sampled_classes,
                raw, normalized, metadata, {
                    "source_episode_sha256": hash_rows[filename]["sha256"],
                    "source_metadata_sha256":
                        hash_rows[filename]["metadata_sha256"],
                    "source_bank_manifest_sha256": source_manifest_digest,
                },
            )
            cache_path = staging / ("episode_%06d.pt" % index)
            torch.save(record, cache_path)
            cache_file_hashes.append(file_sha256(cache_path))
            records.append(record)
            model.last_laplacian_shot_cache = None
        state_after = snapshot_state(model)
        parameters_unchanged = (
            state_before["parameters"].keys()
            == state_after["parameters"].keys()
            and all(
                torch.equal(state_before["parameters"][key], value)
                for key, value in state_after["parameters"].items()
            )
        )
        buffers_unchanged = (
            state_before["buffers"].keys() == state_after["buffers"].keys()
            and all(
                torch.equal(state_before["buffers"][key], value)
                for key, value in state_after["buffers"].items()
            )
        )
        if not parameters_unchanged or not buffers_unchanged:
            raise RuntimeError("model parameters or buffers changed")
        manifest = {
            "cache_format_version": 2,
            "evaluation_role": "development",
            "task": "LaplacianShot Multiscale Development Canonical Cache V2",
            "dataset": "S3DIS",
            "cvfold": source_manifest["cvfold"],
            "bank_seed": source_manifest["bank_seed"],
            "base_classes": source_manifest["base_classes"],
            "novel_classes": source_manifest["novel_classes"],
            "class_pairs": source_manifest["class_pairs"],
            "class_pair_count": 15,
            "episodes_per_pair": 50,
            "episode_count": 750,
            "n_way": 2, "k_shot": 1, "n_queries": 1,
            "pc_npts": 2048, "pc_attribs": "xyzrgbXYZ",
            "pc_augm": False,
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_filename": args.checkpoint.name,
            "checkpoint_sha256": checkpoint_digest,
            "checkpoint_fold": args.checkpoint_fold,
            "checkpoint_iteration": int(checkpoint["iteration"]),
            "source_episode_bank_path": str(episode_dir),
            "source_episode_bank_manifest_sha256": source_manifest_digest,
            "source_episode_bank_seed": source_manifest["bank_seed"],
            "source_episode_bank_role": "development",
            "tensor_schema": tensor_schema(records[0]),
            "total_model_forward_count": len(records),
            "expected_model_forward_count": 750,
            "one_forward_per_episode": True,
            "training_enabled": False,
            "optimizer_used": False,
            "backward_used": False,
            "raw_xyz_channels": [0, 1, 2],
            "normalized_xyz_channels": [6, 7, 8],
            "point_order_source": "formal_query_x_before_single_forward",
            "coordinate_hash_definition": "dtype+shape+bytes for raw and normalized",
            "all_episode_hashes": [
                {
                    "episode_index": row["episode_index"],
                    "batch_sha256_v2": row["batch_sha256_v2"],
                    "cache_file_sha256":
                        cache_file_hashes[row["episode_index"]],
                }
                for row in records
            ],
            "source_bank_unchanged": tree_snapshot(episode_dir) == source_before,
            "model_parameters_unchanged": parameters_unchanged,
            "model_buffers_unchanged": buffers_unchanged,
        }
        manifest["manifest_sha256"] = cache_manifest_hash(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if not manifest["source_bank_unchanged"]:
            raise RuntimeError("source development bank changed")
        checkpoint_after = (
            args.checkpoint.stat().st_size, args.checkpoint.stat().st_mtime_ns
        )
        if checkpoint_after != checkpoint_before:
            raise RuntimeError("checkpoint changed")
        if len(list(staging.glob("episode_*.pt"))) != 750:
            raise RuntimeError("staging episode count mismatch")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
