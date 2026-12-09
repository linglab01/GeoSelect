"""Build the read-only-parent development support/query canonical cache v3."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np


DEVELOPMENT_SEEDS = (31001, 31002, 32001, 32002)
EXPECTED_EPISODES = 750
EXPECTED_PAIRS = 15
EPISODES_PER_PAIR = 50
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
PARENT_TENSORS = (
    "raw_logits", "query_features", "app_prototypes", "query_y",
    "sampled_classes", "query_xyz_raw", "query_xyz_normalized",
)
SUPPORT_TENSORS = (
    "support_features", "support_masks", "support_xyz_raw",
    "support_xyz_normalized", "support_episode_labels",
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode_dir", type=Path, required=True)
    parser.add_argument("--parent_cache_v2", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint_fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output_cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha256(manifest):
    value = dict(manifest)
    value.pop("manifest_sha256", None)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode("utf-8")
    ).hexdigest()


def tensor_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    return np.ascontiguousarray(value)


def hash_named_tensor(digest, name, value):
    array = tensor_array(value)
    digest.update(name.encode("utf-8"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def support_tensor_sha256(record):
    digest = hashlib.sha256()
    for name in SUPPORT_TENSORS:
        hash_named_tensor(digest, name, record[name])
    return digest.hexdigest()


def batch_sha256_v3(record):
    digest = hashlib.sha256()
    for name in (
        "parent_batch_sha256_v2", "parent_episode_file_sha256",
        "support_tensor_sha256", "global_episode_index", "class_pair_id",
        "bank_seed",
    ):
        digest.update(name.encode("utf-8"))
        digest.update(str(record[name]).encode("utf-8"))
    hash_named_tensor(digest, "sampled_classes", record["sampled_classes"])
    return digest.hexdigest()


def tree_snapshot(path):
    path = Path(path)
    return {
        item.relative_to(path).as_posix(): (
            item.stat().st_size, item.stat().st_mtime_ns
        )
        for item in sorted(value for value in path.rglob("*") if value.is_file())
    }


def state_unchanged(before, after):
    import torch
    return (
        before.keys() == after.keys()
        and all(torch.equal(before[key], after[key]) for key in before)
    )


def is_within(path, parent):
    try:
        os.path.commonpath((str(path.resolve()), str(parent.resolve())))
    except ValueError:
        return False
    return os.path.commonpath(
        (str(path.resolve()), str(parent.resolve()))
    ) == str(parent.resolve())


def validate_output_location(output, episode_dir, parent_cache):
    if is_within(output, episode_dir) or is_within(output, parent_cache):
        raise RuntimeError("output cache must not be inside an input directory")


def load_episode(path, metadata_path):
    import h5py
    import torch
    with h5py.File(str(path), "r") as stream:
        support_clouds = torch.from_numpy(stream["support_ptclouds"][:])
        support_masks = torch.from_numpy(stream["support_masks"][:])
        query_clouds = torch.from_numpy(stream["query_ptclouds"][:])
        query_labels = torch.from_numpy(stream["query_labels"][:])
        sampled_classes = torch.from_numpy(stream["sampled_classes"][:])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model_batch = [
        support_clouds.transpose(2, 3), support_masks,
        query_clouds.transpose(1, 2), query_labels,
    ]
    return model_batch, sampled_classes, support_clouds, support_masks, metadata


def canonical_cpu(value):
    result = value.detach().to("cpu", non_blocking=False).contiguous()
    if not bool(result.isfinite().all()):
        raise RuntimeError("canonical tensor is non-finite")
    return result


def alignment_error(name, fresh, parent):
    import torch
    fresh_cpu = fresh.detach().cpu().contiguous()
    parent_cpu = parent.detach().cpu().contiguous()
    if torch.equal(fresh_cpu, parent_cpu):
        return
    shape = (tuple(fresh_cpu.shape), tuple(parent_cpu.shape))
    dtype = (str(fresh_cpu.dtype), str(parent_cpu.dtype))
    if shape[0] == shape[1]:
        difference = (fresh_cpu.float() - parent_cpu.float()).abs()
        maximum = float(difference.max()) if difference.numel() else 0.0
        denominator = float(parent_cpu.float().norm())
        relative = float(difference.norm()) / max(denominator, 1e-12)
    else:
        maximum, relative = float("inf"), float("inf")
    raise RuntimeError(
        "%s alignment mismatch: shape=%s dtype=%s max_absolute_error=%r "
        "relative_l2_error=%r" % (name, shape, dtype, maximum, relative)
    )


def support_episode_labels(masks):
    import torch
    if masks.dtype != torch.int32:
        raise RuntimeError("formal support mask dtype must remain int32")
    if not bool(((masks == 0) | (masks == 1)).all()):
        raise RuntimeError("support masks must contain only 0/1")
    labels = torch.zeros(masks.shape, dtype=torch.int64)
    labels[0][masks[0] == 1] = 1
    labels[1][masks[1] == 1] = 2
    if not bool((labels[0] == 1).any()) or not bool((labels[1] == 2).any()):
        raise RuntimeError("each support way requires foreground points")
    if not bool((labels > 0).equal(masks == 1)):
        raise RuntimeError("support label/mask mapping mismatch")
    return labels.contiguous()


def build_record(parent, support_cache, support_clouds, support_masks,
                 parent_file_hash):
    import torch
    fresh_support = support_cache.get("support_features")
    if fresh_support is None:
        raise RuntimeError("single forward did not capture support features")
    if tuple(fresh_support.shape) != (2, 1, 2048, 128):
        raise RuntimeError("support feature shape mismatch")
    if fresh_support.dtype != torch.float32:
        raise RuntimeError("support feature dtype mismatch")
    result = dict(parent)
    result.update({
        "support_features": canonical_cpu(fresh_support),
        "support_masks": canonical_cpu(support_masks),
        "support_xyz_raw": canonical_cpu(support_clouds[..., 0:3]),
        "support_xyz_normalized":
            canonical_cpu(support_clouds[..., 6:9]),
        "support_episode_labels":
            support_episode_labels(support_masks).cpu().contiguous(),
        "parent_batch_sha256_v2": parent["batch_sha256_v2"],
        "parent_episode_file_sha256": parent_file_hash,
    })
    for name in PARENT_TENSORS:
        if not torch.equal(result[name], parent[name]):
            raise RuntimeError("parent v2 tensor was overwritten: %s" % name)
    result["support_tensor_sha256"] = support_tensor_sha256(result)
    result["batch_sha256_v3"] = batch_sha256_v3(result)
    return result


def support_tensor_schema(record):
    semantics = {
        "support_features": "[N_way,K_shot,N,128]",
        "support_masks": "[N_way,K_shot,N]",
        "support_xyz_raw": "[N_way,K_shot,N,3]",
        "support_xyz_normalized": "[N_way,K_shot,N,3]",
        "support_episode_labels": "[N_way,K_shot,N]",
    }
    return [
        {
            "name": name, "rank": record[name].ndim,
            "dtype": str(record[name].dtype),
            "shape_semantics": semantics[name],
        }
        for name in SUPPORT_TENSORS
    ]


def run(args):
    import torch
    from tools.build_laplacian_multiscale_development_cache_v2 import (
        validate_checkpoint,
    )
    from tools.run_paired_laplacian_shot_evaluation import (
        configure_model, snapshot_state,
    )
    from tools.validate_laplacian_multiscale_development_cache_v2 import (
        _torch_load, validate_cache,
    )
    from tools.validate_laplacian_multiscale_development_episodes import (
        validate_bank,
    )
    episode_dir = args.episode_dir.resolve()
    parent_dir = args.parent_cache_v2.resolve()
    output = args.output_cache.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("final output and staging must not exist")
    validate_output_location(output, episode_dir, parent_dir)
    bank_summary = validate_bank(episode_dir)
    parent_summary = validate_cache(parent_dir)
    if (
        bank_summary["episode_count"] != EXPECTED_EPISODES
        or parent_summary["episode_count"] != EXPECTED_EPISODES
    ):
        raise RuntimeError("development inputs require 750 episodes")
    source_manifest = json.loads(
        (episode_dir / "manifest.json").read_text(encoding="utf-8")
    )
    parent_manifest = json.loads(
        (parent_dir / "manifest.json").read_text(encoding="utf-8")
    )
    fold, seed = args.checkpoint_fold, source_manifest.get("bank_seed")
    source_manifest_file_hash = file_sha256(episode_dir / "manifest.json")
    checkpoint_protocol = CHECKPOINT_PROTOCOL[fold]
    if (
        source_manifest.get("evaluation_role") != "development"
        or seed not in DEVELOPMENT_SEEDS
        or source_manifest.get("cvfold") != fold
        or source_manifest.get("episode_count") != EXPECTED_EPISODES
        or source_manifest.get("class_pair_count") != EXPECTED_PAIRS
        or source_manifest.get("episodes_per_pair") != EPISODES_PER_PAIR
        or parent_manifest.get("cache_format_version") != 2
        or parent_manifest.get("evaluation_role") != "development"
        or parent_manifest.get("cvfold") != fold
        or parent_manifest.get("bank_seed") != seed
        or parent_manifest.get("source_episode_bank_manifest_sha256")
        != source_manifest_file_hash
        or parent_manifest.get("checkpoint_fold") != fold
        or parent_manifest.get("checkpoint_sha256")
        != checkpoint_protocol["sha256"]
        or parent_manifest.get("checkpoint_iteration")
        != checkpoint_protocol["iteration"]
    ):
        raise RuntimeError("development bank/parent/fold/seed protocol mismatch")
    source_before, parent_before = (
        tree_snapshot(episode_dir), tree_snapshot(parent_dir)
    )
    checkpoint_before = (
        args.checkpoint.stat().st_size, args.checkpoint.stat().st_mtime_ns
    )
    checkpoint, model, checkpoint_hash = validate_checkpoint(
        args.checkpoint, fold
    )
    configure_model(model)
    model.eval()
    model.capture_laplacian_shot_inputs = True
    model.capture_laplacian_support_inputs = True
    device = torch.device(args.device)
    model.to(device)
    state_before = snapshot_state(model)
    parent_rows = {
        row["episode_index"]: row
        for row in parent_manifest["all_episode_hashes"]
    }
    records, file_hashes = [], []
    staging.mkdir(parents=True)
    try:
        for index in range(EXPECTED_EPISODES):
            episode_name = "episode_%06d.h5" % index
            batch, sampled, support_clouds, masks, metadata = load_episode(
                episode_dir / episode_name,
                episode_dir / (episode_name + ".metadata.json"),
            )
            parent_path = parent_dir / ("episode_%06d.pt" % index)
            parent = _torch_load(parent_path)
            if (
                metadata["global_episode_index"] != index
                or parent["global_episode_index"] != index
                or metadata["bank_seed"] != seed
            ):
                raise RuntimeError("continuous episode identity mismatch")
            with torch.no_grad():
                returned, _ = model(
                    *[value.to(device) for value in batch],
                    sampled_classes=sampled.cpu().numpy(),
                )
            query_cache = getattr(model, "last_laplacian_shot_cache", None)
            support_cache = getattr(model, "last_laplacian_support_cache", {})
            if query_cache is None:
                raise RuntimeError("single forward did not capture query tensors")
            alignment_error("returned/raw_logits", returned, parent["raw_logits"])
            for name in ("raw_logits", "query_features", "app_prototypes"):
                alignment_error(name, query_cache[name], parent[name])
            record = build_record(
                parent, support_cache, support_clouds, masks,
                file_sha256(parent_path),
            )
            if parent_rows[index]["batch_sha256_v2"] != record[
                    "parent_batch_sha256_v2"]:
                raise RuntimeError("parent manifest batch hash mismatch")
            path = staging / ("episode_%06d.pt" % index)
            torch.save(record, path)
            file_hashes.append(file_sha256(path))
            records.append(record)
            model.last_laplacian_shot_cache = None
            model.last_laplacian_support_cache = {}
        state_after = snapshot_state(model)
        parameters_unchanged = state_unchanged(
            state_before["parameters"], state_after["parameters"]
        )
        buffers_unchanged = state_unchanged(
            state_before["buffers"], state_after["buffers"]
        )
        source_unchanged = tree_snapshot(episode_dir) == source_before
        parent_unchanged = tree_snapshot(parent_dir) == parent_before
        checkpoint_unchanged = checkpoint_before == (
            args.checkpoint.stat().st_size, args.checkpoint.stat().st_mtime_ns
        )
        if not all((
                parameters_unchanged, buffers_unchanged, source_unchanged,
                parent_unchanged, checkpoint_unchanged)):
            raise RuntimeError("read-only/state integrity gate failed")
        manifest = {
            "cache_format_version": 3,
            "evaluation_role": "development",
            "task": "LaplacianShot Development Support-Query Canonical Cache V3",
            "dataset": "S3DIS",
            "cvfold": fold, "bank_seed": seed,
            "base_classes": source_manifest["base_classes"],
            "novel_classes": source_manifest["novel_classes"],
            "class_pairs": source_manifest["class_pairs"],
            "episode_count": 750, "class_pair_count": 15,
            "episodes_per_pair": 50,
            "parent_cache_v2_path": str(parent_dir),
            "parent_cache_format_version": 2,
            "parent_cache_manifest_sha256":
                parent_manifest["manifest_sha256"],
            "parent_episode_file_count": 750,
            "source_episode_bank_path": str(episode_dir),
            "source_episode_bank_manifest_sha256":
                source_manifest_file_hash,
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_fold": fold,
            "checkpoint_iteration": int(checkpoint["iteration"]),
            "one_forward_per_episode": True,
            "total_model_forward_count": 750,
            "expected_model_forward_count": 750,
            "fresh_parent_alignment_pass_count": 750,
            "support_capture_pass_count": 750,
            "training_enabled": False,
            "optimizer_used": False,
            "backward_used": False,
            "support_tensor_schema": support_tensor_schema(records[0]),
            "support_raw_xyz_channels": [0, 1, 2],
            "support_normalized_xyz_channels": [6, 7, 8],
            "support_label_mapping": {
                "background": 0, "way_0_foreground": 1,
                "way_1_foreground": 2,
            },
            "foreground_anchor_eligible_labels": [1, 2],
            "background_anchor_enabled": False,
            "point_order_preserved": True,
            "source_bank_unchanged": source_unchanged,
            "parent_cache_v2_unchanged": parent_unchanged,
            "checkpoint_unchanged": checkpoint_unchanged,
            "model_parameters_unchanged": parameters_unchanged,
            "model_buffers_unchanged": buffers_unchanged,
            "all_episode_hashes": [
                {
                    "episode_index": index,
                    "parent_batch_sha256_v2":
                        record["parent_batch_sha256_v2"],
                    "support_tensor_sha256":
                        record["support_tensor_sha256"],
                    "batch_sha256_v3": record["batch_sha256_v3"],
                    "cache_file_sha256": file_hashes[index],
                }
                for index, record in enumerate(records)
            ],
        }
        manifest["manifest_sha256"] = manifest_sha256(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        from tools.validate_laplacian_support_development_cache_v3 import (
            validate_cache_v3,
        )
        validate_cache_v3(staging)
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
