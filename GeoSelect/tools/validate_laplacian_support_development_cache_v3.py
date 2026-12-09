"""Read-only validator for development support/query canonical cache v3."""

import argparse
from collections import Counter
import json
from pathlib import Path

from tools.build_laplacian_support_development_cache_v3 import (
    CHECKPOINT_PROTOCOL, EPISODES_PER_PAIR, EXPECTED_EPISODES,
    EXPECTED_PAIRS, PARENT_TENSORS, SUPPORT_TENSORS, batch_sha256_v3,
    file_sha256, manifest_sha256, support_tensor_sha256, tree_snapshot,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    return parser


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def validate_support_record(record):
    import torch
    shapes = {
        "support_features": (2, 1, 2048, 128),
        "support_masks": (2, 1, 2048),
        "support_xyz_raw": (2, 1, 2048, 3),
        "support_xyz_normalized": (2, 1, 2048, 3),
        "support_episode_labels": (2, 1, 2048),
    }
    dtypes = {
        "support_features": torch.float32,
        "support_masks": torch.int32,
        "support_xyz_raw": torch.float32,
        "support_xyz_normalized": torch.float32,
        "support_episode_labels": torch.int64,
    }
    for name in SUPPORT_TENSORS:
        value = record[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or not value.is_contiguous()
            or not bool(value.isfinite().all())
            or tuple(value.shape) != shapes[name]
            or value.dtype != dtypes[name]
        ):
            raise RuntimeError("invalid support tensor: %s" % name)
    masks, labels = record["support_masks"], record["support_episode_labels"]
    if (
        not bool(((masks == 0) | (masks == 1)).all())
        or not bool((labels[0][masks[0] == 1] == 1).all())
        or not bool((labels[1][masks[1] == 1] == 2).all())
        or not bool((labels > 0).equal(masks == 1))
        or not bool((labels[0] == 1).any())
        or not bool((labels[1] == 2).any())
        or not bool(((labels == 0) | (labels == 1) | (labels == 2)).all())
    ):
        raise RuntimeError("support mask/episode-label mapping mismatch")


def validate_cache_v3(directory):
    import h5py
    import torch
    from tools.validate_laplacian_multiscale_development_cache_v2 import (
        validate_cache,
    )
    directory = Path(directory)
    before = tree_snapshot(directory)
    manifest = json.loads(
        (directory / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("manifest_sha256") != manifest_sha256(manifest):
        raise RuntimeError("v3 manifest hash mismatch")
    if (
        manifest.get("cache_format_version") != 3
        or manifest.get("evaluation_role") != "development"
        or manifest.get("bank_seed") not in (31001, 31002, 32001, 32002)
        or manifest.get("episode_count") != EXPECTED_EPISODES
        or manifest.get("class_pair_count") != EXPECTED_PAIRS
        or manifest.get("episodes_per_pair") != EPISODES_PER_PAIR
        or manifest.get("parent_cache_format_version") != 2
    ):
        raise RuntimeError("v3 development protocol mismatch")
    fold = manifest["cvfold"]
    protocol = CHECKPOINT_PROTOCOL[fold]
    if (
        manifest.get("checkpoint_fold") != fold
        or manifest.get("checkpoint_sha256") != protocol["sha256"]
        or manifest.get("checkpoint_iteration") != protocol["iteration"]
        or file_sha256(Path(manifest["checkpoint_path"])) != protocol["sha256"]
    ):
        raise RuntimeError("checkpoint protocol mismatch")
    parent_dir = Path(manifest["parent_cache_v2_path"])
    source_dir = Path(manifest["source_episode_bank_path"])
    parent_before = tree_snapshot(parent_dir)
    source_before = tree_snapshot(source_dir)
    checkpoint_path = Path(manifest["checkpoint_path"])
    checkpoint_before = (
        checkpoint_path.stat().st_size, checkpoint_path.stat().st_mtime_ns
    )
    if file_sha256(source_dir / "manifest.json") != manifest[
            "source_episode_bank_manifest_sha256"]:
        raise RuntimeError("source development bank manifest hash mismatch")
    validate_cache(parent_dir)
    parent_manifest = json.loads(
        (parent_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        parent_manifest["manifest_sha256"]
        != manifest["parent_cache_manifest_sha256"]
        or parent_manifest["cvfold"] != fold
        or parent_manifest["bank_seed"] != manifest["bank_seed"]
    ):
        raise RuntimeError("parent v2 identity mismatch")
    files = sorted(directory.glob("episode_*.pt"))
    parents = sorted(parent_dir.glob("episode_*.pt"))
    if len(files) != 750 or len(parents) != 750:
        raise RuntimeError("v3/parent episode count mismatch")
    hash_rows = {
        row["episode_index"]: row for row in manifest["all_episode_hashes"]
    }
    identities, batch_hashes, pairs = set(), set(), Counter()
    for index, (path, parent_path) in enumerate(zip(files, parents)):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("v3 episode files are discontinuous")
        record, parent = torch_load(path), torch_load(parent_path)
        row = hash_rows.get(index)
        if row is None or file_sha256(path) != row["cache_file_sha256"]:
            raise RuntimeError("v3 cache episode file hash mismatch")
        identity = (
            record["episode_index"], record["class_pair_id"],
            record["episode_seed"],
        )
        if (
            identity in identities
            or record["episode_index"] != index
            or record["global_episode_index"] != index
            or record["evaluation_role"] != "development"
            or record["cvfold"] != fold
            or record["bank_seed"] != manifest["bank_seed"]
        ):
            raise RuntimeError("v3 episode identity mismatch")
        identities.add(identity)
        pairs[record["class_pair_id"]] += 1
        for name in PARENT_TENSORS:
            if not torch.equal(record[name], parent[name]):
                raise RuntimeError("v3 differs from parent tensor: %s" % name)
        if (
            record["parent_batch_sha256_v2"] != parent["batch_sha256_v2"]
            or record["parent_episode_file_sha256"] != file_sha256(parent_path)
            or row["parent_batch_sha256_v2"]
            != record["parent_batch_sha256_v2"]
        ):
            raise RuntimeError("parent episode hash chain mismatch")
        validate_support_record(record)
        source_path = source_dir / ("episode_%06d.h5" % index)
        with h5py.File(str(source_path), "r") as stream:
            source_clouds = torch.from_numpy(stream["support_ptclouds"][:])
            source_masks = torch.from_numpy(stream["support_masks"][:])
        if (
            not torch.equal(record["support_masks"], source_masks)
            or not torch.equal(
                record["support_xyz_raw"], source_clouds[..., 0:3]
            )
            or not torch.equal(
                record["support_xyz_normalized"], source_clouds[..., 6:9]
            )
        ):
            raise RuntimeError("support tensors differ from formal episode")
        support_hash = support_tensor_sha256(record)
        batch_hash = batch_sha256_v3(record)
        if (
            record["support_tensor_sha256"] != support_hash
            or row["support_tensor_sha256"] != support_hash
            or record["batch_sha256_v3"] != batch_hash
            or row["batch_sha256_v3"] != batch_hash
            or batch_hash in batch_hashes
        ):
            raise RuntimeError("support/v3 batch hash mismatch or duplicate")
        batch_hashes.add(batch_hash)
    if len(pairs) != 15 or any(value != 50 for value in pairs.values()):
        raise RuntimeError("v3 requires 15x50 class-pair coverage")
    integrity = (
        manifest.get("one_forward_per_episode") is True
        and manifest.get("total_model_forward_count") == 750
        and manifest.get("expected_model_forward_count") == 750
        and manifest.get("fresh_parent_alignment_pass_count") == 750
        and manifest.get("support_capture_pass_count") == 750
        and manifest.get("model_parameters_unchanged") is True
        and manifest.get("model_buffers_unchanged") is True
        and manifest.get("source_bank_unchanged") is True
        and manifest.get("parent_cache_v2_unchanged") is True
        and manifest.get("checkpoint_unchanged") is True
        and manifest.get("background_anchor_enabled") is False
    )
    if not integrity:
        raise RuntimeError("v3 execution/integrity metadata mismatch")
    if tree_snapshot(directory) != before:
        raise RuntimeError("validator modified v3 cache")
    if (
        tree_snapshot(parent_dir) != parent_before
        or tree_snapshot(source_dir) != source_before
        or checkpoint_before != (
            checkpoint_path.stat().st_size, checkpoint_path.stat().st_mtime_ns
        )
    ):
        raise RuntimeError("validator input changed")
    return {
        "status": "valid", "evaluation_role": "development",
        "episode_count": 750, "class_pair_count": 15,
        "unique_identity_count": len(identities),
        "unique_batch_hash_count": len(batch_hashes),
    }


def run(args):
    print(json.dumps(validate_cache_v3(args.cache_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
