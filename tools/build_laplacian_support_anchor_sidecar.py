"""Build deterministic support-only foreground anchor sidecars."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from models.laplacian_support_anchor_selection import (
    MAX_ANCHORS, QUANTIZATION_SCALE,
)


ANCHOR_TENSORS = (
    "anchor_point_indices", "anchor_features_normalized",
    "anchor_episode_labels", "foreground_point_count",
    "unique_candidate_count", "duplicate_count", "duplicate_ratio",
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_v3_dir", type=Path, required=True)
    parser.add_argument("--output_sidecar", type=Path, required=True)
    return parser


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_snapshot(path):
    path = Path(path)
    return {
        item.relative_to(path).as_posix(): (
            item.stat().st_size, item.stat().st_mtime_ns
        )
        for item in sorted(value for value in path.rglob("*") if value.is_file())
    }


def manifest_sha256(manifest):
    value = dict(manifest)
    value.pop("manifest_sha256", None)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode("utf-8")
    ).hexdigest()


def hash_named_tensor(digest, name, value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().contiguous().numpy()
    array = np.ascontiguousarray(value)
    digest.update(name.encode("utf-8"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def anchor_sha256(record):
    digest = hashlib.sha256()
    digest.update(str(record["parent_batch_sha256_v3"]).encode("utf-8"))
    digest.update(str(int(record["episode_index"])).encode("ascii"))
    for name in ANCHOR_TENSORS:
        hash_named_tensor(digest, name, record[name])
    return digest.hexdigest()


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def canonical_cpu(value):
    result = value.detach().cpu().contiguous()
    if not bool(result.isfinite().all()):
        raise RuntimeError("anchor tensor is non-finite")
    return result


def build_record(parent, parent_file_hash):
    from models.laplacian_support_anchor_selection import select_episode_anchors
    identity_names = (
        "episode_index", "global_episode_index", "class_pair_index",
        "class_pair_id", "episode_index_within_pair", "bank_seed",
        "episode_seed", "cvfold", "evaluation_role",
    )
    selected = select_episode_anchors(
        parent["support_features"],
        parent["support_episode_labels"],
    )
    record = {name: parent[name] for name in identity_names}
    record.update({
        name: canonical_cpu(selected[name]) for name in ANCHOR_TENSORS
    })
    record["parent_batch_sha256_v3"] = parent["batch_sha256_v3"]
    record["parent_episode_file_sha256"] = parent_file_hash
    record["anchor_sha256"] = anchor_sha256(record)
    return record


def output_inside_parent(output, parent):
    try:
        return os.path.commonpath(
            (str(output.resolve()), str(parent.resolve()))
        ) == str(parent.resolve())
    except ValueError:
        return False


def run(args):
    import torch
    from tools.validate_laplacian_support_development_cache_v3 import (
        validate_cache_v3,
    )
    parent = args.cache_v3_dir.resolve()
    output = args.output_sidecar.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("final output and staging must not exist")
    if output_inside_parent(output, parent):
        raise RuntimeError("sidecar output must not be inside parent cache")
    validation = validate_cache_v3(parent)
    manifest = json.loads(
        (parent / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        validation["episode_count"] != 750
        or manifest.get("cache_format_version") != 3
        or manifest.get("evaluation_role") != "development"
        or manifest.get("bank_seed") not in (31001, 31002)
        or manifest.get("cvfold") not in (0, 1)
        or manifest.get("class_pair_count") != 15
        or manifest.get("episodes_per_pair") != 50
    ):
        raise RuntimeError("parent development cache v3 protocol mismatch")
    before = tree_snapshot(parent)
    records, file_hashes = [], []
    staging.mkdir(parents=True)
    try:
        for index in range(750):
            parent_path = parent / ("episode_%06d.pt" % index)
            parent_record = torch_load(parent_path)
            if parent_record["episode_index"] != index:
                raise RuntimeError("parent episode identity is discontinuous")
            record = build_record(
                parent_record, file_sha256(parent_path)
            )
            path = staging / ("episode_%06d.pt" % index)
            torch.save(record, path)
            records.append(record)
            file_hashes.append(file_sha256(path))
        unchanged = tree_snapshot(parent) == before
        if not unchanged:
            raise RuntimeError("parent cache changed during anchor selection")
        sidecar_manifest = {
            "sidecar_format_version": 1,
            "evaluation_role": "development",
            "cvfold": manifest["cvfold"],
            "bank_seed": manifest["bank_seed"],
            "episode_count": 750, "class_pair_count": 15,
            "episodes_per_pair": 50,
            "parent_cache_v3_path": str(parent),
            "parent_cache_format_version": 3,
            "parent_cache_manifest_sha256": manifest["manifest_sha256"],
            "parent_episode_file_count": 750,
            "anchor_selection": "support_only_feature_fps",
            "foreground_only": True,
            "background_anchor_enabled": False,
            "max_anchor_count": MAX_ANCHORS,
            "supported_anchor_counts": [8, 16, 32, 64],
            "ordered_prefix_anchor_contract": True,
            "dedup_source": "raw_support_features",
            "dedup_quantization_scale": QUANTIZATION_SCALE,
            "duplicate_tie_break": "lowest_original_point_index",
            "similarity": "cosine",
            "l2_normalization": True,
            "first_anchor": "closest_to_unique_class_centroid",
            "fps_tie_break": "lowest_original_point_index",
            "query_information_used": False,
            "query_labels_used": False,
            "xyz_used": False,
            "random_state_used": False,
            "selection_device": "cpu",
            "replay_device": "cpu",
            "cross_device_selection_allowed": False,
            "all_anchor_hashes": [
                {
                    "episode_index": index,
                    "parent_batch_sha256_v3":
                        record["parent_batch_sha256_v3"],
                    "anchor_sha256": record["anchor_sha256"],
                    "sidecar_file_sha256": file_hashes[index],
                }
                for index, record in enumerate(records)
            ],
            "parent_cache_unchanged": unchanged,
        }
        sidecar_manifest["manifest_sha256"] = manifest_sha256(sidecar_manifest)
        (staging / "manifest.json").write_text(
            json.dumps(sidecar_manifest, indent=2), encoding="utf-8"
        )
        from tools.validate_laplacian_support_anchor_sidecar import (
            validate_sidecar,
        )
        validate_sidecar(parent, staging)
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
