"""Read-only replay validator for support foreground anchor sidecars."""

import argparse
from collections import Counter
import json
from pathlib import Path

from tools.build_laplacian_support_anchor_sidecar import (
    ANCHOR_TENSORS, anchor_sha256, file_sha256, manifest_sha256,
    torch_load, tree_snapshot,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_v3_dir", type=Path, required=True)
    parser.add_argument("--sidecar_dir", type=Path, required=True)
    return parser


def validate_manifest_protocol(manifest, parent_manifest):
    expected = {
        "sidecar_format_version": 1,
        "evaluation_role": "development",
        "cvfold": parent_manifest["cvfold"],
        "bank_seed": parent_manifest["bank_seed"],
        "episode_count": 750, "class_pair_count": 15,
        "episodes_per_pair": 50,
        "parent_cache_format_version": 3,
        "parent_cache_manifest_sha256": parent_manifest["manifest_sha256"],
        "parent_episode_file_count": 750,
        "anchor_selection": "support_only_feature_fps",
        "foreground_only": True,
        "background_anchor_enabled": False,
        "max_anchor_count": 64,
        "supported_anchor_counts": [8, 16, 32, 64],
        "ordered_prefix_anchor_contract": True,
        "dedup_source": "raw_support_features",
        "dedup_quantization_scale": 100000,
        "duplicate_tie_break": "lowest_original_point_index",
        "similarity": "cosine", "l2_normalization": True,
        "first_anchor": "closest_to_unique_class_centroid",
        "fps_tie_break": "lowest_original_point_index",
        "query_information_used": False, "query_labels_used": False,
        "xyz_used": False, "random_state_used": False,
        "selection_device": "cpu",
        "replay_device": "cpu",
        "cross_device_selection_allowed": False,
        "parent_cache_unchanged": True,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError("sidecar manifest mismatch for %s" % name)


def validate_sidecar(cache_v3_dir, sidecar_dir):
    import torch
    from models.laplacian_support_anchor_selection import (
        select_episode_anchors,
    )
    from tools.validate_laplacian_support_development_cache_v3 import (
        validate_cache_v3,
    )
    parent, sidecar_dir = Path(cache_v3_dir), Path(sidecar_dir)
    parent_before, sidecar_before = (
        tree_snapshot(parent), tree_snapshot(sidecar_dir)
    )
    validate_cache_v3(parent)
    parent_manifest = json.loads(
        (parent / "manifest.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (sidecar_dir / "manifest.json").read_text(encoding="utf-8")
    )
    validate_manifest_protocol(manifest, parent_manifest)
    if manifest.get("manifest_sha256") != manifest_sha256(manifest):
        raise RuntimeError("sidecar manifest hash mismatch")
    if Path(manifest.get("parent_cache_v3_path", "")).resolve() != parent.resolve():
        raise RuntimeError("sidecar parent cache path mismatch")
    parents = sorted(parent.glob("episode_*.pt"))
    sidecars = sorted(sidecar_dir.glob("episode_*.pt"))
    if len(parents) != 750 or len(sidecars) != 750:
        raise RuntimeError("sidecar requires 750 continuous episodes")
    rows = {row["episode_index"]: row for row in manifest["all_anchor_hashes"]}
    if len(manifest["all_anchor_hashes"]) != 750 or len(rows) != 750:
        raise RuntimeError("all-anchor hash table must contain 750 identities")
    identities, hashes, pairs = set(), set(), Counter()
    identity_names = (
        "episode_index", "global_episode_index", "class_pair_index",
        "class_pair_id", "episode_index_within_pair", "bank_seed",
        "episode_seed", "cvfold", "evaluation_role",
    )
    shapes = {
        "anchor_point_indices": (2, 64),
        "anchor_features_normalized": (2, 64, 128),
        "anchor_episode_labels": (2, 64),
        "foreground_point_count": (2,),
        "unique_candidate_count": (2,),
        "duplicate_count": (2,),
        "duplicate_ratio": (2,),
    }
    dtypes = {
        "anchor_point_indices": torch.int64,
        "anchor_features_normalized": torch.float32,
        "anchor_episode_labels": torch.int64,
        "foreground_point_count": torch.int64,
        "unique_candidate_count": torch.int64,
        "duplicate_count": torch.int64,
        "duplicate_ratio": torch.float32,
    }
    for index, (parent_path, sidecar_path) in enumerate(zip(parents, sidecars)):
        if sidecar_path.name != "episode_%06d.pt" % index:
            raise RuntimeError("sidecar episode identity is discontinuous")
        source, record = torch_load(parent_path), torch_load(sidecar_path)
        row = rows.get(index)
        if (
            row is None
            or file_sha256(sidecar_path) != row["sidecar_file_sha256"]
            or any(record[name] != source[name] for name in identity_names)
            or record["parent_batch_sha256_v3"] != source["batch_sha256_v3"]
            or record["parent_episode_file_sha256"] != file_sha256(parent_path)
        ):
            raise RuntimeError("sidecar parent identity/hash mismatch")
        identity = (
            record["episode_index"], record["class_pair_id"],
            record["episode_seed"],
        )
        if identity in identities:
            raise RuntimeError("duplicate sidecar identity")
        identities.add(identity)
        pairs[record["class_pair_id"]] += 1
        for name in ANCHOR_TENSORS:
            value = record[name]
            if (
                value.device.type != "cpu" or not value.is_contiguous()
                or not bool(value.isfinite().all())
                or tuple(value.shape) != shapes[name]
                or value.dtype != dtypes[name]
            ):
                raise RuntimeError("invalid anchor tensor: %s" % name)
        replay = select_episode_anchors(
            source["support_features"], source["support_episode_labels"]
        )
        if any(
            not torch.equal(record[name], replay[name])
            for name in ANCHOR_TENSORS
        ):
            raise RuntimeError("deterministic anchor replay mismatch")
        indices = record["anchor_point_indices"]
        labels = record["anchor_episode_labels"]
        if (
            int(indices.min()) < 0 or int(indices.max()) > 2047
            or any(torch.unique(indices[row_index]).numel() != 64
                   for row_index in range(2))
            or not bool((labels[0] == 1).all())
            or not bool((labels[1] == 2).all())
            or bool((record["unique_candidate_count"] < 64).any())
        ):
            raise RuntimeError("foreground/prefix anchor contract mismatch")
        digest = anchor_sha256(record)
        if (
            record["anchor_sha256"] != digest
            or row["anchor_sha256"] != digest
            or row["parent_batch_sha256_v3"]
            != record["parent_batch_sha256_v3"]
            or digest in hashes
        ):
            raise RuntimeError("anchor hash mismatch or duplicate")
        hashes.add(digest)
    if len(pairs) != 15 or any(value != 50 for value in pairs.values()):
        raise RuntimeError("sidecar 15x50 coverage mismatch")
    if (
        tree_snapshot(parent) != parent_before
        or tree_snapshot(sidecar_dir) != sidecar_before
    ):
        raise RuntimeError("validator modified an input")
    return {
        "status": "valid", "evaluation_role": "development",
        "episode_count": 750, "class_pair_count": 15,
        "unique_anchor_hash_count": len(hashes),
    }


def run(args):
    print(json.dumps(
        validate_sidecar(args.cache_v3_dir, args.sidecar_dir), indent=2
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
