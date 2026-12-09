"""Read-only validator for train-mode fixed development episode banks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from tools.build_laplacian_multiscale_development_episodes import (
    EPISODES_PER_PAIR,
    EVALUATION_ROLE,
    file_sha256,
    manifest_hash,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode_dir", type=Path, required=True)
    return parser


def validate_bank(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_sha256") != manifest_hash(manifest):
        raise RuntimeError("manifest SHA256 mismatch")
    if manifest.get("evaluation_role") != EVALUATION_ROLE:
        raise RuntimeError("bank role is not development")
    base = set(manifest["base_classes"])
    novel = set(manifest["novel_classes"])
    if base & novel or len(base) != 6 or len(novel) != 6:
        raise RuntimeError("base/novel split is invalid")
    files = sorted(directory.glob("episode_*.h5"))
    if len(files) != 750:
        raise RuntimeError("development bank must contain 750 episodes")
    hash_rows = {row["file"]: row for row in manifest["all_episode_hashes"]}
    pair_counts = Counter()
    episode_seeds = set()
    episode_hashes = set()
    for index, path in enumerate(files):
        expected_name = "episode_%06d.h5" % index
        if path.name != expected_name or path.name not in hash_rows:
            raise RuntimeError("episode files are missing or discontinuous")
        row = hash_rows[path.name]
        digest = file_sha256(path)
        if digest != row["sha256"] or digest in episode_hashes:
            raise RuntimeError("episode hash mismatch or duplicate")
        episode_hashes.add(digest)
        metadata_path = directory / (path.name + ".metadata.json")
        if file_sha256(metadata_path) != row["metadata_sha256"]:
            raise RuntimeError("episode metadata hash mismatch")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata["evaluation_role"] != EVALUATION_ROLE
            or metadata["global_episode_index"] != index
        ):
            raise RuntimeError("episode role or global index is invalid")
        sampled = set(metadata["sampled_classes"])
        if not sampled <= base or sampled & novel:
            raise RuntimeError("novel class leaked into development episode")
        if set(metadata["support_scene_names"]) & set(
            metadata["query_scene_names"]
        ):
            raise RuntimeError("support/query scene overlap")
        seed = metadata["episode_seed"]
        if seed in episode_seeds:
            raise RuntimeError("duplicate episode seed")
        episode_seeds.add(seed)
        pair_counts[metadata["class_pair_id"]] += 1
        with h5py.File(str(path), "r") as stream:
            support = stream["support_ptclouds"][:]
            masks = stream["support_masks"][:]
            query = stream["query_ptclouds"][:]
            labels = stream["query_labels"][:]
            stored_classes = stream["sampled_classes"][:]
        if (
            support.shape != (2, 1, 2048, 9)
            or masks.shape != (2, 1, 2048)
            or query.shape != (2, 2048, 9)
            or labels.shape != (2, 2048)
            or stored_classes.shape != (2,)
        ):
            raise RuntimeError("episode tensor shape mismatch")
        if (
            support.dtype != np.float32 or query.dtype != np.float32
            or masks.dtype != np.int32 or labels.dtype != np.int64
            or stored_classes.dtype != np.int32
        ):
            raise RuntimeError("episode tensor dtype mismatch")
        if not np.isfinite(support).all() or not np.isfinite(query).all():
            raise RuntimeError("episode contains non-finite points")
        if labels.min() < 0 or labels.max() > 2:
            raise RuntimeError("query label range is invalid")
        if list(stored_classes) != metadata["sampled_classes"]:
            raise RuntimeError("sampled_classes metadata mismatch")
    if len(pair_counts) != 15 or any(
        count != EPISODES_PER_PAIR for count in pair_counts.values()
    ):
        raise RuntimeError("class-pair coverage is invalid")
    return {
        "status": "valid",
        "episode_count": len(files),
        "class_pair_count": len(pair_counts),
        "unique_episode_seed_count": len(episode_seeds),
        "evaluation_role": EVALUATION_ROLE,
    }


def run(args):
    summary = validate_bank(args.episode_dir)
    output = args.episode_dir / "validation_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
