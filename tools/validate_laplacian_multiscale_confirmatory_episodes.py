"""Read-only validator for independent confirmatory episode banks."""

import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from tools.build_laplacian_multiscale_confirmatory_episodes import (
    CONFIRMATORY_SEED,
    EPISODES_PER_PAIR,
    EVALUATION_ROLE,
)
from tools.build_laplacian_multiscale_development_episodes import (
    file_sha256,
    manifest_hash,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode_dir", type=Path, required=True)
    parser.add_argument("--confirmatory_seed", type=int, default=CONFIRMATORY_SEED)
    return parser


def validate_bank(directory, confirmatory_seed=CONFIRMATORY_SEED):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_sha256") != manifest_hash(manifest):
        raise RuntimeError("manifest SHA256 mismatch")
    if (
        manifest.get("evaluation_role") != EVALUATION_ROLE
        or manifest.get("confirmatory_seed") != confirmatory_seed
        or manifest.get("episode_count") != 1500
        or manifest.get("class_pair_count") != 15
        or manifest.get("episodes_per_pair") != EPISODES_PER_PAIR
        or not manifest.get("uses_test_classes")
        or not manifest.get("uses_novel_classes")
        or manifest.get("uses_train_classes")
    ):
        raise RuntimeError("confirmatory protocol mismatch")
    novel = set(manifest["novel_classes"])
    base = set(manifest["base_classes"])
    if novel & base or len(novel) != 6 or len(base) != 6:
        raise RuntimeError("base/novel split mismatch")
    files = sorted(directory.glob("episode_*.h5"))
    if len(files) != 1500:
        raise RuntimeError("confirmatory bank must contain 1500 episodes")
    hash_rows = {row["file"]: row for row in manifest["all_episode_hashes"]}
    pairs = Counter()
    seeds = set()
    episode_hashes = set()
    for index, path in enumerate(files):
        if path.name != "episode_%06d.h5" % index:
            raise RuntimeError("episode files are discontinuous")
        row = hash_rows.get(path.name)
        digest = file_sha256(path)
        if row is None or digest != row["sha256"] or digest in episode_hashes:
            raise RuntimeError("episode hash mismatch or duplicate")
        episode_hashes.add(digest)
        metadata_path = directory / (path.name + ".metadata.json")
        if file_sha256(metadata_path) != row["metadata_sha256"]:
            raise RuntimeError("metadata hash mismatch")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata["evaluation_role"] != EVALUATION_ROLE
            or metadata["confirmatory_seed"] != confirmatory_seed
            or metadata["global_episode_index"] != index
        ):
            raise RuntimeError("confirmatory metadata identity mismatch")
        sampled = set(metadata["sampled_classes"])
        if not sampled <= novel or sampled & base:
            raise RuntimeError("base class leaked into confirmatory episode")
        if set(metadata["support_scene_names"]) & set(
            metadata["query_scene_names"]
        ):
            raise RuntimeError("support/query scene overlap")
        if metadata["episode_seed"] in seeds:
            raise RuntimeError("duplicate episode seed")
        seeds.add(metadata["episode_seed"])
        pairs[metadata["class_pair_id"]] += 1
        with h5py.File(str(path), "r") as stream:
            support = stream["support_ptclouds"][:]
            masks = stream["support_masks"][:]
            query = stream["query_ptclouds"][:]
            labels = stream["query_labels"][:]
            stored = stream["sampled_classes"][:]
        if (
            support.shape != (2, 1, 2048, 9)
            or masks.shape != (2, 1, 2048)
            or query.shape != (2, 2048, 9)
            or labels.shape != (2, 2048)
            or stored.shape != (2,)
        ):
            raise RuntimeError("episode tensor shape mismatch")
        if (
            support.dtype != np.float32 or query.dtype != np.float32
            or masks.dtype != np.int32 or labels.dtype != np.int64
            or stored.dtype != np.int32
        ):
            raise RuntimeError("episode tensor dtype mismatch")
        if not np.isfinite(support).all() or not np.isfinite(query).all():
            raise RuntimeError("episode contains non-finite points")
        if labels.min() < 0 or labels.max() > 2:
            raise RuntimeError("query label range mismatch")
        if list(stored) != metadata["sampled_classes"]:
            raise RuntimeError("sampled_classes metadata mismatch")
    if len(pairs) != 15 or any(
        value != EPISODES_PER_PAIR for value in pairs.values()
    ):
        raise RuntimeError("15x100 class-pair coverage mismatch")
    return {
        "status": "valid",
        "evaluation_role": EVALUATION_ROLE,
        "episode_count": 1500,
        "class_pair_count": 15,
        "unique_episode_seed_count": len(seeds),
    }


def run(args):
    summary = validate_bank(args.episode_dir, args.confirmatory_seed)
    (args.episode_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
