"""Read-only validator for development canonical cache v2."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from tools.build_laplacian_multiscale_development_cache_v2 import (
    CHECKPOINT_PROTOCOL,
    cache_manifest_hash,
    coordinate_sha256,
    development_batch_sha256_v2,
)
from tools.build_laplacian_multiscale_development_episodes import file_sha256


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    return parser


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def validate_cache(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_sha256") != cache_manifest_hash(manifest):
        raise RuntimeError("cache manifest hash mismatch")
    if (
        manifest.get("cache_format_version") != 2
        or manifest.get("evaluation_role") != "development"
        or manifest.get("episode_count") != 750
        or manifest.get("class_pair_count") != 15
        or manifest.get("episodes_per_pair") != 50
    ):
        raise RuntimeError("development cache protocol mismatch")
    fold = manifest["cvfold"]
    if (
        manifest["checkpoint_fold"] != fold
        or manifest["checkpoint_sha256"]
        != CHECKPOINT_PROTOCOL[fold]["sha256"]
    ):
        raise RuntimeError("checkpoint fold/hash mismatch")
    if file_sha256(Path(manifest["checkpoint_path"])) != manifest[
        "checkpoint_sha256"
    ]:
        raise RuntimeError("checkpoint file hash mismatch")
    source_dir = Path(manifest["source_episode_bank_path"])
    source_manifest = source_dir / "manifest.json"
    if file_sha256(source_manifest) != manifest[
        "source_episode_bank_manifest_sha256"
    ]:
        raise RuntimeError("source bank manifest hash mismatch")
    files = sorted(directory.glob("episode_*.pt"))
    if len(files) != 750:
        raise RuntimeError("cache must contain 750 episode files")
    identities = set()
    hashes = set()
    pairs = Counter()
    manifest_hash_rows = {
        row["episode_index"]: row for row in manifest["all_episode_hashes"]
    }
    for index, path in enumerate(files):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("cache episode files are discontinuous")
        record = _torch_load(path)
        if (
            index not in manifest_hash_rows
            or file_sha256(path)
            != manifest_hash_rows[index]["cache_file_sha256"]
        ):
            raise RuntimeError("cache episode file hash mismatch")
        identity = (
            record["episode_index"], record["class_pair_id"],
            record["episode_seed"],
        )
        if identity in identities:
            raise RuntimeError("duplicate episode identity")
        identities.add(identity)
        if (
            record["episode_index"] != index
            or record["global_episode_index"] != index
            or record["bank_seed"] != manifest["bank_seed"]
            or record["cvfold"] != fold
            or record["evaluation_role"] != "development"
        ):
            raise RuntimeError("episode identity metadata mismatch")
        pairs[record["class_pair_id"]] += 1
        tensor_names = (
            "raw_logits", "query_features", "app_prototypes", "query_y",
            "sampled_classes", "query_xyz_raw", "query_xyz_normalized",
        )
        for name in tensor_names:
            value = record[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.device.type != "cpu"
                or not value.is_contiguous()
                or not bool(value.isfinite().all())
            ):
                raise RuntimeError("invalid canonical tensor: %s" % name)
        if (
            record["query_xyz_raw"].shape[-1] != 3
            or record["query_xyz_normalized"].shape
            != record["query_xyz_raw"].shape
            or record["query_y"].shape
            != record["raw_logits"].shape[:2]
        ):
            raise RuntimeError("cache tensor shape mismatch")
        if record["query_y"].min() < 0 or record["query_y"].max() > 2:
            raise RuntimeError("query label range mismatch")
        if record["coordinate_sha256"] != coordinate_sha256(
            record["query_xyz_raw"], record["query_xyz_normalized"]
        ):
            raise RuntimeError("coordinate hash mismatch")
        digest = development_batch_sha256_v2(record)
        if record["batch_sha256_v2"] != digest or digest in hashes:
            raise RuntimeError("batch v2 hash mismatch or duplicate")
        hashes.add(digest)
        source_name = "episode_%06d.h5" % index
        if file_sha256(source_dir / source_name) != record[
            "source_episode_sha256"
        ]:
            raise RuntimeError("source episode hash mismatch")
        if file_sha256(source_dir / (source_name + ".metadata.json")) != record[
            "source_metadata_sha256"
        ]:
            raise RuntimeError("source metadata hash mismatch")
    if len(pairs) != 15 or any(count != 50 for count in pairs.values()):
        raise RuntimeError("15x50 class-pair coverage mismatch")
    if (
        manifest["total_model_forward_count"] != 750
        or not manifest["model_parameters_unchanged"]
        or not manifest["model_buffers_unchanged"]
    ):
        raise RuntimeError("execution integrity metadata mismatch")
    return {
        "status": "valid",
        "episode_count": 750,
        "class_pair_count": 15,
        "unique_identity_count": len(identities),
        "unique_batch_hash_count": len(hashes),
    }


def run(args):
    summary = validate_cache(args.cache_dir)
    (args.cache_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
