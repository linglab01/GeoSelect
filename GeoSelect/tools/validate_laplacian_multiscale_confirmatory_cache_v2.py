"""Read-only validator for confirmatory canonical cache v2."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from tools.build_laplacian_multiscale_confirmatory_cache_v2 import (
    CONFIRMATORY_SEED,
    confirmatory_batch_sha256_v2,
)
from tools.build_laplacian_multiscale_development_cache_v2 import (
    CHECKPOINT_PROTOCOL,
    cache_manifest_hash,
    coordinate_sha256,
)
from tools.build_laplacian_multiscale_development_episodes import file_sha256


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--confirmatory_seed", type=int, default=CONFIRMATORY_SEED)
    return parser


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def validate_cache(directory, confirmatory_seed=CONFIRMATORY_SEED):
    manifest = json.loads(
        (directory / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("manifest_sha256") != cache_manifest_hash(manifest):
        raise RuntimeError("confirmatory cache manifest hash mismatch")
    if (
        manifest.get("cache_format_version") != 2
        or manifest.get("evaluation_role") != "confirmatory"
        or manifest.get("confirmatory_seed") != confirmatory_seed
        or manifest.get("episode_count") != 1500
        or manifest.get("class_pair_count") != 15
        or manifest.get("episodes_per_pair") != 100
    ):
        raise RuntimeError("confirmatory cache protocol mismatch")
    fold = manifest["cvfold"]
    protocol = CHECKPOINT_PROTOCOL[fold]
    if (
        manifest["checkpoint_fold"] != fold
        or manifest["checkpoint_sha256"] != protocol["sha256"]
        or manifest["checkpoint_iteration"] != protocol["iteration"]
        or file_sha256(Path(manifest["checkpoint_path"]))
        != protocol["sha256"]
    ):
        raise RuntimeError("checkpoint fold/hash/iteration mismatch")
    source_dir = Path(manifest["source_episode_bank_path"])
    if file_sha256(source_dir / "manifest.json") != manifest[
        "source_episode_bank_manifest_sha256"
    ]:
        raise RuntimeError("source bank manifest hash mismatch")
    novel = set(manifest["novel_classes"])
    base = set(manifest["base_classes"])
    files = sorted(directory.glob("episode_*.pt"))
    if len(files) != 1500:
        raise RuntimeError("confirmatory cache requires 1500 episodes")
    hash_rows = {
        row["episode_index"]: row for row in manifest["all_episode_hashes"]
    }
    identities = set()
    batch_hashes = set()
    pairs = Counter()
    for index, path in enumerate(files):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("cache episodes are discontinuous")
        if (
            index not in hash_rows
            or file_sha256(path) != hash_rows[index]["cache_file_sha256"]
        ):
            raise RuntimeError("cache episode file hash mismatch")
        record = _torch_load(path)
        identity = (
            record["episode_index"], record["class_pair_id"],
            record["episode_seed"],
        )
        if identity in identities:
            raise RuntimeError("duplicate confirmatory identity")
        identities.add(identity)
        if (
            record["episode_index"] != index
            or record["global_episode_index"] != index
            or record["confirmatory_seed"] != confirmatory_seed
            or record["cvfold"] != fold
            or record["evaluation_role"] != "confirmatory"
        ):
            raise RuntimeError("confirmatory identity mismatch")
        sampled = set(record["sampled_classes"].tolist())
        if not sampled <= novel or sampled & base:
            raise RuntimeError("non-novel class in confirmatory cache")
        pairs[record["class_pair_id"]] += 1
        for name in (
            "raw_logits", "query_features", "app_prototypes", "query_y",
            "sampled_classes", "query_xyz_raw", "query_xyz_normalized",
        ):
            value = record[name]
            if (
                value.device.type != "cpu" or not value.is_contiguous()
                or not bool(value.isfinite().all())
            ):
                raise RuntimeError("invalid canonical tensor: %s" % name)
        if (
            record["raw_logits"].shape != (2, 2048, 3)
            or record["query_features"].shape != (2, 2048, 128)
            or record["app_prototypes"].shape != (2, 3, 128)
            or record["query_y"].shape != (2, 2048)
            or record["query_xyz_raw"].shape != (2, 2048, 3)
            or record["query_xyz_normalized"].shape != (2, 2048, 3)
        ):
            raise RuntimeError("canonical tensor shape mismatch")
        if (
            record["raw_logits"].dtype != torch.float32
            or record["query_features"].dtype != torch.float32
            or record["app_prototypes"].dtype != torch.float32
            or record["query_y"].dtype != torch.int64
            or record["sampled_classes"].dtype != torch.int32
            or record["query_xyz_raw"].dtype != torch.float32
            or record["query_xyz_normalized"].dtype != torch.float32
        ):
            raise RuntimeError("canonical tensor dtype mismatch")
        if (
            int(record["query_y"].min()) < 0
            or int(record["query_y"].max()) > 2
        ):
            raise RuntimeError("query label range mismatch")
        if record["coordinate_sha256"] != coordinate_sha256(
            record["query_xyz_raw"], record["query_xyz_normalized"]
        ):
            raise RuntimeError("coordinate hash mismatch")
        digest = confirmatory_batch_sha256_v2(record)
        if record["batch_sha256_v2"] != digest or digest in batch_hashes:
            raise RuntimeError("batch hash mismatch or duplicate")
        batch_hashes.add(digest)
        source_name = "episode_%06d.h5" % index
        if (
            file_sha256(source_dir / source_name)
            != record["source_episode_sha256"]
            or file_sha256(source_dir / (source_name + ".metadata.json"))
            != record["source_metadata_sha256"]
        ):
            raise RuntimeError("source episode/metadata hash mismatch")
    if len(pairs) != 15 or any(value != 100 for value in pairs.values()):
        raise RuntimeError("15x100 pair coverage mismatch")
    if (
        manifest["total_model_forward_count"] != 1500
        or not manifest["source_bank_unchanged"]
        or not manifest["checkpoint_unchanged"]
        or not manifest["model_parameters_unchanged"]
        or not manifest["model_buffers_unchanged"]
    ):
        raise RuntimeError("execution integrity mismatch")
    return {
        "status": "valid",
        "episode_count": 1500,
        "class_pair_count": 15,
        "unique_identity_count": len(identities),
        "unique_batch_hash_count": len(batch_hashes),
    }


def run(args):
    summary = validate_cache(args.cache_dir, args.confirmatory_seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
