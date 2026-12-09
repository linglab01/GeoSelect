"""Build canonical coordinate cache v2 from a confirmatory episode bank."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from tools.build_laplacian_multiscale_development_cache_v2 import (
    CHECKPOINT_PROTOCOL,
    cache_manifest_hash,
    canonical_cpu,
    coordinate_sha256,
    load_development_episode,
    tensor_schema,
    validate_checkpoint,
)
from tools.build_laplacian_multiscale_development_episodes import (
    file_sha256,
    tree_snapshot,
)
from tools.run_laplacian_coordinate_cache_v2 import extract_query_coordinates
from tools.run_paired_laplacian_shot_evaluation import (
    configure_model,
    snapshot_state,
)
from tools.validate_laplacian_multiscale_confirmatory_episodes import (
    validate_bank,
)


EXPECTED_EPISODES = 1500
CONFIRMATORY_SEED = 41001
CONFIRMATORY_BANK_MANIFEST_SHA256 = {
    0: "e84ce1fb2ede823a3f34ae73a0f48f0ccd50e688ce1fe955875defbda13e1d54",
    1: "0d7cc4e545b85b6a427c0386ec554a60ef8db0a2799aa6d9b0e1b3a4e5fb7d96",
}


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint_fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output_cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confirmatory_seed", type=int, default=CONFIRMATORY_SEED)
    return parser


def _hash_tensor(digest, value):
    array = value.detach().cpu().contiguous().numpy()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def confirmatory_batch_sha256_v2(record):
    digest = hashlib.sha256()
    for key in (
        "source_episode_sha256", "source_metadata_sha256",
        "source_bank_manifest_sha256", "coordinate_sha256",
        "class_pair_id", "evaluation_role",
    ):
        digest.update(str(record[key]).encode("utf-8"))
    for key in (
        "episode_index", "global_episode_index", "class_pair_index",
        "episode_index_within_pair", "confirmatory_seed", "episode_seed",
        "cvfold",
    ):
        digest.update(str(int(record[key])).encode("ascii"))
    for key in (
        "raw_logits", "query_features", "app_prototypes", "query_y",
        "sampled_classes", "query_xyz_raw", "query_xyz_normalized",
    ):
        _hash_tensor(digest, record[key])
    return digest.hexdigest()


def build_record(cache, returned_logits, query_y, sampled_classes, raw,
                 normalized, metadata, hashes):
    if not torch.equal(returned_logits, cache["raw_logits"]):
        raise RuntimeError("returned/captured raw_logits differ")
    result = {
        "raw_logits": canonical_cpu(cache["raw_logits"]),
        "query_features": canonical_cpu(cache["query_features"]),
        "app_prototypes": canonical_cpu(cache["app_prototypes"]),
        "query_y": canonical_cpu(query_y),
        "sampled_classes": canonical_cpu(sampled_classes),
        "query_xyz_raw": canonical_cpu(raw),
        "query_xyz_normalized": canonical_cpu(normalized),
    }
    for key in (
        "global_episode_index", "class_pair_index", "class_pair_id",
        "episode_index_within_pair", "confirmatory_seed", "episode_seed",
        "cvfold", "evaluation_role",
    ):
        result[key] = metadata[key]
    result["episode_index"] = metadata["global_episode_index"]
    result.update(hashes)
    result["coordinate_sha256"] = coordinate_sha256(raw, normalized)
    result["batch_sha256_v2"] = confirmatory_batch_sha256_v2(result)
    return result


def _state_group_equal(before, after, group):
    return (
        before[group].keys() == after[group].keys()
        and all(
            torch.equal(before[group][key], after[group][key])
            for key in before[group]
        )
    )


def run(args):
    episode_dir = args.episode_dir.resolve()
    output = args.output_cache.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("confirmatory cache final/staging already exists")
    if output == episode_dir or episode_dir in output.parents:
        raise RuntimeError("output cache must be outside episode bank")
    validation = validate_bank(episode_dir, args.confirmatory_seed)
    if validation["episode_count"] != EXPECTED_EPISODES:
        raise RuntimeError("confirmatory source must contain 1500 episodes")
    source_manifest_path = episode_dir / "manifest.json"
    source_manifest = json.loads(
        source_manifest_path.read_text(encoding="utf-8")
    )
    if (
        source_manifest.get("evaluation_role") != "confirmatory"
        or source_manifest.get("confirmatory_seed") != args.confirmatory_seed
        or source_manifest.get("cvfold") != args.checkpoint_fold
        or (args.confirmatory_seed == CONFIRMATORY_SEED
            and source_manifest.get("manifest_sha256")
            != CONFIRMATORY_BANK_MANIFEST_SHA256[args.checkpoint_fold])
    ):
        raise RuntimeError("confirmatory role/seed/fold gate failed")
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
    source_hashes = {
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
                    "source_episode_sha256":
                        source_hashes[filename]["sha256"],
                    "source_metadata_sha256":
                        source_hashes[filename]["metadata_sha256"],
                    "source_bank_manifest_sha256": source_manifest_digest,
                },
            )
            cache_path = staging / ("episode_%06d.pt" % index)
            torch.save(record, cache_path)
            records.append(record)
            cache_file_hashes.append(file_sha256(cache_path))
            model.last_laplacian_shot_cache = None
        state_after = snapshot_state(model)
        parameters_unchanged = _state_group_equal(
            state_before, state_after, "parameters"
        )
        buffers_unchanged = _state_group_equal(
            state_before, state_after, "buffers"
        )
        if not parameters_unchanged or not buffers_unchanged:
            raise RuntimeError("model state changed")
        manifest = {
            "cache_format_version": 2,
            "evaluation_role": "confirmatory",
            "confirmatory_seed": args.confirmatory_seed,
            "dataset": "S3DIS",
            "cvfold": source_manifest["cvfold"],
            "novel_classes": source_manifest["novel_classes"],
            "base_classes": source_manifest["base_classes"],
            "class_pairs": source_manifest["class_pairs"],
            "class_pair_count": 15,
            "episodes_per_pair": 100,
            "episode_count": 1500,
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
            "source_episode_bank_seed": args.confirmatory_seed,
            "source_episode_bank_role": "confirmatory",
            "tensor_schema": tensor_schema(records[0]),
            "total_model_forward_count": len(records),
            "expected_model_forward_count": 1500,
            "one_forward_per_episode": True,
            "training_enabled": False,
            "optimizer_used": False,
            "backward_used": False,
            "raw_xyz_channels": [0, 1, 2],
            "normalized_xyz_channels": [6, 7, 8],
            "point_order_source": "formal_query_x_before_single_forward",
            "coordinate_hash_definition":
                "dtype+shape+bytes for raw and normalized",
            "all_episode_hashes": [
                {
                    "episode_index": row["episode_index"],
                    "batch_sha256_v2": row["batch_sha256_v2"],
                    "cache_file_sha256": cache_file_hashes[index],
                }
                for index, row in enumerate(records)
            ],
            "source_bank_unchanged": tree_snapshot(episode_dir) == source_before,
            "checkpoint_unchanged": (
                args.checkpoint.stat().st_size,
                args.checkpoint.stat().st_mtime_ns,
            ) == checkpoint_before,
            "model_parameters_unchanged": parameters_unchanged,
            "model_buffers_unchanged": buffers_unchanged,
        }
        manifest["manifest_sha256"] = cache_manifest_hash(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if (
            not manifest["source_bank_unchanged"]
            or not manifest["checkpoint_unchanged"]
        ):
            raise RuntimeError("source bank or checkpoint changed")
        if len(list(staging.glob("episode_*.pt"))) != 1500:
            raise RuntimeError("staging episode count mismatch")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
