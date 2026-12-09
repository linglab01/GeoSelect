"""Build an atomic read-only-derived rank-8 graph sidecar."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from models.laplacian_shot_multiscale_dual_graph import build_exclusive_rank8
from tools.build_laplacian_multiscale_development_cache_v2 import (
    cache_manifest_hash,
)
from tools.run_paired_laplacian_shot_evaluation import write_json
from tools.validate_laplacian_multiscale_development_cache_v2 import (
    validate_cache,
)


GRAPH_SCOPE = "per_query_cloud"
EXPECTED_EPISODES = 750


def cache_snapshot(cache_dir):
    return {
        str(path.relative_to(cache_dir)):
            (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(
            item for item in Path(cache_dir).rglob("*") if item.is_file()
        )
    }


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def validate_development_manifest(manifest):
    required = {
        "cache_format_version": 2,
        "evaluation_role": "development",
        "episode_count": EXPECTED_EPISODES,
        "class_pair_count": 15,
        "episodes_per_pair": 50,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise RuntimeError(
                "development cache manifest mismatch for %s" % key
            )
    if manifest.get("manifest_sha256") != cache_manifest_hash(manifest):
        raise RuntimeError("development cache manifest SHA256 mismatch")


def validate_development_record(record, index, manifest):
    required = {
        "episode_index", "global_episode_index", "cvfold", "bank_seed",
        "class_pair_index", "class_pair_id", "episode_index_within_pair",
        "episode_seed", "evaluation_role", "batch_sha256_v2",
        "query_features", "query_xyz_raw", "query_xyz_normalized",
    }
    missing = required - set(record)
    if missing:
        raise RuntimeError(
            "development cache episode missing fields: %s" % sorted(missing)
        )
    if (
        record["episode_index"] != index
        or record["global_episode_index"] != index
        or record["cvfold"] != manifest["cvfold"]
        or record["bank_seed"] != manifest["bank_seed"]
        or record["evaluation_role"] != "development"
    ):
        raise RuntimeError("development episode identity mismatch")
    if (
        not isinstance(record["batch_sha256_v2"], str)
        or len(record["batch_sha256_v2"]) != 64
    ):
        raise RuntimeError("parent batch SHA256 v2 is missing or invalid")
    features = record["query_features"]
    raw = record["query_xyz_raw"]
    normalized = record["query_xyz_normalized"]
    if (
        features.ndim != 3 or raw.ndim != 3 or normalized.ndim != 3
        or features.shape[0:2] != (2, 2048)
        or raw.shape != (2, 2048, 3)
        or normalized.shape != (2, 2048, 3)
    ):
        raise RuntimeError("development coordinate/feature shape mismatch")
    for value in (features, raw, normalized):
        if (
            value.device.type != "cpu" or not value.is_contiguous()
            or not bool(value.isfinite().all())
        ):
            raise RuntimeError("development graph input tensor is invalid")


def load_development_coordinate_cache_v2(cache_dir):
    """Load a formally validated development cache without graph assumptions."""
    cache_dir = Path(cache_dir)
    validate_cache(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("development cache manifest does not exist")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_development_manifest(manifest)
    files = sorted(cache_dir.glob("episode_*.pt"))
    if len(files) != manifest["episode_count"]:
        raise RuntimeError("development cache episode file count mismatch")
    records = []
    for index, path in enumerate(files):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("development cache files are discontinuous")
        record = _torch_load(path)
        validate_development_record(record, index, manifest)
        records.append(record)
    return manifest, records


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--output_sidecar", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def _hash_tensor(digest, value):
    array = value.detach().cpu().contiguous().numpy()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def graph_sha256(parent_hash, episode_index, tensors):
    digest = hashlib.sha256()
    digest.update(str(parent_hash).encode("ascii"))
    digest.update(str(int(episode_index)).encode("ascii"))
    for value in tensors:
        _hash_tensor(digest, value)
    return digest.hexdigest()


def build_sidecar_record(record, device):
    semantic_indices = []
    geometry_indices = []
    semantic_distances = []
    geometry_distances = []
    for cloud_index in range(record["query_features"].shape[0]):
        indices, distances = build_exclusive_rank8(
            record["query_features"][cloud_index].to(device)
        )
        semantic_indices.append(indices.cpu().contiguous())
        semantic_distances.append(distances.cpu().contiguous())
        indices, distances = build_exclusive_rank8(
            record["query_xyz_raw"][cloud_index].to(device)
        )
        geometry_indices.append(indices.cpu().contiguous())
        geometry_distances.append(distances.cpu().contiguous())
    tensors = [
        torch.stack(semantic_indices).long().contiguous(),
        torch.stack(geometry_indices).long().contiguous(),
        torch.stack(semantic_distances).contiguous(),
        torch.stack(geometry_distances).contiguous(),
    ]
    result = {
        "episode_index": int(record["episode_index"]),
        "global_episode_index": int(record["global_episode_index"]),
        "class_pair_index": int(record["class_pair_index"]),
        "class_pair_id": str(record["class_pair_id"]),
        "episode_index_within_pair":
            int(record["episode_index_within_pair"]),
        "bank_seed": int(record["bank_seed"]),
        "episode_seed": int(record["episode_seed"]),
        "cvfold": int(record["cvfold"]),
        "evaluation_role": str(record["evaluation_role"]),
        "parent_batch_sha256_v2": str(record["batch_sha256_v2"]),
        "semantic_neighbor_rank8": tensors[0],
        "geometry_neighbor_rank8": tensors[1],
        "semantic_neighbor_distance_rank8": tensors[2],
        "geometry_neighbor_distance_rank8": tensors[3],
    }
    result["graph_sha256"] = graph_sha256(
        result["parent_batch_sha256_v2"], result["episode_index"], tensors
    )
    return result


def run(args):
    output = args.output_sidecar.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("sidecar output and staging must not exist")
    cache_path = args.cache_dir.resolve()
    if output == cache_path or cache_path in output.parents:
        raise RuntimeError("sidecar output must be outside the parent cache")
    before = cache_snapshot(args.cache_dir)
    manifest, records = load_development_coordinate_cache_v2(args.cache_dir)
    staging.mkdir(parents=True)
    try:
        device = torch.device(args.device)
        graph_hashes = []
        for record in records:
            sidecar = build_sidecar_record(record, device)
            path = staging / ("episode_%06d.pt" % sidecar["episode_index"])
            torch.save(sidecar, path)
            graph_hashes.append({
                "episode_index": sidecar["episode_index"],
                "graph_sha256": sidecar["graph_sha256"],
            })
        sidecar_manifest = {
            "sidecar_format_version": 1,
            "evaluation_role": "development",
            "graph_scope": GRAPH_SCOPE,
            "graph_scope_source": "sidecar_builder_fixed_protocol",
            "parent_cache_path": str(args.cache_dir.resolve()),
            "parent_cache_format_version": 2,
            "parent_cache_manifest_sha256": manifest["manifest_sha256"],
            "parent_episode_file_count": len(records),
            "cvfold": manifest["cvfold"],
            "bank_seed": manifest["bank_seed"],
            "class_pair_count": 15,
            "episodes_per_pair": 50,
            "semantic_knn_candidate_count": 9,
            "geometry_knn_candidate_count": 9,
            "explicit_self_removal": True,
            "neighbors_after_self_removal": 8,
            "local_rank_slice": [0, 2],
            "middle_rank_slice": [2, 8],
            "local_neighbor_count": 2,
            "middle_neighbor_count": 6,
            "directed_graph": True,
            "symmetric_graph": False,
            "edge_weighting": "unit_after_ring_normalization",
            "semantic_feature_source": "query_features",
            "geometry_coordinate_source": "query_xyz_raw",
            "normalized_xyz_used": False,
            "all_graph_hashes": graph_hashes,
        }
        sidecar_manifest["manifest_sha256"] = cache_manifest_hash(
            sidecar_manifest
        )
        write_json(staging / "manifest.json", sidecar_manifest)
        if len(list(staging.glob("episode_*.pt"))) != len(records):
            raise RuntimeError("sidecar episode count mismatch")
        if cache_snapshot(args.cache_dir) != before:
            raise RuntimeError("canonical cache changed")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
