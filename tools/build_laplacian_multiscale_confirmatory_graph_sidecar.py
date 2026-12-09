"""Build an atomic rank-8 graph sidecar for confirmatory cache v2."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from models.laplacian_shot_multiscale_dual_graph import build_exclusive_rank8
from tools.build_laplacian_multiscale_development_cache_v2 import (
    cache_manifest_hash,
)
from tools.build_laplacian_multiscale_graph_sidecar import (
    cache_snapshot,
    graph_sha256,
)
from tools.run_paired_laplacian_shot_evaluation import write_json
from tools.validate_laplacian_multiscale_confirmatory_cache_v2 import (
    validate_cache,
)


EXPECTED_EPISODES = 1500
CONFIRMATORY_SEED = 41001
GRAPH_SCOPE = "per_query_cloud"


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--output_sidecar", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confirmatory_seed", type=int, default=CONFIRMATORY_SEED)
    return parser


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_confirmatory_coordinate_cache_v2(cache_dir, confirmatory_seed=CONFIRMATORY_SEED):
    cache_dir = Path(cache_dir)
    validate_cache(cache_dir, confirmatory_seed)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("cache_format_version") != 2
        or manifest.get("evaluation_role") != "confirmatory"
        or manifest.get("confirmatory_seed") != confirmatory_seed
        or manifest.get("episode_count") != EXPECTED_EPISODES
        or manifest.get("class_pair_count") != 15
        or manifest.get("episodes_per_pair") != 100
        or manifest.get("manifest_sha256") != cache_manifest_hash(manifest)
    ):
        raise RuntimeError("confirmatory cache contract mismatch")
    files = sorted(cache_dir.glob("episode_*.pt"))
    if len(files) != EXPECTED_EPISODES:
        raise RuntimeError("confirmatory cache episode count mismatch")
    records = []
    for index, path in enumerate(files):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("confirmatory cache files are discontinuous")
        record = _torch_load(path)
        required = {
            "episode_index", "global_episode_index", "class_pair_index",
            "class_pair_id", "episode_index_within_pair",
            "confirmatory_seed", "episode_seed", "cvfold",
            "evaluation_role", "batch_sha256_v2", "query_features",
            "query_xyz_raw", "query_xyz_normalized",
        }
        if not required.issubset(record):
            raise RuntimeError("confirmatory cache episode is incomplete")
        if (
            record["episode_index"] != index
            or record["global_episode_index"] != index
            or record["confirmatory_seed"] != confirmatory_seed
            or record["cvfold"] != manifest["cvfold"]
            or record["evaluation_role"] != "confirmatory"
            or not 0 <= record["class_pair_index"] <= 14
            or not 0 <= record["episode_index_within_pair"] <= 99
            or not isinstance(record["batch_sha256_v2"], str)
            or len(record["batch_sha256_v2"]) != 64
        ):
            raise RuntimeError("confirmatory cache episode identity mismatch")
        features = record["query_features"]
        raw = record["query_xyz_raw"]
        normalized = record["query_xyz_normalized"]
        if (
            features.shape != (2, 2048, 128)
            or raw.shape != (2, 2048, 3)
            or normalized.shape != (2, 2048, 3)
        ):
            raise RuntimeError("confirmatory graph input shape mismatch")
        for value in (features, raw, normalized):
            if (
                value.device.type != "cpu" or not value.is_contiguous()
                or not bool(value.isfinite().all())
            ):
                raise RuntimeError("confirmatory graph input is invalid")
        records.append(record)
    return manifest, records


def build_sidecar_record(record, device):
    semantic_indices = []
    geometry_indices = []
    semantic_distances = []
    geometry_distances = []
    for cloud in range(2):
        indices, distances = build_exclusive_rank8(
            record["query_features"][cloud].to(device)
        )
        semantic_indices.append(indices.cpu().contiguous())
        semantic_distances.append(distances.cpu().contiguous())
        indices, distances = build_exclusive_rank8(
            record["query_xyz_raw"][cloud].to(device)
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
        "confirmatory_seed": int(record["confirmatory_seed"]),
        "episode_seed": int(record["episode_seed"]),
        "cvfold": int(record["cvfold"]),
        "evaluation_role": "confirmatory",
        "parent_batch_sha256_v2": str(record["batch_sha256_v2"]),
        "semantic_neighbor_rank8": tensors[0],
        "geometry_neighbor_rank8": tensors[1],
        "semantic_neighbor_distance_rank8": tensors[2],
        "geometry_neighbor_distance_rank8": tensors[3],
    }
    result["graph_sha256"] = graph_sha256(
        result["parent_batch_sha256_v2"], result["episode_index"], tensors
    )
    validate_graph_record(result, record)
    return result


def validate_graph_record(sidecar, parent):
    index_names = (
        "semantic_neighbor_rank8", "geometry_neighbor_rank8",
    )
    distance_names = (
        "semantic_neighbor_distance_rank8",
        "geometry_neighbor_distance_rank8",
    )
    self_index = torch.arange(2048)[:, None]
    for name in index_names:
        value = sidecar[name]
        if (
            value.shape != (2, 2048, 8) or value.dtype != torch.int64
            or value.device.type != "cpu" or not value.is_contiguous()
            or int(value.min()) < 0 or int(value.max()) > 2047
            or bool((value == self_index[None]).any())
        ):
            raise RuntimeError("invalid confirmatory rank-8 indices")
        if bool((value[:, :, :2, None] == value[:, :, None, 2:]).any()):
            raise RuntimeError("local/middle rings overlap")
    for name in distance_names:
        value = sidecar[name]
        if (
            value.shape != (2, 2048, 8) or value.dtype != torch.float32
            or value.device.type != "cpu" or not value.is_contiguous()
            or not bool(value.isfinite().all())
            or bool((value[:, :, 1:] < value[:, :, :-1]).any())
        ):
            raise RuntimeError("invalid confirmatory rank-8 distances")
    for key in (
        "episode_index", "global_episode_index", "class_pair_index",
        "class_pair_id", "episode_index_within_pair", "confirmatory_seed",
        "episode_seed", "cvfold", "evaluation_role",
    ):
        if sidecar[key] != parent[key]:
            raise RuntimeError("sidecar/parent identity mismatch")


def run(args):
    output = args.output_sidecar.resolve()
    staging = Path(str(output) + ".staging")
    cache_path = args.cache_dir.resolve()
    if output.exists() or staging.exists():
        raise RuntimeError("sidecar final/staging already exists")
    if output == cache_path or cache_path in output.parents:
        raise RuntimeError("sidecar output must be outside parent cache")
    before = cache_snapshot(cache_path)
    manifest, records = load_confirmatory_coordinate_cache_v2(cache_path, args.confirmatory_seed)
    staging.mkdir(parents=True)
    try:
        device = torch.device(args.device)
        graph_hashes = []
        for record in records:
            sidecar = build_sidecar_record(record, device)
            torch.save(
                sidecar,
                staging / ("episode_%06d.pt" % sidecar["episode_index"]),
            )
            graph_hashes.append({
                "episode_index": sidecar["episode_index"],
                "graph_sha256": sidecar["graph_sha256"],
            })
        unchanged = cache_snapshot(cache_path) == before
        sidecar_manifest = {
            "sidecar_format_version": 1,
            "evaluation_role": "confirmatory",
            "confirmatory_seed": args.confirmatory_seed,
            "cvfold": manifest["cvfold"],
            "graph_scope": GRAPH_SCOPE,
            "graph_scope_source": "sidecar_builder_fixed_protocol",
            "parent_cache_path": str(cache_path),
            "parent_cache_format_version": 2,
            "parent_cache_manifest_sha256": manifest["manifest_sha256"],
            "parent_episode_file_count": 1500,
            "novel_classes": manifest["novel_classes"],
            "base_classes": manifest["base_classes"],
            "class_pairs": manifest["class_pairs"],
            "class_pair_count": 15,
            "episodes_per_pair": 100,
            "episode_count": 1500,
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
            "semantic_feature_source": "query_features",
            "geometry_coordinate_source": "query_xyz_raw",
            "normalized_xyz_used": False,
            "all_graph_hashes": graph_hashes,
            "parent_cache_unchanged": unchanged,
        }
        sidecar_manifest["manifest_sha256"] = cache_manifest_hash(
            sidecar_manifest
        )
        (staging / "manifest.json").write_text(
            json.dumps(sidecar_manifest, indent=2), encoding="utf-8"
        )
        if not unchanged:
            raise RuntimeError("parent cache changed")
        if len(list(staging.glob("episode_*.pt"))) != 1500:
            raise RuntimeError("sidecar staging count mismatch")
        staging.rename(output)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
