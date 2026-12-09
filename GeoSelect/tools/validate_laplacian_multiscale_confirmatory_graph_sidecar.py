"""Read-only validator for confirmatory rank-8 graph sidecars."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.build_laplacian_multiscale_confirmatory_graph_sidecar import (
    _torch_load,
    validate_graph_record,
)
from tools.build_laplacian_multiscale_development_cache_v2 import (
    cache_manifest_hash,
)
from tools.build_laplacian_multiscale_graph_sidecar import (
    cache_snapshot,
    graph_sha256,
)
from tools.validate_laplacian_multiscale_confirmatory_cache_v2 import (
    validate_cache,
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--sidecar_dir", type=Path, required=True)
    parser.add_argument("--confirmatory_seed", type=int, default=41001)
    return parser


def validate_sidecar(cache_dir, sidecar_dir, confirmatory_seed=41001):
    before = cache_snapshot(cache_dir)
    validate_cache(cache_dir, confirmatory_seed)
    cache_manifest = json.loads(
        (cache_dir / "manifest.json").read_text(encoding="utf-8")
    )
    side_manifest = json.loads(
        (sidecar_dir / "manifest.json").read_text(encoding="utf-8")
    )
    expected = {
        "sidecar_format_version": 1,
        "evaluation_role": "confirmatory",
        "confirmatory_seed": confirmatory_seed,
        "cvfold": cache_manifest["cvfold"],
        "parent_cache_manifest_sha256": cache_manifest["manifest_sha256"],
        "parent_episode_file_count": 1500,
        "episode_count": 1500,
        "class_pair_count": 15,
        "episodes_per_pair": 100,
        "graph_scope": "per_query_cloud",
        "semantic_knn_candidate_count": 9,
        "geometry_knn_candidate_count": 9,
        "neighbors_after_self_removal": 8,
        "local_rank_slice": [0, 2],
        "middle_rank_slice": [2, 8],
        "normalized_xyz_used": False,
    }
    for key, value in expected.items():
        if side_manifest.get(key) != value:
            raise RuntimeError("sidecar manifest mismatch for %s" % key)
    if side_manifest.get("manifest_sha256") != cache_manifest_hash(
        side_manifest
    ):
        raise RuntimeError("sidecar manifest hash mismatch")
    cache_files = sorted(cache_dir.glob("episode_*.pt"))
    side_files = sorted(sidecar_dir.glob("episode_*.pt"))
    if len(cache_files) != 1500 or len(side_files) != 1500:
        raise RuntimeError("cache/sidecar episode count mismatch")
    graph_rows = {
        row["episode_index"]: row for row in side_manifest["all_graph_hashes"]
    }
    pairs = Counter()
    for index, (cache_path, side_path) in enumerate(
        zip(cache_files, side_files)
    ):
        if side_path.name != "episode_%06d.pt" % index:
            raise RuntimeError("sidecar files are discontinuous")
        parent = _torch_load(cache_path)
        sidecar = _torch_load(side_path)
        validate_graph_record(sidecar, parent)
        tensors = [
            sidecar["semantic_neighbor_rank8"],
            sidecar["geometry_neighbor_rank8"],
            sidecar["semantic_neighbor_distance_rank8"],
            sidecar["geometry_neighbor_distance_rank8"],
        ]
        expected_hash = graph_sha256(
            parent["batch_sha256_v2"], index, tensors
        )
        if (
            sidecar["parent_batch_sha256_v2"]
            != parent["batch_sha256_v2"]
            or sidecar["graph_sha256"] != expected_hash
            or index not in graph_rows
            or graph_rows[index]["graph_sha256"] != expected_hash
        ):
            raise RuntimeError("sidecar graph/parent hash mismatch")
        pairs[sidecar["class_pair_id"]] += 1
    if len(pairs) != 15 or any(value != 100 for value in pairs.values()):
        raise RuntimeError("sidecar 15x100 identity coverage mismatch")
    if cache_snapshot(cache_dir) != before:
        raise RuntimeError("parent cache changed during validation")
    return {
        "status": "valid",
        "episode_count": 1500,
        "class_pair_count": 15,
        "evaluation_role": "confirmatory",
    }


def run(args):
    print(json.dumps(
        validate_sidecar(args.cache_dir, args.sidecar_dir, args.confirmatory_seed), indent=2
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
