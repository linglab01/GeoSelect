"""Read-only full replay validator for full-mutual geometry sidecars."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from models.laplacian_full_mutual_normal_plane_topology import (
    SELECTION_STATUS, TOPOLOGY_ROLE, apply_full_mutual_geometry,
    build_full_mutual_topology, formal_geometry_distances,
)
from tools.build_laplacian_full_mutual_normal_plane_sidecar import (
    file_sha256, manifest_sha256, tensor_sha256, topology_sha256,
    torch_load, validate_audit,
)
from tools.run_laplacian_support_anchor_dev_selection import snapshot
from tools.run_laplacian_support_gated_centroid_dev_v2 import load_bank_v2


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_v3_dir", type=Path, required=True)
    parser.add_argument("--parent_graph_sidecar", type=Path, required=True)
    parser.add_argument("--normal_plane_audit_dir", type=Path, required=True)
    parser.add_argument("--sidecar_dir", type=Path, required=True)
    return parser


def validate_sidecar(cache_v3_dir, parent_graph_sidecar,
                     normal_plane_audit_dir, sidecar_dir):
    import torch
    inputs = tuple(Path(value).resolve() for value in (
        cache_v3_dir, parent_graph_sidecar, normal_plane_audit_dir,
        sidecar_dir,
    ))
    before = {str(path): snapshot(path) for path in inputs}
    cache_manifest = json.loads(
        (inputs[0] / "manifest.json").read_text(encoding="utf-8")
    )
    bank = load_bank_v2(
        inputs[0], inputs[1],
        cache_manifest["cvfold"], cache_manifest["bank_seed"],
    )
    audit = validate_audit(inputs[2])
    manifest = json.loads(
        (inputs[3] / "manifest.json").read_text(encoding="utf-8")
    )
    expected = {
        "sidecar_format_version": 1,
        "evaluation_role": "development",
        "topology_role": TOPOLOGY_ROLE,
        "selection_status": SELECTION_STATUS,
        "episode_count": 750, "class_pair_count": 15,
        "episodes_per_pair": 50,
        "cvfold": bank["identity"][0], "bank_seed": bank["identity"][1],
        "candidate_k": 32, "audit_scales": [8, 16, 32],
        "output_neighbor_count": 8,
        "local_ring": [0, 2], "middle_ring": [2, 8],
        "full_mutual_for_all_points": True,
        "unstable_fallback_enabled": False,
        "query_labels_used": False, "semantic_features_used": False,
        "model_predictions_used": False,
        "deterministic_knn_backend": "scipy.spatial.cKDTree",
        "knn_device": "cpu", "covariance_device": "cpu",
        "replay_device": "cpu", "cross_device_topology_allowed": False,
        "source_cache_v3_manifest_sha256":
            bank["manifest"]["manifest_sha256"],
        "parent_graph_manifest_sha256":
            bank["graph_manifest"]["manifest_sha256"],
        "normal_plane_audit_summary_sha256": audit["content_sha256"],
        "input_unchanged": True,
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError("full-mutual manifest mismatch for %s" % name)
    if manifest.get("manifest_sha256") != manifest_sha256(manifest):
        raise RuntimeError("full-mutual manifest SHA256 mismatch")
    files = sorted(inputs[3].glob("episode_*.pt"))
    rows = {row["episode_index"]: row
            for row in manifest["all_topology_hashes"]}
    if len(files) != 750 or len(rows) != 750:
        raise RuntimeError("full-mutual sidecar requires 750 episodes")
    pairs, hashes = Counter(), set()
    for index, (cache_record, parent_graph, path) in enumerate(zip(
            bank["records"], bank["graphs"], files)):
        if path.name != "episode_%06d.pt" % index:
            raise RuntimeError("sidecar episodes are discontinuous")
        record, row = torch_load(path), rows[index]
        if (
            record["episode_index"] != index
            or record["fold"] != bank["identity"][0]
            or record["bank_seed"] != bank["identity"][1]
            or record["cache_v3_batch_sha256"]
            != cache_record["batch_sha256_v3"]
            or record["parent_graph_sha256"] != parent_graph["graph_sha256"]
            or file_sha256(path) != row["sidecar_file_sha256"]
        ):
            raise RuntimeError("sidecar episode parent identity mismatch")
        pairs[record["class_pair_id"]] += 1
        expected_indices, expected_distances = [], []
        for cloud in range(2):
            indices, distances = build_full_mutual_topology(
                cache_record["query_xyz_raw"][cloud].numpy()
            )
            expected_indices.append(indices)
            expected_distances.append(distances)
        indices = record["geometry_neighbor_rank8_full_mutual"]
        distances = record["geometry_distance_rank8_full_mutual"]
        replay_indices = torch.from_numpy(np.stack(expected_indices)).to(
            dtype=indices.dtype
        )
        replay_distances = torch.stack([
            formal_geometry_distances(
                cache_record["query_xyz_raw"][cloud],
                replay_indices[cloud],
            ) for cloud in range(2)
        ]).to(dtype=distances.dtype)
        if (
            indices.device.type != "cpu" or distances.device.type != "cpu"
            or not indices.is_contiguous() or not distances.is_contiguous()
            or tuple(indices.shape) != (2, 2048, 8)
            or tuple(distances.shape) != (2, 2048, 8)
            or not torch.equal(indices, replay_indices)
            or not torch.equal(distances, replay_distances)
            or not bool(distances.isfinite().all())
        ):
            raise RuntimeError("strict full-mutual replay mismatch")
        for cloud in range(2):
            if (
                any(torch.unique(indices[cloud, source]).numel() != 8
                    for source in range(2048))
                or bool((indices[cloud] == torch.arange(2048)[:, None]).any())
                or int(indices[cloud].min()) < 0
                or int(indices[cloud].max()) >= 2048
            ):
                raise RuntimeError("invalid full-mutual neighbor identity")
        formal_distance = torch.stack([
            formal_geometry_distances(
                cache_record["query_xyz_raw"][cloud], indices[cloud]
            ) for cloud in range(2)
        ]).to(distances.dtype)
        if not torch.equal(distances, formal_distance):
            raise RuntimeError("geometry distance does not match new neighbors")
        if (
            record["parent_geometry_sha256"] != tensor_sha256(
                parent_graph["geometry_neighbor_rank8"]
            ) + ":" + tensor_sha256(
                parent_graph["geometry_neighbor_distance_rank8"]
            )
            or record["parent_semantic_sha256"] != tensor_sha256(
                parent_graph["semantic_neighbor_rank8"]
            ) + ":" + tensor_sha256(
                parent_graph["semantic_neighbor_distance_rank8"]
            )
        ):
            raise RuntimeError("parent graph tensor hash mismatch")
        adapted = apply_full_mutual_geometry(parent_graph, record)
        if any(
            not torch.equal(adapted[name], parent_graph[name])
            for name in (
                "semantic_neighbor_rank8",
                "semantic_neighbor_distance_rank8",
            )
        ):
            raise RuntimeError("adapter changed semantic graph")
        digest = topology_sha256(record)
        if (
            record["topology_sha256"] != digest
            or row["topology_sha256"] != digest or digest in hashes
        ):
            raise RuntimeError("topology hash mismatch or duplicate")
        hashes.add(digest)
    if len(pairs) != 15 or any(value != 50 for value in pairs.values()):
        raise RuntimeError("sidecar requires 15x50 class-pair coverage")
    if {str(path): snapshot(path) for path in inputs} != before:
        raise RuntimeError("validator modified an input")
    return {
        "status": "valid", "evaluation_role": "development",
        "episode_count": 750, "class_pair_count": 15,
        "unique_topology_hash_count": len(hashes),
    }


def run(args):
    print(json.dumps(validate_sidecar(
        args.cache_v3_dir, args.parent_graph_sidecar,
        args.normal_plane_audit_dir, args.sidecar_dir,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
