"""Build atomic full-mutual normal-plane development geometry sidecars."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from models.laplacian_full_mutual_normal_plane_topology import (
    SELECTION_STATUS, TOPOLOGY_ROLE, build_full_mutual_topology,
    formal_geometry_distances,
)
from tools.run_laplacian_support_anchor_dev_selection import (
    snapshot, stable_hash,
)
from tools.run_laplacian_support_gated_centroid_dev_v2 import (
    load_bank_v2, validate_stable_json,
)


TOPOLOGY_TENSORS = (
    "geometry_neighbor_rank8_full_mutual",
    "geometry_distance_rank8_full_mutual",
)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_v3_dir", type=Path, required=True)
    parser.add_argument("--parent_graph_sidecar", type=Path, required=True)
    parser.add_argument("--normal_plane_audit_dir", type=Path, required=True)
    parser.add_argument("--output_sidecar", type=Path, required=True)
    return parser


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def torch_load(path):
    import torch
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_sha256(value):
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def hash_named_tensor(digest, name, value):
    array = value.detach().cpu().contiguous().numpy()
    digest.update(name.encode("utf-8"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def topology_sha256(record):
    digest = hashlib.sha256()
    for name in (
        "cache_v3_batch_sha256", "parent_graph_sha256",
        "parent_geometry_sha256", "parent_semantic_sha256",
        "evaluation_role", "topology_role", "selection_status",
        "fold", "bank_seed", "episode_index", "episode_seed",
        "class_pair_id", "class_pair_index", "local_neighbor_count",
        "middle_neighbor_count", "output_neighbor_count",
    ):
        digest.update(name.encode("utf-8"))
        digest.update(str(record[name]).encode("utf-8"))
    for name in TOPOLOGY_TENSORS:
        hash_named_tensor(digest, name, record[name])
    return digest.hexdigest()


def manifest_sha256(manifest):
    return stable_hash(manifest, "manifest_sha256")


def validate_audit(directory):
    summary = validate_stable_json(
        directory / "normal_plane_geometry_audit_summary.json"
    )
    cells = validate_stable_json(
        directory / "normal_plane_geometry_audit_cell_results.json"
    )
    metadata = validate_stable_json(directory / "metadata.json")
    episodes = sum(
        1 for line in (
            directory / "normal_plane_geometry_audit_episode_results.jsonl"
        ).open("r", encoding="utf-8") if line.strip()
    )
    gates = summary["audit_gates"]
    if (
        metadata.get("evaluation_role") != "development"
        or metadata.get("audit_only") is not True
        or metadata.get("graph_prediction_executed") is not False
        or metadata.get("query_labels_used_only_after_topology") is not True
        or metadata.get("input_unchanged") is not True
        or episodes != 3000 or cells.get("cell_count") != 30
        or gates.get("normal_plane_supports_topology_v1") is not False
        or gates.get(
            "net_purification_margin_overall_positive"
        ) is not False
    ):
        raise RuntimeError("normal-plane audit provenance gate failed")
    return summary


def make_record(cache_record, parent_graph, indices, distances):
    import torch
    parent_distance = parent_graph["geometry_neighbor_distance_rank8"]
    index_tensor = torch.from_numpy(indices).to(
        dtype=parent_graph["geometry_neighbor_rank8"].dtype
    ).cpu().contiguous()
    distance_rows = [
        formal_geometry_distances(
            cache_record["query_xyz_raw"][cloud],
            index_tensor[cloud],
        ) for cloud in range(index_tensor.shape[0])
    ]
    distance_tensor = torch.stack(distance_rows).to(
        dtype=parent_distance.dtype
    ).cpu().contiguous()
    record = {
        "evaluation_role": "development",
        "topology_role": TOPOLOGY_ROLE,
        "selection_status": SELECTION_STATUS,
        "fold": cache_record["cvfold"],
        "bank_seed": cache_record["bank_seed"],
        "episode_index": cache_record["episode_index"],
        "episode_seed": cache_record["episode_seed"],
        "class_pair_id": str(cache_record["class_pair_id"]),
        "class_pair_index": cache_record["class_pair_index"],
        "cache_v3_batch_sha256": cache_record["batch_sha256_v3"],
        "parent_graph_sha256": parent_graph["graph_sha256"],
        "parent_geometry_sha256": tensor_sha256(
            parent_graph["geometry_neighbor_rank8"]
        ) + ":" + tensor_sha256(parent_distance),
        "parent_semantic_sha256": tensor_sha256(
            parent_graph["semantic_neighbor_rank8"]
        ) + ":" + tensor_sha256(
            parent_graph["semantic_neighbor_distance_rank8"]
        ),
        "geometry_neighbor_rank8_full_mutual": index_tensor,
        "geometry_distance_rank8_full_mutual": distance_tensor,
        "local_neighbor_count": 2, "middle_neighbor_count": 6,
        "output_neighbor_count": 8,
    }
    record["topology_sha256"] = topology_sha256(record)
    return record


def output_inside(output, parent):
    try:
        return os.path.commonpath(
            (str(output.resolve()), str(parent.resolve()))
        ) == str(parent.resolve())
    except ValueError:
        return False


def current_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args):
    import torch
    output = args.output_sidecar.resolve()
    staging = Path(str(output) + ".staging")
    inputs = (
        args.cache_v3_dir.resolve(),
        args.parent_graph_sidecar.resolve(),
        args.normal_plane_audit_dir.resolve(),
    )
    if output.exists() or staging.exists():
        raise RuntimeError("final output and staging must not exist")
    if any(output_inside(output, value) for value in inputs):
        raise RuntimeError("output sidecar must be outside every input")
    before = {str(path): snapshot(path) for path in inputs}
    cache_manifest = json.loads(
        (inputs[0] / "manifest.json").read_text(encoding="utf-8")
    )
    bank = load_bank_v2(
        inputs[0], inputs[1],
        cache_manifest["cvfold"], cache_manifest["bank_seed"],
    )
    audit = validate_audit(inputs[2])
    staging.mkdir(parents=True)
    try:
        records, file_hashes = [], []
        for cache_record, parent_graph in zip(
                bank["records"], bank["graphs"]):
            all_indices, all_distances = [], []
            for cloud in range(2):
                indices, distances = build_full_mutual_topology(
                    cache_record["query_xyz_raw"][cloud].numpy()
                )
                all_indices.append(indices)
                all_distances.append(distances)
            record = make_record(
                cache_record, parent_graph,
                np.stack(all_indices), np.stack(all_distances),
            )
            path = staging / ("episode_%06d.pt" % record["episode_index"])
            torch.save(record, path)
            records.append(record)
            file_hashes.append(file_sha256(path))
        pairs = Counter(record["class_pair_id"] for record in records)
        if len(records) != 750 or len(pairs) != 15 or any(
                value != 50 for value in pairs.values()):
            raise RuntimeError("sidecar requires continuous 15x50 coverage")
        unchanged = {
            str(path): snapshot(path) for path in inputs
        } == before
        if not unchanged:
            raise RuntimeError("builder modified an input")
        manifest = {
            "sidecar_format_version": 1,
            "evaluation_role": "development",
            "topology_role": TOPOLOGY_ROLE,
            "selection_status": SELECTION_STATUS,
            "episode_count": 750, "class_pair_count": 15,
            "episodes_per_pair": 50,
            "cvfold": bank["identity"][0],
            "bank_seed": bank["identity"][1],
            "candidate_k": 32, "audit_scales": [8, 16, 32],
            "output_neighbor_count": 8,
            "local_ring": [0, 2], "middle_ring": [2, 8],
            "full_mutual_for_all_points": True,
            "unstable_fallback_enabled": False,
            "query_labels_used": False, "semantic_features_used": False,
            "model_predictions_used": False,
            "deterministic_knn_backend": "scipy.spatial.cKDTree",
            "knn_device": "cpu", "covariance_device": "cpu",
            "replay_device": "cpu",
            "cross_device_topology_allowed": False,
            "source_cache_v3_path": str(inputs[0]),
            "source_cache_v3_manifest_sha256":
                bank["manifest"]["manifest_sha256"],
            "parent_graph_sidecar_path": str(inputs[1]),
            "parent_graph_manifest_sha256":
                bank["graph_manifest"]["manifest_sha256"],
            "normal_plane_audit_path": str(inputs[2]),
            "normal_plane_audit_summary_sha256": audit["content_sha256"],
            "audit_selection_provenance":
                "post-audit exploratory mutual_np8 result",
            "replacement_contract": {
                "replaced_fields": [
                    "geometry_neighbor_rank8",
                    "geometry_neighbor_distance_rank8",
                ],
                "semantic_fields_unchanged": True,
                "metadata_unchanged": True,
            },
            "tensor_schema": {
                "geometry_neighbor_rank8_full_mutual":
                    {"shape": [2, 2048, 8], "dtype": str(
                        records[0][
                            "geometry_neighbor_rank8_full_mutual"
                        ].dtype)},
                "geometry_distance_rank8_full_mutual":
                    {"shape": [2, 2048, 8], "dtype": str(
                        records[0][
                            "geometry_distance_rank8_full_mutual"
                        ].dtype)},
            },
            "all_topology_hashes": [{
                "episode_index": index,
                "topology_sha256": record["topology_sha256"],
                "sidecar_file_sha256": file_hashes[index],
            } for index, record in enumerate(records)],
            "input_unchanged": unchanged,
            "code_commit": current_commit(),
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        }
        manifest["manifest_sha256"] = manifest_sha256(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        from tools.validate_laplacian_full_mutual_normal_plane_sidecar import (
            validate_sidecar,
        )
        validate_sidecar(inputs[0], inputs[1], inputs[2], staging)
        os.replace(str(staging), str(output))
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
