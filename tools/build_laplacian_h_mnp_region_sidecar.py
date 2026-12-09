"""Atomic CPU builder for deterministic H-MNP region sidecars."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from models.laplacian_h_mnp_hierarchical_graph import (
    ALGORITHM_ID, build_region_topology,
)
from tools.build_laplacian_full_mutual_normal_plane_sidecar import (
    file_sha256, manifest_sha256, torch_load,
)
from tools.laplacian_h_mnp_io import load_bank_v2, snapshot


FIELDS = ("point_region_id", "region_sizes", "point_soft_weight_rank8",
          "region_edge_index_unit", "region_edge_weight_unit",
          "region_edge_index_soft", "region_edge_weight_soft")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_v3_dir", type=Path, required=True)
    parser.add_argument("--parent_graph_sidecar", type=Path, required=True)
    parser.add_argument("--full_mutual_sidecar", type=Path, required=True)
    parser.add_argument("--output_sidecar", type=Path, required=True)
    return parser


def tensor_hash(digest, name, value):
    array = value.detach().cpu().contiguous().numpy()
    digest.update(name.encode("utf-8")); digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode()); digest.update(array.tobytes())


def sidecar_sha256(record):
    digest = hashlib.sha256()
    for name in ("evaluation_role", "algorithm_identity", "cvfold",
                 "bank_seed", "episode_index", "episode_seed",
                 "cache_v3_batch_sha256", "parent_graph_sha256",
                 "full_mutual_topology_sha256", "region_count"):
        digest.update(name.encode()); digest.update(str(record[name]).encode())
    for cloud in record["clouds"]:
        for name in FIELDS:
            tensor_hash(digest, name, cloud[name])
    return digest.hexdigest()


def make_cloud(neighbors, distances):
    import torch
    built = build_region_topology(neighbors.numpy(), distances.numpy())
    result = {name: torch.from_numpy(built[name]).cpu().contiguous()
              for name in FIELDS}
    result.update({
        "region_count": built["region_count"],
        "reciprocal_edge_ratio": built["reciprocal_edge_ratio"],
        "region_boundary_edge_ratio": built["region_boundary_edge_ratio"],
    })
    return result


def make_record(cache, parent, mnp):
    started = time.perf_counter()
    clouds = [make_cloud(
        mnp["geometry_neighbor_rank8_full_mutual"][cloud],
        mnp["geometry_distance_rank8_full_mutual"][cloud]) for cloud in range(2)]
    record = {
        "evaluation_role": "development", "algorithm_identity": ALGORITHM_ID,
        "cvfold": cache["cvfold"], "bank_seed": cache["bank_seed"],
        "episode_index": cache["episode_index"],
        "episode_seed": cache["episode_seed"],
        "class_pair_id": str(cache["class_pair_id"]),
        "class_pair_index": cache["class_pair_index"],
        "cache_v3_batch_sha256": cache["batch_sha256_v3"],
        "parent_graph_sha256": parent["graph_sha256"],
        "full_mutual_topology_sha256": mnp["topology_sha256"],
        "region_count": [cloud["region_count"] for cloud in clouds],
        "clouds": clouds,
        "region_construction_runtime_seconds": time.perf_counter() - started,
    }
    record["sidecar_sha256"] = sidecar_sha256(record)
    return record


def run(args):
    from tools.validate_laplacian_full_mutual_normal_plane_sidecar import (
        validate_sidecar as validate_mnp,
    )
    output = args.output_sidecar.resolve(); staging = Path(str(output) + ".staging")
    inputs = tuple(path.resolve() for path in (
        args.cache_v3_dir, args.parent_graph_sidecar, args.full_mutual_sidecar))
    if output.exists() or staging.exists():
        raise RuntimeError("final/staging already exists")
    before = {str(path): snapshot(path) for path in inputs}
    mnp_manifest = json.loads((inputs[2] / "manifest.json").read_text("utf-8"))
    validate_mnp(inputs[0], inputs[1],
                 Path(mnp_manifest["normal_plane_audit_path"]), inputs[2])
    cache_manifest = json.loads((inputs[0] / "manifest.json").read_text("utf-8"))
    bank = load_bank_v2(inputs[0], inputs[1], cache_manifest["cvfold"],
                        cache_manifest["bank_seed"])
    staging.mkdir(parents=True)
    started = time.perf_counter()
    try:
        rows, region_counts = [], []
        import torch
        for index, (cache, parent) in enumerate(zip(bank["records"], bank["graphs"])):
            mnp = torch_load(inputs[2] / ("episode_%06d.pt" % index))
            record = make_record(cache, parent, mnp)
            path = staging / ("episode_%06d.pt" % index); torch.save(record, path)
            rows.append({"episode_index": index, "sidecar_sha256":
                         record["sidecar_sha256"], "file_sha256": file_sha256(path)})
            region_counts.extend(record["region_count"])
        unchanged = {str(path): snapshot(path) for path in inputs} == before
        manifest = {
            "sidecar_format_version": 1, "evaluation_role": "development",
            "algorithm_identity": ALGORITHM_ID,
            "fixed_protocol": {"neighbor_count": 8,
                "parent_choice": "rank_sum,distance,point_index",
                "region_renumber": "minimum_point_index",
                "topology_device": "cpu", "parameter_count": 0},
            "cvfold": bank["identity"][0], "bank_seed": bank["identity"][1],
            "episode_count": 750, "class_pair_count": 15,
            "source_cache_v3_manifest_sha256": bank["manifest"]["manifest_sha256"],
            "parent_graph_manifest_sha256": bank["graph_manifest"]["manifest_sha256"],
            "full_mutual_manifest_sha256": mnp_manifest["manifest_sha256"],
            "contains_ground_truth": False, "contains_prediction": False,
            "contains_learned_feature": False, "query_labels_used": False,
            "region_schema": {"point_region_id": "[2][N]",
                              "region_sizes": "[2][R]",
                              "region_edges": "[2][2,E]"},
            "weight_schema": {"point_soft_weight_rank8": "[2][N,8]",
                              "region_edge_weight": "[2][E]"},
            "runtime_statistics": {"total_seconds": time.perf_counter()-started,
                "mean_region_count": float(np.mean(region_counts))},
            "all_episode_hashes": rows, "input_unchanged": unchanged,
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        }
        manifest["manifest_sha256"] = manifest_sha256(manifest)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
        if not unchanged: raise RuntimeError("builder modified input")
        from tools.validate_laplacian_h_mnp_region_sidecar import validate_sidecar
        validate_sidecar(inputs[0], inputs[1], inputs[2], staging)
        os.replace(str(staging), str(output))
    except BaseException:
        if staging.exists(): shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
