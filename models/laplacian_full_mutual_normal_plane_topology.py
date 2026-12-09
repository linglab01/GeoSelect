"""Full-mutual normal-plane topology derived from the formal audit core."""

import numpy as np

from models.laplacian_normal_plane_geometry_audit import (
    build_label_free_topologies,
)


TOPOLOGY_ROLE = "full_mutual_normal_plane_geometry"
SELECTION_STATUS = "post_audit_exploratory_full_mutual_candidate"


def build_full_mutual_topology(xyz):
    """Apply formal mutual_np8 to all points with no stability fallback."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    placeholder = np.empty((len(xyz), 8), dtype=np.int64)
    for source in range(len(xyz)):
        placeholder[source] = [
            (source + offset + 1) % len(xyz) for offset in range(8)
        ]
    formal = build_label_free_topologies(xyz, placeholder)
    indices = np.ascontiguousarray(formal["mutual_np8"], dtype=np.int64)
    delta = xyz[indices] - xyz[:, None, :]
    distances = np.ascontiguousarray(
        np.sqrt(np.sum(delta * delta, axis=-1)), dtype=np.float64
    )
    if (
        indices.shape != (2048, 8)
        or any(len(set(row.tolist())) != 8 for row in indices)
        or np.any(indices == np.arange(2048)[:, None])
        or int(indices.min()) < 0 or int(indices.max()) >= 2048
        or not np.isfinite(distances).all()
    ):
        raise RuntimeError("invalid full-mutual normal-plane topology")
    return indices, distances


def formal_geometry_distances(xyz, neighbor_indices):
    """Match the existing graph builder's expanded squared-distance semantics."""
    import torch
    from models.laplacian_shot_refinement import (
        expanded_pairwise_squared_euclidean,
    )
    xyz = xyz.detach().to("cpu", non_blocking=False).contiguous()
    neighbor_indices = neighbor_indices.detach().to(
        "cpu", dtype=torch.int64, non_blocking=False
    ).contiguous()
    pairwise = expanded_pairwise_squared_euclidean(xyz, xyz)
    return torch.gather(pairwise, 1, neighbor_indices).sqrt().contiguous()


def apply_full_mutual_geometry(parent_graph_record, replacement_record):
    """Return a copy with only the two formal geometry tensors replaced."""
    import torch
    result = dict(parent_graph_record)
    geometry_indices = replacement_record[
        "geometry_neighbor_rank8_full_mutual"
    ]
    geometry_distances = replacement_record[
        "geometry_distance_rank8_full_mutual"
    ]
    if (
        geometry_indices.shape
        != parent_graph_record["geometry_neighbor_rank8"].shape
        or geometry_indices.dtype
        != parent_graph_record["geometry_neighbor_rank8"].dtype
        or geometry_indices.device
        != parent_graph_record["geometry_neighbor_rank8"].device
        or geometry_distances.shape
        != parent_graph_record["geometry_neighbor_distance_rank8"].shape
        or geometry_distances.dtype
        != parent_graph_record["geometry_neighbor_distance_rank8"].dtype
        or geometry_distances.device
        != parent_graph_record["geometry_neighbor_distance_rank8"].device
    ):
        raise RuntimeError("replacement geometry tensor contract mismatch")
    result["geometry_neighbor_rank8"] = geometry_indices
    result["geometry_neighbor_distance_rank8"] = geometry_distances
    for name in (
        "semantic_neighbor_rank8", "semantic_neighbor_distance_rank8"
    ):
        if not torch.equal(result[name], parent_graph_record[name]):
            raise RuntimeError("adapter changed a semantic graph tensor")
    changed = {
        key for key in result
        if key in parent_graph_record
        and isinstance(result[key], torch.Tensor)
        and not torch.equal(result[key], parent_graph_record[key])
    }
    if changed - {
            "geometry_neighbor_rank8",
            "geometry_neighbor_distance_rank8"}:
        raise RuntimeError("adapter changed a non-geometry tensor")
    return result
