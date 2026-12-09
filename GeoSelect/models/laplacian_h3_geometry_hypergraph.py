"""H3-GHR V1: parameter-free geometry hypergraph reasoning over frozen H2 nodes."""

import time

import numpy as np
import torch

from models.laplacian_h2_mnp_meso_region import aggregate_meso_probability, hierarchical_residual

CANDIDATES = ("HG000", "HGLOCAL", "HGPLANE", "HGHYB")


def estimate_point_normals_frozen(xyz, neighbor_rank8):
    if neighbor_rank8.ndim != 2 or neighbor_rank8.shape[1] != 8:
        raise ValueError("frozen rank-8 geometry topology required")
    delta = xyz[neighbor_rank8.to(xyz.device, dtype=torch.long)] - xyz[:, None]
    covariance = torch.matmul(delta.transpose(1, 2), delta) / 8.0
    result = torch.linalg.eigh(covariance).eigenvectors[:, :, 0]
    if not bool(result.isfinite().all()): raise RuntimeError("non-finite normals")
    return result


def aggregate_meso_orientation_and_centroid(xyz, point_normals, point_meso, meso_count):
    from tools import scannet_a2_deterministic_runtime_v1 as deterministic_runtime
    ids = point_meso.to(xyz.device, dtype=torch.long)
    if deterministic_runtime.is_enabled():
        original_device = ids.device
        counts = torch.bincount(
            ids.detach().cpu(), minlength=meso_count)
        counts = counts.to(device=original_device, dtype=xyz.dtype)
    else:
        counts = torch.bincount(ids, minlength=meso_count).to(xyz.dtype)
    if bool((counts == 0).any()): raise ValueError("empty meso node")
    centroid = torch.zeros((meso_count, 3), dtype=xyz.dtype, device=xyz.device)
    centroid.index_add_(0, ids, xyz); centroid /= counts[:, None]
    outer = point_normals[:, :, None] * point_normals[:, None, :]
    tensor = torch.zeros((meso_count, 3, 3), dtype=xyz.dtype, device=xyz.device)
    tensor.index_add_(0, ids, outer); tensor /= counts[:, None, None]
    orientation = torch.linalg.eigh(tensor).eigenvectors[:, :, -1]
    if not bool(orientation.isfinite().all() and centroid.isfinite().all()):
        raise RuntimeError("non-finite meso geometry")
    return orientation, centroid


def canonical_meso_adjacency(edge_index, meso_count):
    adjacency = [set() for _ in range(meso_count)]
    for left, right in edge_index.detach().cpu().long().t().tolist():
        if not (0 <= left < meso_count and 0 <= right < meso_count): raise ValueError("edge endpoint")
        if left != right: adjacency[left].add(right); adjacency[right].add(left)
    return tuple(tuple(sorted(values)) for values in adjacency)


def canonicalize_hyperedges(hyperedges):
    return tuple(sorted(set(tuple(sorted(set(map(int, edge)))) for edge in hyperedges if len(set(edge)) >= 3)))


def build_local_hyperedges(adjacency):
    return canonicalize_hyperedges([(center,) + neighbors for center, neighbors in enumerate(adjacency)])


def compute_plane_scores(center, neighbors, orientation, centroid):
    if not neighbors:
        empty = torch.empty(0, dtype=centroid.dtype, device=centroid.device)
        return empty, empty, empty
    ids = torch.tensor(neighbors, dtype=torch.long, device=centroid.device)
    delta = centroid[ids] - centroid[center]
    distance = torch.linalg.vector_norm(delta, dim=1)
    orientation_penalty = 1.0 - torch.abs((orientation[ids] * orientation[center]).sum(1))
    eps = torch.finfo(centroid.dtype).eps
    offset = 0.5 * (torch.abs((delta * orientation[center]).sum(1)) +
                    torch.abs((-delta * orientation[ids]).sum(1))) / (distance + eps)
    orientation_penalty = orientation_penalty.clamp(0, 1); offset = offset.clamp(0, 1)
    return orientation_penalty, offset, torch.maximum(orientation_penalty, offset)


def build_plane_hyperedges(adjacency, orientation, centroid):
    edges, values = [], []
    for center, neighbors in enumerate(adjacency):
        orientation_penalty, offset, score = compute_plane_scores(center, neighbors, orientation, centroid)
        if score.numel() == 0: continue
        threshold = torch.quantile(score, 0.5)
        selected = [node for node, keep in zip(neighbors, (score <= threshold).tolist()) if keep]
        if len(selected) >= 2: edges.append((center,) + tuple(selected))
        values.append((orientation_penalty, offset, score, threshold))
    return canonicalize_hyperedges(edges), values


def normalized_incidence_propagation(node_probability, structural_hyperedges):
    if not structural_hyperedges: return node_probability
    accum = node_probability.clone()  # singleton identity incidence
    degree = torch.ones(node_probability.shape[0], dtype=node_probability.dtype, device=node_probability.device)
    for edge in structural_hyperedges:
        ids = torch.tensor(edge, dtype=torch.long, device=node_probability.device)
        hyper_probability = node_probability[ids].mean(0)
        accum.index_add_(0, ids, hyper_probability.expand(len(edge), -1))
        degree.index_add_(0, ids, torch.ones(len(edge), dtype=degree.dtype, device=degree.device))
    result = accum / degree[:, None]
    result /= result.sum(1, keepdim=True)
    if not bool(result.isfinite().all()): raise RuntimeError("non-finite incidence propagation")
    return result


def h3_geometry_hypergraph_prediction(h2_probability, xyz, neighbor_rank8,
        point_region_id, micro_to_meso_region_id, meso_region_count,
        meso_edge_index, candidate):
    if candidate not in CANDIDATES: raise ValueError("unknown candidate")
    if candidate == "HG000": return h2_probability, {"candidate": candidate, "structural_hyperedge_count": 0, "finite": True}
    point_meso = micro_to_meso_region_id.to(h2_probability.device)[point_region_id.to(h2_probability.device, dtype=torch.long)]
    normal_started = time.perf_counter()
    normals = estimate_point_normals_frozen(xyz, neighbor_rank8)
    orientation, centroid = aggregate_meso_orientation_and_centroid(xyz, normals, point_meso, meso_region_count)
    normal_seconds = time.perf_counter() - normal_started
    construction_started = time.perf_counter()
    adjacency = canonical_meso_adjacency(meso_edge_index, meso_region_count)
    local = build_local_hyperedges(adjacency) if candidate in ("HGLOCAL", "HGHYB") else ()
    plane, plane_values = build_plane_hyperedges(adjacency, orientation, centroid) if candidate in ("HGPLANE", "HGHYB") else ((), [])
    hyperedges = canonicalize_hyperedges(local + plane)
    construction_seconds = time.perf_counter() - construction_started
    if not hyperedges:
        return h2_probability, {"candidate": candidate, "meso_region_count": meso_region_count,
            "existing_meso_edge_count": sum(map(len, adjacency)), "structural_hyperedge_count": 0,
            "local_hyperedge_count": len(local), "plane_hyperedge_count": len(plane),
            "normal_estimation_seconds": normal_seconds, "hypergraph_construction_seconds": construction_seconds,
            "hypergraph_propagation_seconds": 0.0, "feedback_seconds": 0.0, "finite": True}
    meso_pre, _ = aggregate_meso_probability(h2_probability, point_meso, meso_region_count)
    started = time.perf_counter(); meso_post = normalized_incidence_propagation(meso_pre, hyperedges); propagation_seconds = time.perf_counter() - started
    final, feedback_seconds = hierarchical_residual(h2_probability, point_meso, meso_pre, meso_post)
    flattened = [(o, p, s, t) for o, p, s, t in plane_values]
    def mean_part(index): return float(torch.cat([v[index] for v in flattened]).mean().cpu()) if flattened else 0.0
    sizes = [len(edge) for edge in hyperedges]; nodes = set(node for edge in hyperedges for node in edge)
    return final, {"candidate": candidate, "meso_region_count": meso_region_count,
        "existing_meso_edge_count": sum(map(len, adjacency)), "structural_hyperedge_count": len(hyperedges),
        "local_hyperedge_count": len(local), "plane_hyperedge_count": len(plane),
        "hyperedge_size_mean": float(np.mean(sizes)), "hyperedge_size_min": min(sizes), "hyperedge_size_max": max(sizes),
        "incidence_count": sum(sizes), "nodes_in_structural_hyperedges": len(nodes),
        "nodes_in_structural_hyperedges_ratio": len(nodes) / float(meso_region_count),
        "structural_hyperedges_per_node_mean": sum(sizes) / float(meso_region_count),
        "orientation_penalty_mean": mean_part(0), "plane_offset_penalty_mean": mean_part(1),
        "plane_score_mean": mean_part(2), "plane_tau_mean": float(torch.stack([v[3] for v in flattened]).mean().cpu()) if flattened else 0.0,
        "meso_probability_l1_delta_mean": float((meso_post - meso_pre).abs().sum(1).mean().cpu()),
        "point_probability_l1_delta_mean": float((final - h2_probability).abs().sum(1).mean().cpu()),
        "normal_estimation_seconds": normal_seconds, "hypergraph_construction_seconds": construction_seconds,
        "hypergraph_propagation_seconds": propagation_seconds, "feedback_seconds": feedback_seconds,
        "finite": bool(final.isfinite().all())}
