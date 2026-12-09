"""Parameter-free H-MNP region topology and hierarchical propagation."""

import math
import time

import numpy as np


ALGORITHM_ID = "h_mnp_strongest_reciprocal_basin_v1"


def build_region_topology(neighbors, distances):
    """Build deterministic O(N*K) reciprocal basins and soft graphs on CPU."""
    neighbors = np.ascontiguousarray(neighbors, dtype=np.int64)
    distances = np.ascontiguousarray(distances)
    if neighbors.ndim != 2 or neighbors.shape != distances.shape:
        raise ValueError("neighbors/distances must share [N,K] shape")
    count, width = neighbors.shape
    if width != 8 or np.any(neighbors < 0) or np.any(neighbors >= count):
        raise ValueError("H-MNP requires valid rank-8 point topology")
    reverse = [dict((int(j), rank) for rank, j in enumerate(row))
               for row in neighbors]
    parent = np.arange(count, dtype=np.int64)
    reciprocal_edges = 0
    for source in range(count):
        candidates = []
        for rank, target in enumerate(neighbors[source]):
            reverse_rank = reverse[int(target)].get(source)
            if reverse_rank is not None:
                reciprocal_edges += 1
                candidates.append((rank + reverse_rank,
                                   float(distances[source, rank]),
                                   int(target)))
        if candidates:
            parent[source] = min(candidates)[2]

    root = np.arange(count, dtype=np.int64)
    def find(value):
        while root[value] != value:
            root[value] = root[root[value]]
            value = int(root[value])
        return value
    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            root[max(left, right)] = min(left, right)
    for source, target in enumerate(parent):
        union(source, int(target))
    components = {}
    for point in range(count):
        components.setdefault(find(point), []).append(point)
    ordered = sorted(components.values(), key=lambda points: min(points))
    point_region = np.empty(count, dtype=np.int64)
    for region, points in enumerate(ordered):
        point_region[points] = region
    sizes = np.asarray([len(points) for points in ordered], dtype=np.int64)

    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise RuntimeError("non-finite or negative H-MNP distances")
    weights64 = np.empty((count, width), dtype=np.float64)
    log_weights64 = np.empty((count, width), dtype=np.float64)
    tiny64 = np.finfo(np.float64).tiny
    for source in range(count):
        median = float(np.median(distances[source]))
        if not math.isfinite(median):
            raise RuntimeError("non-finite H-MNP distance median")
        distance_denom = max(median, tiny64)
        costs64 = np.empty(width, dtype=np.float64)
        for rank, target in enumerate(neighbors[source]):
            reverse_rank = reverse[int(target)].get(source)
            reverse_cost = ((reverse_rank + 1) / float(width)
                            if reverse_rank is not None else 1.0)
            costs64[rank] = (
                float(distances[source, rank]) / distance_denom
                + (rank + 1) / float(width) + reverse_cost
            ) / 3.0
        if not np.isfinite(costs64).all():
            raise RuntimeError("non-finite H-MNP point edge cost")
        min_cost = float(costs64.min())
        stable = np.exp(-(costs64 - min_cost))
        denom = float(stable.sum())
        if not math.isfinite(denom) or denom <= 0:
            raise RuntimeError("invalid H-MNP point weight denominator")
        weights64[source] = stable / denom
        log_weights64[source] = -(costs64 - min_cost) - math.log(denom)

    collected_logs = {}
    for source in range(count):
        source_region = int(point_region[source])
        for rank, target in enumerate(neighbors[source]):
            target_region = int(point_region[int(target)])
            if source_region != target_region:
                collected_logs.setdefault(
                    (source_region, target_region), []
                ).append(float(log_weights64[source, rank]))
    edge_pairs = sorted(collected_logs)
    edge_index = np.asarray(edge_pairs, dtype=np.int64).T if edge_pairs else (
        np.empty((2, 0), dtype=np.int64))
    log_raw64 = np.empty(len(edge_pairs), dtype=np.float64)
    for index, pair in enumerate(edge_pairs):
        values = np.asarray(collected_logs[pair], dtype=np.float64)
        maximum = float(values.max())
        log_raw64[index] = (
            maximum + math.log(float(np.exp(values - maximum).sum()))
            - math.log(float(len(values)))
        )
    soft64 = np.empty(len(edge_pairs), dtype=np.float64)
    for region in range(len(ordered)):
        mask = edge_index[0] == region
        if np.any(mask):
            values = log_raw64[mask]
            shifted = np.exp(values - float(values.max()))
            denom = float(shifted.sum())
            if not math.isfinite(denom) or denom <= 0:
                raise RuntimeError("invalid H-MNP region weight denominator")
            soft64[mask] = shifted / denom
    weights = weights64.astype(distances.dtype, copy=False)
    soft = soft64.astype(distances.dtype, copy=False)
    unit = np.ones(len(edge_pairs), dtype=distances.dtype)
    for region in range(len(ordered)):
        mask = edge_index[0] == region
        if np.any(mask):
            unit[mask] /= unit[mask].sum()
    point_sums = weights.sum(axis=1, dtype=np.float64)
    tolerance = np.finfo(distances.dtype).eps * width * 8.0
    region_sums = np.asarray([
        soft[edge_index[0] == region].sum(dtype=np.float64)
        for region in range(len(ordered))
        if np.any(edge_index[0] == region)
    ], dtype=np.float64)
    if (not np.isfinite(weights).all() or not np.isfinite(soft).all()
            or np.any(weights < 0) or np.any(soft < 0)):
        raise RuntimeError("non-finite H-MNP weights")
    if (not np.isfinite(point_sums).all() or np.any(point_sums <= 0)
            or not np.all(np.abs(point_sums - 1.0) <= tolerance)):
        raise RuntimeError("invalid normalized H-MNP point weight rows")
    if (not np.isfinite(region_sums).all() or np.any(region_sums <= 0)
            or not np.all(np.abs(region_sums - 1.0) <= tolerance)):
        raise RuntimeError("invalid normalized H-MNP region weight rows")
    return {
        "strongest_reciprocal_parent": parent,
        "point_region_id": point_region,
        "region_count": len(ordered), "region_sizes": sizes,
        "point_soft_weight_rank8": np.ascontiguousarray(weights),
        "region_edge_index_unit": np.ascontiguousarray(edge_index),
        "region_edge_weight_unit": np.ascontiguousarray(unit),
        "region_edge_index_soft": np.ascontiguousarray(edge_index.copy()),
        "region_edge_weight_soft": np.ascontiguousarray(soft),
        "reciprocal_edge_ratio": reciprocal_edges / float(count * width),
        "region_boundary_edge_ratio": len([
            1 for i in range(count) for j in neighbors[i]
            if point_region[i] != point_region[int(j)]
        ]) / float(count * width),
    }


def aggregate_region_unary(native_unary, point_region_id, region_count):
    import torch
    from tools import scannet_a2_deterministic_runtime_v1 as deterministic_runtime
    result = torch.zeros((region_count, native_unary.shape[1]),
                         dtype=native_unary.dtype, device=native_unary.device)
    ids = point_region_id.to(native_unary.device, dtype=torch.long)
    result.index_add_(0, ids, native_unary)
    if deterministic_runtime.is_enabled():
        original_device = ids.device
        counts = torch.bincount(
            ids.detach().cpu(), minlength=region_count)
        counts = counts.to(device=original_device, dtype=native_unary.dtype)
    else:
        counts = torch.bincount(ids, minlength=region_count).to(native_unary.dtype)
    return result / counts[:, None]


def region_propagation(region_unary, edge_index, edge_weight):
    """Existing Laplacian bound form with official lambda/iteration contract."""
    import torch
    from models.laplacian_shot_refinement import (
        OFFICIAL_LAMBDA, OFFICIAL_MAX_ITER, OFFICIAL_RELATIVE_TOLERANCE,
    )
    assignment = torch.softmax(-region_unary, dim=1)
    old_energy, converged, delta = math.inf, False, math.inf
    started = time.perf_counter()
    edge_index = edge_index.to(region_unary.device, dtype=torch.long)
    edge_weight = edge_weight.to(region_unary.device, dtype=region_unary.dtype)
    for iteration in range(OFFICIAL_MAX_ITER):
        message = torch.zeros_like(assignment)
        if edge_index.shape[1]:
            message.index_add_(0, edge_index[0],
                               edge_weight[:, None] * assignment[edge_index[1]])
        updated = torch.softmax(-region_unary + OFFICIAL_LAMBDA * message, dim=1)
        energy = float((updated * torch.log(updated.clamp_min(1e-20))
                        + region_unary * updated
                        - OFFICIAL_LAMBDA * message * updated).sum().cpu())
        assignment = updated
        if iteration > 1:
            delta = abs(energy - old_energy)
            if delta <= OFFICIAL_RELATIVE_TOLERANCE * abs(old_energy):
                converged = True
                break
        old_energy = energy
    if not bool(assignment.isfinite().all()):
        raise RuntimeError("non-finite region propagation")
    return assignment, {
        "converged": converged, "iteration_count": iteration + 1,
        "runtime_seconds": time.perf_counter() - started,
        "output_finite_ratio": 1.0, "final_convergence_delta": float(delta),
    }


def adaptive_fusion(point_probability, region_probability):
    import torch
    point = point_probability / point_probability.sum(1, keepdim=True)
    region = region_probability / region_probability.sum(1, keepdim=True)
    point_top = torch.topk(point, k=2, dim=1).values
    region_top = torch.topk(region, k=2, dim=1).values
    point_confidence = point_top[:, 0] - point_top[:, 1]
    region_confidence = region_top[:, 0] - region_top[:, 1]
    agreement = (1.0 - 0.5 * (point - region).abs().sum(1)).clamp(0.0, 1.0)
    gate = ((1.0 - point_confidence) * region_confidence * agreement).clamp(0, 1)
    final = (1.0 - gate[:, None]) * point + gate[:, None] * region
    final = final / final.sum(1, keepdim=True).clamp_min(
        torch.finfo(final.dtype).tiny)
    if not bool(final.isfinite().all()):
        raise RuntimeError("non-finite adaptive fusion")
    return final, gate
