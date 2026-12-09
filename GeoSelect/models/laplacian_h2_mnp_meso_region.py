"""Deterministic parameter-free Level-2 meso regions for H-MNP."""

import time

import numpy as np

from models.laplacian_h_mnp_hierarchical_graph import region_propagation


ALGORITHM_ID = "h2_mnp_mutual_best_meso_region_v1"


def build_meso_topology(point_region_id, region_count, region_sizes,
                        neighbors, distances, micro_edge_index):
    """Build mutual-best meso components using only existing MNP/micro edges."""
    point_region_id = np.asarray(point_region_id, dtype=np.int64)
    region_sizes = np.asarray(region_sizes, dtype=np.int64)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    distances = np.asarray(distances)
    micro_edge_index = np.asarray(micro_edge_index, dtype=np.int64)
    if point_region_id.ndim != 1 or len(region_sizes) != region_count:
        raise ValueError("invalid micro region identity")
    if neighbors.shape != distances.shape or neighbors.shape[0] != len(point_region_id):
        raise ValueError("existing MNP topology shape mismatch")
    if not np.isfinite(distances).all():
        raise ValueError("non-finite MNP distance")
    adjacency = [set() for _ in range(region_count)]
    for source, target in micro_edge_index.T:
        if source != target:
            adjacency[int(source)].add(int(target))
            adjacency[int(target)].add(int(source))
    reverse = [set(map(int, row)) for row in neighbors]
    stats = {}
    for source, row in enumerate(neighbors):
        left = int(point_region_id[source])
        for rank, target_value in enumerate(row):
            target = int(target_value); right = int(point_region_id[target])
            if left == right or right not in adjacency[left]:
                continue
            pair = (min(left, right), max(left, right))
            item = stats.setdefault(pair, [0, 0.0, 0])
            item[1] += float(distances[source, rank])
            item[2] += 1
            if source in reverse[target]:
                item[0] += 1
    choice = np.full(region_count, -1, dtype=np.int64)
    pair_statistics = []
    by_region = [[] for _ in range(region_count)]
    for pair in sorted(stats):
        reciprocal, distance_sum, shared = stats[pair]
        mean_distance = distance_sum / shared
        pair_statistics.append((pair[0], pair[1], reciprocal, mean_distance, shared))
        by_region[pair[0]].append((pair[1], reciprocal, mean_distance, shared))
        by_region[pair[1]].append((pair[0], reciprocal, mean_distance, shared))
    for region, candidates in enumerate(by_region):
        if candidates:
            choice[region] = min(candidates,
                key=lambda x: (-x[1], x[2], -x[3], x[0]))[0]
    parent = np.arange(region_count, dtype=np.int64)
    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]; value = int(parent[value])
        return value
    def union(left, right):
        left, right = find(left), find(right)
        if left != right: parent[max(left, right)] = min(left, right)
    mutual_edges = []
    for left in range(region_count):
        right = int(choice[left])
        if right > left and choice[right] == left:
            mutual_edges.append((left, right)); union(left, right)
    components = {}
    for region in range(region_count):
        components.setdefault(find(region), []).append(region)
    ordered = sorted(components.values(), key=min)
    micro_to_meso = np.empty(region_count, dtype=np.int64)
    for meso, members in enumerate(ordered): micro_to_meso[members] = meso
    meso_sizes_micro = np.asarray([len(x) for x in ordered], dtype=np.int64)
    meso_sizes_points = np.zeros(len(ordered), dtype=np.int64)
    np.add.at(meso_sizes_points, micro_to_meso, region_sizes)
    induced = sorted(set((int(micro_to_meso[a]), int(micro_to_meso[b]))
                         for a, b in micro_edge_index.T
                         if micro_to_meso[a] != micro_to_meso[b]))
    edge_index = (np.asarray(induced, dtype=np.int64).T if induced
                  else np.empty((2, 0), dtype=np.int64))
    weight = np.ones(len(induced), dtype=distances.dtype)
    for source in range(len(ordered)):
        mask = edge_index[0] == source
        if np.any(mask): weight[mask] /= int(mask.sum())
    return {"micro_to_meso_region_id": micro_to_meso,
        "meso_region_count": len(ordered),
        "meso_region_sizes_micro": meso_sizes_micro,
        "meso_region_sizes_points": meso_sizes_points,
        "meso_edge_index_unit": np.ascontiguousarray(edge_index),
        "meso_edge_weight_unit": np.ascontiguousarray(weight),
        "mutual_best_edge_index": (np.asarray(mutual_edges, dtype=np.int64).T
            if mutual_edges else np.empty((2, 0), dtype=np.int64)),
        "pair_statistics": np.asarray(pair_statistics, dtype=np.float64).reshape(-1, 5)}


def aggregate_meso_probability(point_probability, point_meso_id, meso_count):
    import torch
    from tools import scannet_a2_deterministic_runtime_v1 as deterministic_runtime
    started = time.perf_counter()
    ids = point_meso_id.to(point_probability.device, dtype=torch.long)
    result = torch.zeros((meso_count, point_probability.shape[1]),
                         dtype=point_probability.dtype, device=point_probability.device)
    result.index_add_(0, ids, point_probability)
    if deterministic_runtime.is_enabled():
        original_device = ids.device
        counts = torch.bincount(
            ids.detach().cpu(), minlength=meso_count)
        counts = counts.to(device=original_device, dtype=point_probability.dtype)
    else:
        counts = torch.bincount(ids, minlength=meso_count).to(point_probability.dtype)
    result = result / counts[:, None]
    result = result / result.sum(1, keepdim=True)
    return result, time.perf_counter() - started


def hierarchical_residual(point_probability, point_meso_id, meso_pre, meso_post):
    """Stable log-domain p_H2 proportional to p_HREG * post/pre."""
    import torch
    started = time.perf_counter()
    ids = point_meso_id.to(point_probability.device, dtype=torch.long)
    tiny = torch.finfo(point_probability.dtype).tiny
    logits = (torch.log(point_probability.clamp_min(tiny))
              + torch.log(meso_post[ids].clamp_min(tiny))
              - torch.log(meso_pre[ids].clamp_min(tiny)))
    result = torch.softmax(logits, dim=1)
    if not bool(result.isfinite().all()): raise RuntimeError("non-finite H2REG")
    return result, time.perf_counter() - started


def h2reg_prediction(hreg_probability, point_region_id, micro_to_meso,
                     meso_count, edge_index, edge_weight):
    import torch
    point_meso = micro_to_meso.to(hreg_probability.device)[
        point_region_id.to(hreg_probability.device, dtype=torch.long)]
    pre, aggregation_seconds = aggregate_meso_probability(
        hreg_probability, point_meso, meso_count)
    unary = -torch.log(pre.clamp_min(torch.finfo(pre.dtype).tiny))
    post, propagation = region_propagation(unary, edge_index, edge_weight)
    final, feedback_seconds = hierarchical_residual(
        hreg_probability, point_meso, pre, post)
    return final, {"meso_aggregation_seconds": aggregation_seconds,
        "meso_propagation_seconds": propagation["runtime_seconds"],
        "meso_feedback_seconds": feedback_seconds,
        "meso_propagation": propagation}
