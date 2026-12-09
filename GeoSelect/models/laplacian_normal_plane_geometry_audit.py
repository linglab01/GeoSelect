"""Deterministic label-free normal-plane geometry topology audit core."""

import numpy as np


CANDIDATE_K = 32
AUDIT_SCALES = (8, 16, 32)
OUTPUT_NEIGHBORS = 8
EPSILON = 1e-12


def deterministic_knn32(xyz):
    """CPU-float64 cKDTree candidates ordered by (squared distance, index)."""
    from scipy.spatial import cKDTree
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    if xyz.shape != (2048, 3):
        raise ValueError("xyz must have shape [2048,3]")
    _, queried = cKDTree(xyz).query(xyz, k=33, workers=1)
    result = np.empty((len(xyz), CANDIDATE_K), dtype=np.int64)
    squared = np.empty((len(xyz), CANDIDATE_K), dtype=np.float64)
    for source in range(len(xyz)):
        candidates = [int(value) for value in queried[source] if int(value) != source]
        candidates = sorted(
            set(candidates),
            key=lambda target: (
                float(np.sum((xyz[target] - xyz[source]) ** 2)), target
            ),
        )
        if len(candidates) < CANDIDATE_K:
            raise RuntimeError("cKDTree query did not yield 32 non-self points")
        result[source] = candidates[:CANDIDATE_K]
        squared[source] = [
            float(np.sum((xyz[target] - xyz[source]) ** 2))
            for target in result[source]
        ]
    return np.ascontiguousarray(result), np.ascontiguousarray(squared)


def multiscale_local_geometry(xyz, neighbors):
    """Compute all scale covariances from cumulative sums/outer products."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64)
    neighbor_xyz = xyz[neighbors]
    cumulative_sum = np.cumsum(neighbor_xyz, axis=1)
    outer = neighbor_xyz[..., :, None] * neighbor_xyz[..., None, :]
    cumulative_outer = np.cumsum(outer, axis=1)
    output = {}
    for scale in AUDIT_SCALES:
        mean = cumulative_sum[:, scale - 1] / scale
        covariance = (
            cumulative_outer[:, scale - 1] / scale
            - mean[..., :, None] * mean[..., None, :]
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        smallest, middle, largest = (
            eigenvalues[:, 0], eigenvalues[:, 1], eigenvalues[:, 2]
        )
        valid = (
            np.isfinite(eigenvalues).all(axis=1)
            & np.isfinite(eigenvectors).all(axis=(1, 2))
            & (largest > EPSILON)
        )
        denominator = np.maximum(largest, EPSILON)
        total = np.maximum(largest + middle + smallest, EPSILON)
        output[scale] = {
            "normal": np.ascontiguousarray(eigenvectors[:, :, 0]),
            "lambda_max": largest, "lambda_mid": middle,
            "lambda_min": smallest,
            "planarity": (middle - smallest) / denominator,
            "scattering": smallest / denominator,
            "linearity": (largest - middle) / denominator,
            "curvature": smallest / total, "valid": valid,
            "covariance": covariance,
        }
    return output


def normal_angle_degrees(first, second):
    cosine = np.clip(np.abs(np.sum(first * second, axis=-1)), 0.0, 1.0)
    return np.degrees(np.arccos(cosine))


def normal_stability(geometry):
    angles = {
        "angle_8_16": normal_angle_degrees(
            geometry[8]["normal"], geometry[16]["normal"]
        ),
        "angle_16_32": normal_angle_degrees(
            geometry[16]["normal"], geometry[32]["normal"]
        ),
        "angle_8_32": normal_angle_degrees(
            geometry[8]["normal"], geometry[32]["normal"]
        ),
    }
    maximum = np.maximum.reduce(list(angles.values()))
    valid = (
        geometry[8]["valid"] & geometry[16]["valid"]
        & geometry[32]["valid"]
    )
    stable = (
        valid & (maximum <= 30.0)
        & (geometry[16]["planarity"] >= 0.30)
        & (geometry[16]["scattering"] <= 0.10)
    )
    return np.ascontiguousarray(stable), angles


def edge_geometry(xyz, neighbors, normal16):
    xyz = np.asarray(xyz, dtype=np.float64)
    delta = xyz[neighbors] - xyz[:, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    source_normal = normal16[:, None, :]
    target_normal = normal16[neighbors]
    normal_disagreement = 1.0 - np.abs(
        np.sum(source_normal * target_normal, axis=-1)
    )
    residual = 0.5 * (
        np.abs(np.sum(delta * source_normal, axis=-1))
        + np.abs(np.sum((-delta) * target_normal, axis=-1))
    ) / np.maximum(distance, EPSILON)
    neighbor_sets = [set(row.tolist()) for row in neighbors]
    mutual = np.asarray([
        [source in neighbor_sets[target] for target in neighbors[source]]
        for source in range(len(neighbors))
    ], dtype=bool)
    return {
        "xyz_distance": np.ascontiguousarray(distance),
        "normal_disagreement": np.ascontiguousarray(normal_disagreement),
        "plane_residual": np.ascontiguousarray(residual),
        "mutual_k32": np.ascontiguousarray(mutual),
    }


def stable_metric_ranks(values, neighbor_indices):
    ranks = np.empty(values.shape, dtype=np.int64)
    for source in range(values.shape[0]):
        order = sorted(
            range(values.shape[1]),
            key=lambda position: (
                float(values[source, position]),
                int(neighbor_indices[source, position]),
            ),
        )
        for rank, position in enumerate(order):
            ranks[source, position] = rank
    return ranks


def mutual_np8(neighbors, geometry):
    distance_rank = stable_metric_ranks(
        geometry["xyz_distance"], neighbors
    )
    normal_rank = stable_metric_ranks(
        geometry["normal_disagreement"], neighbors
    )
    plane_rank = stable_metric_ranks(
        geometry["plane_residual"], neighbors
    )
    rank_sum = distance_rank + normal_rank + plane_rank
    output = np.empty((len(neighbors), OUTPUT_NEIGHBORS), dtype=np.int64)
    for source in range(len(neighbors)):
        order = sorted(
            range(CANDIDATE_K),
            key=lambda position: (
                0 if geometry["mutual_k32"][source, position] else 1,
                int(rank_sum[source, position]),
                int(distance_rank[source, position]),
                int(neighbors[source, position]),
            ),
        )
        output[source] = neighbors[source, order[:OUTPUT_NEIGHBORS]]
    if any(len(set(row.tolist())) != 8 for row in output):
        raise RuntimeError("mutual_np8 did not produce eight unique neighbors")
    return np.ascontiguousarray(output)


def build_label_free_topologies(xyz, current_xyz8):
    """Build every topology before labels are available."""
    candidates, squared_distance = deterministic_knn32(xyz)
    local = multiscale_local_geometry(xyz, candidates)
    stable, angles = normal_stability(local)
    edges = edge_geometry(xyz, candidates, local[16]["normal"])
    mutual = mutual_np8(candidates, edges)
    selective = mutual.copy()
    selective[~stable] = np.asarray(current_xyz8, dtype=np.int64)[~stable]
    return {
        "current_xyz8": np.ascontiguousarray(current_xyz8, dtype=np.int64),
        "recomputed_xyz8": np.ascontiguousarray(candidates[:, :8]),
        "mutual_np8": mutual,
        "selective_mutual_np8": np.ascontiguousarray(selective),
        "candidate_k32": candidates, "candidate_squared_distance": squared_distance,
        "local_geometry": local, "normal_stable": stable,
        "normal_angles": angles, "candidate_edge_geometry": edges,
    }


def _components(neighbors):
    parent = np.arange(len(neighbors))
    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parent[second] = first
    for source, row in enumerate(neighbors):
        for target in row:
            union(source, int(target))
    counts = {}
    for node in range(len(neighbors)):
        root = find(node)
        counts[root] = counts.get(root, 0) + 1
    return len(counts), max(counts.values()) / len(neighbors)


def topology_metrics(xyz, neighbors, labels, normal16, stable, current_boundary):
    """Label-dependent purity audit; topology construction is already complete."""
    xyz = np.asarray(xyz, dtype=np.float64)
    neighbors = np.asarray(neighbors, dtype=np.int64)
    labels = np.asarray(labels)
    sources = np.repeat(np.arange(len(neighbors)), neighbors.shape[1])
    targets = neighbors.reshape(-1)
    valid = (targets >= 0) & (targets < len(neighbors))
    self_edges = int(np.sum(targets == sources))
    out_of_range = int(np.sum(~valid))
    pairs = list(zip(sources[valid].tolist(), targets[valid].tolist()))
    unique_pairs = set(pairs)
    duplicate = len(pairs) - len(unique_pairs)
    same = labels[sources[valid]] == labels[targets[valid]]
    distances = np.linalg.norm(
        xyz[targets[valid]] - xyz[sources[valid]], axis=1
    )
    ni, nj = normal16[sources[valid]], normal16[targets[valid]]
    delta = xyz[targets[valid]] - xyz[sources[valid]]
    disagreement = 1.0 - np.abs(np.sum(ni * nj, axis=1))
    residual = .5 * (
        np.abs(np.sum(delta * ni, axis=1))
        + np.abs(np.sum((-delta) * nj, axis=1))
    ) / np.maximum(distances, EPSILON)
    pair_set = set(pairs)
    mutual = np.asarray([
        (target, source) in pair_set for source, target in pairs
    ])
    degree = np.zeros(len(neighbors), dtype=np.int64)
    for source, target in unique_pairs:
        degree[source] += 1
        degree[target] += 1
    components, largest = _components(neighbors)
    boundary_sources = current_boundary[sources[valid]]
    stable_sources = stable[sources[valid]]
    def cross_rate(mask):
        return float(np.mean(~same[mask])) if np.any(mask) else 0.0
    return {
        "directed_edge_count": len(pairs),
        "unique_directed_edge_count": len(unique_pairs),
        "duplicate_neighbor_count": duplicate,
        "duplicate_neighbor_ratio": duplicate / max(len(pairs), 1),
        "self_edge_count": self_edges, "out_of_range_edge_count": out_of_range,
        "same_class_edge_count": int(same.sum()),
        "same_class_edge_rate": float(same.mean()),
        "cross_class_edge_count": int((~same).sum()),
        "cross_class_edge_rate": float((~same).mean()),
        "mean_edge_distance": float(distances.mean()),
        "p50_edge_distance": float(np.percentile(distances, 50)),
        "p90_edge_distance": float(np.percentile(distances, 90)),
        "p95_edge_distance": float(np.percentile(distances, 95)),
        "max_edge_distance": float(distances.max()),
        "mutual_edge_ratio": float(mutual.mean()),
        "mean_normal_disagreement": float(disagreement.mean()),
        "mean_plane_residual": float(residual.mean()),
        "undirected_average_degree": float(degree.mean()),
        "isolated_node_ratio": float(np.mean(degree == 0)),
        "connected_component_count": components,
        "largest_connected_component_ratio": largest,
        "boundary_source_ratio": float(current_boundary.mean()),
        "boundary_source_cross_class_edge_rate": cross_rate(boundary_sources),
        "non_boundary_source_cross_class_edge_rate": cross_rate(~boundary_sources),
        "stable_point_coverage": float(stable.mean()),
        "stable_source_cross_class_edge_rate": cross_rate(stable_sources),
        "unstable_source_cross_class_edge_rate": cross_rate(~stable_sources),
    }


def purification_metrics(current, candidate, labels, current_boundary):
    labels = np.asarray(labels)
    def edges(value):
        return {(source, int(target)) for source, row in enumerate(value)
                for target in row}
    current_edges, candidate_edges = edges(current), edges(candidate)
    overlap = current_edges & candidate_edges
    removed, introduced = current_edges - candidate_edges, candidate_edges - current_edges
    current_wrong = {edge for edge in current_edges
                     if labels[edge[0]] != labels[edge[1]]}
    current_correct = current_edges - current_wrong
    introduced_wrong = {edge for edge in introduced
                        if labels[edge[0]] != labels[edge[1]]}
    introduced_correct = introduced - introduced_wrong
    wrong_removal = len(current_wrong - candidate_edges) / max(len(current_wrong), 1)
    correct_retention = len(current_correct & candidate_edges) / max(
        len(current_correct), 1
    )
    current_cross = len(current_wrong) / max(len(current_edges), 1)
    candidate_wrong = {edge for edge in candidate_edges
                       if labels[edge[0]] != labels[edge[1]]}
    candidate_cross = len(candidate_wrong) / max(len(candidate_edges), 1)
    boundary_current = {edge for edge in current_edges if current_boundary[edge[0]]}
    boundary_candidate = {edge for edge in candidate_edges if current_boundary[edge[0]]}
    def rate(edge_set):
        return sum(labels[a] != labels[b] for a, b in edge_set) / max(len(edge_set), 1)
    return {
        "current_edge_overlap_rate": len(overlap) / max(len(current_edges), 1),
        "wrong_edge_removal_rate": wrong_removal,
        "correct_edge_retention_rate": correct_retention,
        "correct_edge_removal_rate": 1.0 - correct_retention,
        "net_purification_margin": wrong_removal - (1.0 - correct_retention),
        "newly_introduced_wrong_edge_rate":
            len(introduced_wrong) / max(len(introduced), 1),
        "newly_introduced_correct_edge_rate":
            len(introduced_correct) / max(len(introduced), 1),
        "cross_class_rate_reduction": current_cross - candidate_cross,
        "boundary_cross_class_rate_reduction":
            rate(boundary_current) - rate(boundary_candidate),
    }
