"""Deterministic support-only foreground feature anchor selection."""

import numpy as np


MAX_ANCHORS = 64
QUANTIZATION_SCALE = 100000


def quantized_unique_indices(features, point_indices):
    """Keep the lowest original point index for every quantized feature."""
    array = np.asarray(features, dtype=np.float32)
    indices = np.asarray(point_indices, dtype=np.int64)
    if array.ndim != 2 or array.shape[0] != indices.shape[0]:
        raise ValueError("candidate feature/index shape mismatch")
    order = np.argsort(indices, kind="stable")
    quantized = np.rint(array[order] * QUANTIZATION_SCALE).astype(np.int64)
    kept, seen = [], set()
    for position, key_array in zip(indices[order], quantized):
        key = key_array.tobytes()
        if key not in seen:
            seen.add(key)
            kept.append(int(position))
    return np.asarray(kept, dtype=np.int64)


def select_class_anchors(features, episode_labels, class_label,
                         max_anchors=MAX_ANCHORS):
    """Return ordered point indices, normalized features, and audit counts."""
    import torch
    import torch.nn.functional as F
    features = features.detach().to(
        "cpu", non_blocking=False
    ).contiguous()
    episode_labels = episode_labels.detach().to(
        "cpu", non_blocking=False
    ).contiguous()
    if class_label not in (1, 2):
        raise ValueError("only foreground episode labels 1/2 are eligible")
    if features.shape != (2048, 128) or episode_labels.shape != (2048,):
        raise ValueError("support class tensor shape mismatch")
    if features.dtype != torch.float32 or not bool(features.isfinite().all()):
        raise RuntimeError("support features must be finite float32")
    point_indices = torch.nonzero(
        episode_labels == class_label, as_tuple=False
    ).flatten()
    foreground_count = int(point_indices.numel())
    if foreground_count < max_anchors:
        raise RuntimeError("foreground candidate count is below 64")
    raw_candidates = features[point_indices]
    if not bool((raw_candidates.norm(dim=1) > 0).all()):
        raise RuntimeError("foreground feature norm must be positive")
    unique_points_np = quantized_unique_indices(
        raw_candidates.detach().cpu().numpy(),
        point_indices.detach().cpu().numpy(),
    )
    if len(unique_points_np) < max_anchors:
        raise RuntimeError("unique foreground candidate count is below 64")
    unique_points = torch.as_tensor(
        unique_points_np, dtype=torch.int64, device="cpu"
    )
    candidates = F.normalize(
        features[unique_points], p=2, dim=-1, eps=1e-12
    )
    if (
        candidates.dtype != torch.float32
        or not bool(candidates.isfinite().all())
        or float((candidates.norm(dim=1) - 1).abs().max().cpu()) > 1e-5
    ):
        raise RuntimeError("candidate L2 normalization failed")
    center = candidates.mean(dim=0)
    if float(center.norm().cpu()) < 1e-12:
        first = 0
    else:
        center = F.normalize(center, p=2, dim=0, eps=1e-12)
        first = int(torch.argmax(candidates @ center).item())
    selected = [first]
    chosen = torch.zeros(
        candidates.shape[0], dtype=torch.bool, device="cpu"
    )
    chosen[first] = True
    minimum_distance = 1.0 - candidates @ candidates[first]
    for _ in range(1, max_anchors):
        scores = minimum_distance.clone()
        scores[chosen] = -float("inf")
        next_index = int(torch.argmax(scores).item())
        selected.append(next_index)
        chosen[next_index] = True
        distance = 1.0 - candidates @ candidates[next_index]
        minimum_distance = torch.minimum(minimum_distance, distance)
    selected_tensor = torch.as_tensor(
        selected, dtype=torch.int64, device="cpu"
    )
    anchor_points = unique_points[selected_tensor]
    if int(torch.unique(anchor_points).numel()) != max_anchors:
        raise RuntimeError("feature FPS produced duplicate anchors")
    duplicate_count = foreground_count - len(unique_points_np)
    return {
        "anchor_point_indices": anchor_points,
        "anchor_features_normalized": candidates[selected_tensor],
        "foreground_point_count": foreground_count,
        "unique_candidate_count": len(unique_points_np),
        "duplicate_count": duplicate_count,
        "duplicate_ratio": float(duplicate_count) / foreground_count,
    }


def select_episode_anchors(support_features, support_episode_labels):
    """Select the ordered 64-anchor prefix sequence for both foreground ways."""
    import torch
    support_features = support_features.detach().to(
        "cpu", non_blocking=False
    ).contiguous()
    support_episode_labels = support_episode_labels.detach().to(
        "cpu", non_blocking=False
    ).contiguous()
    rows = [
        select_class_anchors(
            support_features[class_label - 1, 0],
            support_episode_labels[class_label - 1, 0],
            class_label,
        )
        for class_label in (1, 2)
    ]
    return {
        "anchor_point_indices": torch.stack([
            row["anchor_point_indices"] for row in rows
        ]).contiguous(),
        "anchor_features_normalized": torch.stack([
            row["anchor_features_normalized"] for row in rows
        ]).contiguous(),
        "anchor_episode_labels": torch.stack([
            torch.full((MAX_ANCHORS,), class_label, dtype=torch.int64,
                       device="cpu")
            for class_label in (1, 2)
        ]).contiguous(),
        "foreground_point_count": torch.tensor([
            row["foreground_point_count"] for row in rows
        ], dtype=torch.int64, device="cpu").contiguous(),
        "unique_candidate_count": torch.tensor([
            row["unique_candidate_count"] for row in rows
        ], dtype=torch.int64, device="cpu").contiguous(),
        "duplicate_count": torch.tensor([
            row["duplicate_count"] for row in rows
        ], dtype=torch.int64, device="cpu").contiguous(),
        "duplicate_ratio": torch.tensor([
            row["duplicate_ratio"] for row in rows
        ], dtype=torch.float32, device="cpu").contiguous(),
    }
