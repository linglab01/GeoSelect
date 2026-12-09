"""Fixed support representation constructions for semantic alignment audit."""


METHODS = ("fps8", "centroid", "medoid", "center8")


def class_center_representations(features, labels, class_label):
    """Construct centroid, medoid and center8 from support foreground only."""
    import torch
    import torch.nn.functional as F
    if class_label not in (1, 2):
        raise ValueError("class_label must be episode-local foreground 1/2")
    features = features.detach().to("cpu").float().contiguous()
    labels = labels.detach().to("cpu").contiguous()
    point_indices = torch.nonzero(
        labels == class_label, as_tuple=False
    ).flatten()
    if point_indices.numel() < 8:
        raise RuntimeError("center representations require eight foreground points")
    normalized = F.normalize(
        features[point_indices], p=2, dim=-1, eps=1e-12
    )
    centroid = F.normalize(
        normalized.mean(dim=0), p=2, dim=0, eps=1e-12
    )
    similarities = normalized @ centroid
    # point_indices are ascending; torch.argmax therefore resolves exact ties
    # to the lowest original support point index.
    medoid_position = int(torch.argmax(similarities).item())
    ordered_positions = sorted(
        range(int(point_indices.numel())),
        key=lambda position: (
            -float(similarities[position]), int(point_indices[position])
        ),
    )
    center_positions = torch.tensor(ordered_positions[:8], dtype=torch.int64)
    return {
        "centroid": centroid.contiguous(),
        "medoid": normalized[medoid_position].contiguous(),
        "medoid_point_index": int(point_indices[medoid_position]),
        "center8": normalized[center_positions].contiguous(),
        "center8_point_indices":
            point_indices[center_positions].contiguous(),
    }


def episode_support_representations(support_features, support_labels,
                                    formal_anchor_features):
    """Return four normalized class-row representations without query input."""
    import torch
    centers = [
        class_center_representations(
            support_features[class_label - 1, 0],
            support_labels[class_label - 1, 0],
            class_label,
        )
        for class_label in (1, 2)
    ]
    return {
        "fps8": formal_anchor_features[:, :8].detach().cpu().float().contiguous(),
        "centroid": torch.stack([
            value["centroid"] for value in centers
        ]).contiguous(),
        "medoid": torch.stack([
            value["medoid"] for value in centers
        ]).contiguous(),
        "center8": torch.stack([
            value["center8"] for value in centers
        ]).contiguous(),
        "medoid_point_indices": torch.tensor([
            value["medoid_point_index"] for value in centers
        ], dtype=torch.int64),
        "center8_point_indices": torch.stack([
            value["center8_point_indices"] for value in centers
        ]).contiguous(),
    }


def representation_scores(query_features, representations):
    """Compute per-class cosine scores for all four fixed representations."""
    import torch
    import torch.nn.functional as F
    query = F.normalize(
        query_features.float(), p=2, dim=-1, eps=1e-12
    )
    scores = {}
    for method in METHODS:
        support = representations[method].to(query.device)
        if support.ndim == 2:
            scores[method] = torch.einsum("bnf,cf->bnc", query, support)
        else:
            scores[method] = torch.einsum(
                "bnf,caf->bnca", query, support
            ).mean(dim=-1)
        if not bool(scores[method].isfinite().all()):
            raise RuntimeError("non-finite alignment score")
    return scores
