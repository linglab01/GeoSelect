"""Fixed support-centroid message gated by frozen DF foreground prediction."""

from models.laplacian_support_anchor_alignment import (
    class_center_representations,
)


CENTER_STRENGTH = 0.125


def support_centroids(support_features, support_episode_labels):
    """Build the two centroids using the formal alignment-audit definition."""
    import torch
    rows = []
    for class_label in (1, 2):
        if not bool((
                support_episode_labels[class_label - 1, 0] == class_label
        ).any()):
            raise RuntimeError("support foreground class has no points")
        representation = class_center_representations(
            support_features[class_label - 1, 0],
            support_episode_labels[class_label - 1, 0],
            class_label,
        )
        rows.append(representation["centroid"])
    return torch.stack(rows).contiguous()


def centroid_message(query_features, centroids):
    """Return the ungated, zero-background, zero-sum centroid message."""
    import torch
    import torch.nn.functional as F
    query = F.normalize(
        query_features.float(), p=2, dim=-1, eps=1e-12
    )
    centroids = centroids.to(query.device, dtype=torch.float32)
    scores = torch.einsum("bnf,cf->bnc", query, centroids)
    delta = scores[..., 0] - scores[..., 1]
    message = torch.stack(
        (torch.zeros_like(delta), 0.5 * delta, -0.5 * delta), dim=-1
    )
    if (
        not bool(message.isfinite().all())
        or not bool((message[..., 0] == 0).all())
        or not bool((message.sum(dim=-1) == 0).all())
    ):
        raise RuntimeError("invalid centroid message")
    return message


def gate_centroid_message(message, df_prediction):
    """Apply the fixed hard foreground gate derived only from DF prediction."""
    foreground_gate = df_prediction != 0
    gated = foreground_gate.unsqueeze(-1).to(message.dtype) * message
    if not bool((gated[~foreground_gate] == 0).all()):
        raise RuntimeError("DF-background message must be exactly zero")
    if not bool((gated[foreground_gate] == message[foreground_gate]).all()):
        raise RuntimeError("DF-foreground message must be preserved")
    return gated, foreground_gate


def shuffled_gated_message(gated_message):
    """Fixed label control: retain the gate and swap foreground directions."""
    return gated_message[..., [0, 2, 1]]
