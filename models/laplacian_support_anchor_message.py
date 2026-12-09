"""Parameter-free support-to-query foreground anchor message."""


ANCHOR_COUNTS = (8, 16, 32, 64)
TOP_K_VALUES = (1, 2, 4, 8)


def support_anchor_message(query_features, anchor_features_normalized,
                           anchor_count, top_k):
    import torch
    import torch.nn.functional as F
    if anchor_count not in ANCHOR_COUNTS:
        raise ValueError("anchor_count is outside the fixed protocol")
    if top_k not in TOP_K_VALUES or top_k > anchor_count:
        raise ValueError("top_k is outside the fixed protocol")
    query = F.normalize(
        query_features.to(dtype=torch.float32), p=2, dim=-1, eps=1e-12
    )
    anchors = anchor_features_normalized[:, :anchor_count].to(
        device=query.device, dtype=torch.float32
    )
    similarity = torch.einsum("bnf,caf->bnca", query, anchors)
    class_scores = torch.topk(
        similarity, k=top_k, dim=-1, largest=True, sorted=True
    ).values.mean(dim=-1)
    delta = class_scores[..., 0] - class_scores[..., 1]
    message = torch.stack(
        (torch.zeros_like(delta), 0.5 * delta, -0.5 * delta), dim=-1
    )
    if (
        not bool(message.isfinite().all())
        or not bool((message[..., 0] == 0).all())
        or not bool((message.sum(dim=-1) == 0).all())
    ):
        raise RuntimeError("invalid zero-sum anchor message")
    return message


def shuffled_anchor_message(message):
    """Fixed negative control: swap episode-local foreground labels 1 and 2."""
    shuffled = message[..., [0, 2, 1]]
    if not bool((shuffled[..., 0] == 0).all()):
        raise RuntimeError("shuffled background message must remain zero")
    return shuffled
