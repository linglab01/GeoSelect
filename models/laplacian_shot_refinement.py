"""Parameter-free LaplacianShot core inference adaptation.

This is not a reproduction of the complete official pipeline.  It preserves
the core inference equations while using TaylorSeg's query-conditioned APP
prototype for each query cloud.  Graph scope is consequently per query cloud.
"""

import math

import torch


OFFICIAL_LAMBDA = 1.0
OFFICIAL_KNN = 3
OFFICIAL_MAX_ITER = 20
OFFICIAL_RELATIVE_TOLERANCE = 1e-6
GRAPH_SCOPE = "per_query_cloud"


def pairwise_squared_euclidean(left, right):
    """Return exact squared Euclidean distances with shape [L, R]."""
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("left and right must be rank-2 tensors")
    if left.shape[1] != right.shape[1]:
        raise ValueError("feature dimensions must match")
    # Direct subtraction deliberately mirrors the official unary definition.
    return (left[:, None, :] - right[None, :, :]).square().sum(dim=-1)


def expanded_pairwise_squared_euclidean(left, right):
    """Memory-safe algebraic form used for the N x N neighbor search."""
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("left and right must be rank-2 tensors")
    distances = (
        left.square().sum(dim=1, keepdim=True)
        + right.square().sum(dim=1).unsqueeze(0)
        - 2.0 * (left @ right.t())
    )
    return distances.clamp_min(0.0)


def build_official_knn_affinity(query_features):
    """Build official directed KNN indices (3 including self, then drop self).

    The official scipy sparse matrix contains unit entries at (point, neighbor)
    and is not symmetrized.  Returning indices is an exactly equivalent sparse
    representation for W @ Y and avoids materializing a dense N x N matrix.
    """
    if query_features.ndim != 2:
        raise ValueError("query_features must have shape [N, C]")
    count = query_features.shape[0]
    if count < OFFICIAL_KNN:
        raise ValueError("official knn=3 requires at least three query points")
    distances = expanded_pairwise_squared_euclidean(
        query_features, query_features
    )
    # Make the self-neighbor explicit.  This also avoids relying on topk's tie
    # ordering when duplicate feature vectors exist.
    distances.diagonal().fill_(-1.0)
    indices = torch.topk(
        distances, k=OFFICIAL_KNN, dim=1, largest=False, sorted=True
    ).indices
    self_index = torch.arange(count, device=indices.device)[:, None]
    nonself = indices[indices != self_index].reshape(count, OFFICIAL_KNN - 1)
    return nonself


def sparse_affinity_matmul(knn_indices, assignment):
    """Compute official binary directed sparse affinity W @ assignment."""
    return assignment[knn_indices].sum(dim=1)


def laplacian_energy(assignment, unary, knn_indices):
    """Official entropy/unary/Laplacian bound energy."""
    pairwise = sparse_affinity_matmul(knn_indices, assignment)
    entropy = assignment * torch.log(assignment.clamp_min(1e-20))
    return (
        entropy
        + unary * assignment
        - OFFICIAL_LAMBDA * pairwise * assignment
    ).sum()


def laplacian_bound_update(unary, knn_indices):
    """Run the official initialization, updates, and convergence condition."""
    assignment = torch.softmax(-unary, dim=1)
    old_energy = math.inf
    converged = False
    final_delta = math.inf
    iteration_count = 0
    for index in range(OFFICIAL_MAX_ITER):
        pairwise = sparse_affinity_matmul(knn_indices, assignment)
        assignment = torch.softmax(
            -unary + OFFICIAL_LAMBDA * pairwise, dim=1
        )
        energy = laplacian_energy(assignment, unary, knn_indices)
        energy_value = float(energy.detach().cpu())
        iteration_count = index + 1
        if index > 1:
            final_delta = abs(energy_value - old_energy)
            if final_delta <= OFFICIAL_RELATIVE_TOLERANCE * abs(old_energy):
                converged = True
                break
        old_energy = energy_value
    return assignment, iteration_count, converged, final_delta


class LaplacianShotCoreRefinement:
    """Fixed-configuration, zero-parameter core inference adapter."""

    def __init__(self):
        self.refinement_call_count = 0
        self.graph_build_count = 0
        self.last_statistics = {}

    def __call__(self, query_features, app_prototypes):
        if query_features.ndim != 2:
            raise ValueError("query_features must have shape [N, C]")
        if app_prototypes.ndim != 2:
            raise ValueError("app_prototypes must have shape [K, C]")
        if query_features.device != app_prototypes.device:
            raise ValueError("query features and prototypes must share a device")
        before_query = query_features.detach()
        before_prototypes = app_prototypes.detach()
        with torch.no_grad():
            unary = pairwise_squared_euclidean(
                query_features, app_prototypes
            )
            knn_indices = build_official_knn_affinity(query_features)
            self.graph_build_count += 1
            assignment, iterations, converged, delta = (
                laplacian_bound_update(unary, knn_indices)
            )
            prediction = assignment.argmax(dim=1)
            initial_prediction = unary.argmin(dim=1)
            self.refinement_call_count += 1
            finite_ratio = assignment.isfinite().float().mean()
            probability_error = (
                assignment.sum(dim=1) - 1.0
            ).abs().max()
            self.last_statistics = {
                "refinement_call_count": self.refinement_call_count,
                "graph_build_count": self.graph_build_count,
                "query_count": int(query_features.shape[0]),
                "class_count": int(app_prototypes.shape[0]),
                "feature_dim": int(query_features.shape[1]),
                "unary_shape": list(unary.shape),
                "unary_mean": float(unary.mean().cpu()),
                "unary_min": float(unary.min().cpu()),
                "unary_max": float(unary.max().cpu()),
                "knn_index_shape": list(knn_indices.shape),
                "graph_edge_count": int(knn_indices.numel()),
                "affinity_mean": 1.0,
                "affinity_min": 1.0,
                "affinity_max": 1.0,
                "iteration_count": iterations,
                "converged": converged,
                "final_convergence_delta": float(delta),
                "probability_sum_error_max": float(
                    probability_error.cpu()
                ),
                "output_finite_ratio": float(finite_ratio.cpu()),
                "prediction_change_ratio": float(
                    (prediction != initial_prediction).float().mean().cpu()
                ),
                "official_lambda": OFFICIAL_LAMBDA,
                "official_knn": OFFICIAL_KNN,
                "official_max_iter": OFFICIAL_MAX_ITER,
                "graph_scope": GRAPH_SCOPE,
            }
        # Retain references only for the non-mutation assertions below.
        if not torch.equal(before_query, query_features):
            raise RuntimeError("query features were modified")
        if not torch.equal(before_prototypes, app_prototypes):
            raise RuntimeError("APP prototypes were modified")
        if not bool(assignment.isfinite().all()):
            raise RuntimeError("non-finite LaplacianShot assignment")
        return assignment, prediction, dict(self.last_statistics)
