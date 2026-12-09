"""Exclusive-ring multiscale native-logit Laplacian inference."""

import math

import torch

from models.laplacian_shot_refinement import (
    OFFICIAL_MAX_ITER,
    OFFICIAL_RELATIVE_TOLERANCE,
    expanded_pairwise_squared_euclidean,
)


ALPHA_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
BETA_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
MAXIMUM_KNN = 9
MIDDLE_EDGE_WEIGHT = 1.0 / 3.0


def build_exclusive_rank8(features):
    """Return eight sorted non-self neighbors and squared distances."""
    if features.ndim != 2 or features.shape[0] < MAXIMUM_KNN:
        raise ValueError("features must have shape [N,C] with N >= 9")
    distances = expanded_pairwise_squared_euclidean(features, features)
    distances.diagonal().fill_(-1.0)
    values, indices = torch.topk(
        distances, k=MAXIMUM_KNN, dim=1, largest=False, sorted=True
    )
    self_index = torch.arange(features.shape[0], device=features.device)[:, None]
    keep = indices != self_index
    return (
        indices[keep].reshape(features.shape[0], 8),
        values[keep].reshape(features.shape[0], 8).clamp_min(0.0).sqrt(),
    )


def split_exclusive_rings(rank8):
    if rank8.ndim != 2 or rank8.shape[1] != 8:
        raise ValueError("rank8 must have shape [N,8]")
    return rank8[:, :2], rank8[:, 2:8]


def local_message(assignment, local_indices):
    return assignment[local_indices].sum(dim=1)


def middle_message(assignment, middle_indices):
    return MIDDLE_EDGE_WEIGHT * assignment[middle_indices].sum(dim=1)


def multiscale_message(assignment, rank8, alpha):
    if alpha not in ALPHA_VALUES:
        raise ValueError("alpha is outside the fixed candidate set")
    local, middle = split_exclusive_rings(rank8)
    return (
        alpha * local_message(assignment, local)
        + (1.0 - alpha) * middle_message(assignment, middle)
    )


def dual_multiscale_message(assignment, semantic_rank8, geometry_rank8,
                            alpha_s, alpha_g, beta):
    if beta not in BETA_VALUES:
        raise ValueError("beta is outside the fixed candidate set")
    semantic = multiscale_message(assignment, semantic_rank8, alpha_s)
    geometry = multiscale_message(assignment, geometry_rank8, alpha_g)
    return beta * semantic + (1.0 - beta) * geometry


def multiscale_energy(assignment, native_unary, propagation):
    entropy = assignment * torch.log(assignment.clamp_min(1e-20))
    return (entropy + native_unary * assignment - propagation * assignment).sum()


def multiscale_bound_update(native_unary, propagation_function):
    assignment = torch.softmax(-native_unary, dim=1)
    old_energy = math.inf
    converged = False
    final_delta = math.inf
    iterations = 0
    for index in range(OFFICIAL_MAX_ITER):
        propagation = propagation_function(assignment)
        assignment = torch.softmax(-native_unary + propagation, dim=1)
        energy = float(multiscale_energy(
            assignment, native_unary, propagation_function(assignment)
        ).detach().cpu())
        iterations = index + 1
        if index > 1:
            final_delta = abs(energy - old_energy)
            if final_delta <= OFFICIAL_RELATIVE_TOLERANCE * abs(old_energy):
                converged = True
                break
        old_energy = energy
    return assignment, iterations, converged, final_delta


class ExclusiveRingMultiscaleDualGraph:
    """Zero-parameter fixed-candidate multiscale inference core."""

    def __init__(self):
        self.call_count = 0

    def semantic(self, native_unary, semantic_rank8, alpha_s):
        return self._run(native_unary, lambda value: multiscale_message(
            value, semantic_rank8, alpha_s
        ))

    def geometry(self, native_unary, geometry_rank8, alpha_g):
        return self._run(native_unary, lambda value: multiscale_message(
            value, geometry_rank8, alpha_g
        ))

    def dual(self, native_unary, semantic_rank8, geometry_rank8,
             alpha_s, alpha_g, beta):
        return self._run(native_unary, lambda value: dual_multiscale_message(
            value, semantic_rank8, geometry_rank8, alpha_s, alpha_g, beta
        ))

    def _run(self, native_unary, propagation):
        with torch.no_grad():
            probabilities, iterations, converged, delta = (
                multiscale_bound_update(native_unary, propagation)
            )
            self.call_count += 1
        if not bool(probabilities.isfinite().all()):
            raise RuntimeError("non-finite multiscale output")
        return probabilities, probabilities.argmax(1), {
            "iteration_count": iterations,
            "converged": converged,
            "final_convergence_delta": float(delta),
            "probability_sum_error_max": float(
                (probabilities.sum(1) - 1.0).abs().max().cpu()
            ),
            "output_finite_ratio": 1.0,
        }
