"""Explicit, fail-closed deterministic CUDA runtime contract for A2 audit."""
from __future__ import annotations

import importlib
from contextlib import contextmanager
import os
import sys


VERSION = "SCANNET_A2_DETERMINISTIC_RUNTIME_V1"
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
DETERMINISTIC_BINCOUNT_BACKEND = "cpu"
DETERMINISTIC_BINCOUNT_BACKENDS = {
    "aggregate_region_unary": "cpu",
    "aggregate_meso_probability": "cpu",
    "aggregate_meso_orientation_and_centroid": "cpu",
}
_A2_SCOPE_DEPTH = 0


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def is_enabled():
    """Return true only inside the fully enabled A2 deterministic scope."""
    torch = sys.modules.get("torch")
    return bool(
        _A2_SCOPE_DEPTH > 0
        and torch is not None
        and torch.are_deterministic_algorithms_enabled()
        and torch.backends.cudnn.deterministic
        and not torch.backends.cudnn.benchmark
        and not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == CUBLAS_WORKSPACE_CONFIG
    )


def prepare_environment():
    """Set only the process-level CUBLAS contract before CUDA initialization."""
    loaded = sys.modules.get("torch")
    previous_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if loaded is not None and loaded.cuda.is_initialized():
        require(previous_cublas == CUBLAS_WORKSPACE_CONFIG,
                "CUBLAS deterministic contract must be set before CUDA initialization")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    return {
        "version": VERSION,
        "scope": "A2_P5_refinement_only",
        "CUBLAS_WORKSPACE_CONFIG_before": previous_cublas,
        "CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE_CONFIG,
        "deterministic_bincount_backend": DETERMINISTIC_BINCOUNT_BACKEND,
        "deterministic_bincount_backends": dict(DETERMINISTIC_BINCOUNT_BACKENDS),
    }


def _runtime_state(torch):
    return {
        "deterministic_algorithms_enabled":
            bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "TF32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "TF32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def _set_runtime_state(torch, state):
    torch.use_deterministic_algorithms(
        state["deterministic_algorithms_enabled"])
    torch.backends.cudnn.deterministic = state["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = state["cudnn_benchmark"]
    torch.backends.cuda.matmul.allow_tf32 = state["TF32_matmul"]
    torch.backends.cudnn.allow_tf32 = state["TF32_cudnn"]


@contextmanager
def a2_scope():
    """Enable deterministic flags for A2/P5 and restore them in ``finally``."""
    global _A2_SCOPE_DEPTH
    require(_A2_SCOPE_DEPTH == 0, "Nested A2 deterministic scope is forbidden")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == CUBLAS_WORKSPACE_CONFIG,
            "A2 deterministic environment was not prepared before CUDA")
    torch = importlib.import_module("torch")
    before = _runtime_state(torch)
    deterministic = {
        "deterministic_algorithms_enabled": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "TF32_matmul": False,
        "TF32_cudnn": False,
    }
    record = {"settings_before": before, "settings_during": None,
              "settings_after_restore": None, "restore_verified": False}
    _set_runtime_state(torch, deterministic)
    _A2_SCOPE_DEPTH = 1
    try:
        record["settings_during"] = _runtime_state(torch)
        require(record["settings_during"] == deterministic and is_enabled(),
                "A2 deterministic runtime setting verification failed")
        yield record
    finally:
        try:
            _set_runtime_state(torch, before)
            record["settings_after_restore"] = _runtime_state(torch)
            record["restore_verified"] = (
                record["settings_after_restore"] == before)
            require(record["restore_verified"],
                    "A2 runtime restoration verification failed")
        finally:
            _A2_SCOPE_DEPTH = 0
