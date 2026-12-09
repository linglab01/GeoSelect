"""Frozen Geometry-Uncertainty-Guided Semantic Rescue (GUSR)."""
from __future__ import annotations

import numpy as np

FROZEN_GUSR_SCORE = "G_entropy_minus_S_entropy"
FROZEN_GUSR_THRESHOLD = 0.5264238119125366
FROZEN_GUSR_SOURCE = "Phase A.5 seed31001 calibration"


def frozen_gusr_gate(geometry_prediction, semantic_prediction,
                     geometry_probability, semantic_logits):
    """Return the frozen gate and the exact Phase-A.5 observable signals.

    Ground truth is intentionally absent from this API.
    """
    from tools.run_mmse_phasea5_separability_audit import observable_signals
    g = np.asarray(geometry_prediction).reshape(-1)
    s = np.asarray(semantic_prediction).reshape(-1)
    gp = np.asarray(geometry_probability)
    sl = np.asarray(semantic_logits)
    if gp.ndim != 2 or sl.ndim != 2 or len(g) != len(s) or len(g) != len(gp) or len(g) != len(sl):
        raise ValueError("unaligned GUSR inputs")
    all_signals = observable_signals(sl * 0.0, gp, sl)
    signals = {key: all_signals[key] for key in
               ("G_entropy", "S_softmax_entropy", FROZEN_GUSR_SCORE)}
    score = signals[FROZEN_GUSR_SCORE]
    gate = (g != s) & (score >= FROZEN_GUSR_THRESHOLD)
    return gate, signals


def apply_frozen_gusr(geometry_prediction, semantic_prediction, gate_mask):
    g = np.asarray(geometry_prediction).reshape(-1)
    s = np.asarray(semantic_prediction).reshape(-1)
    gate = np.asarray(gate_mask, dtype=bool).reshape(-1)
    if not (g.shape == s.shape == gate.shape):
        raise ValueError("unaligned GUSR predictions/gate")
    final = g.copy()
    final[gate] = s[gate]
    return final
