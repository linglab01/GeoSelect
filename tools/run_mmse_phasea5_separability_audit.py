"""MMSE-Taylor Phase A.5 selective-rescue separability audit V1."""
from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from tools import run_mmse_phasea_v2_probe600 as probe
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import run_mmse_phasea_v2_probe600 as probe


DEFAULT_OUTPUT = Path("/data/outputs/TaylorSeg/mmse_phasea5_separability_v1/")
COVERAGES = (0.01, 0.02, 0.05, 0.10)
EXPECTED_QUERY_POINTS = 2_457_600
SCORE_NAMES = (
    "S_confidence", "S_margin", "negative_S_entropy",
    "negative_G_confidence", "negative_G_margin", "G_entropy",
    "S_conf_minus_G_conf", "S_margin_minus_G_margin",
    "G_entropy_minus_S_entropy",
)


def build_parser():
    parser = probe.build_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir=DEFAULT_OUTPUT)
    return parser


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def probability_signals(probability, prefix):
    ordered = np.sort(probability, axis=1)
    top1, margin = ordered[:, -1], ordered[:, -1] - ordered[:, -2]
    entropy = -(probability * np.log(np.clip(probability, 1e-12, None))).sum(axis=1)
    return {prefix + "_top1_probability": top1.astype(np.float32),
            prefix + "_margin": margin.astype(np.float32),
            prefix + "_entropy": entropy.astype(np.float32)}


def observable_signals(raw_taylor_logits, isym_probability, semantic_logits):
    """Build scores exclusively from prediction-time tensors; GT is not accepted."""
    a_logits = np.asarray(raw_taylor_logits, dtype=np.float64)
    g_prob = np.asarray(isym_probability, dtype=np.float64)
    s_logits = np.asarray(semantic_logits, dtype=np.float64)
    if not (a_logits.shape == g_prob.shape == s_logits.shape) or a_logits.ndim != 2:
        raise ValueError("A/G/S score tensors must share [N,classes]")
    if not all(np.isfinite(value).all() for value in (a_logits, g_prob, s_logits)):
        raise ValueError("observable inputs contain NaN or Inf")
    a_prob, s_prob = softmax(a_logits), softmax(s_logits)
    result = {}
    result.update(probability_signals(a_prob, "A"))
    result.update(probability_signals(g_prob, "G"))
    result.update(probability_signals(s_prob, "S_softmax"))
    ordered_logits = np.sort(s_logits, axis=1)
    result["S_raw_logit_margin"] = (ordered_logits[:, -1] - ordered_logits[:, -2]).astype(np.float32)
    a, g, s = a_logits.argmax(1), g_prob.argmax(1), s_logits.argmax(1)
    result.update(A_eq_G=(a == g), A_eq_S=(a == s), G_eq_S=(g == s))
    result["S_conf_minus_G_conf"] = result["S_softmax_top1_probability"] - result["G_top1_probability"]
    result["S_margin_minus_G_margin"] = result["S_softmax_margin"] - result["G_margin"]
    result["G_entropy_minus_S_entropy"] = result["G_entropy"] - result["S_softmax_entropy"]
    result.update(
        S_confidence=result["S_softmax_top1_probability"],
        S_margin=result["S_softmax_margin"],
        negative_S_entropy=-result["S_softmax_entropy"],
        negative_G_confidence=-result["G_top1_probability"],
        negative_G_margin=-result["G_margin"])
    return result


def audit_labels(geometry_prediction, semantic_prediction, ground_truth):
    g, s, y = [np.asarray(value).reshape(-1) for value in
               (geometry_prediction, semantic_prediction, ground_truth)]
    if not (g.shape == s.shape == y.shape):
        raise ValueError("audit labels require aligned predictions and GT")
    rescue, danger = (g != y) & (s == y), (g == y) & (s != y)
    labels = np.zeros(y.shape, dtype=np.int8)
    labels[rescue], labels[danger] = 1, -1
    return labels, g != s


def roc_auc_safe(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive, negative = labels == 1, labels == 0
    if not positive.any() or not negative.any():
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    n_pos, n_neg = positive.sum(), negative.sum()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc_safe(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positive = labels == 1
    if not positive.any() or positive.all():
        return None
    order = np.argsort(-scores, kind="mergesort")
    ranked = positive[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(precision[ranked].sum() / positive.sum())


def topk_metrics(labels, scores, fractions=COVERAGES):
    labels, scores = np.asarray(labels), np.asarray(scores)
    positives = int((labels == 1).sum())
    order = np.argsort(-scores, kind="mergesort")
    output = {}
    for fraction in fractions:
        count = min(len(labels), max(1, int(np.ceil(len(labels) * fraction)))) if len(labels) else 0
        rescued = int((labels[order[:count]] == 1).sum()) if count else 0
        name = "top%d_percent" % round(fraction * 100)
        output[name] = {"count": count,
                        "precision": rescued / count if count else None,
                        "recall": rescued / positives if positives else None}
    return output


def separability_metrics(audit_label, disagreement, scores):
    eligible = disagreement & (audit_label != 0)
    binary = (audit_label[eligible] == 1).astype(np.int8)
    selected_scores = np.asarray(scores)[eligible]
    return {"eligible_count": int(eligible.sum()),
            "rescue_count": int(binary.sum()),
            "danger_count": int((binary == 0).sum()),
            "roc_auc": roc_auc_safe(binary, selected_scores),
            "pr_auc": pr_auc_safe(binary, selected_scores),
            "topk": topk_metrics(binary, selected_scores)}


def select_calibration_gates(rows, coverages=COVERAGES):
    """Select score and threshold using calibration seed 31001 exclusively."""
    calibration = [row for row in rows if row["seed"] == 31001]
    if not calibration or any(row["seed"] != 31001 for row in calibration):
        raise RuntimeError("calibration must contain seed31001 only")
    result = {}
    for coverage in coverages:
        candidates = []
        for name in SCORE_NAMES:
            score = np.concatenate([row["scores"][name] for row in calibration])
            disagreement = np.concatenate([row["disagreement"] for row in calibration])
            labels = np.concatenate([row["audit_label"] for row in calibration])
            values = score[disagreement]
            threshold = float(np.quantile(values, 1.0 - coverage, method="higher"))
            gate = disagreement & (score >= threshold)
            rescue = int((gate & (labels == 1)).sum())
            danger = int((gate & (labels == -1)).sum())
            candidates.append({"score": name, "threshold": threshold,
                               "calibration_selected_count": int(gate.sum()),
                               "calibration_net": rescue - danger,
                               "calibration_rescue_precision":
                                   rescue / max(rescue + danger, 1)})
        best = max(candidates, key=lambda value: (
            value["calibration_net"], value["calibration_rescue_precision"],
            -SCORE_NAMES.index(value["score"])))
        result[str(coverage)] = dict(best, target_coverage=coverage,
                                     selection_seed=31001,
                                     validation_seed_used_for_selection=False)
    return result


def compute_miou(prediction, target, class_count=3):
    prediction, target = np.asarray(prediction), np.asarray(target)
    values = []
    for label in range(class_count):
        pred, truth = prediction == label, target == label
        union = int((pred | truth).sum())
        if union:
            values.append(float((pred & truth).sum()) / union)
    return float(np.mean(values)) if values else 0.0


def apply_frozen_gate(rows, gate_spec, fold=None):
    selected_rows = [row for row in rows if row["seed"] == 31002
                     and (fold is None or row["fold"] == fold)]
    if not selected_rows:
        return None
    y = np.concatenate([row["ground_truth"] for row in selected_rows])
    g = np.concatenate([row["geometry_prediction"] for row in selected_rows])
    s = np.concatenate([row["semantic_prediction"] for row in selected_rows])
    disagreement = np.concatenate([row["disagreement"] for row in selected_rows])
    score = np.concatenate([row["scores"][gate_spec["score"]] for row in selected_rows])
    labels = np.concatenate([row["audit_label"] for row in selected_rows])
    gate = disagreement & (score >= gate_spec["threshold"])
    final = g.copy(); final[gate] = s[gate]
    rescue, danger = int((gate & (labels == 1)).sum()), int((gate & (labels == -1)).sum())
    baseline_acc, gated_acc = float((g == y).mean()), float((final == y).mean())
    baseline_miou, gated_miou = compute_miou(g, y), compute_miou(final, y)
    return {"selected_count": int(gate.sum()), "selected_coverage": float(gate.mean()),
            "rescue_count": rescue, "danger_count": danger,
            "rescue_precision": rescue / max(rescue + danger, 1),
            "net": rescue - danger, "net_ratio": (rescue - danger) / len(y),
            "baseline_isym_accuracy": baseline_acc, "gated_accuracy": gated_acc,
            "accuracy_delta": gated_acc - baseline_acc,
            "baseline_isym_miou": baseline_miou, "gated_miou": gated_miou,
            "miou_delta": gated_miou - baseline_miou}


def replay_signal_episode(record, bank_manifest, taylor, semantic, geometry, device):
    """Thin Probe600 replay that additionally exposes prediction-time scores."""
    import torch
    from tools.build_laplacian_support_development_cache_v3 import load_episode
    episode_dir = Path(bank_manifest["source_episode_bank_path"])
    index = int(record["episode_index"]); name = "episode_%06d.h5" % index
    batch, sampled, _, _, metadata = load_episode(
        episode_dir / name, episode_dir / (name + ".metadata.json"))
    for field in ("class_pair_index", "episode_index_within_pair", "class_pair_id",
                  "bank_seed", "episode_seed"):
        if str(metadata[field]) != str(record[field]):
            raise RuntimeError("frozen H5/Cache metadata mismatch: %s" % field)
    query_clouds = batch[2].transpose(1, 2).contiguous()
    with torch.no_grad():
        live_logits, _ = taylor(*[value.to(device) for value in batch],
                                sampled_classes=sampled.cpu().numpy())
    if not torch.equal(live_logits.cpu(), record["raw_logits"]):
        raise RuntimeError("live Taylor logits != Cache V3 raw_logits")
    xyz, rgb, y = query_clouds[..., :3].cpu(), query_clouds[..., 3:6].cpu(), batch[3].cpu()
    if (not torch.equal(xyz, record["query_xyz_raw"]) or not torch.equal(y, record["query_y"])
            or not torch.equal(sampled.cpu(), record["sampled_classes"])):
        raise RuntimeError("Probe600 exact tensor identity failure")
    raw_prediction = live_logits.argmax(2).cpu()
    g_prediction, g_probability, _ = geometry.predict(
        index, xyz, y, raw_prediction, sampled.tolist())
    identity = {"episode_id": "%d/%d/%d" % (record["cvfold"], record["bank_seed"], index),
                "fold": int(record["cvfold"]), "class_ids": sampled.tolist(),
                "support_query_identity": record["batch_sha256_v3"]}
    s_logits, _ = semantic(xyz, rgb, sampled.tolist(), identity)
    n = y.numel()
    a_logits = live_logits.reshape(n, -1).detach().cpu().numpy()
    g_prob = g_probability.detach().cpu().numpy()
    s_logit = s_logits.detach().cpu().numpy()
    signals = observable_signals(a_logits, g_prob, s_logit)
    s_prediction = s_logits.argmax(1).reshape_as(y).cpu().numpy().reshape(-1)
    g_prediction = g_prediction.cpu().numpy().reshape(-1)
    y_np = y.numpy().reshape(-1)
    label, disagreement = audit_labels(g_prediction, s_prediction, y_np)
    return {"fold": int(record["cvfold"]), "seed": int(record["bank_seed"]),
            "class_pair_id": str(record["class_pair_id"]), "episode_index": index,
            "ground_truth": y_np, "geometry_prediction": g_prediction,
            "semantic_prediction": s_prediction, "audit_label": label,
            "disagreement": disagreement, "scores": signals}


def subset(rows, fold=None, seed=None, pair=None):
    return [row for row in rows if (fold is None or row["fold"] == fold)
            and (seed is None or row["seed"] == seed)
            and (pair is None or row["class_pair_id"] == pair)]


def separability_report(rows):
    labels = np.concatenate([row["audit_label"] for row in rows])
    disagreement = np.concatenate([row["disagreement"] for row in rows])
    return {name: separability_metrics(labels, disagreement,
            np.concatenate([row["scores"][name] for row in rows])) for name in SCORE_NAMES}


def point_summary(rows):
    labels = np.concatenate([row["audit_label"] for row in rows])
    disagreement = np.concatenate([row["disagreement"] for row in rows])
    output = {"num_points": int(len(labels)), "disagreement_count": int(disagreement.sum()),
              "rescue_count": int((labels == 1).sum()),
              "danger_count": int((labels == -1).sum())}
    output["signals"] = {}
    for name in rows[0]["scores"]:
        value = np.concatenate([row["scores"][name] for row in rows]).astype(np.float64)
        output["signals"][name] = {"mean": float(value.mean()), "std": float(value.std()),
                                    "min": float(value.min()), "max": float(value.max())}
    return output


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), "utf-8")


def run(args):
    if args.resume:
        raise ValueError("Phase A.5 V1 intentionally does not support --resume")
    if args.max_episodes < 0 or args.max_episodes > probe.EXPECTED_EPISODES:
        raise ValueError("--max_episodes must be in [0,600]")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("output directory must be empty")
    output.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mmse_phasea5"); logger.handlers.clear(); logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(output / "run.log", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(formatter); logger.addHandler(handler)
    started = time.perf_counter()
    geometry = probe.load_geometry_experts(args)
    banks, manifests = probe.load_banks_and_provenance(args, geometry)
    identity = probe.build_protocol_identity(args, manifests)
    identity.update(phase="MMSE_PHASEA5_SEPARABILITY_V1",
                    expected_query_points=EXPECTED_QUERY_POINTS,
                    calibration_seed=31001, untouched_validation_seed=31002,
                    score_names=list(SCORE_NAMES), coverage_targets=list(COVERAGES),
                    gt_usage="audit labels and final metrics only; never observable scores")
    write_json(output / "run_manifest.json",
               {"protocol_identity": identity, "environment": probe.environment_info(), "status": "running"})
    taylor, semantic = probe.load_taylor_models(identity, args.device), probe.load_semantic_models(args)
    target = args.max_episodes or probe.EXPECTED_EPISODES
    rows = []
    for fold in probe.FOLDS:
        for seed in probe.BANK_SEEDS:
            bank, records = banks[(fold, seed)]
            for record in records:
                if len(rows) >= target: break
                rows.append(replay_signal_episode(record, manifests[(fold, seed)][0],
                    taylor[fold], semantic[fold], geometry[(fold, seed)], args.device))
                if len(rows) % args.log_interval == 0 or len(rows) == target:
                    labels = rows[-1]["audit_label"]
                    logger.info("fold=S%d seed=%d pair=%s episode=%d elapsed=%.1fs "
                                "G_wrong/S_right=%d G_right/S_wrong=%d",
                                fold, seed, record["class_pair_id"], record["episode_index"],
                                time.perf_counter() - started,
                                int((labels == 1).sum()), int((labels == -1).sum()))
            if len(rows) >= target: break
        if len(rows) >= target: break
    if len(rows) != target or (not args.max_episodes and len(rows) != 600):
        raise RuntimeError("Phase A.5 episode coverage mismatch")
    if not args.max_episodes and sum(len(row["ground_truth"]) for row in rows) != EXPECTED_QUERY_POINTS:
        raise RuntimeError("Phase A.5 formal query point count mismatch")
    overall = separability_report(rows)
    fold_report = {"S%d" % fold: separability_report(subset(rows, fold=fold))
                   for fold in probe.FOLDS if subset(rows, fold=fold)}
    seed_report = {str(seed): separability_report(subset(rows, seed=seed))
                   for seed in probe.BANK_SEEDS if subset(rows, seed=seed)}
    fold_seed = {"S%d/%d" % (fold, seed): separability_report(subset(rows, fold, seed))
                 for fold in probe.FOLDS for seed in probe.BANK_SEEDS if subset(rows, fold, seed)}
    cells = {"S%d/%s" % (fold, pair): separability_report(subset(rows, fold=fold, pair=pair))
             for fold in probe.FOLDS for pair in sorted(set(
                 row["class_pair_id"] for row in rows if row["fold"] == fold))}
    thresholds = select_calibration_gates(rows)
    validation = {}
    for coverage, spec in thresholds.items():
        validation[coverage] = {"threshold": spec,
            "overall": apply_frozen_gate(rows, spec),
            "S0": apply_frozen_gate(rows, spec, 0),
            "S1": apply_frozen_gate(rows, spec, 1)}
    complete = not args.max_episodes
    passes = []
    for coverage, value in validation.items():
        if not all(value.get(key) for key in ("overall", "S0", "S1")): continue
        gate_pass = (value["overall"]["net"] > 0 and value["S0"]["net"] > 0
                     and value["S1"]["net"] > 0
                     and value["overall"]["rescue_precision"] >= 0.70
                     and value["S0"]["gated_miou"] >= value["S0"]["baseline_isym_miou"]
                     and value["S1"]["gated_miou"] >= value["S1"]["baseline_isym_miou"])
        value["validation_gate_pass"] = gate_pass; passes.append(gate_pass)
    oracle_labels = np.concatenate([row["audit_label"] for row in rows])
    summary = {"phase": "MMSE_PHASEA5_SEPARABILITY_V1",
               "episode_count": len(rows), "formal_complete": complete,
               "validation_gate_pass": bool(any(passes)) if complete else None,
               "best_validation_miou_gain": max(
                   (value["overall"]["miou_delta"] for value in validation.values()
                    if value["overall"] is not None), default=None),
               "oracle": {"label": "DIAGNOSTIC UPPER BOUND ONLY",
                          "rescuable_points": int((oracle_labels == 1).sum())}}
    write_json(output / "point_signal_summary.json", point_summary(rows))
    for name, value in (("separability_overall.json", overall),
                        ("separability_fold.json", fold_report),
                        ("separability_seed.json", seed_report),
                        ("separability_fold_seed.json", fold_seed),
                        ("separability_cells.json", cells),
                        ("calibration_thresholds.json", thresholds),
                        ("validation_gate_results.json", validation),
                        ("phasea5_summary.json", summary)):
        write_json(output / name, value)
    manifest = json.loads((output / "run_manifest.json").read_text("utf-8"))
    manifest.update(status="complete", episode_count=len(rows),
                    elapsed_seconds=time.perf_counter() - started)
    write_json(output / "run_manifest.json", manifest)
    logger.info("Phase A.5 audit complete: %d episodes", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
