"""Fixed 4x5 development smoke for full-mutual normal-plane geometry."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from models.laplacian_full_mutual_normal_plane_topology import (
    TOPOLOGY_ROLE, apply_full_mutual_geometry,
)
from tools.build_laplacian_full_mutual_normal_plane_sidecar import (
    torch_load,
)
from tools.run_laplacian_multiscale_confirmatory import graph_prediction
from tools.run_laplacian_support_anchor_dev_selection import (
    BANK_IDENTITIES, argument_path, compute_miou, load_frozen_multiscale,
    snapshot,
)
from tools.run_laplacian_support_gated_centroid_dev_v2 import load_bank_v2


EPISODE_INDICES = (0, 1, 2, 3, 4)
ALPHA_S = 0.0
ALPHA_G = 0.25
BETA = 0.5


def build_parser():
    parser = argparse.ArgumentParser()
    for fold, seed in BANK_IDENTITIES:
        suffix = "s%d_seed%d" % (fold, seed)
        parser.add_argument(
            "--cache_v3_%s" % suffix, type=Path, required=True
        )
        parser.add_argument(
            "--parent_graph_sidecar_%s" % suffix, type=Path, required=True
        )
        parser.add_argument(
            "--full_mutual_sidecar_%s" % suffix, type=Path, required=True
        )
    parser.add_argument(
        "--frozen_multiscale_config", type=Path, required=True
    )
    parser.add_argument("--output_log", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def fixed_episode_protocol():
    return [
        (fold, seed, episode_index)
        for fold, seed in BANK_IDENTITIES
        for episode_index in EPISODE_INDICES
    ]


def native_prediction(raw_logits):
    """Formal A: argmin(-raw_logits), exactly equivalent to logits argmax."""
    return (-raw_logits).argmin(2)


def correction_counts(df_prediction, mnp_prediction, target):
    df_correct = df_prediction == target
    mnp_correct = mnp_prediction == target
    corrected = int((~df_correct & mnp_correct).sum())
    harmed = int((df_correct & ~mnp_correct).sum())
    return corrected, harmed, corrected - harmed


def finite_tensor(value):
    return bool(value.isfinite().all())


def validate_replacement_manifest(manifest, bank, fold, seed):
    expected = {
        "evaluation_role": "development",
        "topology_role": TOPOLOGY_ROLE,
        "cvfold": fold,
        "bank_seed": seed,
        "episode_count": 750,
        "full_mutual_for_all_points": True,
        "unstable_fallback_enabled": False,
        "query_labels_used": False,
        "source_cache_v3_manifest_sha256":
            bank["manifest"]["manifest_sha256"],
        "parent_graph_manifest_sha256":
            bank["graph_manifest"]["manifest_sha256"],
    }
    for name, value in expected.items():
        if manifest.get(name) != value:
            raise RuntimeError(
                "full-mutual identity mismatch for %s" % name
            )


def load_smoke_bank(cache_dir, graph_dir, replacement_dir, fold, seed):
    from tools.validate_laplacian_full_mutual_normal_plane_sidecar import (
        validate_sidecar,
    )
    manifest = json.loads(
        (replacement_dir / "manifest.json").read_text(encoding="utf-8")
    )
    audit_dir = Path(manifest["normal_plane_audit_path"])
    # This is the formal full-replay validator; it also invokes the formal
    # Cache V3 and parent multiscale graph validation/loader path.
    validate_sidecar(cache_dir, graph_dir, audit_dir, replacement_dir)
    bank = load_bank_v2(cache_dir, graph_dir, fold, seed)
    validate_replacement_manifest(manifest, bank, fold, seed)
    replacements = [
        torch_load(replacement_dir / ("episode_%06d.pt" % index))
        for index in EPISODE_INDICES
    ]
    return bank, manifest, replacements


def clone_graph_tensors(graph):
    import torch
    return {
        name: value.detach().clone()
        for name, value in graph.items()
        if isinstance(value, torch.Tensor)
    }


def validate_adapter(parent, adapted, replacement):
    import torch
    for name in (
        "semantic_neighbor_rank8",
        "semantic_neighbor_distance_rank8",
    ):
        if not torch.equal(parent[name], adapted[name]):
            raise RuntimeError("MNP adapter changed semantic graph")
    pairs = (
        ("geometry_neighbor_rank8",
         "geometry_neighbor_rank8_full_mutual"),
        ("geometry_neighbor_distance_rank8",
         "geometry_distance_rank8_full_mutual"),
    )
    for graph_name, replacement_name in pairs:
        if not torch.equal(adapted[graph_name], replacement[replacement_name]):
            raise RuntimeError("MNP adapter replacement identity mismatch")


def evaluate_episode(record, parent, replacement, fold, seed, device):
    import torch
    before = clone_graph_tensors(parent)
    logits = record["raw_logits"].to(device)
    if not finite_tensor(logits):
        raise RuntimeError("raw_logits contains non-finite values")
    a_prediction = native_prediction(logits)
    df_prediction, df_stats = graph_prediction(
        logits, parent, device, "dual", ALPHA_S, ALPHA_G, BETA
    )
    mnp_graph = apply_full_mutual_geometry(parent, replacement)
    validate_adapter(parent, mnp_graph, replacement)
    mnp_prediction, mnp_stats = graph_prediction(
        logits, mnp_graph, device, "dual", ALPHA_S, ALPHA_G, BETA
    )
    for name, value in before.items():
        if not torch.equal(parent[name], value):
            raise RuntimeError("parent graph was modified in place")
    if not torch.equal(logits, record["raw_logits"].to(device)):
        raise RuntimeError("raw_logits input identity changed")
    graph_finite = all(
        finite_tensor(mnp_graph[name])
        for name in (
            "semantic_neighbor_distance_rank8",
            "geometry_neighbor_distance_rank8",
        )
    )
    output_finite = all(
        finite_tensor(value)
        for value in (a_prediction.float(), df_prediction.float(),
                      mnp_prediction.float())
    )
    if not graph_finite or not output_finite:
        raise RuntimeError("non-finite graph or branch output")

    # Query labels are deliberately accessed only after all predictions exist.
    target = record["query_y"].to(device)
    class_count = logits.shape[2]
    branch_miou = {
        "A": compute_miou(a_prediction, target, class_count),
        "DF": compute_miou(df_prediction, target, class_count),
        "MNP_DF": compute_miou(mnp_prediction, target, class_count),
    }
    corrected, harmed, net = correction_counts(
        df_prediction, mnp_prediction, target
    )
    changed = int((df_prediction != mnp_prediction).sum())
    point_count = int(df_prediction.numel())
    geometry_equal = torch.equal(
        parent["geometry_neighbor_rank8"],
        mnp_graph["geometry_neighbor_rank8"],
    )
    edge_difference = float(
        (parent["geometry_neighbor_rank8"]
         != mnp_graph["geometry_neighbor_rank8"]).float().mean().cpu()
    )
    stats_finite = all(
        math.isfinite(float(stats[name]))
        for stats in (df_stats, mnp_stats)
        for name in ("runtime_seconds", "output_finite_ratio")
    )
    if not stats_finite:
        raise RuntimeError("non-finite graph execution statistics")
    return {
        "fold": fold, "bank_seed": seed,
        "episode_index": record["episode_index"],
        "episode_seed": record["episode_seed"],
        "class_pair_id": str(record["class_pair_id"]),
        "branch_miou": branch_miou,
        "delta_miou": {
            "DF_minus_A": branch_miou["DF"] - branch_miou["A"],
            "MNP_DF_minus_A":
                branch_miou["MNP_DF"] - branch_miou["A"],
            "MNP_DF_minus_DF":
                branch_miou["MNP_DF"] - branch_miou["DF"],
        },
        "changed_prediction_points": changed,
        "changed_prediction_ratio": changed / float(point_count),
        "corrected_points": corrected, "harmed_points": harmed,
        "net_corrected_minus_harmed": net,
        "geometry_edge_identity_difference_ratio": edge_difference,
        "geometry_identical_to_parent": geometry_equal,
        "graph_stats": {"DF": df_stats, "MNP_DF": mnp_stats},
        "finite": True,
        "semantic_graph_identity": True,
        "adapter_geometry_replacement_identity": True,
        "parent_graph_unchanged": True,
    }


def direction(value):
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def summarize(rows):
    deltas = [row["delta_miou"]["MNP_DF_minus_DF"] for row in rows]
    fold_delta = {
        "S%d" % fold: float(np.mean([
            row["delta_miou"]["MNP_DF_minus_DF"]
            for row in rows if row["fold"] == fold
        ])) for fold in (0, 1)
    }
    return {
        "episode_count": len(rows),
        "mean_miou": {
            name: float(np.mean([row["branch_miou"][name] for row in rows]))
            for name in ("A", "DF", "MNP_DF")
        },
        "MNP_DF_minus_DF": {
            "mean": float(np.mean(deltas)),
            "positive_episode_count": sum(value > 0 for value in deltas),
            "negative_episode_count": sum(value < 0 for value in deltas),
            "zero_episode_count": sum(value == 0 for value in deltas),
        },
        "fold_mean_delta": fold_delta,
        "corrected_points": sum(row["corrected_points"] for row in rows),
        "harmed_points": sum(row["harmed_points"] for row in rows),
        "net_corrected_minus_harmed": sum(
            row["net_corrected_minus_harmed"] for row in rows
        ),
        "smoke_direction_overall": direction(float(np.mean(deltas))),
        "smoke_direction_s0": direction(fold_delta["S0"]),
        "smoke_direction_s1": direction(fold_delta["S1"]),
    }


def run(args):
    output = args.output_log.resolve()
    staging = Path(str(output) + ".staging")
    if output.exists() or staging.exists():
        raise RuntimeError("output log and staging must not exist")
    frozen = load_frozen_multiscale(args.frozen_multiscale_config)
    if (
        frozen["selected_alpha_s"] != ALPHA_S
        or frozen["selected_alpha_g"] != ALPHA_G
        or frozen["selected_beta"] != BETA
    ):
        raise RuntimeError("frozen graph parameters mismatch")
    input_paths = [args.frozen_multiscale_config.resolve()]
    for fold, seed in BANK_IDENTITIES:
        input_paths.extend([
            argument_path(args, "cache_v3", fold, seed).resolve(),
            argument_path(
                args, "parent_graph_sidecar", fold, seed
            ).resolve(),
            argument_path(
                args, "full_mutual_sidecar", fold, seed
            ).resolve(),
        ])
    before = {str(path): snapshot(path) for path in input_paths}
    rows, input_identity = [], []
    started = time.perf_counter()
    for fold, seed in BANK_IDENTITIES:
        cache = argument_path(args, "cache_v3", fold, seed)
        graph = argument_path(args, "parent_graph_sidecar", fold, seed)
        sidecar = argument_path(args, "full_mutual_sidecar", fold, seed)
        bank, manifest, replacements = load_smoke_bank(
            cache, graph, sidecar, fold, seed
        )
        input_identity.append({
            "fold": fold, "bank_seed": seed,
            "cache_manifest_sha256": bank["manifest"]["manifest_sha256"],
            "parent_graph_manifest_sha256":
                bank["graph_manifest"]["manifest_sha256"],
            "full_mutual_manifest_sha256": manifest["manifest_sha256"],
        })
        for episode_index, replacement in zip(
                EPISODE_INDICES, replacements):
            record, parent = (
                bank["records"][episode_index],
                bank["graphs"][episode_index],
            )
            if (
                record["episode_index"] != episode_index
                or replacement["episode_index"] != episode_index
                or replacement["cache_v3_batch_sha256"]
                != record["batch_sha256_v3"]
                or replacement["parent_graph_sha256"]
                != parent["graph_sha256"]
            ):
                raise RuntimeError("episode batch identity mismatch")
            rows.append(evaluate_episode(
                record, parent, replacement, fold, seed, args.device
            ))
    unchanged = {
        str(path): snapshot(path) for path in input_paths
    } == before
    gates = {
        "twenty_of_twenty_finite":
            len(rows) == 20 and all(row["finite"] for row in rows),
        "adapter_geometry_replacement_identity": all(
            row["adapter_geometry_replacement_identity"] for row in rows
        ),
        "semantic_graph_identity": all(
            row["semantic_graph_identity"] for row in rows
        ),
        "parent_graph_unchanged": all(
            row["parent_graph_unchanged"] for row in rows
        ),
        "input_readonly": unchanged,
        "no_confirmatory": True,
        "graph_prediction_completed": len(rows) == 20,
    }
    if not all(gates.values()):
        raise RuntimeError("smoke correctness gate failed")
    report = {
        "format_version": 1,
        "evaluation_role": "development",
        "experiment_role": "smoke_only_not_confirmatory_decision",
        "fixed_episode_protocol": [
            {"fold": fold, "bank_seed": seed, "episode_index": index}
            for fold, seed, index in fixed_episode_protocol()
        ],
        "frozen_parameters": {
            "alpha_s": ALPHA_S, "alpha_g": ALPHA_G, "beta": BETA,
        },
        "input_identity": input_identity,
        "episode_results": rows,
        "summary": summarize(rows),
        "smoke_gates": gates,
        "input_unchanged": unchanged,
        "runtime_seconds": time.perf_counter() - started,
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
    }
    staging.parent.mkdir(parents=True, exist_ok=True)
    try:
        staging.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        os.replace(str(staging), str(output))
    except BaseException:
        if staging.exists():
            staging.unlink()
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
