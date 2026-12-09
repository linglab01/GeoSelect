"""Formal fixed-protocol MMSE Phase-A V2 Probe600 runner.

This runner only replays frozen development episodes and graph assets.  It does
not build graphs, sample points, train models, or alter frozen inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


FOLDS = (0, 1)
BANK_SEEDS = (31001, 31002)
SELECTED_WITHIN_PAIR = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45)
EXPECTED_PAIRS = 15
EXPECTED_PER_BANK = 150
EXPECTED_EPISODES = 600
MMFSS_FILENAMES = {0: "s30_2w1s.pth", 1: "s31_2w1s.pth"}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for fold in FOLDS:
        for seed in BANK_SEEDS:
            suffix = "s%d_seed%d" % (fold, seed)
            for name in ("cache_v3", "parent_graph_sidecar", "full_mutual_sidecar",
                         "h_mnp_region_sidecar", "h2_meso_sidecar"):
                parser.add_argument("--%s_%s" % (name, suffix), type=Path, required=True)
    parser.add_argument("--frozen_multiscale_config", type=Path, required=True)
    parser.add_argument("--mmfss_official_root", type=Path, required=True)
    parser.add_argument("--mmfss_checkpoint_root", type=Path, required=True)
    parser.add_argument("--mmfss_config_s0", type=Path, required=True)
    parser.add_argument("--mmfss_config_s1", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path,
                        default=Path("/data/outputs/TaylorSeg/mmse_phasea_v2_probe600/"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_episodes", type=int, default=0,
                        help="Smoke-only episode limit; 0 requires all 600 episodes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log_interval", type=int, default=10)
    return parser


def argument_path(args, prefix, fold, seed):
    return getattr(args, "%s_s%d_seed%d" % (prefix, fold, seed)).resolve()


def load_manifest(directory):
    path = Path(directory) / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    return value, file_sha256(path)


def selected_records(records, fold, seed):
    """Select by explicit metadata, never by global-index arithmetic."""
    selected, coverage = [], {}
    for record in records:
        pair = int(record["class_pair_index"])
        within = int(record["episode_index_within_pair"])
        if not 0 <= pair < EXPECTED_PAIRS:
            raise RuntimeError("invalid class_pair_index")
        if within in SELECTED_WITHIN_PAIR:
            if int(record["cvfold"]) != fold or int(record["bank_seed"]) != seed:
                raise RuntimeError("selected record fold/seed mismatch")
            key = (pair, within)
            if key in coverage:
                raise RuntimeError("duplicate pair/within-pair metadata")
            coverage[key] = int(record["episode_index"])
            selected.append(record)
    expected = {(pair, within) for pair in range(EXPECTED_PAIRS)
                for within in SELECTED_WITHIN_PAIR}
    if set(coverage) != expected or len(selected) != EXPECTED_PER_BANK:
        raise RuntimeError("Probe600 metadata coverage mismatch")
    return sorted(selected, key=lambda row: (int(row["class_pair_index"]),
                                             int(row["episode_index_within_pair"])))


def graph_paths(args, fold, seed):
    return {name: argument_path(args, name, fold, seed) for name in
            ("cache_v3", "parent_graph_sidecar", "full_mutual_sidecar",
             "h_mnp_region_sidecar", "h2_meso_sidecar")}


def build_protocol_identity(args, bank_manifests):
    mmfss = {}
    for fold in FOLDS:
        path = (args.mmfss_checkpoint_root / MMFSS_FILENAMES[fold]).resolve()
        if not path.is_file():
            raise RuntimeError("MM-FSS checkpoint missing: %s" % path)
        config = getattr(args, "mmfss_config_s%d" % fold).resolve()
        mmfss["S%d" % fold] = {
            "path": str(path), "sha256": file_sha256(path),
            "config_path": str(config), "config_sha256": file_sha256(config)}
    banks, taylor_by_fold = {}, {}
    for (fold, seed), details in bank_manifests.items():
        manifest, manifest_file_hash, sidecar_hashes = details
        checkpoint = Path(manifest["checkpoint_path"]).resolve()
        if not checkpoint.is_file() or file_sha256(checkpoint) != manifest["checkpoint_sha256"]:
            raise RuntimeError("Taylor checkpoint path/hash mismatch in Cache V3 manifest")
        taylor = {"path": str(checkpoint), "sha256": manifest["checkpoint_sha256"],
                  "iteration": int(manifest["checkpoint_iteration"])}
        previous = taylor_by_fold.setdefault("S%d" % fold, taylor)
        if previous != taylor:
            raise RuntimeError("Taylor checkpoint differs between seeds in one fold")
        banks["S%d_seed%d" % (fold, seed)] = {
            "asset_paths": {key: str(value) for key, value in
                            graph_paths(args, fold, seed).items()},
            "cache_v3_manifest_file_sha256": manifest_file_hash,
            "cache_v3_manifest_sha256": manifest["manifest_sha256"],
            "source_episode_bank": manifest["source_episode_bank_path"],
            "source_episode_bank_manifest_sha256":
                manifest["source_episode_bank_manifest_sha256"],
            "graph_sidecar_manifest_sha256": sidecar_hashes,
        }
        source_manifest = Path(manifest["source_episode_bank_path"]) / "manifest.json"
        if file_sha256(source_manifest) != manifest["source_episode_bank_manifest_sha256"]:
            raise RuntimeError("source frozen H5 bank manifest hash mismatch")
    frozen = args.frozen_multiscale_config.resolve()
    return {
        "name": "MMSE_PHASEA_V2_PROBE600", "expected_episodes": EXPECTED_EPISODES,
        "folds": list(FOLDS), "bank_seeds": list(BANK_SEEDS),
        "class_pairs_per_fold": EXPECTED_PAIRS,
        "episodes_per_pair_per_seed": len(SELECTED_WITHIN_PAIR),
        "selected_episode_index_within_pair": list(SELECTED_WITHIN_PAIR),
        "taylor_checkpoints": taylor_by_fold, "mmfss_checkpoints": mmfss,
        "mmfss_official_root": str(args.mmfss_official_root.resolve()),
        "banks": banks, "frozen_multiscale_config": str(frozen),
        "frozen_multiscale_config_sha256": file_sha256(frozen),
        "device": args.device,
    }


def environment_info():
    result = {"python": sys.version, "platform": platform.platform(),
              "hostname": platform.node(), "pid": os.getpid()}
    try:
        import torch
        result.update(torch_version=torch.__version__, cuda=torch.version.cuda,
                      cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        result["torch_error"] = repr(exc)
    return result


def prepare_output(args, identity):
    output = args.output_dir.resolve()
    manifest_path = output / "run_manifest.json"
    episode_path = output / "mmse_phasea_v2_episode_results.jsonl"
    completed = []
    if args.resume:
        if not manifest_path.is_file() or not episode_path.is_file():
            raise RuntimeError("--resume requires run_manifest.json and episode JSONL")
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior.get("protocol_identity") != identity:
            raise RuntimeError("resume run manifest does not exactly match current protocol")
        completed = [json.loads(line) for line in episode_path.read_text("utf-8").splitlines()
                     if line.strip()]
    else:
        if output.exists() and any(output.iterdir()):
            raise RuntimeError("output directory is not empty; use --resume only for an identical run")
        output.mkdir(parents=True, exist_ok=True)
        episode_path.write_text("", encoding="utf-8")
    run_manifest = {"protocol_identity": identity, "environment": environment_info(),
                    "status": "running", "completed_episodes": len(completed)}
    manifest_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True), "utf-8")
    return output, completed, run_manifest


def configure_logging(output):
    logger = logging.getLogger("mmse_phasea_v2_probe600")
    logger.handlers.clear(); logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(output / "run.log", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setFormatter(formatter); logger.addHandler(handler)
    return logger


def load_banks_and_provenance(args, geometry_experts):
    result, manifests = {}, {}
    for fold in FOLDS:
        for seed in BANK_SEEDS:
            paths = graph_paths(args, fold, seed)
            bank = geometry_experts[(fold, seed)].bank
            manifest, manifest_hash = load_manifest(paths["cache_v3"])
            if bank["manifest"] != manifest:
                raise RuntimeError("Cache V3 manifest changed during validated load")
            sidecars = {}
            for name in ("parent_graph_sidecar", "full_mutual_sidecar",
                         "h_mnp_region_sidecar", "h2_meso_sidecar"):
                value, digest = load_manifest(paths[name])
                sidecars[name] = {"manifest_sha256": value.get("manifest_sha256"),
                                  "manifest_file_sha256": digest}
            result[(fold, seed)] = (bank, selected_records(bank["records"], fold, seed))
            manifests[(fold, seed)] = (manifest, manifest_hash, sidecars)
    return result, manifests


def load_taylor_models(identity, device):
    import torch
    from tools.run_paired_laplacian_shot_evaluation import load_checkpoint, configure_model
    models = {}
    for fold in FOLDS:
        info = identity["taylor_checkpoints"]["S%d" % fold]
        checkpoint, model = load_checkpoint(Path(info["path"]))
        if int(checkpoint["iteration"]) != info["iteration"]:
            raise RuntimeError("Taylor checkpoint iteration mismatch")
        configure_model(model); model.to(torch.device(device)); model.eval()
        models[fold] = model
    return models


def load_semantic_models(args):
    from models.mmse_phasea import MMFSSSemanticExpert
    result = {}
    for fold in FOLDS:
        result[fold] = MMFSSSemanticExpert.from_checkpoint(
            args.mmfss_official_root,
            getattr(args, "mmfss_config_s%d" % fold),
            args.mmfss_checkpoint_root / MMFSS_FILENAMES[fold], 2, 1, 1, fold)
    return result


def load_geometry_experts(args):
    from models.mmse_phasea_graph_geometry import FrozenISYMGeometryExpert
    result = {}
    for fold in FOLDS:
        for seed in BANK_SEEDS:
            paths = graph_paths(args, fold, seed)
            result[(fold, seed)] = FrozenISYMGeometryExpert(
                paths["cache_v3"], paths["parent_graph_sidecar"],
                paths["full_mutual_sidecar"], paths["h_mnp_region_sidecar"],
                paths["h2_meso_sidecar"], args.frozen_multiscale_config,
                fold, seed, args.device)
    return result


def replay_episode(record, bank_manifest, taylor, semantic, geometry, device):
    import torch
    from tools.build_laplacian_support_development_cache_v3 import load_episode
    episode_dir = Path(bank_manifest["source_episode_bank_path"])
    index = int(record["episode_index"])
    name = "episode_%06d.h5" % index
    batch, sampled, _, _, metadata = load_episode(
        episode_dir / name, episode_dir / (name + ".metadata.json"))
    query_clouds = batch[2].transpose(1, 2).contiguous()
    identity_fields = ("class_pair_index", "episode_index_within_pair", "class_pair_id",
                       "bank_seed", "episode_seed")
    for field in identity_fields:
        expected = record[field]
        if str(metadata[field]) != str(expected):
            raise RuntimeError("frozen H5/Cache V3 metadata mismatch: %s" % field)
    if int(metadata["global_episode_index"]) != index:
        raise RuntimeError("frozen H5 global episode index mismatch")
    sampled_np = sampled.cpu().numpy()
    with torch.no_grad():
        live_logits, _ = taylor(*[value.to(device) for value in batch],
                                sampled_classes=sampled_np)
    if not torch.equal(live_logits.detach().cpu(), record["raw_logits"].detach().cpu()):
        raise RuntimeError("live logits != Cache V3 raw_logits")
    query_y = batch[3].detach().cpu()
    raw_prediction = live_logits.argmax(2).detach().cpu()
    xyz = query_clouds[..., :3].detach().cpu()
    rgb = query_clouds[..., 3:6].detach().cpu()
    if (not torch.equal(xyz, record["query_xyz_raw"])
            or not torch.equal(query_y, record["query_y"])
            or not torch.equal(sampled.detach().cpu(), record["sampled_classes"])):
        raise RuntimeError("H5/live/Cache V3 tensor identity mismatch")
    isym_prediction, isym_probability, _ = geometry.predict(
        index, xyz, query_y, raw_prediction, sampled_np.tolist())
    episode_meta = {"episode_id": "%d/%d/%d" % (record["cvfold"], record["bank_seed"], index),
                    "fold": int(record["cvfold"]), "bank_seed": int(record["bank_seed"]),
                    "class_ids": sampled_np.astype(int).tolist(),
                    "cell_id": str(record["class_pair_id"]),
                    "class_pair_id": str(record["class_pair_id"]),
                    "class_pair_index": int(record["class_pair_index"]),
                    "episode_index": index,
                    "episode_index_within_pair": int(record["episode_index_within_pair"]),
                    "support_query_identity": str(record["batch_sha256_v3"])}
    semantic_logits, _ = semantic(xyz, rgb, episode_meta["class_ids"], episode_meta)
    if not bool(semantic_logits.isfinite().all()):
        raise RuntimeError("semantic logits contain NaN or Inf")
    semantic_prediction = semantic_logits.argmax(1).reshape_as(query_y).cpu()
    return episode_meta, query_y.numpy(), raw_prediction.numpy(), \
        isym_prediction.reshape_as(query_y).cpu().numpy(), semantic_prediction.numpy()


def pair_aggregate(rows, field):
    values = [row[field] for row in rows]
    integer_keys = [key for key, value in values[0].items()
                    if isinstance(value, int) and not isinstance(value, bool)]
    result = {key: sum(value[key] for value in values) for key in integer_keys}
    points = max(result["num_points"], 1)
    result.update(
        disagreement_ratio=result["disagreement_count"] / points,
        geometry_accuracy=result["geometry_correct"] / points,
        semantic_accuracy=result["semantic_correct"] / points,
        geometry_miou=float(np.mean([value["geometry_miou"] for value in values])),
        semantic_miou=float(np.mean([value["semantic_miou"] for value in values])),
        net_ratio=result["net"] / points)
    return result


def triple_aggregate(rows):
    values = [row["triple_expert_diagnostics"] for row in rows]
    result = {key: sum(value[key] for value in values) for key in values[0]}
    points = max(result["num_points"], 1)
    for key in ("A_wrong_G_wrong_S_right", "G_wrong_S_right", "G_right_S_wrong"):
        result[key + "_ratio"] = result[key] / points
    result["net"] = result["G_wrong_S_right"] - result["G_right_S_wrong"]
    result["net_ratio"] = result["net"] / points
    return result


def grouped_probe_aggregates(rows):
    def summarize(selected):
        return {"raw_geometry_vs_semantic": pair_aggregate(selected, "raw_geometry_vs_semantic"),
                "final_isym_vs_semantic": pair_aggregate(selected, "final_isym_vs_semantic"),
                "triple_expert_diagnostics": triple_aggregate(selected)}
    # Partial smoke runs may contain only a subset of folds.
    # Aggregate only groups that are actually present; an absent fold is
    # different from a real fold whose metrics happen to be zero.
    present_folds = sorted(set(int(row["fold"]) for row in rows))
    by_fold = {
        "S%d" % fold: summarize(
            [row for row in rows if int(row["fold"]) == fold]
        )
        for fold in present_folds
    }
    pair_ids = sorted(set(row["class_pair_id"] for row in rows))
    by_pair = {pair: summarize([row for row in rows if row["class_pair_id"] == pair])
               for pair in pair_ids}
    by_fold_pair = {}
    cell_nets = []
    for fold in FOLDS:
        for pair in sorted(set(row["class_pair_id"] for row in rows if row["fold"] == fold)):
            key = "S%d/%s" % (fold, pair)
            value = summarize([row for row in rows
                               if row["fold"] == fold and row["class_pair_id"] == pair])
            by_fold_pair[key] = value
            cell_nets.append(value["triple_expert_diagnostics"]["net"])
    return {"by_fold": by_fold, "by_class_pair_id": by_pair,
            "by_fold_and_class_pair_id": by_fold_pair,
            "positive_cell_count": sum(value > 0 for value in cell_nets),
            "negative_cell_count": sum(value < 0 for value in cell_nets),
            "zero_cell_count": sum(value == 0 for value in cell_nets)}


def restore_audit(output, provenance, completed):
    from models.mmse_phasea_graph_geometry import PhaseAV2Audit
    audit = PhaseAV2Audit(output, provenance)
    audit.records = list(completed)
    with audit.episodes.open("w", encoding="utf-8") as stream:
        for row in completed:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    return audit


def run(args):
    if args.max_episodes < 0 or args.log_interval < 1:
        raise ValueError("--max_episodes must be >=0 and --log_interval must be positive")
    started = time.perf_counter()
    geometry_experts = load_geometry_experts(args)
    banks, bank_manifests = load_banks_and_provenance(args, geometry_experts)
    identity = build_protocol_identity(args, bank_manifests)
    output, completed, run_manifest = prepare_output(args, identity)
    logger = configure_logging(output)
    completed_keys = {(row["fold"], row["bank_seed"], row["episode_index"])
                      for row in completed}
    valid_keys = {(fold, seed, int(record["episode_index"]))
                  for (fold, seed), (_, records) in banks.items() for record in records}
    if len(completed_keys) != len(completed) or not completed_keys.issubset(valid_keys):
        raise RuntimeError("resume episode JSONL is duplicated or outside current Probe600 protocol")
    taylor_models = load_taylor_models(identity, args.device)
    semantic_models = load_semantic_models(args)
    audit = restore_audit(output, identity, completed)
    target = args.max_episodes or EXPECTED_EPISODES
    if target > EXPECTED_EPISODES:
        raise ValueError("--max_episodes cannot exceed 600")
    processed = len(completed)
    for fold in FOLDS:
        for seed in BANK_SEEDS:
            bank, records = banks[(fold, seed)]
            manifest = bank_manifests[(fold, seed)][0]
            for record in records:
                key = (fold, seed, int(record["episode_index"]))
                if key in completed_keys:
                    continue
                if processed >= target:
                    break
                meta, y, raw, isym, semantic = replay_episode(
                    record, manifest, taylor_models[fold], semantic_models[fold],
                    geometry_experts[(fold, seed)], args.device)
                audit.add(meta, y, raw, isym, semantic)
                processed += 1
                final = audit.records[-1]["final_isym_vs_semantic"]
                if processed % args.log_interval == 0 or processed == target:
                    logger.info("fold=S%d seed=%d class_pair=%s episode=%d elapsed=%.1fs "
                                "G_wrong/S_right=%d G_right/S_wrong=%d", fold, seed,
                                meta["class_pair_id"], meta["episode_index"],
                                time.perf_counter() - started,
                                final["geometry_wrong_semantic_right"],
                                final["geometry_right_semantic_wrong"])
            if processed >= target:
                break
        if processed >= target:
            break
    if processed != target:
        raise RuntimeError("processed episode count does not match requested protocol")
    if not args.max_episodes and processed != EXPECTED_EPISODES:
        raise RuntimeError("formal run requires exactly 600 episodes")
    summary_path = audit.finalize()
    aggregates = grouped_probe_aggregates(audit.records)
    summary = json.loads(summary_path.read_text("utf-8"))
    summary["probe600_aggregates"] = aggregates
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), "utf-8")
    run_manifest.update(status="complete", completed_episodes=processed,
                        elapsed_seconds=time.perf_counter() - started,
                        output_files=sorted(path.name for path in output.iterdir()))
    (output / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True), "utf-8")
    logger.info("MMSE Phase-A V2 Probe600 complete: %d episodes", processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
