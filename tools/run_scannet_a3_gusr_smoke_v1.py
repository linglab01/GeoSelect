"""ScanNet A3=P6 frozen-GUSR no-GT integration smoke, 45 episodes per fold."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.mmse_phasea import MMFSSSemanticExpert
from tools import run_scannet_geometry_formal9000_v1 as original
from tools import run_scannet_hierarchical_formal9000_v1 as a2_runner
from tools import scannet_a3_gusr_contract_v1 as a3_contract
from tools import scannet_hierarchical_formal9000_contract_v1 as a2_contract
from tools import scannet_mmfss_semantic_contract_v1 as semantic_contract
from tools.scannet_formal9000_contract_v1 import (
    CHECKPOINTS, SEED, check, frozen_config, inventory, object_sha, sha256, test_classes)


FOLD_ASSETS = {
    0: {
        "episode_bank": Path("/data/outputs/TaylorSeg/scannet_formal9000_baseline_seed52001/S0/dataset/blocks_bs1_s1/segpn_eval_S_0_N_2_K_1_test_episodes_100_pts_2048"),
        "semantic_checkpoint": Path("/data/checkpoints/MMFSS/ScanNet/sc0_2w1s.pth"),
        "checkpoint_provenance": Path("/data/checkpoints/MMFSS/ScanNet/sc0_2w1s.provenance.json"),
        "a2_reference_root": Path("/data/outputs/TaylorSeg/scannet_hierarchical_formal9000_seed52001_v1/S0"),
        "semantic_checkpoint_sha256": "2b73a4b5a82a7985a248480676a512bf86a3686cbeaae4a86fddfd109cfeefdb",
    },
    1: {
        "episode_bank": Path("/data/outputs/TaylorSeg/scannet_formal9000_baseline_seed52001/S1/dataset/blocks_bs1_s1/segpn_eval_S_1_N_2_K_1_test_episodes_100_pts_2048"),
        "semantic_checkpoint": Path("/data/checkpoints/MMFSS/ScanNet/sc1_2w1s.pth"),
        "checkpoint_provenance": Path("/data/checkpoints/MMFSS/ScanNet/sc1_2w1s.provenance.json"),
        "a2_reference_root": Path("/data/outputs/TaylorSeg/scannet_hierarchical_formal9000_seed52001_v1/S1"),
        "semantic_checkpoint_sha256": "1d4e1b9ac6db36330ffd2c10aa20513247e9965e4c07c168850e36f1dd50bb8d",
    },
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), "utf-8")


def resolve_fold_assets(args):
    check(args.fold in FOLD_ASSETS, "Only ScanNet folds 0/1 are allowed")
    for name in ("episode_bank", "semantic_checkpoint", "checkpoint_provenance",
                 "a2_reference_root"):
        if getattr(args, name) is None:
            setattr(args, name, FOLD_ASSETS[args.fold][name])
    if args.output is None:
        args.output = Path("/data/outputs/TaylorSeg/scannet_a3_gusr_smoke90_seed52001_v1") / ("S%d" % args.fold)
    return args


def a2_probability(probability, graph, xyz, structures=None):
    """Return canonical P5/ISYM probability; all kernels come from the frozen A2 runner."""
    import torch
    values = []
    for cloud in range(2):
        if structures is None:
            micro, meso = a2_runner.region_structures(
                graph["geometry_neighbor_rank8"][cloud],
                graph["geometry_neighbor_distance_rank8"][cloud])
        else:
            converted = [{key: torch.from_numpy(value).cpu().contiguous()
                          if isinstance(value, np.ndarray) else value
                          for key, value in structure.items()}
                         for structure in structures[cloud]]
            micro, meso = converted
        value = a2_runner.refine_cloud(
            probability[cloud], xyz[cloud],
            graph["geometry_neighbor_rank8"][cloud].to(probability.device), micro, meso)
        values.append(value)
    result = torch.stack(values)
    check(tuple(result.shape) == (2, 2048, 3) and bool(result.isfinite().all()),
          "Invalid A2/P5 probability")
    return result


def run(args):
    resolve_fold_assets(args)
    check(args.seed == SEED and args.episodes_per_pair == 1,
          "A3 smoke is frozen to seed52001 and 45 episodes")
    check(all(value is not None for value in (
        args.episode_bank, args.taylor_checkpoint, args.semantic_checkpoint,
        args.checkpoint_provenance, args.a2_reference_root, args.official_root,
        args.config, args.clip_weight, args.frozen_config, args.class_names, args.output)),
        "All frozen A3 smoke assets are required")
    check(str(args.device).startswith("cuda"), "A3 smoke requires CUDA")

    from tools import scannet_parallel_execution_v1 as execution
    from tools import scannet_a1_topology_cache_v3 as topology_cache
    backend, workers, inflight = execution.options(args)
    cache_mode = topology_cache.validate_options(args)
    execution_before = execution.execution_sources()
    execution.protect_output(args.output, [args.episode_bank, args.taylor_checkpoint,
        args.semantic_checkpoint, args.checkpoint_provenance, args.a2_reference_root,
        args.config, args.clip_weight, args.frozen_config, args.class_names])

    bank, output = args.episode_bank.resolve(), args.output.resolve()
    staging = output.with_name(output.name + ".staging")
    check(bank.is_dir() and not output.exists() and not staging.exists(),
          "Missing bank or existing A3 output/staging")
    check(bank.name == "segpn_eval_S_%d_N_2_K_1_test_episodes_100_pts_2048" % args.fold,
          "Wrong fold Formal9000 bank")
    check(sha256(args.taylor_checkpoint) == CHECKPOINTS[args.fold],
          "TaylorSeg checkpoint SHA256 mismatch")
    check(sha256(args.semantic_checkpoint) ==
          FOLD_ASSETS[args.fold]["semantic_checkpoint_sha256"],
          "ScanNet MMFSS checkpoint frozen SHA256 mismatch")

    semantic_provenance = semantic_contract.validate_checkpoint_provenance(
        args.checkpoint_provenance, args.semantic_checkpoint, args.fold)
    config_asset = semantic_contract.validate_config(args.config)
    clip_asset = semantic_contract.validate_clip(args.clip_weight)
    classes = test_classes(args.class_names, args.fold)
    class_sha = sha256(args.class_names)
    all_rows, selected = inventory(bank, classes, 1)
    check(len(all_rows) == 4500 and len(selected) == 45,
          "A3 smoke requires 4500-row bank and 45 selected pairs")
    bank_sha = object_sha(all_rows)
    references, reference_assets = semantic_contract.load_a2_reference(
        args.a2_reference_root, args.fold, selected, bank_sha, class_sha)
    geometry_config = frozen_config(args.frozen_config)
    a2_identity = a2_contract.algorithm_identity()
    gusr_identity = a3_contract.gusr_identity()
    source_before = a3_contract.combined_source_snapshot(args.official_root)

    import h5py
    import torch
    from tools.run_paired_laplacian_shot_evaluation import (
        configure_model, load_checkpoint, resolve_checkpoint_fold, snapshot_state, state_equal)
    checkpoint_schema = semantic_contract.load_checkpoint_schema(args.semantic_checkpoint, torch)
    torch.cuda.set_device(torch.device(args.device))
    metadata, model = load_checkpoint(args.taylor_checkpoint)
    resolve_checkpoint_fold(metadata, args.fold, args.fold)
    configure_model(model); model.to(args.device)
    model_before = snapshot_state(model)
    semantic = MMFSSSemanticExpert.from_checkpoint(
        args.official_root, args.config, args.semantic_checkpoint, 2, 1, 1, args.fold)
    check(semantic.data_name == "scannetv2", "Semantic expert schema mismatch")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    from models import laplacian_normal_plane_geometry_audit as normal
    from models import laplacian_shot_refinement as refinement
    geometry_config.update(
        candidate_knn=normal.CANDIDATE_K, normal_scales=list(normal.AUDIT_SCALES),
        output_neighbors=normal.OUTPUT_NEIGHBORS, normal_epsilon=normal.EPSILON,
        max_iter=refinement.OFFICIAL_MAX_ITER,
        relative_tolerance=refinement.OFFICIAL_RELATIVE_TOLERANCE,
        unary="negative_native_logits", graph_scope="per_query_cloud")

    preflight = {
        "version": a3_contract.VERSION, "dataset": "scannet", "fold": args.fold,
        "seed": SEED, "episode_count": 45, "class_pair_count": 45,
        "episodes_per_pair": 1, "stage": "A3=P6", "query_gt_read": False,
        "parameter_tuning": False, "gusr_identity": gusr_identity,
        "a2_algorithm_identity": a2_identity, "geometry_config": geometry_config,
        "semantic_checkpoint": semantic_provenance, "checkpoint_schema": checkpoint_schema,
        "config": config_asset, "clip": clip_asset,
        "class_names_sha256": class_sha, "bank_inventory_sha256": bank_sha,
        "a2_reference": reference_assets, "source_sha256": source_before,
        "execution_backend": backend, "cpu_workers": workers,
        "execution_source_sha256": execution_before,
        "a1_topology_cache": cache_mode,
    }
    staging.mkdir(parents=True)
    write_json(staging / "preflight_provenance.json", preflight)
    preflight_sha = sha256(staging / "preflight_provenance.json")

    def produce():
        for episode_number, row in enumerate(selected):
            path = bank / row["file"]
            check(sha256(path) == row["sha256"], "H5 changed before A3 inference")
            with h5py.File(path, "r") as h5:
                support = np.asarray(h5["support_ptclouds"])
                masks = np.asarray(h5["support_masks"])
                query = np.asarray(h5["query_ptclouds"])
                sampled = np.asarray(h5["sampled_classes"]).tolist()
            check(support.shape == (2, 1, 2048, 9) and masks.shape == (2, 1, 2048)
                  and query.shape == (2, 2048, 9), "Invalid 2-way 1-shot H5 shape")
            check(np.isfinite(support).all() and np.isfinite(query).all()
                  and np.isin(masks, (0, 1)).all(), "Invalid H5 values")
            identity = semantic_contract.episode_identity(row, query, sampled, episode_number)
            identity.update(references[row["file"]])
            sx = torch.from_numpy(support).transpose(2, 3).contiguous().to(args.device)
            sy = torch.from_numpy(masks).to(args.device)
            qx = torch.from_numpy(query).transpose(1, 2).contiguous().to(args.device)
            dummy_y = torch.zeros((2, 2048), dtype=torch.long, device=args.device)
            with torch.no_grad():
                model.last_laplacian_shot_cache = None
                raw, _ = model(sx, sy, qx, dummy_y, sampled_classes=sampled)
                captured = model.last_laplacian_shot_cache
                check(captured is not None and torch.equal(captured["raw_logits"], raw),
                      "TaylorSeg capture identity failure")
                xyz = torch.from_numpy(query[..., :3]).to(args.device)
                cache = topology_cache.EpisodeTopologyCache(
                    dict(row, episode_number=episode_number), query[..., :3], geometry_config
                ) if cache_mode == "episode" else None
                with cache if cache else nullcontext():
                    a1 = original.geometry(raw, captured["query_features"], xyz)
                    probability, graph = a2_runner.geometry_inputs(
                        raw, captured["query_features"], xyz)
                check(torch.equal(probability.argmax(2), a1),
                      "A1 probability adapter identity failure")
                sem_logits, _ = semantic(
                    torch.from_numpy(np.ascontiguousarray(query[..., :3])),
                    torch.from_numpy(np.ascontiguousarray(query[..., 3:6])), sampled,
                    {"episode_id": "ScanNet/S%d/%d" % (args.fold, episode_number),
                     "fold": args.fold, "class_ids": sampled,
                     "support_query_identity": identity["query_sha256"]})
                sem_prediction = sem_logits.argmax(1).reshape(2, 2048)
                semantic_contract.validate_semantic_output(sem_logits, sem_prediction)
                p5 = a2_probability(probability, graph, xyz) if backend == "serial" else None
            payload = execution.prepare_topology(graph) if backend == "parallel" else None
            yield episode_number, payload, (row, path, identity, query, p5, probability,
                                            graph, xyz, sem_logits, sem_prediction)

    pool = execution.OrderedPool(workers, inflight) if backend == "parallel" else None
    jobs = pool.map(produce()) if pool else ((number, context, None)
                                             for number, _, context in produce())
    records = []
    gate_true = changed_points = 0
    try:
        with (staging / "episode_results.jsonl").open("w", encoding="utf-8") as stream:
            for episode_number, context, structures in jobs:
                row, path, identity, query, p5, probability, graph, xyz, sem_logits, sem_prediction = context
                with torch.no_grad():
                    if structures is not None:
                        p5 = a2_probability(probability, graph, xyz, structures)
                a2_prediction = p5.argmax(2).cpu().numpy().astype(np.int64, copy=False)
                check(object_sha(a2_prediction.tolist()) == identity["a2_prediction_sha256"],
                      "A2/P5 prediction/reference identity failure")
                semantic_array = sem_prediction.cpu().numpy().astype(np.int64, copy=False)
                a3, gate, result = a3_contract.apply_frozen_a3(
                    a2_prediction, semantic_array, p5, sem_logits)
                semantic_output = semantic_contract.validate_semantic_output(
                    sem_logits, semantic_array)
                record = dict(identity)
                record.update(semantic_output)
                record.update(result)
                record["a2_prediction_sha256"] = identity["a2_prediction_sha256"]
                record.update(
                    checkpoint_sha256=semantic_provenance["asset"]["sha256"],
                    checkpoint_provenance_sha256=semantic_provenance["manifest_sha256"],
                    config_sha256=config_asset["sha256"], clip_sha256=clip_asset["sha256"],
                    semantic_source_sha256=object_sha(source_before["semantic"]),
                    a2_reference_manifest_sha256=reference_assets["manifest_sha256"])
                records.append(record); gate_true += result["gate_true_count"]
                changed_points += result["changed_point_count"]
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                check(sha256(path) == row["sha256"], "H5 changed during A3 inference")
    finally:
        if hasattr(jobs, "close"):
            jobs.close()

    check(len(records) == 45 and len({tuple(row["sampled_classes"]) for row in records}) == 45,
          "A3 smoke coverage mismatch")
    total_points = 45 * 2 * 2048
    check(source_before == a3_contract.combined_source_snapshot(args.official_root),
          "A3 source mutation")
    check(execution.execution_sources() == execution_before, "Execution source mutation")
    check(a2_contract.algorithm_identity() == a2_identity and
          a3_contract.gusr_identity() == gusr_identity, "A2/GUSR identity mutation")
    check(state_equal(model_before, snapshot_state(model)), "TaylorSeg model state mutation")
    check(sha256(args.taylor_checkpoint) == CHECKPOINTS[args.fold] and
          sha256(args.semantic_checkpoint) == FOLD_ASSETS[args.fold]["semantic_checkpoint_sha256"],
          "Checkpoint mutation")
    check(all(sha256(bank / row["file"]) == row["sha256"] for row in all_rows),
          "Formal9000 bank mutation")
    check(sha256(Path(reference_assets["root"]) / "run_manifest.json") ==
          reference_assets["manifest_sha256"] and
          sha256(Path(reference_assets["root"]) / "episode_results.jsonl") ==
          reference_assets["episode_results_sha256"], "A2 reference mutation")

    summary = {
        "version": a3_contract.VERSION, "status": "complete", "dataset": "scannet",
        "fold": args.fold, "seed": SEED, "stage": "A3=P6", "episode_count": 45,
        "class_pair_count": 45, "A2_identity_verified": True,
        "semantic_identity_verified": True, "gusr_identity_verified": True,
        "p6_replacement_identity_verified": True,
        "gusr_threshold": a3_contract.FROZEN_THRESHOLD,
        "gate_true_points": gate_true, "gate_total_points": total_points,
        "gate_ratio": float(gate_true / total_points), "changed_points": changed_points,
        "changed_ratio": float(changed_points / total_points),
        "A2_miou": None, "A3_miou": None, "delta_A3_A2_pp": None,
        "checkpoint_sha256": semantic_provenance["asset"]["sha256"],
        "config_sha256": config_asset["sha256"], "clip_sha256": clip_asset["sha256"],
        "bank_inventory_sha256": bank_sha,
        "A2_reference_manifest_sha256": reference_assets["manifest_sha256"],
        "A2_reference_episode_results_sha256": reference_assets["episode_results_sha256"],
        "semantic_source_sha256": source_before["semantic"],
        "GUSR_source_function_SHA256": gusr_identity,
        "query_gt_read": False, "parameter_tuning": False,
    }
    write_json(staging / "summary.json", summary)
    manifest = dict(summary, preflight_provenance_sha256=preflight_sha,
                    episode_results_sha256=sha256(staging / "episode_results.jsonl"),
                    summary_sha256=sha256(staging / "summary.json"), source_sha256=source_before,
                    semantic_checkpoint_provenance=semantic_provenance,
                    checkpoint_schema=checkpoint_schema, execution_backend=backend,
                    cpu_workers=workers, a1_topology_cache=cache_mode,
                    execution_source_sha256=execution_before)
    write_json(staging / "run_manifest.json", manifest)
    check(sha256(staging / "summary.json") == manifest["summary_sha256"] and
          sha256(staging / "episode_results.jsonl") == manifest["episode_results_sha256"] and
          sha256(staging / "preflight_provenance.json") == preflight_sha,
          "A3 report mutation")
    os.replace(staging, output)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--episodes-per-pair", type=int, choices=(1,), default=1)
    parser.add_argument("--episode-bank", type=Path)
    parser.add_argument("--taylor-checkpoint", type=Path)
    parser.add_argument("--semantic-checkpoint", type=Path)
    parser.add_argument("--checkpoint-provenance", type=Path)
    parser.add_argument("--a2-reference-root", type=Path)
    parser.add_argument("--official-root", type=Path,
                        default=Path("/data/projects/Multimodality-3D-Few-Shot-main"))
    parser.add_argument("--config", type=Path, default=Path(
        "/data/projects/Multimodality-3D-Few-Shot-main/config/scannetv2_COSeg_fs.yaml"))
    parser.add_argument("--clip-weight", type=Path, default=semantic_contract.default_clip_path())
    parser.add_argument("--class-names", type=Path,
                        default=Path("datasets/ScanNet/meta/scannet_classnames.txt"))
    parser.add_argument("--frozen-config", type=Path, default=Path(
        "/data/outputs/TaylorSeg/laplacian_multiscale_dev_selection_dualseed/final/frozen_multiscale_config.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execution-backend", choices=("serial", "parallel"), default="serial")
    parser.add_argument("--cpu-workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--a1-topology-cache", choices=("off", "episode"), default="off")
    parser.add_argument("--formal-promotion-validation", action="store_true")
    parser.add_argument("--equivalence-receipt", type=Path)
    parser.set_defaults(benchmark_episodes=None, aggregate=None)
    return parser


def main():
    try:
        run(build_parser().parse_args())
        return 0
    except Exception as error:
        print("SCANNET_A3_GUSR_STOP: " + str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
