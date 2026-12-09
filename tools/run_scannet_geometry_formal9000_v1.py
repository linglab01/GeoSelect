"""ScanNet A0->A1 only, existing H5 bank only. No dataset generator is imported.

Run --fold 0 and --fold 1 into OUTPUT/S0 and OUTPUT/S1. Then --aggregate OUTPUT
verifies both completed folds and writes overall_summary.json/run_manifest.json.
Smoke reads the SAME 4500-file bank, choosing the first natural filename per pair.
No file in the bank is created/modified. A missing bank never triggers sampling.
If the bank has no historical manifest, provenance records a content inventory
SHA256 honestly as derived, not as a historical seed proof. --seed is fixed52001.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.scannet_formal9000_contract_v1 import (
    BASELINE, CHECKPOINTS, SEED, baseline_identity, check, counts, frozen_config, inventory,
    metric, object_sha, sha256, test_classes)


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def geometry(raw, features, xyz):
    """Same canonical S3DIS P1 calls; taxonomy-free, per query cloud.

    Semantic graph means native TaylorSeg query features, not an MMFSS expert.
    FullMutual replaces only the parent geometry neighbors, exactly as in A1.
    """
    import torch
    from models.laplacian_shot_multiscale_dual_graph import build_exclusive_rank8, ExclusiveRingMultiscaleDualGraph
    from models.laplacian_full_mutual_normal_plane_topology import build_full_mutual_topology, formal_geometry_distances, apply_full_mutual_geometry
    check(tuple(raw.shape) == (2, 2048, 3) and tuple(xyz.shape) == (2, 2048, 3) and tuple(features.shape[:2]) == (2, 2048), "Geometry shape contract")
    check(bool(raw.isfinite().all()) and bool(features.isfinite().all()) and bool(xyz.isfinite().all()), "Nonfinite Geometry input")
    sem, geo, sd, gd, full, fd = [], [], [], [], [], []
    for cloud in range(2):
        si, ds = build_exclusive_rank8(features[cloud])
        gi, dg = build_exclusive_rank8(xyz[cloud])
        fi, _ = build_full_mutual_topology(xyz[cloud].detach().cpu().numpy())
        fi = torch.as_tensor(fi, dtype=torch.long)
        sem.append(si.cpu()); sd.append(ds.cpu()); geo.append(gi.cpu()); gd.append(dg.cpu())
        full.append(fi); fd.append(formal_geometry_distances(xyz[cloud].cpu(), fi))
    parent = dict(semantic_neighbor_rank8=torch.stack(sem), semantic_neighbor_distance_rank8=torch.stack(sd),
                  geometry_neighbor_rank8=torch.stack(geo), geometry_neighbor_distance_rank8=torch.stack(gd))
    graph = apply_full_mutual_geometry(parent, dict(geometry_neighbor_rank8_full_mutual=torch.stack(full),
                                                  geometry_distance_rank8_full_mutual=torch.stack(fd)))
    predictions = []
    for cloud in range(2):
        probability, prediction, _ = ExclusiveRingMultiscaleDualGraph().dual(
            -raw[cloud], graph["semantic_neighbor_rank8"][cloud].to(raw.device),
            graph["geometry_neighbor_rank8"][cloud].to(raw.device), 0.0, .25, .5)
        check(bool(probability.isfinite().all()), "Nonfinite A1 probability")
        predictions.append(prediction)
    return torch.stack(predictions)


def source_hashes(excluded=()):
    repo = Path(__file__).resolve().parents[1]
    # Include model, normal-plane, probability update, class taxonomy and metric code.
    files = [p for folder in ("models", "tools", "dataloaders", "runs", "utils") for p in (repo/folder).rglob("*.py")]
    return {str(p.relative_to(repo)): sha256(p) for p in sorted(files)
            if p.relative_to(repo).as_posix() not in excluded}


def discover_manifest(bank, supplied):
    if supplied is not None:
        check(supplied.is_file(), "Explicit bank manifest missing")
        return supplied.resolve()
    # The baseline bank is nested under S{fold}/dataset/blocks_bs1_s1/...
    for parent in [bank]+list(bank.parents)[:4]:
        for name in ("manifest.json", "run_manifest.json"):
            if (parent/name).is_file():
                return parent/name
    return None


def run_fold(args):
    if args.finalize_only:
        from tools.scannet_finalization_v1 import recover
        return recover(args)

    check(args.fold in (0, 1) and args.seed == SEED and args.episodes_per_pair in (1, 100), "Fixed ScanNet protocol only")
    check(all(v is not None for v in (args.episode_bank, args.checkpoint, args.output)), "--episode-bank, --checkpoint, --output required")
    bank, checkpoint, output = args.episode_bank.resolve(), args.checkpoint.resolve(), args.output.resolve()
    check(bank.name == "segpn_eval_S_%d_N_2_K_1_test_episodes_100_pts_2048" % args.fold,
          "Expected the original fold-specific 100-episode-per-pair H5 bank directory")
    staging = output.with_name(output.name+".staging")
    check(bank.is_dir() and not output.exists() and not staging.exists(), "Missing bank or existing output/staging")
    check(all(target != bank and bank not in target.parents and target not in bank.parents for target in (output, staging)), "Output must be disjoint from bank")
    check(sha256(checkpoint) == CHECKPOINTS[args.fold], "ScanNet checkpoint SHA256 mismatch")
    classes = test_classes(args.class_names, args.fold)
    config = frozen_config(args.frozen_config)
    source_before = source_hashes()
    class_sha = sha256(args.class_names)
    bank_manifest = discover_manifest(bank, args.bank_manifest)
    manifest_sha = sha256(bank_manifest) if bank_manifest else None
    if bank_manifest:
        historical = json.loads(bank_manifest.read_text("utf-8"))
        for key in ("seed", "bank_seed", "confirmatory_seed"):
            if key in historical:
                check(historical[key] == SEED, "Historical bank seed mismatch")
        if "dataset" in historical:
            check(str(historical["dataset"]).lower() == "scannet", "Historical dataset mismatch")
        for key in ("fold", "cvfold"):
            if key in historical:
                check(historical[key] in (args.fold, "S%d" % args.fold), "Historical bank fold mismatch")
    print("Indexing existing H5 bank and hashing all 4500 episodes", flush=True)
    all_rows, selected = inventory(bank, classes, args.episodes_per_pair)
    check(len(selected) == 45*args.episodes_per_pair, "Selected episode coverage mismatch")
    # Lazy runtime imports: --help/tests do not load Torch, CUDA, models or H5.
    import torch
    import h5py
    from tools.run_paired_laplacian_shot_evaluation import load_checkpoint, configure_model, resolve_checkpoint_fold, snapshot_state, state_equal
    from models import laplacian_normal_plane_geometry_audit as normal
    from models import laplacian_shot_refinement as refinement
    check(str(args.device).startswith("cuda"), "Original TaylorSeg checkpoint forward requires CUDA")
    torch.cuda.set_device(torch.device(args.device))
    metadata, model = load_checkpoint(checkpoint)
    resolve_checkpoint_fold(metadata, args.fold, args.fold)
    configure_model(model)
    model.to(args.device)
    model_before = snapshot_state(model)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    config.update(candidate_knn=normal.CANDIDATE_K, normal_scales=list(normal.AUDIT_SCALES),
                  output_neighbors=normal.OUTPUT_NEIGHBORS, normal_epsilon=normal.EPSILON,
                  max_iter=refinement.OFFICIAL_MAX_ITER, relative_tolerance=refinement.OFFICIAL_RELATIVE_TOLERANCE,
                  unary="negative_native_logits", graph_scope="per_query_cloud")
    staging.mkdir(parents=True)
    write(staging/"preflight_provenance.json", dict(
        fold=args.fold, seed=SEED, episodes_per_pair=args.episodes_per_pair,
        checkpoint_sha256=CHECKPOINTS[args.fold], class_names_sha256=class_sha,
        geometry_config=config, source_sha256=source_before,
        bank_inventory_sha256=object_sha(all_rows), bank_manifest_sha256=manifest_sha,
        torch=torch.__version__))
    totals = {name: np.zeros((3, 21), dtype=np.int64) for name in ("A0", "A1")}
    started = time.monotonic()
    with (staging/"episode_results.jsonl").open("w", encoding="utf-8") as stream, (staging/"run.log").open("w", encoding="utf-8") as log:
        for index, row in enumerate(selected):
            path = bank/row["file"]
            check(sha256(path) == row["sha256"], "H5 changed before inference")
            with h5py.File(path, "r") as h5:
                support = np.asarray(h5["support_ptclouds"])
                masks = np.asarray(h5["support_masks"])
                query = np.asarray(h5["query_ptclouds"])
                sampled = np.asarray(h5["sampled_classes"]).tolist()
            check(support.shape == (2, 1, 2048, 9) and masks.shape == (2, 1, 2048) and query.shape == (2, 2048, 9), "Expected 2-way 1-shot xyzrgbXYZ H5")
            check(np.isfinite(support).all() and np.isfinite(query).all() and np.isin(masks, (0, 1)).all() and sampled == row["sampled_classes"], "Invalid input/ordered classes")
            sx = torch.from_numpy(support).transpose(2, 3).contiguous().to(args.device)
            sy = torch.from_numpy(masks).to(args.device)
            qx = torch.from_numpy(query).transpose(1, 2).contiguous().to(args.device)
            # In baseline seg_pn.forward query_y is loss-only. Never pass query GT.
            dummy_y = torch.zeros((2, 2048), dtype=torch.long, device=args.device)
            with torch.no_grad():
                model.last_laplacian_shot_cache = None
                logits, _ = model(sx, sy, qx, dummy_y, sampled_classes=sampled)
                captured = model.last_laplacian_shot_cache
                check(captured is not None and torch.equal(captured["raw_logits"], logits), "Current TaylorSeg capture identity failed")
                a0 = logits.softmax(-1).argmax(-1)
                a1 = geometry(logits, captured["query_features"], torch.from_numpy(query[...,:3]).to(args.device))
            predictions = {"A0": a0.cpu().numpy(), "A1": a1.cpu().numpy()}
            with h5py.File(path, "r") as h5:
                target = np.asarray(h5["query_labels"])
            check(target.shape == (2, 2048), "Target shape mismatch")
            episode = dict(row, episode_number=index, prediction_sha256={k: object_sha(v.tolist()) for k, v in predictions.items()})
            for name, prediction in predictions.items():
                count = counts(prediction, target, sampled)
                totals[name] += count
                episode[name+"_counts"] = count.tolist()
            stream.write(json.dumps(episode, sort_keys=True)+"\n"); stream.flush()
            if (index+1) % args.log_interval == 0 or index+1 == len(selected):
                message = "episodes=%d/%d fold=S%d elapsed=%.1fs" % (index+1, len(selected), args.fold, time.monotonic()-started)
                print(message, flush=True); log.write(message+"\n"); log.flush()
    check(state_equal(model_before, snapshot_state(model)), "TaylorSeg parameters/buffers changed")
    check(sha256(checkpoint) == CHECKPOINTS[args.fold] and sha256(args.class_names) == class_sha and frozen_config(args.frozen_config)["source_config_sha256"] == config["source_config_sha256"], "Frozen asset mutation")
    check(source_hashes() == source_before, "Source mutation")
    check({p.name for p in bank.glob("*.h5")} == {r["file"] for r in all_rows} and all(sha256(bank/r["file"]) == r["sha256"] for r in all_rows), "H5 bank mutation")
    check(bank_manifest is None or sha256(bank_manifest) == manifest_sha, "Bank manifest mutation")
    finalize(args, bank, checkpoint, output, staging, classes, config, source_before,
             class_sha, bank_manifest, manifest_sha, all_rows, selected, totals,
             dict(torch=torch.__version__, finalization_mode="inference",
                  historical_source_snapshot_available=True, historical_config_snapshot_available=True,
                  historical_inference_source_sha256=source_before,
                  historical_inference_config_sha256=config["source_config_sha256"],
                  source_hash_origin="historical_preflight_verified_after_inference"))


def finalize(args, bank, checkpoint, output, staging, classes, config, source_before,
             class_sha, bank_manifest, manifest_sha, all_rows, selected, totals, provenance,
             final_check=None):
    """Shared canonical metric, reports and atomic directory promotion."""
    from tools.scannet_finalization_v1 import canonical_sources, validate_geometry_config
    validate_geometry_config(config)
    algorithm_identity = canonical_sources(Path(__file__).resolve().parents[1])
    metrics = {name: metric(value, classes) for name, value in totals.items()}
    identity = baseline_identity(metrics["A0"]["miou"], args.fold)
    if args.episodes_per_pair == 100:
        check(identity["baseline_identity_pass"], "SCANNET_A0_BASELINE_IDENTITY_FAIL: expected %.6f actual %.12f" % (BASELINE[args.fold], metrics["A0"]["miou"]))
    summary = dict(dataset="scannet", fold=args.fold, seed=SEED, n_way=2, k_shot=1,
                   episodes_per_pair=args.episodes_per_pair, episode_count=len(selected), class_pair_count=45,
                   A0_miou=metrics["A0"]["miou"], A1_miou=metrics["A1"]["miou"],
                   delta_miou_pp=(metrics["A1"]["miou"]-metrics["A0"]["miou"])*100,
                   metrics=metrics, test_classes=classes, geometry_config=config,
                   algorithm_identity=algorithm_identity, algorithm_identity_verified=True, **identity)
    manifest = dict(summary, status="complete", evaluation_role="geometry_smoke" if args.episodes_per_pair == 1 else "fixed_formal_geometry_validation",
                    episode_bank=str(bank), episode_bank_manifest_sha256=manifest_sha or object_sha(all_rows),
                    episode_bank_manifest_path=str(bank_manifest) if bank_manifest else None,
                    bank_manifest_origin="historical_file" if bank_manifest else "derived_content_inventory_not_historical_seed_proof",
                    bank_inventory_sha256=object_sha(all_rows), checkpoint_sha256=CHECKPOINTS[args.fold],
                    class_names_sha256=class_sha, source_sha256=source_before, inputs_unchanged=True,
                    episode_resampling=False, query_gt_used_for_prediction=False, parameter_tuning=False,
                    episode_order="natural H5 filename order; smoke takes first filename within each pair",
                    label_spaces={"ScanNet_global_0": "unannotated", "episode_local_0": "background; excluded from foreground mIoU"},
                    metric="TaylorSeg evaluate_metric: global foreground counts, IoU denominator+0.001",
                    python=sys.version, **provenance)
    write(staging/"bank_inventory.json", all_rows)
    write(staging/"summary.json", summary)
    manifest["summary_sha256"] = sha256(staging/"summary.json")
    manifest["episode_results_sha256"] = sha256(staging/"episode_results.jsonl")
    write(staging/"run_manifest.json", manifest)
    check(json.loads((staging/"run_manifest.json").read_text("utf-8")) == manifest
          and sha256(staging/"summary.json") == manifest["summary_sha256"]
          and object_sha(json.loads((staging/"bank_inventory.json").read_text("utf-8"))) == manifest["bank_inventory_sha256"]
          and sha256(staging/"episode_results.jsonl") == manifest["episode_results_sha256"],
          "Final report hash mismatch")
    if final_check is not None:
        final_check()
    check(not output.exists(), "Output appeared during run")
    os.replace(str(staging), str(output))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("metrics", "geometry_config")}, sort_keys=True), flush=True)


def aggregate(root):
    from tools.scannet_finalization_v1 import validate_fold_manifest
    root = root.resolve()
    check(not (root/"overall_summary.json").exists() and not (root/"run_manifest.json").exists(), "Aggregate output exists")
    manifests = [json.loads((root/("S%d" % f)/"run_manifest.json").read_text("utf-8")) for f in (0, 1)]
    for fold, m in enumerate(manifests):
        validate_fold_manifest(m, fold)
        check(m["status"] == "complete" and m["fold"] == fold and m["seed"] == SEED and m["episode_count"] == 4500 and m["episodes_per_pair"] == 100 and m["dataset"] == "scannet", "Only two complete formal folds can aggregate")
        for file, key in (("summary.json", "summary_sha256"), ("episode_results.jsonl", "episode_results_sha256")):
            check(sha256(root/("S%d" % fold)/file) == m[key], "Fold output hash mismatch")
        saved_summary = json.loads((root/("S%d" % fold)/"summary.json").read_text("utf-8"))
        check(all(m[key] == value for key, value in saved_summary.items()) and m["checkpoint_sha256"] == CHECKPOINTS[fold], "Fold summary/manifest inconsistency")
    check(manifests[0]["geometry_config"] == manifests[1]["geometry_config"]
          and manifests[0]["algorithm_identity"] == manifests[1]["algorithm_identity"]
          and manifests[0]["class_names_sha256"] == manifests[1]["class_names_sha256"], "Fold config/algorithm/taxonomy mismatch")
    check(set(manifests[0]["test_classes"]).isdisjoint(manifests[1]["test_classes"]) and set(manifests[0]["test_classes"]+manifests[1]["test_classes"]) == set(range(1,21)), "Two-fold taxonomy mismatch")
    metrics = {name: metric(sum((np.array(m["metrics"][name]["counts"]) for m in manifests)), list(range(1,21))) for name in ("A0", "A1")}
    summary = dict(dataset="scannet", seed=SEED, episode_count=9000, A0_miou=metrics["A0"]["miou"], A1_miou=metrics["A1"]["miou"],
                   delta_miou_pp=(metrics["A1"]["miou"]-metrics["A0"]["miou"])*100, metrics=metrics,
                   aggregation="Pooled per-global-class sufficient counts, 20 foreground classes; equals fold mean because folds are disjoint and each has 10 classes",
                   folds={"S%d" % i: {k: m[k] for k in ("A0_miou", "A1_miou", "delta_miou_pp")} for i,m in enumerate(manifests)})
    write(root/"overall_summary.json", summary)
    write(root/"run_manifest.json", dict(status="complete", **summary, fold_provenance={"S%d" % f: m for f,m in enumerate(manifests)}, source_fold_manifests={"S%d" % f:sha256(root/("S%d" % f)/"run_manifest.json") for f in (0,1)}))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", type=int, choices=(0,1))
    p.add_argument("--episodes-per-pair", type=int, choices=(1,100), default=1)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--episode-bank", type=Path)
    p.add_argument("--bank-manifest", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--class-names", type=Path, default=Path("datasets/ScanNet/meta/scannet_classnames.txt"))
    p.add_argument("--frozen-config", type=Path, default=Path("/data/outputs/TaylorSeg/laplacian_multiscale_dev_selection_dualseed/final/frozen_multiscale_config.json"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-interval", type=int, default=45)
    p.add_argument("--finalize-only", action="store_true",
                   help="CPU-only recovery of complete OUTPUT.staging; requires --episodes-per-pair 100")
    p.add_argument("--aggregate", type=Path)
    return p


def main():
    args = build_parser().parse_args()
    try:
        check(args.log_interval > 0, "log interval must be positive")
        check(not (args.aggregate and args.finalize_only), "Recovery cannot aggregate")
        if args.aggregate:
            aggregate(args.aggregate)
        else:
            run_fold(args)
        return 0
    except Exception as error:
        print("SCANNET_GEOMETRY_STOP: " + str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
