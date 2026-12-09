"""CPU-only finalization. Hashes below freeze reviewed pre-fix source (LF UTF-8).

Legacy JSONL contains historical H5 hashes, but no historical source/config
snapshot. Canonical source validation is NOT proof of historical runtime state;
this distinction is retained in the recovered manifest. No Torch/model imports.
"""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.scannet_formal9000_contract_v1 import (
    CHECKPOINTS, SEED, check, counts, frozen_config, inventory, metric,
    object_sha, sha256, test_classes)

CANONICAL_GEOMETRY_FUNCTION_SHA256 = '29108f7e487f79a89ad7540987f49b65e722e0a029f49580fc6b93ac32d936b2'
CANONICAL_METRIC_FUNCTION_SHA256 = 'c632ad80c9e9b1a6efcdde13a0cd5be7dccfc1f3583c34f6377f27c26305376f'
CANONICAL_COUNTS_FUNCTION_SHA256 = '227d305b2f5302005ea7566009ca6075582905f98d1c0d4b41b7ed4e44cf14b7'
# Unrelated to legacy ScanNet recovery; no historical source identity is asserted.
S3DIS_FORMAL3000_SOURCE_PATHS = ('tools/build_formal3000_ablation_stage_cache_v1.py', 'tools/formal3000_stage_contract_v1.py', 'tools/run_formal3000_ablation_chain_v1.py', 'tools/validate_formal3000_ablation_stage_cache_v1.py', 'tools/run_final_ablation_a0_a4_v1.py', 'models/final_ablation_a0_a4.py')


def function_sha(path, name):
    source = path.read_text("utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest()


def canonical_sources(repo):
    # Algorithm identity is deliberately independent of unrelated repository files.
    verified = {}
    for path, name, expected in (
            ("tools/run_scannet_geometry_formal9000_v1.py", "geometry", CANONICAL_GEOMETRY_FUNCTION_SHA256),
            ("tools/scannet_formal9000_contract_v1.py", "metric", CANONICAL_METRIC_FUNCTION_SHA256),
            ("tools/scannet_formal9000_contract_v1.py", "counts", CANONICAL_COUNTS_FUNCTION_SHA256)):
        check(function_sha(repo/path, name) == expected, "Canonical %s source hash mismatch" % name)
        verified[name+"_function_sha256"] = expected
    return verified


def geometry_config(path, repo):
    config = frozen_config(path)
    # Read constants without importing model modules (and therefore Torch).
    def constants(file):
        values = {}
        for node in ast.parse((repo/file).read_text("utf-8")).body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        values[target.id] = value
        return values
    normal = constants("models/laplacian_normal_plane_geometry_audit.py")
    refinement = constants("models/laplacian_shot_refinement.py")
    config.update(candidate_knn=normal["CANDIDATE_K"], normal_scales=list(normal["AUDIT_SCALES"]),
                  output_neighbors=normal["OUTPUT_NEIGHBORS"], normal_epsilon=normal["EPSILON"],
                  max_iter=refinement["OFFICIAL_MAX_ITER"], relative_tolerance=refinement["OFFICIAL_RELATIVE_TOLERANCE"],
                  unary="negative_native_logits", graph_scope="per_query_cloud")
    validate_geometry_config(config)
    return config


def read_completed(path, selected, classes, bank):
    """Reconstruct exactly the original sufficient counts; never infer predictions."""
    import h5py
    check(len(selected) == 4500, "Recovery requires 4500 episodes")
    totals = {name: np.zeros((3, 21), dtype=np.int64) for name in ("A0", "A1")}
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    check(len(rows) == 4500, "Recovery requires exactly 4500 JSONL rows")
    for number, (saved, expected) in enumerate(zip(rows, selected)):
        check(type(saved.get("episode_number")) is int and saved["episode_number"] == number,
              "episode_number must uniquely cover 0..4499 in original order")
        check(all(saved.get(k) == v for k, v in expected.items()),
              "Episode H5 SHA256 / ordered classes / pair / filename identity mismatch")
        with h5py.File(bank/expected["file"], "r") as h5:
            target = np.asarray(h5["query_labels"])
        check(target.shape == (2, 2048), "Target shape mismatch")
        ground_truth = counts(target, target, expected["sampled_classes"])[0]
        allowed = [0]+expected["sampled_classes"]
        for name in totals:
            value = np.asarray(saved[name+"_counts"])
            check(value.shape == (3, 21) and value.dtype.kind in "iu"
                  and (value >= 0).all() and (value <= 4096).all(), "Invalid saved integer counts")
            metric(value, classes)  # Existing canonical sufficient-count validator.
            check(value[0].sum() == value[1].sum() == 4096
                  and np.array_equal(value[0], ground_truth)
                  and not np.any(value[:, [i for i in range(21) if i not in allowed]]),
                  "Saved count / H5 target identity mismatch")
            prediction_sha = saved.get("prediction_sha256", {}).get(name, "")
            check(isinstance(prediction_sha, str) and len(prediction_sha) == 64
                  and all(c in "0123456789abcdef" for c in prediction_sha), "Invalid saved prediction SHA256")
            totals[name] += value
    return totals


def recover(args):
    from tools import run_scannet_geometry_formal9000_v1 as runner
    check(args.fold in (0, 1) and args.seed == SEED and args.episodes_per_pair == 100,
          "Recovery requires fixed formal protocol: --fold 0/1 --episodes-per-pair 100")
    check(all(v is not None for v in (args.episode_bank, args.checkpoint, args.output)),
          "--episode-bank, --checkpoint, --output required")
    bank, checkpoint, output = args.episode_bank.resolve(), args.checkpoint.resolve(), args.output.resolve()
    staging = output.with_name(output.name+".staging")
    check(bank.is_dir() and staging.is_dir() and not output.exists(), "Missing bank/staging or existing output")
    check(bank.name == "segpn_eval_S_%d_N_2_K_1_test_episodes_100_pts_2048" % args.fold, "Wrong fold-specific bank")
    check(all(target != bank and bank not in target.parents and target not in bank.parents
              for target in (output, staging)), "Output must be disjoint from bank")
    check(not staging.is_symlink(), "Staging must not be a symlink")
    for name in ("episode_results.jsonl", "preflight_provenance.json", "bank_inventory.json", "summary.json", "run_manifest.json"):
        check(not (staging/name).is_symlink(), "Staging artifact must not be a symlink")
    repo = Path(__file__).resolve().parents[1]
    canonical_sources(repo)
    # Legacy has no historical snapshot. Do not read unrelated S3DIS sources.
    # Existing preflight retains its exact full-source validation, without filtering.
    preflight_path = staging/"preflight_provenance.json"
    excluded = () if preflight_path.exists() else S3DIS_FORMAL3000_SOURCE_PATHS
    def source_snapshot():
        return runner.source_hashes(excluded=excluded)
    source_before = source_snapshot()
    check(sha256(checkpoint) == CHECKPOINTS[args.fold], "ScanNet checkpoint SHA256 mismatch")
    classes = test_classes(args.class_names, args.fold)
    class_sha = sha256(args.class_names)
    config = geometry_config(args.frozen_config, repo)
    bank_manifest = runner.discover_manifest(bank, args.bank_manifest)
    manifest_sha = sha256(bank_manifest) if bank_manifest else None
    if bank_manifest:
        historical = json.loads(bank_manifest.read_text("utf-8"))
        for key in ("seed", "bank_seed", "confirmatory_seed"):
            check(key not in historical or historical[key] == SEED, "Historical bank seed mismatch")
        check("dataset" not in historical or str(historical["dataset"]).lower() == "scannet", "Historical dataset mismatch")
        for key in ("fold", "cvfold"):
            check(key not in historical or historical[key] in (args.fold, "S%d" % args.fold), "Historical bank fold mismatch")
    print("CPU finalization: validating existing 4500 episodes and hashes; no model forward", flush=True)
    all_rows, selected = inventory(bank, classes, 100)  # Also enforces 45 pairs x 100.
    results = staging/"episode_results.jsonl"
    results_sha = sha256(results)
    preflight_sha = sha256(preflight_path) if preflight_path.exists() else None
    preflight = json.loads(preflight_path.read_text("utf-8")) if preflight_sha else None
    if preflight is not None:
        validate_preflight(preflight, args.fold, class_sha, config, source_before,
                           object_sha(all_rows), manifest_sha)
    totals = read_completed(results, selected, classes, bank)

    def unchanged():
        check(sha256(results) == results_sha, "Episode results mutation")
        check(sha256(checkpoint) == CHECKPOINTS[args.fold] and sha256(args.class_names) == class_sha
              and geometry_config(args.frozen_config, repo) == config, "Frozen asset mutation")
        check(source_snapshot() == source_before, "Source mutation during recovery")
        check({p.name for p in bank.glob("*.h5")} == {r["file"] for r in all_rows}
              and all(sha256(bank/r["file"]) == r["sha256"] for r in all_rows), "H5 bank mutation")
        check(bank_manifest is None or sha256(bank_manifest) == manifest_sha, "Bank manifest mutation")
        check((sha256(preflight_path) if preflight_path.exists() else None) == preflight_sha, "Preflight mutation")

    unchanged()
    provenance = dict(finalization_mode="cpu_recovery", recovery_gpu_forward_count=0,
                      s3dis_formal3000_source_guard="not_applicable_to_scannet_recovery",
                      current_recovery_source_excluded_paths=list(excluded),
                      inputs_unchanged_scope="recovery interval; saved per-episode H5 hashes also match",
                      python_version_scope="recovery runtime",
                      historical_source_snapshot_available=preflight is not None,
                      historical_config_snapshot_available=preflight is not None,
                      source_hash_origin="preflight_and_recovery" if preflight else "current_recovery_only",
                      historical_inference_source_sha256=preflight["source_sha256"] if preflight else None,
                      historical_inference_config_sha256=preflight["geometry_config"]["source_config_sha256"] if preflight else None,
                      current_recovery_source_sha256=source_before,
                      current_recovery_repository_sha256=object_sha(source_before),
                      preflight_provenance_sha256=preflight_sha,
                      recovery_input_episode_results_sha256=results_sha,
                      historical_model_state_verified=None,
                      torch=preflight.get("torch") if preflight else None,
                      provenance_note="JSONL/H5 identity and sufficient counts are verified. Without preflight there is no historical full source/config snapshot; current recovery hashes do not prove the historical runtime repository state.")
    runner.finalize(args, bank, checkpoint, output, staging, classes, config, source_before,
                    class_sha, bank_manifest, manifest_sha, all_rows, selected, totals,
                    provenance, final_check=unchanged)


METRIC_REPORT_CONTRACT = "TaylorSeg evaluate_metric: global foreground counts, IoU denominator+0.001"


def validate_preflight(preflight, fold, class_sha, config, sources, bank_sha, manifest_sha):
    expected = dict(fold=fold, seed=SEED, episodes_per_pair=100,
                    checkpoint_sha256=CHECKPOINTS[fold], class_names_sha256=class_sha,
                    geometry_config=config, source_sha256=sources,
                    bank_inventory_sha256=bank_sha, bank_manifest_sha256=manifest_sha)
    check(isinstance(preflight, dict) and all(preflight.get(k) == v for k, v in expected.items()),
          "Historical preflight provenance mismatch")


def validate_fold_manifest(m, fold):
    from tools.scannet_formal9000_contract_v1 import baseline_identity
    required = dict(status="complete", dataset="scannet", fold=fold, seed=SEED,
                    n_way=2, k_shot=1, episodes_per_pair=100, episode_count=4500,
                    class_pair_count=45, evaluation_role="fixed_formal_geometry_validation",
                    checkpoint_sha256=CHECKPOINTS[fold], algorithm_identity_verified=True,
                    metric=METRIC_REPORT_CONTRACT)
    check(all(m.get(k) == v for k, v in required.items()), "Fold protocol/report identity mismatch")
    expected_algorithms = dict(geometry_function_sha256=CANONICAL_GEOMETRY_FUNCTION_SHA256,
                               metric_function_sha256=CANONICAL_METRIC_FUNCTION_SHA256,
                               counts_function_sha256=CANONICAL_COUNTS_FUNCTION_SHA256)
    check(m.get("algorithm_identity") == expected_algorithms, "Fold algorithm identity mismatch")
    config = m["geometry_config"]
    validate_geometry_config(config)
    fold_zero = {10,6,7,19,3,13,12,5,14,2}
    expected_classes = fold_zero if fold == 0 else set(range(1,21))-fold_zero
    check(len(m["test_classes"]) == 10 and set(m["test_classes"]) == expected_classes, "Fold class split mismatch")
    for name in ("A0", "A1"):
        saved = m["metrics"][name]
        value = np.asarray(saved["counts"])
        check(value.dtype.kind in "iu" and value.shape == (3,21) and (value >= 0).all()
              and (value <= 4500*4096).all() and value[0].sum() == 4500*4096,
              "Fold sufficient counts mismatch")
        check(metric(value, m["test_classes"]) == saved and m[name+"_miou"] == saved["miou"],
              "Fold canonical metric/report mismatch")
    identity = baseline_identity(m["A0_miou"], fold)
    check(identity["baseline_identity_pass"] and all(m.get(k) == v for k,v in identity.items()),
          "Fold baseline replay identity mismatch")
    check(m["delta_miou_pp"] == (m["A1_miou"]-m["A0_miou"])*100, "Fold delta mismatch")


def validate_geometry_config(config):
    from tools.scannet_formal9000_contract_v1 import CONFIG, CONFIG_SHA256
    expected_config = dict(CONFIG, canonical_config_sha256=CONFIG_SHA256,
                          candidate_knn=32, normal_scales=[8,16,32], output_neighbors=8,
                          normal_epsilon=1e-12, max_iter=20, relative_tolerance=1e-6,
                          unary="negative_native_logits", graph_scope="per_query_cloud")
    check(all(config.get(k) == v for k,v in expected_config.items()), "Fold frozen config mismatch")
