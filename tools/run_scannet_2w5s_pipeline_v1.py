"""Direct-bank ScanNet K5 A0--A3 using only canonical frozen algorithms."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from tools import scannet_2w5s_contract_v1 as contract


def load_bank(bank, fold, episodes_per_pair, classes):
    bank = Path(bank).resolve(); path = bank / "manifest.json"
    contract.check(path.is_file(), "K5 bank manifest missing")
    manifest = json.loads(path.read_text("utf-8")); expected_count = 45 * episodes_per_pair
    expected = {"version": contract.VERSION, "dataset": "scannet", "fold": fold, "seed": 52001,
        "n_way": 2, "k_shot": 5, "n_queries": 1, "point_count": 2048,
        "class_pair_count": 45, "episodes_per_pair": episodes_per_pair,
        "episode_count": expected_count, "isolated_from_k1_banks": True}
    contract.check(all(manifest.get(key) == value for key, value in expected.items()),
                   "K5 bank protocol identity mismatch")
    contract.check(manifest.get("test_classes") == sorted(classes), "K5 bank taxonomy mismatch")
    records = manifest.get("records", []); contract.check(len(records) == expected_count, "bank coverage mismatch")
    groups = {}
    for number, row in enumerate(records):
        contract.check(row.get("episode_number") == number and row.get("fold") == fold,
                       "episode sequence/fold mismatch")
        contract.check(contract.sha256(bank / row["file"]) == row["sha256"], "episode H5 SHA mismatch")
        pair = tuple(row["class_pair"]); contract.check(pair == tuple(sorted(row["sampled_classes"])),
                                                        "class-pair identity mismatch")
        groups.setdefault(pair, set()).add(row["episode_index_within_pair"])
    contract.check(len(groups) == 45 and all(value == set(range(episodes_per_pair)) for value in groups.values()),
                   "45-pair episode coverage mismatch")
    return manifest


def frozen_a0_a2(model, support, masks, query, sampled, device):
    import torch
    from tools import run_scannet_geometry_formal9000_v1 as geometry
    from tools import run_scannet_hierarchical_formal9000_v1 as hierarchical
    sx = torch.from_numpy(support).transpose(2, 3).contiguous().to(device)
    sy = torch.from_numpy(masks).to(device)
    qx = torch.from_numpy(query).transpose(1, 2).contiguous().to(device)
    dummy = torch.zeros((2, 2048), dtype=torch.long, device=device)
    with torch.no_grad():
        model.last_laplacian_shot_cache = None
        raw, _ = model(sx, sy, qx, dummy, sampled_classes=sampled)
        captured = model.last_laplacian_shot_cache
        contract.check(captured is not None and torch.equal(captured["raw_logits"], raw),
                       "Taylor capture identity mismatch")
        xyz = torch.from_numpy(query[..., :3]).to(device)
        a0 = raw.softmax(-1).argmax(-1)
        a1 = geometry.geometry(raw, captured["query_features"], xyz)
        probability, graph = hierarchical.geometry_inputs(raw, captured["query_features"], xyz)
        contract.check(torch.equal(probability.argmax(2), a1), "A1/P1 identity mismatch")
        p5 = []
        for cloud in range(2):
            neighbors = graph["geometry_neighbor_rank8"][cloud]
            micro, meso = hierarchical.region_structures(
                neighbors, graph["geometry_neighbor_distance_rank8"][cloud])
            p5.append(hierarchical.refine_cloud(
                probability[cloud], xyz[cloud], neighbors.to(device), micro, meso))
        p5 = torch.stack(p5); a2 = p5.argmax(2)
    return xyz, {"A0": a0, "A1": a1, "A2": a2}, p5


def run(args):
    import h5py
    import torch
    from models.mmse_phasea import tensor_fingerprint
    from tools import scannet_a3_gusr_contract_v1 as gusr
    from tools.run_paired_laplacian_shot_evaluation import configure_model, load_checkpoint, resolve_checkpoint_fold
    from tools.scannet_2w5s_semantic_adapter_v1 import ScanNet2W5SSemanticExpert
    contract.check(args.fold in (0, 1) and args.seed == 52001 and args.episodes_per_pair in (1, 100),
                   "fixed ScanNet K5 protocol only")
    classes = contract.metric_contract.test_classes(args.class_names, args.fold)
    bank = Path(args.episode_bank).resolve(); bank_manifest = load_bank(bank, args.fold, args.episodes_per_pair, classes)
    assets = contract.fold_assets(args.fold)
    contract.validate_file(args.taylor_checkpoint, assets["taylor_checkpoint_sha256"], "Taylor K5 checkpoint")
    frozen_identity = contract.canonical_identity(args.frozen_config)
    metadata, model = load_checkpoint(args.taylor_checkpoint); resolve_checkpoint_fold(metadata, args.fold, args.fold)
    configure_model(model); model.to(args.device); model.eval()
    semantic = None
    if not args.stop_after_a2:
        semantic = ScanNet2W5SSemanticExpert.from_checkpoint(
            args.mmfss_official_root, args.mmfss_config, args.mmfss_checkpoint,
            args.clip_path, args.fold)
    output = args.output.resolve(); staging = output.with_name(output.name + ".staging")
    contract.check(not output.exists() and not staging.exists(), "output/staging exists")
    staging.mkdir(parents=True); names = ("A0", "A1", "A2") if args.stop_after_a2 else ("A0", "A1", "A2", "A3")
    totals = {name: np.zeros((3, 21), dtype=np.int64) for name in names}
    rows, started = [], time.perf_counter()
    for index, identity in enumerate(bank_manifest["records"]):
        h5_path = bank / identity["file"]
        with h5py.File(h5_path, "r") as source:
            support = np.asarray(source["support_ptclouds"]); masks = np.asarray(source["support_masks"])
            query = np.asarray(source["query_ptclouds"]); sampled = np.asarray(source["sampled_classes"])
        contract.validate_episode_arrays(support, masks, query, np.zeros((2, 2048), np.int64), sampled)
        sampled = list(map(int, sampled)); contract.check(sampled == identity["sampled_classes"], "ordered pair mismatch")
        xyz, tensors, p5 = frozen_a0_a2(model, support, masks, query, sampled, args.device)
        predictions = {name: value.detach().cpu().numpy().astype(np.int64) for name, value in tensors.items()}
        gate = None; semantic_identity = None
        if not args.stop_after_a2:
            rgb = torch.from_numpy(query[..., 3:6]).to(args.device)
            episode_metadata = {"episode_id": "S%d/%s" % (args.fold, identity["file"]),
                "fold": args.fold, "class_ids": sampled, "k_shot": 5,
                "support_query_identity": tensor_fingerprint(support, masks, query, sampled)}
            logits, semantic_prediction, _, semantic_identity = semantic(xyz, rgb, sampled, episode_metadata)
            a3, gate, gusr_identity = gusr.apply_frozen_a3(
                predictions["A2"], semantic_prediction, p5, logits)
            predictions["A3"] = a3
        # Query GT is opened only after A0/A1/A2/A3 are immutable arrays.
        with h5py.File(h5_path, "r") as source: target = np.asarray(source["query_labels"])
        record = {"episode_number": index, "file": identity["file"], "sha256": identity["sha256"],
            "class_pair": identity["class_pair"], "class_pair_index": identity["class_pair_index"],
            "episode_index_within_pair": identity["episode_index_within_pair"], "sampled_classes": sampled,
            "prediction_sha256": {}, "counts": {}}
        for name in names:
            prediction = predictions[name]
            contract.check(prediction.shape == (2, 2048) and np.isin(prediction, (0, 1, 2)).all(),
                           name + " prediction validity failure")
            value = contract.counts(prediction, target, sampled); totals[name] += value
            record["prediction_sha256"][name] = contract.array_sha256(prediction)
            record["counts"][name] = value.tolist()
        if not args.stop_after_a2:
            before, after = predictions["A2"] == target, predictions["A3"] == target
            gate = np.asarray(gate, dtype=bool)
            record["gusr"] = dict(gusr_identity,
                selected_count=int(gate.sum()), rescue=int((gate & ~before & after).sum()),
                damage=int((gate & before & ~after).sum()), semantic_identity=semantic_identity)
        rows.append(record)
    metrics = {name: contract.metric(totals[name], classes) for name in names}
    summary = {"version": contract.VERSION, "status": "complete", "dataset": "scannet",
        "fold": args.fold, "seed": 52001, "n_way": 2, "k_shot": 5, "n_queries": 1,
        "point_count": 2048, "episode_count": len(rows), "class_pair_count": 45,
        "episodes_per_pair": args.episodes_per_pair, "test_classes": classes,
        **{name + "_mIoU": metrics[name]["miou"] for name in names},
        "delta_A1_A0_pp": (metrics["A1"]["miou"] - metrics["A0"]["miou"]) * 100,
        "delta_A2_A1_pp": (metrics["A2"]["miou"] - metrics["A1"]["miou"]) * 100,
        "metrics": metrics, "runtime_seconds": time.perf_counter() - started,
        "stage_mapping": contract.STAGE_MAPPING, "zero_transfer": True, "parameter_tuning": False,
        "nmsv_v2_used": False, "query_gt_used_for_prediction": False,
        "taylor_checkpoint_sha256": assets["taylor_checkpoint_sha256"],
        "mmfss_checkpoint_sha256": None if args.stop_after_a2 else assets["mmfss_checkpoint_sha256"],
        "class_names_sha256": contract.sha256(args.class_names),
        "episode_bank_manifest_sha256": contract.sha256(bank / "manifest.json"), **frozen_identity}
    if not args.stop_after_a2:
        summary.update(delta_A3_A2_pp=(metrics["A3"]["miou"] - metrics["A2"]["miou"]) * 100,
                       delta_A3_A0_pp=(metrics["A3"]["miou"] - metrics["A0"]["miou"]) * 100)
        accounting = {key: sum(row["gusr"][key] for row in rows) for key in ("selected_count", "rescue", "damage")}
        points = len(rows) * 4096; accounting.update(coverage=accounting["selected_count"] / points,
            net=accounting["rescue"] - accounting["damage"],
            rescue_damage_ratio=accounting["rescue"] / max(accounting["damage"], 1),
            rescue_precision=accounting["rescue"] / max(accounting["selected_count"], 1))
        summary["gusr_accounting"] = accounting
    with (staging / "episode_results.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows: stream.write(json.dumps(row, sort_keys=True) + "\n")
    (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), "utf-8")
    manifest = dict(summary, source_identity={"pipeline_sha256": contract.sha256(Path(__file__)),
        "contract_sha256": contract.sha256(Path(contract.__file__)),
        "semantic_adapter_sha256": contract.sha256(Path(__file__).with_name("scannet_2w5s_semantic_adapter_v1.py"))})
    (staging / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    os.replace(str(staging), str(output)); return 0


def aggregate(root, output):
    folds = [json.loads((Path(root) / ("S%d" % fold) / "summary.json").read_text("utf-8")) for fold in (0, 1)]
    contract.check(all(row.get("status") == "complete" and row.get("k_shot") == 5 and
                       row.get("episode_count") == 4500 for row in folds), "formal fold summary invalid")
    result = {"version": contract.VERSION, "episode_count": 9000, "folds": {"S0": folds[0], "S1": folds[1]},
        "arithmetic_fold_mean": {name: sum(row[name + "_mIoU"] for row in folds) / 2
                                 for name in ("A0", "A1", "A2", "A3")}}
    classes = sorted(set(folds[0]["test_classes"] + folds[1]["test_classes"]))
    result["pooled"] = {name: contract.metric(sum((np.asarray(row["metrics"][name]["counts"], np.int64)
        for row in folds), np.zeros((3, 21), np.int64)), classes) for name in ("A0", "A1", "A2", "A3")}
    output = Path(output); contract.check(not output.exists(), "aggregate output exists")
    output.mkdir(parents=True); (output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True), "utf-8")
    return 0


def build_parser(default_episodes=1, stop_after_a2=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1), required=True); parser.add_argument("--seed", type=int, default=52001)
    parser.add_argument("--episodes-per-pair", type=int, choices=(1, 100), default=default_episodes)
    parser.add_argument("--episode-bank", type=Path, required=True); parser.add_argument("--class-names", type=Path, required=True)
    parser.add_argument("--taylor-checkpoint", type=Path, required=True); parser.add_argument("--frozen-config", type=Path, required=True)
    parser.add_argument("--mmfss-official-root", type=Path); parser.add_argument("--mmfss-config", type=Path)
    parser.add_argument("--mmfss-checkpoint", type=Path); parser.add_argument("--clip-path", type=Path)
    parser.add_argument("--device", default="cuda:0"); parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(stop_after_a2=stop_after_a2); return parser

