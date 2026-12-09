"""Shared K5-only orchestration for S3DIS A0--A3; imports frozen algorithms."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from tools import s3dis_2w5s_contract_v1 as contract


def read_manifest(path):
    return json.loads((Path(path) / "manifest.json").read_text("utf-8"))


def validate_bank(bank, fold, episodes_per_pair):
    bank = Path(bank).resolve(); manifest = read_manifest(bank)
    expected_count = contract.CLASS_PAIR_COUNT * episodes_per_pair
    for key, expected in (("dataset", "s3dis"), ("fold", fold), ("n_way", 2),
                          ("k_shot", 5), ("n_queries", 1), ("point_count", 2048),
                          ("class_pair_count", 15), ("episodes_per_pair", episodes_per_pair),
                          ("episode_count", expected_count), ("isolated_from_k1_banks", True)):
        contract.check(manifest.get(key) == expected, "episode-bank manifest mismatch: " + key)
    records = manifest.get("records", [])
    contract.check(len(records) == expected_count, "episode-bank record coverage mismatch")
    groups = {}
    for number, row in enumerate(records):
        contract.check(row["episode_number"] == number, "episode ordering mismatch")
        contract.check(contract.sha256(bank / row["file"]) == row["sha256"], "episode H5 SHA mismatch")
        key = tuple(row["sampled_classes"]); groups.setdefault(key, set()).add(row["episode_index_within_pair"])
    contract.check(len(groups) == 15 and all(v == set(range(episodes_per_pair)) for v in groups.values()),
                   "15-pair coverage mismatch")
    return manifest


def confusion(prediction, target):
    return np.bincount((target.reshape(-1) * 3 + prediction.reshape(-1)), minlength=9).reshape(3, 3)


def aggregate(rows, variant):
    matrix = sum((row["confusion"][variant] for row in rows), np.zeros((3, 3), dtype=np.int64))
    union = matrix.sum(0) + matrix.sum(1) - matrix.diagonal()
    values = [matrix[i, i] / union[i] for i in range(3) if union[i]]
    return float(np.mean(values))


def frozen_a0_a2(model, support, masks, query, sampled, device):
    """Call the canonical online P0, P1 and P2--P5 implementation unchanged."""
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
                       "Taylor feature/logit capture mismatch")
        xyz = torch.from_numpy(query[..., :3]).to(device)
        a0 = raw.softmax(-1).argmax(-1)
        a1 = geometry.geometry(raw, captured["query_features"], xyz)
        probability, graph = hierarchical.geometry_inputs(raw, captured["query_features"], xyz)
        contract.check(torch.equal(probability.argmax(2), a1), "A1 probability identity mismatch")
        p5 = []
        for cloud in range(2):
            neighbors = graph["geometry_neighbor_rank8"][cloud]
            distances = graph["geometry_neighbor_distance_rank8"][cloud]
            micro, meso = hierarchical.region_structures(neighbors, distances)
            p5.append(hierarchical.refine_cloud(
                probability[cloud], xyz[cloud], neighbors.to(device), micro, meso))
        p5 = torch.stack(p5)
        a2 = p5.argmax(2)
    return raw, xyz, {"A0": a0, "A1": a1, "A2": a2}, p5


def run(args):
    import torch
    import h5py
    from models.mmse_gusr import apply_frozen_gusr, frozen_gusr_gate
    from tools.run_paired_laplacian_shot_evaluation import (
        configure_model, load_checkpoint, resolve_checkpoint_fold)
    from tools.s3dis_2w5s_semantic_adapter_v1 import S3DIS2W5SSemanticExpert

    contract.check(args.seed == 51001, "only frozen seed51001 is allowed")
    bank_manifest = validate_bank(args.episode_bank, args.fold, args.episodes_per_pair)
    episode_count = 15 * args.episodes_per_pair
    frozen_identity = contract.frozen_identity(args.frozen_hggr_config)
    assets = contract.fold_assets(args.fold)
    contract.validate_file(args.taylor_checkpoint, assets["taylor_checkpoint_sha256"], "Taylor checkpoint")
    metadata, model = load_checkpoint(args.taylor_checkpoint)
    resolve_checkpoint_fold(metadata, args.fold, args.fold)
    configure_model(model); model.to(args.device); model.eval()
    semantic = None
    if not args.stop_after_a2:
        semantic = S3DIS2W5SSemanticExpert.from_checkpoint(
            args.mmfss_official_root, args.mmfss_config, args.mmfss_checkpoint, args.fold)
    output = args.output.resolve(); staging = output.with_name(output.name + ".staging")
    contract.check(not output.exists() and not staging.exists(), "output exists")
    staging.mkdir(parents=True)
    rows, started = [], time.perf_counter()
    try:
        for index in range(episode_count):
            identity = bank_manifest["records"][index]
            h5_path = Path(args.episode_bank) / identity["file"]
            contract.check(contract.sha256(h5_path) == identity["sha256"], "episode H5 changed")
            with h5py.File(h5_path, "r") as source:
                support = np.asarray(source["support_ptclouds"])
                masks = np.asarray(source["support_masks"])
                query = np.asarray(source["query_ptclouds"])
                sampled = np.asarray(source["sampled_classes"]).astype(int).tolist()
            contract.validate_episode_arrays(support, masks, query,
                                             np.zeros((2, 2048), np.int64), sampled)
            contract.check(sampled == identity["sampled_classes"], "ordered class identity mismatch")
            raw, xyz, tensors, p5 = frozen_a0_a2(model, support, masks, query, sampled, args.device)
            predictions = {name: value.detach().cpu().numpy() for name, value in tensors.items()}
            gate = None
            if not args.stop_after_a2:
                from models.mmse_phasea import tensor_fingerprint
                rgb = torch.from_numpy(query[..., 3:6]).to(args.device)
                semantic_metadata = {"fold": args.fold,
                    "episode_id": "S%d/%s" % (args.fold, identity["file"]),
                    "episode_index": index,
                    "episode_file": identity["file"], "sampled_classes": sampled,
                    "class_ids": sampled,
                    "n_way": 2, "k_shot": 5, "n_queries": 1,
                    "support_query_identity": tensor_fingerprint(
                        support, masks, query, np.asarray(sampled, dtype=np.int32))}
                semantic_logits, _ = semantic(xyz, rgb, sampled, semantic_metadata)
                semantic_prediction = semantic_logits.argmax(1).reshape(2, 2048).cpu().numpy()
                p5_numpy = p5.detach().cpu().numpy()
                gate, _ = frozen_gusr_gate(predictions["A2"], semantic_prediction,
                                            p5_numpy.reshape(-1, 3), semantic_logits.detach().cpu().numpy())
                a3 = apply_frozen_gusr(predictions["A2"], semantic_prediction,
                                       gate.reshape(2, 2048))
                predictions["A3"] = a3.reshape(2, 2048)
            # Prediction is frozen before query GT is opened.
            with h5py.File(h5_path, "r") as source:
                target = np.asarray(source["query_labels"])
            row = {"episode_number": index,
                "class_pair_id": bank_manifest["records"][index]["class_pair_id"],
                "sampled_classes": list(map(int, sampled)),
                "prediction_sha256": {name: contract.object_sha256(value.tolist()) for name, value in predictions.items()},
                "confusion": {name: confusion(value, target).tolist() for name, value in predictions.items()}}
            if not args.stop_after_a2:
                gate = np.asarray(gate, dtype=bool).reshape(2, 2048)
                before, after = predictions["A2"] == target, predictions["A3"] == target
                row["gusr"] = {"selected_count": int(gate.sum()),
                    "rescue": int((gate & ~before & after).sum()),
                    "damage": int((gate & before & ~after).sum())}
            rows.append(row)
        # Restore arrays only for aggregation; JSON rows remain portable.
        metric_rows = [{"confusion": {k: np.asarray(v, dtype=np.int64) for k, v in r["confusion"].items()}} for r in rows]
        names = ("A0", "A1", "A2") if args.stop_after_a2 else ("A0", "A1", "A2", "A3")
        metrics = {name: aggregate(metric_rows, name) for name in names}
        summary = {"version": contract.VERSION, "dataset": "s3dis", "fold": args.fold,
            "n_way": 2, "k_shot": 5, "n_queries": 1, "point_count": 2048,
            "seed": args.seed, "episode_count": episode_count, "class_pair_count": 15,
            **{name + "_mIoU": metrics[name] for name in names},
            "delta_A1_A0_pp": (metrics["A1"] - metrics["A0"]) * 100,
            "delta_A2_A1_pp": (metrics["A2"] - metrics["A1"]) * 100,
            "runtime_seconds": time.perf_counter() - started,
            "stage_mapping": contract.STAGE_MAPPING, "zero_transfer": True,
            "parameter_tuning": False, "nmsv_v2_used": False,
            "taylor_checkpoint_sha256": assets["taylor_checkpoint_sha256"],
            "mmfss_checkpoint_sha256": None if args.stop_after_a2 else assets["mmfss_checkpoint_sha256"],
            "episode_bank_manifest_sha256": contract.sha256(Path(args.episode_bank) / "manifest.json"),
            **frozen_identity}
        if not args.stop_after_a2:
            summary.update(delta_A3_A2_pp=(metrics["A3"] - metrics["A2"]) * 100,
                           delta_A3_A0_pp=(metrics["A3"] - metrics["A0"]) * 100)
            totals = {key: sum(row["gusr"][key] for row in rows) for key in ("selected_count", "rescue", "damage")}
            points = episode_count * 2 * 2048
            totals.update(coverage=totals["selected_count"] / points,
                          net=totals["rescue"] - totals["damage"],
                          rescue_damage_ratio=totals["rescue"] / max(totals["damage"], 1),
                          rescue_precision=totals["rescue"] / max(totals["selected_count"], 1))
            summary["gusr_accounting"] = totals
        with (staging / "episode_results.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows: stream.write(json.dumps(row, sort_keys=True) + "\n")
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), "utf-8")
        manifest = dict(summary, status="complete", source_identity={
            "orchestration_sha256": contract.sha256(Path(__file__)),
            "semantic_adapter_sha256": contract.sha256(Path(__file__).with_name("s3dis_2w5s_semantic_adapter_v1.py"))})
        (staging / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
        os.replace(str(staging), str(output))
        return 0
    except BaseException:
        raise


def build_parser(default_episodes=1, stop_after_a2=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--seed", type=int, default=51001)
    parser.add_argument("--episodes-per-pair", type=int, choices=(1, 100), default=default_episodes)
    parser.add_argument("--episode-bank", type=Path, required=True)
    parser.add_argument("--taylor-checkpoint", type=Path, required=True)
    parser.add_argument("--frozen-hggr-config", type=Path, required=True)
    parser.add_argument("--mmfss-official-root", type=Path)
    parser.add_argument("--mmfss-config", type=Path)
    parser.add_argument("--mmfss-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(stop_after_a2=stop_after_a2)
    return parser
