"""Independent deterministic test-mode fixed confirmatory episode builder."""

import argparse
import json
import os
import platform
import shutil
from pathlib import Path

import numpy as np

from tools.build_laplacian_multiscale_development_episodes import (
    K_SHOT,
    N_QUERIES,
    N_WAY,
    PC_ATTRIBS,
    PC_NPTS,
    WAY_NUM,
    WAY_RATIO,
    class_pairs,
    current_commit,
    episode_seed,
    file_sha256,
    generate_traced_episode,
    manifest_hash,
    seed_everything,
    snapshot_sha256,
    tree_snapshot,
)


CONFIRMATORY_SEED = 41001
EPISODES_PER_PAIR = 100
EVALUATION_ROLE = "confirmatory"


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--cvfold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--confirmatory_seed", type=int, default=CONFIRMATORY_SEED)
    return parser


def confirmatory_pairs(test_classes, fold):
    values = class_pairs(test_classes, fold)
    for row in values:
        pair = row["sampled_classes"]
        row["class_pair_id"] = "S%d_novel_pair_%02d_%d_%d" % (
            fold, row["class_pair_index"], pair[0], pair[1]
        )
    return values


def bank_directory(output_root, fold, confirmatory_seed=CONFIRMATORY_SEED):
    name = (
        "segpn_confirmatory_S_%d_N_2_K_1_seed_%d_"
        "episodes_100_pts_2048" % (fold, confirmatory_seed)
    )
    return (
        Path(output_root) / "laplacian_multiscale_confirmatory_episodes"
        / name
    )


def readonly_source_snapshot(root):
    excluded = (
        "laplacian_multiscale_confirmatory_episodes" + os.sep,
    )
    return {
        key: value for key, value in tree_snapshot(root).items()
        if not key.startswith(excluded)
    }


def run(args):
    data_path = args.data_path.resolve()
    if args.output_root.resolve() != data_path:
        raise RuntimeError("output_root must equal data_path")
    if not (data_path / "class2scans_100.pkl").is_file():
        raise RuntimeError("class2scans_100.pkl is required")
    final = bank_directory(data_path, args.cvfold, args.confirmatory_seed).resolve()
    staging = Path(str(final) + ".staging")
    if final.exists() or staging.exists():
        raise RuntimeError("confirmatory final/staging already exists")
    before = readonly_source_snapshot(data_path)
    from dataloaders.loader import MyDataset, write_episode

    dataset = MyDataset(
        str(data_path), "s3dis", cvfold=args.cvfold,
        n_way=N_WAY, k_shot=K_SHOT, n_queries=N_QUERIES,
        mode="test", num_point=PC_NPTS, pc_attribs=PC_ATTRIBS,
        pc_augm=False, way_ratio=WAY_RATIO, way_num=WAY_NUM,
    )
    novel = [int(value) for value in dataset.dataset.test_classes]
    base = [int(value) for value in dataset.dataset.train_classes]
    pairs = confirmatory_pairs(novel, args.cvfold)
    staging.mkdir(parents=True)
    hashes = []
    try:
        seed_everything(args.confirmatory_seed)
        global_index = 0
        seen_seeds = set()
        for pair in pairs:
            for within in range(EPISODES_PER_PAIR):
                derived = episode_seed(
                    args.confirmatory_seed, args.cvfold,
                    pair["class_pair_index"], within,
                )
                if derived in seen_seeds:
                    raise RuntimeError("confirmatory episode seed collision")
                seen_seeds.add(derived)
                seed_everything(derived)
                episode, support_scenes, query_scenes = (
                    generate_traced_episode(
                        dataset, pair["sampled_classes"]
                    )
                )
                filename = "episode_%06d.h5" % global_index
                episode_path = staging / filename
                write_episode(str(episode_path), episode)
                metadata = {
                    "evaluation_role": EVALUATION_ROLE,
                    "cvfold": args.cvfold,
                    "confirmatory_seed": args.confirmatory_seed,
                    "episode_seed": derived,
                    "class_pair_index": pair["class_pair_index"],
                    "class_pair_id": pair["class_pair_id"],
                    "episode_index_within_pair": within,
                    "global_episode_index": global_index,
                    "sampled_classes": pair["sampled_classes"],
                    "support_scene_names": support_scenes,
                    "query_scene_names": query_scenes,
                }
                metadata_path = staging / (filename + ".metadata.json")
                metadata_path.write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )
                hashes.append({
                    "file": filename,
                    "sha256": file_sha256(episode_path),
                    "metadata_sha256": file_sha256(metadata_path),
                })
                global_index += 1
        if global_index != 1500:
            raise RuntimeError("confirmatory bank must contain 1500 episodes")
        try:
            import torch
            torch_version = torch.__version__
        except ModuleNotFoundError:
            torch_version = "unavailable"
        manifest = {
            "format_version": 1,
            "evaluation_role": EVALUATION_ROLE,
            "dataset": "S3DIS",
            "cvfold": args.cvfold,
            "confirmatory_seed": args.confirmatory_seed,
            "novel_classes": novel,
            "base_classes": base,
            "class_pairs": pairs,
            "class_pair_count": 15,
            "episodes_per_pair": EPISODES_PER_PAIR,
            "episode_count": 1500,
            "n_way": N_WAY, "k_shot": K_SHOT,
            "n_queries": N_QUERIES, "pc_npts": PC_NPTS,
            "pc_attribs": PC_ATTRIBS, "pc_augm": False,
            "way_ratio": WAY_RATIO, "way_num": WAY_NUM,
            "uses_test_classes": True,
            "uses_novel_classes": True,
            "uses_train_classes": False,
            "source_data_path": str(data_path),
            "source_data_snapshot_hash": snapshot_sha256(before),
            "generator_file": str(Path(__file__).resolve()),
            "generator_commit": current_commit(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "torch_version": torch_version,
            "episode_schema": {
                "h5": [
                    "support_ptclouds", "support_masks", "query_ptclouds",
                    "query_labels", "sampled_classes",
                ],
                "metadata": sorted(metadata),
            },
            "episode_file_pattern": "episode_%06d.h5",
            "all_episode_hashes": hashes,
        }
        manifest["manifest_sha256"] = manifest_hash(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if readonly_source_snapshot(data_path) != before:
            raise RuntimeError("source data or existing episode banks changed")
        final.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(final)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
