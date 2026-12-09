"""Independent deterministic train-mode fixed-episode development builder."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np


DEVELOPMENT_SEEDS = (31001, 31002, 32001, 32002)
EPISODES_PER_PAIR = 50
N_WAY = 2
K_SHOT = 1
N_QUERIES = 1
PC_NPTS = 2048
PC_ATTRIBS = "xyzrgbXYZ"
WAY_RATIO = [0.05, 0.05]
WAY_NUM = [100, 100]
EVALUATION_ROLE = "development"


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--cvfold", type=int, choices=(0, 1), required=True)
    parser.add_argument(
        "--bank_seed", type=int, choices=DEVELOPMENT_SEEDS, required=True
    )
    return parser


def episode_seed(bank_seed, fold, pair_index, episode_within_pair):
    payload = "%d|%d|%d|%d" % (
        bank_seed, fold, pair_index, episode_within_pair
    )
    return int.from_bytes(
        hashlib.sha256(payload.encode("ascii")).digest()[:4], "big"
    )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ModuleNotFoundError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_snapshot(root):
    root = Path(root)
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(item for item in root.rglob("*") if item.is_file())
    }


def source_data_snapshot(root):
    return {
        key: value for key, value in tree_snapshot(root).items()
        if not key.startswith(
            "laplacian_multiscale_development_episodes" + os.sep
        )
    }


def snapshot_sha256(snapshot):
    return hashlib.sha256(
        json.dumps(snapshot, sort_keys=True).encode("utf-8")
    ).hexdigest()


def class_pairs(train_classes, fold):
    pairs = list(itertools.combinations(list(train_classes), 2))
    if len(pairs) != 15:
        raise RuntimeError("formal train split must produce 15 class pairs")
    return [
        {
            "class_pair_index": index,
            "class_pair_id": "S%d_base_pair_%02d_%d_%d" % (
                fold, index, pair[0], pair[1]
            ),
            "sampled_classes": list(pair),
        }
        for index, pair in enumerate(pairs)
    ]


def bank_directory(output_root, fold, seed):
    name = (
        "segpn_development_S_%d_N_2_K_1_seed_%d_"
        "episodes_50_pts_2048" % (fold, seed)
    )
    return (
        Path(output_root) / "laplacian_multiscale_development_episodes" / name
    )


def generate_traced_episode(dataset, sampled_classes):
    """Call formal MyDataset sampling while tracing its selected scene names."""
    import dataloaders.loader as loader

    original = loader.sample_K_pointclouds
    calls = []

    def traced(data_path, num_point, pc_attribs, pc_augm, pc_augm_config,
               scan_names, sampled_class, all_classes, is_support=False):
        calls.append({
            "scene_names": [str(value) for value in scan_names],
            "is_support": bool(is_support),
        })
        return original(
            data_path, num_point, pc_attribs, pc_augm, pc_augm_config,
            scan_names, sampled_class, all_classes, is_support=is_support,
        )

    loader.sample_K_pointclouds = traced
    try:
        episode = dataset.__getitem__(0, sampled_classes)
    finally:
        loader.sample_K_pointclouds = original
    query_scenes = [
        name for call in calls if not call["is_support"]
        for name in call["scene_names"]
    ]
    support_scenes = [
        name for call in calls if call["is_support"]
        for name in call["scene_names"]
    ]
    if set(query_scenes) & set(support_scenes):
        raise RuntimeError("formal sampling produced support/query overlap")
    return episode, support_scenes, query_scenes


def manifest_hash(manifest):
    value = dict(manifest)
    value.pop("manifest_sha256", None)
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode("utf-8")
    ).hexdigest()


def current_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args):
    data_path = args.data_path.resolve()
    if args.output_root.resolve() != data_path:
        raise RuntimeError(
            "output_root must equal data_path so banks use the dedicated "
            "<data_path>/laplacian_multiscale_development_episodes location"
        )
    if not (data_path / "class2scans_100.pkl").is_file():
        raise RuntimeError("class2scans_100.pkl is required; refusing creation")
    final = bank_directory(args.output_root, args.cvfold, args.bank_seed).resolve()
    staging = Path(str(final) + ".staging")
    if final.exists():
        raise RuntimeError("final development bank already exists")
    if staging.exists():
        raise RuntimeError("development staging directory already exists")
    before = source_data_snapshot(data_path)
    eval_before = {
        key: value for key, value in before.items()
        if "segpn_eval_" in key
    }
    from dataloaders.loader import MyDataset, write_episode

    dataset = MyDataset(
        str(data_path), "s3dis", cvfold=args.cvfold,
        n_way=N_WAY, k_shot=K_SHOT, n_queries=N_QUERIES,
        mode="train", num_point=PC_NPTS, pc_attribs=PC_ATTRIBS,
        pc_augm=False, way_ratio=WAY_RATIO, way_num=WAY_NUM,
    )
    base = [int(value) for value in dataset.dataset.train_classes]
    novel = [int(value) for value in dataset.dataset.test_classes]
    pairs = class_pairs(base, args.cvfold)
    staging.mkdir(parents=True)
    hashes = []
    try:
        seed_everything(args.bank_seed)
        global_index = 0
        seen_seeds = set()
        for pair in pairs:
            for within in range(EPISODES_PER_PAIR):
                derived_seed = episode_seed(
                    args.bank_seed, args.cvfold,
                    pair["class_pair_index"], within,
                )
                if derived_seed in seen_seeds:
                    raise RuntimeError("derived episode seed collision")
                seen_seeds.add(derived_seed)
                seed_everything(derived_seed)
                episode, support_scenes, query_scenes = (
                    generate_traced_episode(
                        dataset, pair["sampled_classes"]
                    )
                )
                filename = "episode_%06d.h5" % global_index
                path = staging / filename
                write_episode(str(path), episode)
                metadata = {
                    "support_scene_names": support_scenes,
                    "query_scene_names": query_scenes,
                    "cvfold": args.cvfold,
                    "class_pair_index": pair["class_pair_index"],
                    "class_pair_id": pair["class_pair_id"],
                    "sampled_classes": pair["sampled_classes"],
                    "bank_seed": args.bank_seed,
                    "episode_seed": derived_seed,
                    "episode_index_within_pair": within,
                    "global_episode_index": global_index,
                    "evaluation_role": EVALUATION_ROLE,
                }
                (staging / (filename + ".metadata.json")).write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )
                hashes.append({
                    "file": filename,
                    "sha256": file_sha256(path),
                    "metadata_sha256": file_sha256(
                        staging / (filename + ".metadata.json")
                    ),
                })
                global_index += 1
        if global_index != 750:
            raise RuntimeError("development bank did not produce 750 episodes")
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
            "base_classes": base,
            "novel_classes": novel,
            "base_class_source_order": base,
            "class_pairs": pairs,
            "class_pair_count": 15,
            "episodes_per_pair": EPISODES_PER_PAIR,
            "episode_count": 750,
            "bank_seed": args.bank_seed,
            "n_way": N_WAY, "k_shot": K_SHOT,
            "n_queries": N_QUERIES, "pc_npts": PC_NPTS,
            "pc_attribs": PC_ATTRIBS, "pc_augm": False,
            "way_ratio": WAY_RATIO, "way_num": WAY_NUM,
            "uses_train_classes": True,
            "uses_test_classes": False,
            "uses_novel_classes": False,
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
                "metadata": [
                    "support_scene_names", "query_scene_names", "cvfold",
                    "class_pair_index", "class_pair_id", "bank_seed",
                    "episode_seed", "episode_index_within_pair",
                    "global_episode_index", "evaluation_role",
                ],
            },
            "episode_file_pattern": "episode_%06d.h5",
            "all_episode_hashes": hashes,
        }
        manifest["manifest_sha256"] = manifest_hash(manifest)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        after = source_data_snapshot(data_path)
        if after != before:
            raise RuntimeError("source data_path changed during generation")
        if {
            key: value for key, value in after.items()
            if "segpn_eval_" in key
        } != eval_before:
            raise RuntimeError("existing segpn_eval directories changed")
        final.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(final)
    except BaseException:
        if staging.exists():
            shutil.rmtree(str(staging))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
