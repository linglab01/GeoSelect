"""Build isolated ScanNet N=2 K=5 banks from an explicit processed data path."""
from __future__ import annotations

import argparse
import json
import os
import hashlib
import random
from itertools import combinations
from pathlib import Path

from tools import scannet_2w5s_contract_v1 as contract


def episode_seed(seed, fold, pair_index, within):
    value = "%d|%d|%d|%d|SCANNET_N2K5" % (seed, fold, pair_index, within)
    return int.from_bytes(hashlib.sha256(value.encode("ascii")).digest()[:4], "big")


def seed_all(value):
    import numpy as np
    random.seed(value); np.random.seed(value)
    try:
        import torch
        torch.manual_seed(value)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(value)
    except ModuleNotFoundError:
        pass


def bank_name(fold, episodes_per_pair, seed=contract.SEED):
    return "segpn_eval_S_%d_N_2_K_5_seed_%d_episodes_%d_pts_2048" % (
        fold, seed, episodes_per_pair)


def build(args):
    from dataloaders.loader import MyDataset, write_episode
    from tools.build_laplacian_multiscale_development_episodes import generate_traced_episode
    data_path = args.data_path.resolve()
    contract.check((data_path / "class2scans_100.pkl").is_file() and (data_path / "data").is_dir(),
                   "--data-path must be the processed ScanNet directory containing data/ and class2scans_100.pkl")
    final = args.output_root.resolve() / bank_name(args.fold, args.episodes_per_pair, args.seed)
    staging = final.with_name(final.name + ".staging")
    contract.check(not final.exists() and not staging.exists(), "K5 bank output exists")
    dataset = MyDataset(str(data_path), "scannet", cvfold=args.fold, n_way=2, k_shot=5,
        n_queries=1, mode="test", num_point=2048, pc_attribs="xyzrgbXYZ",
        pc_augm=False, way_ratio=[0.05, 0.05], way_num=[100, 100])
    classes = sorted(map(int, dataset.dataset.test_classes)); pairs = list(combinations(classes, 2))
    contract.check(len(classes) == 10 and len(pairs) == 45, "ScanNet fold must have 10 classes / 45 pairs")
    staging.mkdir(parents=True); records, seen_seeds = [], set()
    for pair_index, pair in enumerate(pairs):
        for within in range(args.episodes_per_pair):
            number = pair_index * args.episodes_per_pair + within
            derived = episode_seed(args.seed, args.fold, pair_index, within); seed_all(derived)
            contract.check(derived not in seen_seeds, "episode seed collision")
            seen_seeds.add(derived)
            episode, support_scenes, query_scenes = generate_traced_episode(dataset, list(pair))
            contract.validate_episode_arrays(*episode)
            name = "episode_%06d.h5" % number; path = staging / name
            write_episode(str(path), episode)
            records.append({"file": name, "sha256": contract.sha256(path), "fold": args.fold,
                "episode_number": number, "class_pair": list(pair), "class_pair_index": pair_index,
                "episode_index_within_pair": within, "episode_seed": derived,
                "sampled_classes": list(pair), "support_scene_names": support_scenes,
                "query_scene_names": query_scenes})
    manifest = {"version": contract.VERSION, "dataset": "scannet", "fold": args.fold,
        "seed": args.seed, "n_way": 2, "k_shot": 5, "n_queries": 1, "point_count": 2048,
        "pc_attribs": "xyzrgbXYZ", "augmentation": False, "test_classes": classes,
        "class_pair_count": 45, "episodes_per_pair": args.episodes_per_pair,
        "episode_count": 45 * args.episodes_per_pair, "isolated_from_k1_banks": True,
        "records": records, "generator_sha256": contract.sha256(Path(__file__))}
    manifest["manifest_content_sha256"] = contract.object_sha256(manifest)
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    os.replace(str(staging), str(final)); return final


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--data-path", type=Path, required=True)
    value.add_argument("--output-root", type=Path, required=True)
    value.add_argument("--fold", type=int, choices=(0, 1), required=True)
    value.add_argument("--seed", type=int, default=52001)
    value.add_argument("--episodes-per-pair", type=int, choices=(1, 100), required=True)
    return value


if __name__ == "__main__": print(build(parser().parse_args()))
