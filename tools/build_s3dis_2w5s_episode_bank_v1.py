"""Build an isolated deterministic S3DIS N=2 K=5 episode bank."""
from __future__ import annotations

import argparse
import json
import os
import random
from itertools import combinations
from pathlib import Path

import numpy as np

from tools import s3dis_2w5s_contract_v1 as contract


def episode_seed(seed, fold, pair_index, within):
    import hashlib
    value = "%d|%d|%d|%d|N2K5" % (seed, fold, pair_index, within)
    return int.from_bytes(hashlib.sha256(value.encode("ascii")).digest()[:4], "big")


def seed_all(value):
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
    root = args.output_root.resolve()
    final = root / bank_name(args.fold, args.episodes_per_pair, args.seed)
    staging = final.with_name(final.name + ".staging")
    contract.check(not final.exists() and not staging.exists(), "K5 bank output already exists")
    dataset = MyDataset(str(args.data_path.resolve()), "s3dis", cvfold=args.fold,
        n_way=2, k_shot=5, n_queries=1, mode="test", num_point=2048,
        pc_attribs="xyzrgbXYZ", pc_augm=False, way_ratio=[0.05, 0.05], way_num=[100, 100])
    test_classes = list(map(int, dataset.dataset.test_classes))
    pairs = list(combinations(test_classes, 2))
    contract.check(len(pairs) == 15, "S3DIS fold must expose six test classes / 15 pairs")
    staging.mkdir(parents=True)
    records = []
    try:
        for pair_index, pair in enumerate(pairs):
            for within in range(args.episodes_per_pair):
                global_index = pair_index * args.episodes_per_pair + within
                derived = episode_seed(args.seed, args.fold, pair_index, within)
                seed_all(derived)
                episode, support_scenes, query_scenes = generate_traced_episode(dataset, list(pair))
                contract.validate_episode_arrays(*episode)
                name = "episode_%06d.h5" % global_index
                path = staging / name
                write_episode(str(path), episode)
                records.append({"file": name, "sha256": contract.sha256(path),
                    "fold": args.fold, "episode_number": global_index,
                    "episode_index_within_pair": within, "episode_seed": derived,
                    "class_pair_index": pair_index,
                    "class_pair_id": "S%d_novel_pair_%02d_%d_%d" % (args.fold, pair_index, pair[0], pair[1]),
                    "sampled_classes": list(pair), "support_scene_names": support_scenes,
                    "query_scene_names": query_scenes})
        manifest = {"version": contract.VERSION, "dataset": contract.DATASET,
            "fold": args.fold, "seed": args.seed, "n_way": 2, "k_shot": 5,
            "n_queries": 1, "point_count": 2048, "class_pair_count": 15,
            "episodes_per_pair": args.episodes_per_pair,
            "episode_count": 15 * args.episodes_per_pair,
            "test_classes": test_classes, "records": records,
            "isolated_from_k1_banks": True,
            "generator_sha256": contract.sha256(Path(__file__))}
        manifest["manifest_content_sha256"] = contract.object_sha256(manifest)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
        os.replace(str(staging), str(final))
    except BaseException:
        # Preserve staging for forensic inspection; never touch an old K1 bank.
        raise
    return final


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--data-path", type=Path, required=True)
    value.add_argument("--output-root", type=Path, required=True)
    value.add_argument("--fold", type=int, choices=(0, 1), required=True)
    value.add_argument("--seed", type=int, default=contract.SEED)
    value.add_argument("--episodes-per-pair", type=int, choices=(1, 100), required=True)
    return value


if __name__ == "__main__":
    print(build(parser().parse_args()))
