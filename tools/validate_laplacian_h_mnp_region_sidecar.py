"""Independent strict CPU replay validator for H-MNP region sidecars."""

import argparse
import json
from pathlib import Path

import torch

from models.laplacian_h_mnp_hierarchical_graph import ALGORITHM_ID
from tools.build_laplacian_full_mutual_normal_plane_sidecar import (
    file_sha256, manifest_sha256, torch_load,
)
from tools.build_laplacian_h_mnp_region_sidecar import (
    FIELDS, make_record, sidecar_sha256,
)
from tools.laplacian_h_mnp_io import load_bank_v2, snapshot


def build_parser():
    parser = argparse.ArgumentParser()
    for name in ("cache_v3_dir", "parent_graph_sidecar",
                 "full_mutual_sidecar", "sidecar_dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    return parser


def validate_sidecar(cache_dir, graph_dir, mnp_dir, sidecar_dir):
    inputs = tuple(Path(path).resolve() for path in
                   (cache_dir, graph_dir, mnp_dir, sidecar_dir))
    before = {str(path): snapshot(path) for path in inputs}
    cache_manifest = json.loads((inputs[0]/"manifest.json").read_text("utf-8"))
    bank = load_bank_v2(inputs[0], inputs[1], cache_manifest["cvfold"],
                        cache_manifest["bank_seed"])
    mnp_manifest = json.loads((inputs[2]/"manifest.json").read_text("utf-8"))
    manifest = json.loads((inputs[3]/"manifest.json").read_text("utf-8"))
    expected = {"evaluation_role":"development", "algorithm_identity":ALGORITHM_ID,
        "episode_count":750, "class_pair_count":15,
        "source_cache_v3_manifest_sha256":bank["manifest"]["manifest_sha256"],
        "parent_graph_manifest_sha256":bank["graph_manifest"]["manifest_sha256"],
        "full_mutual_manifest_sha256":mnp_manifest["manifest_sha256"],
        "query_labels_used":False, "contains_ground_truth":False,
        "contains_prediction":False, "input_unchanged":True}
    if any(manifest.get(k) != v for k,v in expected.items()):
        raise RuntimeError("H-MNP manifest mismatch")
    if manifest["manifest_sha256"] != manifest_sha256(manifest):
        raise RuntimeError("H-MNP manifest hash mismatch")
    rows = {row["episode_index"]:row for row in manifest["all_episode_hashes"]}
    files = sorted(inputs[3].glob("episode_*.pt"))
    if len(files)!=750 or len(rows)!=750: raise RuntimeError("requires 750 episodes")
    for index,(cache,parent,path) in enumerate(zip(bank["records"],bank["graphs"],files)):
        mnp=torch_load(inputs[2]/("episode_%06d.pt"%index)); actual=torch_load(path)
        replay=make_record(cache,parent,mnp)
        if actual["sidecar_sha256"] != sidecar_sha256(actual):
            raise RuntimeError("sidecar hash mismatch")
        if rows[index]["file_sha256"] != file_sha256(path):
            raise RuntimeError("file hash mismatch")
        if actual["sidecar_sha256"] != replay["sidecar_sha256"]:
            raise RuntimeError("CPU replay hash mismatch")
        for left,right in zip(actual["clouds"],replay["clouds"]):
            for name in FIELDS:
                if not torch.equal(left[name],right[name]):
                    raise RuntimeError("strict CPU replay mismatch: "+name)
    if {str(path):snapshot(path) for path in inputs} != before:
        raise RuntimeError("validator modified input")
    return {"status":"valid","episode_count":750,"strict_cpu_replay":True}


def run(args):
    print(json.dumps(validate_sidecar(args.cache_v3_dir,args.parent_graph_sidecar,
        args.full_mutual_sidecar,args.sidecar_dir),indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
