"""Neutral IO, identity, hashing, and metric helpers for H-MNP."""

import hashlib
import json
from pathlib import Path

import numpy as np


BANK_IDENTITIES=((0,31001),(0,31002),(1,31001),(1,31002))
FROZEN_SHA256="c07a13f41e0549b0502a2f0ac386e465563ee0767ba8abe041864ec8d85bf4fd"


def canonical_bytes(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def stable_hash(value,key="content_sha256"):
    clean=dict(value); clean.pop(key,None)
    return hashlib.sha256(canonical_bytes(clean)).hexdigest()


def add_hash(value,key="content_sha256"):
    value[key]=stable_hash(value,key); return value


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def snapshot(path):
    path=Path(path)
    if path.is_file():
        stat=path.stat(); return {path.name:(stat.st_size,stat.st_mtime_ns,file_sha256(path))}
    return {item.relative_to(path).as_posix():(item.stat().st_size,item.stat().st_mtime_ns)
            for item in sorted(value for value in path.rglob("*") if value.is_file())}


def argument_path(args,prefix,fold,seed):
    return getattr(args,"%s_s%d_seed%d"%(prefix,fold,seed))


def torch_load(path):
    import torch
    try: return torch.load(path,map_location="cpu",weights_only=False)
    except TypeError: return torch.load(path,map_location="cpu")


def load_frozen_multiscale(path):
    value=json.loads(Path(path).read_text("utf-8")); stored=value.get("frozen_config_sha256")
    clean=dict(value); clean.pop("frozen_config_sha256",None)
    actual=hashlib.sha256(json.dumps(clean,sort_keys=True).encode()).hexdigest()
    expected={"selected_alpha_s":0.0,"selected_alpha_g":0.25,"selected_beta":0.5,
              "development_seeds":[31001,31002],"total_episode_count":3000,
              "fold_pair_cell_count":30,"episodes_per_cell":100}
    if stored!=actual or stored!=FROZEN_SHA256 or any(value.get(k)!=v for k,v in expected.items()):
        raise RuntimeError("frozen multiscale identity mismatch")
    return value


def load_bank_v2(cache_dir,graph_dir,fold,seed):
    from tools.build_laplacian_multiscale_graph_sidecar import load_development_coordinate_cache_v2
    from tools.run_laplacian_multiscale_dev_selection import load_sidecars
    from tools.validate_laplacian_support_development_cache_v3 import validate_cache_v3
    validate_cache_v3(cache_dir)
    manifest=json.loads((cache_dir/"manifest.json").read_text("utf-8"))
    if manifest.get("evaluation_role")!="development" or manifest.get("cvfold")!=fold or manifest.get("bank_seed")!=seed or manifest.get("episode_count")!=750:
        raise RuntimeError("H-MNP bank identity mismatch")
    parent_manifest,parents=load_development_coordinate_cache_v2(Path(manifest["parent_cache_v2_path"]))
    if parent_manifest["manifest_sha256"]!=manifest["parent_cache_manifest_sha256"]:
        raise RuntimeError("H-MNP parent cache mismatch")
    graph_manifest,graphs=load_sidecars(graph_dir,parent_manifest,parents)
    records=[torch_load(cache_dir/("episode_%06d.pt"%index)) for index in range(750)]
    if any(graph["parent_batch_sha256_v2"]!=record["parent_batch_sha256_v2"] for record,graph in zip(records,graphs)):
        raise RuntimeError("H-MNP cache/graph batch mismatch")
    return {"identity":(fold,seed),"records":records,"graphs":graphs,
            "manifest":manifest,"graph_manifest":graph_manifest}


def compute_miou(prediction,target,class_count):
    values=[]
    for label in range(class_count):
        pred,truth=prediction==label,target==label; union=int((pred|truth).sum())
        if union: values.append(float((pred&truth).sum())/union)
    return float(np.mean(values)) if values else 0.0
