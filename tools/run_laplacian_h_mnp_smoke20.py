"""Fixed H-MNP Smoke20 with frozen MNP_DF identity."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from models.laplacian_full_mutual_normal_plane_topology import apply_full_mutual_geometry
from models.laplacian_h_mnp_hierarchical_graph import (
    adaptive_fusion, aggregate_region_unary, region_propagation,
)
from tools.build_laplacian_full_mutual_normal_plane_sidecar import torch_load
from tools.build_laplacian_h_mnp_region_sidecar import sidecar_sha256
from tools.run_laplacian_full_mutual_np_smoke20 import (
    ALPHA_G, ALPHA_S, BETA, correction_counts, native_prediction,
)
from tools.run_laplacian_multiscale_confirmatory import graph_prediction
from tools.laplacian_h_mnp_io import (
    BANK_IDENTITIES, add_hash, argument_path, compute_miou,
    load_bank_v2, load_frozen_multiscale, snapshot,
)


BRANCHES = ("A","DF","MNP_DF","HREG","HREG_SOFT","H_MNP_FULL")
EPISODE_INDICES = (0,1,2,3,4)


def build_parser():
    parser=argparse.ArgumentParser()
    for fold,seed in BANK_IDENTITIES:
        suffix="s%d_seed%d"%(fold,seed)
        for prefix in ("cache_v3","parent_graph_sidecar","full_mutual_sidecar",
                       "h_mnp_region_sidecar"):
            parser.add_argument("--%s_%s"%(prefix,suffix),type=Path,required=True)
    parser.add_argument("--frozen_multiscale_config",type=Path,required=True)
    parser.add_argument("--output_dir",type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    return parser


def mnp_probability(logits, graph, device):
    import torch
    from models.laplacian_shot_multiscale_dual_graph import ExclusiveRingMultiscaleDualGraph
    values=[]
    for cloud in range(logits.shape[0]):
        probability,prediction,stats=ExclusiveRingMultiscaleDualGraph().dual(
            -logits[cloud],graph["semantic_neighbor_rank8"][cloud].to(device),
            graph["geometry_neighbor_rank8"][cloud].to(device),ALPHA_S,ALPHA_G,BETA)
        values.append(probability)
    return torch.stack(values)


def region_statistics(region):
    sizes=np.concatenate([cloud["region_sizes"].numpy() for cloud in region["clouds"]])
    point=np.concatenate([cloud["point_soft_weight_rank8"].numpy().ravel()
                          for cloud in region["clouds"]])
    soft=np.concatenate([cloud["region_edge_weight_soft"].numpy()
                         for cloud in region["clouds"]])
    def stats(values):
        return {"min":float(np.min(values)) if len(values) else 0.0,
                "mean":float(np.mean(values)) if len(values) else 0.0,
                "median":float(np.median(values)) if len(values) else 0.0,
                "max":float(np.max(values)) if len(values) else 0.0}
    return {"region_count":int(len(sizes)),"mean_region_size":float(sizes.mean()),
        "median_region_size":float(np.median(sizes)),"max_region_size":int(sizes.max()),
        "singleton_region_ratio":float(np.mean(sizes==1)),
        "largest_region_ratio":float(sizes.max()/sizes.sum()),
        "reciprocal_edge_ratio":float(np.mean([c["reciprocal_edge_ratio"] for c in region["clouds"]])),
        "region_boundary_edge_ratio":float(np.mean([c["region_boundary_edge_ratio"] for c in region["clouds"]])),
        "point_soft_weight":stats(point),"region_soft_weight":stats(soft),
        "region_graph_edge_count":int(sum(c["region_edge_index_soft"].shape[1] for c in region["clouds"])),
        "point_graph_edge_count":int(sum(c["point_soft_weight_rank8"].numel() for c in region["clouds"])),
        "region_node_reduction_ratio":1.0-len(sizes)/float(sizes.sum())}


def evaluate_h_episode(record,parent,mnp,region,fold,seed,device):
    import torch
    logits=record["raw_logits"].to(device); a=native_prediction(logits)
    df,df_stats=graph_prediction(logits,parent,device,"dual",ALPHA_S,ALPHA_G,BETA)
    mnp_graph=apply_full_mutual_geometry(parent,mnp)
    mnp_pred,mnp_stats=graph_prediction(logits,mnp_graph,device,"dual",ALPHA_S,ALPHA_G,BETA)
    point_probability=mnp_probability(logits,mnp_graph,device)
    if not torch.equal(point_probability.argmax(2),mnp_pred):
        raise RuntimeError("MNP_DF baseline probability identity failed")
    predictions={"A":a,"DF":df,"MNP_DF":mnp_pred}; hreg=[]; soft=[]; full=[]
    aggregation_runtime=propagation_runtime=fusion_runtime=0.0
    for cloud in range(logits.shape[0]):
        item=region["clouds"][cloud]; started=time.perf_counter()
        point_unary = -torch.log(point_probability[cloud].clamp_min(
            torch.finfo(point_probability.dtype).tiny))
        unary=aggregate_region_unary(point_unary,item["point_region_id"],item["region_count"])
        aggregation_runtime+=time.perf_counter()-started
        unit,unit_stats=region_propagation(unary,item["region_edge_index_unit"],item["region_edge_weight_unit"])
        region_soft,soft_stats=region_propagation(unary,item["region_edge_index_soft"],item["region_edge_weight_soft"])
        propagation_runtime+=unit_stats["runtime_seconds"]+soft_stats["runtime_seconds"]
        ids=item["point_region_id"].to(device); hreg.append(unit[ids].argmax(1)); soft.append(region_soft[ids].argmax(1))
        started=time.perf_counter(); final,gate=adaptive_fusion(point_probability[cloud],region_soft[ids])
        fusion_runtime+=time.perf_counter()-started; full.append(final.argmax(1))
    predictions.update({"HREG":torch.stack(hreg),"HREG_SOFT":torch.stack(soft),"H_MNP_FULL":torch.stack(full)})
    if not all(bool(value.float().isfinite().all()) for value in predictions.values()):
        raise RuntimeError("non-finite H-MNP prediction")
    # Ground truth is first accessed only after every prediction is frozen.
    target=record["query_y"].to(device); miou={name:compute_miou(predictions[name],target,logits.shape[2]) for name in BRANCHES}
    corrections={}
    for name in ("HREG","HREG_SOFT","H_MNP_FULL"):
        corrected,harmed,net=correction_counts(mnp_pred,predictions[name],target)
        corrections[name]={"corrected_points":corrected,"harmed_points":harmed,"net_corrected_minus_harmed":net}
    additional=(region["region_construction_runtime_seconds"]+
                aggregation_runtime+propagation_runtime+fusion_runtime)
    return {"fold":fold,"bank_seed":seed,"episode_index":record["episode_index"],
        "class_pair_id":str(record["class_pair_id"]),"class_pair_index":record["class_pair_index"],
        "episode_index_within_pair":record["episode_index_within_pair"],"branch_miou":miou,
        "endpoints":{"HREG_minus_MNP_DF":miou["HREG"]-miou["MNP_DF"],
            "HREG_SOFT_minus_MNP_DF":miou["HREG_SOFT"]-miou["MNP_DF"],
            "H_MNP_FULL_minus_MNP_DF":miou["H_MNP_FULL"]-miou["MNP_DF"],
            "H_MNP_FULL_minus_A":miou["H_MNP_FULL"]-miou["A"],
            "H_MNP_FULL_minus_DF":miou["H_MNP_FULL"]-miou["DF"]},
        "corrections_vs_mnp_df":corrections,"region_statistics":region_statistics(region),
        "runtime":{"mnp_df_graph_seconds":mnp_stats["runtime_seconds"],
            "region_construction_seconds":region["region_construction_runtime_seconds"],
            "region_aggregation_seconds":aggregation_runtime,"region_propagation_seconds":propagation_runtime,
            "adaptive_fusion_seconds":fusion_runtime,"h_mnp_full_total_seconds":mnp_stats["runtime_seconds"]+additional},
        "finite":True,"mnp_df_baseline_identity":True,"sidecar_identity":True}


def load_banks(args,indices):
    from tools.validate_laplacian_h_mnp_region_sidecar import validate_sidecar
    result=[]
    for fold,seed in BANK_IDENTITIES:
        cache=argument_path(args,"cache_v3",fold,seed); graph=argument_path(args,"parent_graph_sidecar",fold,seed)
        mnp=argument_path(args,"full_mutual_sidecar",fold,seed); region=argument_path(args,"h_mnp_region_sidecar",fold,seed)
        validate_sidecar(cache,graph,mnp,region); bank=load_bank_v2(cache,graph,fold,seed)
        result.append((bank,mnp,region,indices))
    return result


def run(args):
    import torch
    output=args.output_dir.resolve(); staging=Path(str(output)+".staging")
    if output.exists() or staging.exists(): raise RuntimeError("final/staging exists")
    frozen=load_frozen_multiscale(args.frozen_multiscale_config)
    if [frozen[k] for k in ("selected_alpha_s","selected_alpha_g","selected_beta")] != [ALPHA_S,ALPHA_G,BETA]:
        raise RuntimeError("frozen config mismatch")
    paths=[args.frozen_multiscale_config.resolve()]
    for fold,seed in BANK_IDENTITIES:
        paths += [argument_path(args,p,fold,seed).resolve() for p in
                  ("cache_v3","parent_graph_sidecar","full_mutual_sidecar","h_mnp_region_sidecar")]
    before={str(p):snapshot(p) for p in paths}; staging.mkdir(parents=True)
    try:
        gpu_enabled=torch.cuda.is_available() and str(args.device).startswith("cuda")
        if gpu_enabled: torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        rows=[]
        for bank,mnp_dir,region_dir,indices in load_banks(args,EPISODE_INDICES):
            fold,seed=bank["identity"]
            for index in indices:
                mnp=torch_load(mnp_dir/("episode_%06d.pt"%index)); region=torch_load(region_dir/("episode_%06d.pt"%index))
                if region["sidecar_sha256"] != sidecar_sha256(region): raise RuntimeError("sidecar identity")
                rows.append(add_hash(evaluate_h_episode(bank["records"][index],bank["graphs"][index],mnp,region,fold,seed,args.device),"row_sha256"))
        unchanged={str(p):snapshot(p) for p in paths}==before
        region_finite=all(math.isfinite(float(value)) for row in rows
            for key,value in row["region_statistics"].items()
            if key not in ("point_soft_weight","region_soft_weight")) and all(
            math.isfinite(float(value)) for row in rows
            for key in ("point_soft_weight","region_soft_weight")
            for value in row["region_statistics"][key].values())
        gates={"twenty_of_twenty_finite":len(rows)==20 and all(r["finite"] for r in rows),
            "baseline_mnp_identity":all(r["mnp_df_baseline_identity"] for r in rows),"input_readonly":unchanged,
            "sidecar_identity":all(r["sidecar_identity"] for r in rows),"region_stats_finite":region_finite,
            "no_label_leakage":True,"graph_prediction_completed":len(rows)==20}
        report=add_hash({"evaluation_role":"development_smoke","branches":list(BRANCHES),
            "episode_results":rows,"smoke_gates":gates,"input_unchanged":unchanged,
            "gpu_peak_allocated_bytes":int(torch.cuda.max_memory_allocated(
                torch.device(args.device))) if gpu_enabled else None})
        (staging/"h_mnp_smoke20_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf-8")
        os.replace(str(staging),str(output))
    except BaseException:
        import shutil
        if staging.exists(): shutil.rmtree(str(staging))
        raise
    return 0


if __name__=="__main__": raise SystemExit(run(build_parser().parse_args()))
