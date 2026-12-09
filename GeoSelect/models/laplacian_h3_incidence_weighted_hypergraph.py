"""H3-IGHG V1: member-incidence geometry weighting on frozen HGPLANE structure."""
import time
import numpy as np
import torch
from models.laplacian_h2_mnp_meso_region import aggregate_meso_probability,hierarchical_residual
from models.laplacian_h3_geometry_hypergraph import (estimate_point_normals_frozen,
 aggregate_meso_orientation_and_centroid,canonical_meso_adjacency,build_plane_hyperedges)
CANDIDATES=("I000","ISRC","ISYM")

def _stable_principal_orientation(tensor):
    """Return the principal orientation with a rare numerical fallback.

    Fast path is exactly the original CUDA/dtype torch.linalg.eigh.
    Only a failed eigendecomposition falls back to a symmetrized
    CPU float64 solve. The mathematical orientation tensor is unchanged.
    """
    try:
        return torch.linalg.eigh(tensor).eigenvectors[:, -1]
    except RuntimeError:
        if not bool(torch.isfinite(tensor).all()):
            raise RuntimeError(
                "Non-finite hyperedge orientation tensor"
            )

        stable = 0.5 * (
            tensor + tensor.transpose(0, 1)
        )

        stable_cpu = stable.detach().to(
            device="cpu",
            dtype=torch.float64,
        )

        try:
            normal_cpu = torch.linalg.eigh(
                stable_cpu
            ).eigenvectors[:, -1]
        except RuntimeError:
            # Last-resort decomposition for a degenerate 3x3 PSD tensor.
            # This is still the principal direction of the same tensor.
            _, _, vh = torch.linalg.svd(
                stable_cpu,
                full_matrices=False,
            )
            normal_cpu = vh[0]

        normal = normal_cpu.to(
            device=tensor.device,
            dtype=tensor.dtype,
        )

        norm = torch.linalg.vector_norm(normal)

        if (
            not bool(torch.isfinite(norm))
            or float(norm.item()) <= 0.0
        ):
            raise RuntimeError(
                "Invalid principal orientation after fallback"
            )

        return normal / norm


def compute_incidence_geometry_errors(hyperedges,orientation,centroid):
 errors=[]; models=[]; eps=torch.finfo(centroid.dtype).eps
 for edge_id,edge in enumerate(hyperedges):
  ids=torch.tensor(edge,dtype=torch.long,device=centroid.device); center=centroid[ids].mean(0); normals=orientation[ids]; tensor=(normals[:,:,None]*normals[:,None,:]).mean(0); normal=_stable_principal_orientation(tensor); scale=torch.median(torch.linalg.vector_norm(centroid[ids]-center,dim=1))+eps; ori=(1.0-torch.abs((normals*normal).sum(1))).clamp(0,1); plane=(torch.abs(((centroid[ids]-center)*normal).sum(1))/scale).clamp(0,1)
  errors.extend((int(node),edge_id,ori[index],plane[index],torch.maximum(ori[index],plane[index])) for index,node in enumerate(edge)); models.append((center,normal,scale))
 return tuple(errors),tuple(models)

def compute_incidence_reliability(incidences):
 return tuple((node,edge,1.0/(1.0+combined)) for node,edge,_,_,combined in incidences)

def weighted_node_to_hyperedge(node_probability,hyperedges,reliability):
 by_edge={}
 for node,edge,weight in reliability: by_edge.setdefault(edge,[]).append((node,weight))
 messages=[]
 for edge_id,edge in enumerate(hyperedges):
  values=by_edge[edge_id]; ids=torch.tensor([v[0] for v in values],dtype=torch.long,device=node_probability.device); weights=torch.stack([v[1] for v in values]).to(node_probability.device); messages.append((weights[:,None]*node_probability[ids]).sum(0)/weights.sum())
 return torch.stack(messages) if messages else torch.empty((0,node_probability.shape[1]),dtype=node_probability.dtype,device=node_probability.device)

def source_weighted_incidence_propagation(node_probability,hyperedges,reliability):
 if not hyperedges: return node_probability,torch.empty((0,node_probability.shape[1]),device=node_probability.device)
 messages=weighted_node_to_hyperedge(node_probability,hyperedges,reliability); result=node_probability.clone(); degree=torch.ones(node_probability.shape[0],dtype=node_probability.dtype,device=node_probability.device)
 for edge_id,edge in enumerate(hyperedges):
  ids=torch.tensor(edge,dtype=torch.long,device=node_probability.device); result.index_add_(0,ids,messages[edge_id].expand(len(edge),-1)); degree.index_add_(0,ids,torch.ones(len(edge),dtype=degree.dtype,device=degree.device))
 result/=degree[:,None]; result/=result.sum(1,keepdim=True); return result,messages

def symmetric_incidence_propagation(node_probability,hyperedges,reliability):
 if not hyperedges: return node_probability,torch.empty((0,node_probability.shape[1]),device=node_probability.device)
 messages=weighted_node_to_hyperedge(node_probability,hyperedges,reliability); result=node_probability.clone(); degree=torch.ones(node_probability.shape[0],dtype=node_probability.dtype,device=node_probability.device)
 for node,edge,weight in reliability:
  index=torch.tensor([node],dtype=torch.long,device=node_probability.device); result.index_add_(0,index,(weight*messages[edge])[None]); degree.index_add_(0,index,weight[None])
 result/=degree[:,None]; result/=result.sum(1,keepdim=True); return result,messages

def _dist(prefix,value): return {prefix+"_mean":float(value.mean().cpu()),prefix+"_std":float(value.std(unbiased=False).cpu()),prefix+"_min":float(value.min().cpu()),prefix+"_max":float(value.max().cpu())}

def incidence_weighted_hypergraph_prediction(h2_probability,xyz,neighbor_rank8,point_region_id,
 micro_to_meso_region_id,meso_region_count,meso_edge_index,candidate,original_h3_probability=None):
 if candidate not in CANDIDATES: raise ValueError("unknown candidate")
 if candidate=="I000":
  if original_h3_probability is None: raise ValueError("I000 requires frozen H3 tensor")
  return original_h3_probability,{"candidate":candidate,"finite":True}
 point_meso=micro_to_meso_region_id.to(h2_probability.device)[point_region_id.to(h2_probability.device,dtype=torch.long)]; started=time.perf_counter(); normals=estimate_point_normals_frozen(xyz,neighbor_rank8); orientation,centroid=aggregate_meso_orientation_and_centroid(xyz,normals,point_meso,meso_region_count); adjacency=canonical_meso_adjacency(meso_edge_index,meso_region_count); hyperedges,_=build_plane_hyperedges(adjacency,orientation,centroid); incidences,_=compute_incidence_geometry_errors(hyperedges,orientation,centroid); reliability=compute_incidence_reliability(incidences); reliability_seconds=time.perf_counter()-started
 if not hyperedges: return h2_probability,{"candidate":candidate,"structural_hyperedge_count":0,"finite":True}
 pre,_=aggregate_meso_probability(h2_probability,point_meso,meso_region_count); started=time.perf_counter(); post,messages=(source_weighted_incidence_propagation(pre,hyperedges,reliability) if candidate=="ISRC" else symmetric_incidence_propagation(pre,hyperedges,reliability)); propagation_seconds=time.perf_counter()-started; final,feedback_seconds=hierarchical_residual(h2_probability,point_meso,pre,post); ori=torch.stack([v[2] for v in incidences]); plane=torch.stack([v[3] for v in incidences]); combined=torch.stack([v[4] for v in incidences]); weights=torch.stack([v[2] for v in reliability]); uniform=torch.stack([pre[list(edge)].mean(0) for edge in hyperedges]); message_delta=(messages-uniform).abs().sum(1); ranges=[]; stds=[]
 for edge_id in range(len(hyperedges)):
  values=torch.stack([weight for _,edge,weight in reliability if edge==edge_id]); ranges.append(values.max()-values.min()); stds.append(values.std(unbiased=False))
 ranges=torch.stack(ranges); stds=torch.stack(stds); nodes=set(node for node,_,_ in reliability); stats={"candidate":candidate,"structural_hyperedge_count":len(hyperedges),"incidence_count":len(incidences),"meso_region_count":meso_region_count,"nodes_in_structural_hyperedges":len(nodes),"nodes_in_structural_hyperedges_ratio":len(nodes)/float(meso_region_count),"incidence_weight_mean":float(weights.mean().cpu()),"incidence_weight_std":float(weights.std(unbiased=False).cpu()),"incidence_weight_min":float(weights.min().cpu()),"incidence_weight_max":float(weights.max().cpu()),"incidence_weight_median":float(torch.quantile(weights,.5).cpu()),"fraction_incidence_below_0_95":float((weights<.95).float().mean().cpu()),"fraction_incidence_below_0_90":float((weights<.90).float().mean().cpu()),"fraction_incidence_below_0_80":float((weights<.80).float().mean().cpu()),"fraction_incidence_below_0_70":float((weights<.70).float().mean().cpu()),"within_hyperedge_weight_range_mean":float(ranges.mean().cpu()),"within_hyperedge_weight_range_median":float(torch.quantile(ranges,.5).cpu()),"within_hyperedge_weight_range_max":float(ranges.max().cpu()),"within_hyperedge_weight_std_mean":float(stds.mean().cpu()),"hyperedge_message_l1_delta_mean":float(message_delta.mean().cpu()),"hyperedge_message_l1_delta_median":float(torch.quantile(message_delta,.5).cpu()),"hyperedge_message_l1_delta_max":float(message_delta.max().cpu()),"meso_probability_l1_delta_mean":float((post-pre).abs().sum(1).mean().cpu()),"point_probability_l1_delta_mean":float((final-h2_probability).abs().sum(1).mean().cpu()),"source_weighted_message_delta_mean":float(message_delta.mean().cpu()),"destination_weight_effect_mean":float((1.0-weights).mean().cpu()) if candidate=="ISYM" else 0.0,"incidence_reliability_seconds":reliability_seconds,"node_to_hyperedge_seconds":propagation_seconds,"hyperedge_to_node_seconds":propagation_seconds,"feedback_seconds":feedback_seconds,"finite":bool(final.isfinite().all())}; stats.update(_dist("incidence_orientation_error",ori)); stats.update(_dist("incidence_plane_error",plane)); stats.update(_dist("incidence_combined_error",combined))
 if original_h3_probability is not None:
  frozen,_=aggregate_meso_probability(original_h3_probability,point_meso,meso_region_count); stats["ighg_vs_hgplane_meso_l1_mean"]=float((post-frozen).abs().sum(1).mean().cpu()); stats["ighg_vs_hgplane_point_l1_mean"]=float((final-original_h3_probability).abs().sum(1).mean().cpu())
 return final,stats
