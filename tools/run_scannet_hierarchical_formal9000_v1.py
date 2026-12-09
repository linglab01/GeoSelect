"""Frozen ScanNet A0/A1/A2 on the SAME bank. No resampling or tuning.

--reference-root is the completed A0/A1 Formal9000 output, read-only.
Smoke compares the selected episodes to their saved full-bank predictions/counts.
A2=P5: H-MNP -> H2REG -> HGPLANE -> ISYM. No semantic model or GUSR.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import run_scannet_geometry_formal9000_v1 as original
from tools import scannet_hierarchical_formal9000_contract_v1 as contract
from tools import scannet_finalization_v1 as provenance
from tools.scannet_formal9000_contract_v1 import (
    CHECKPOINTS, SEED, check, counts, frozen_config, inventory, metric, object_sha, sha256, test_classes)
write = original.write
discover_manifest = original.discover_manifest
source_hashes = contract.source_snapshot

def geometry_inputs(raw, features, xyz):
    """Same canonical S3DIS P1 calls; taxonomy-free, per query cloud.

    Semantic graph means native TaylorSeg query features, not an MMFSS expert.
    FullMutual replaces only the parent geometry neighbors, exactly as in A1.
    """
    import torch
    from models.laplacian_shot_multiscale_dual_graph import build_exclusive_rank8, ExclusiveRingMultiscaleDualGraph
    from models.laplacian_full_mutual_normal_plane_topology import build_full_mutual_topology, formal_geometry_distances, apply_full_mutual_geometry
    check(tuple(raw.shape) == (2, 2048, 3) and tuple(xyz.shape) == (2, 2048, 3) and tuple(features.shape[:2]) == (2, 2048), "Geometry shape contract")
    check(bool(raw.isfinite().all()) and bool(features.isfinite().all()) and bool(xyz.isfinite().all()), "Nonfinite Geometry input")
    sem, geo, sd, gd, full, fd = [], [], [], [], [], []
    for cloud in range(2):
        si, ds = build_exclusive_rank8(features[cloud])
        gi, dg = build_exclusive_rank8(xyz[cloud])
        fi, _ = build_full_mutual_topology(xyz[cloud].detach().cpu().numpy())
        fi = torch.as_tensor(fi, dtype=torch.long)
        sem.append(si.cpu()); sd.append(ds.cpu()); geo.append(gi.cpu()); gd.append(dg.cpu())
        full.append(fi); fd.append(formal_geometry_distances(xyz[cloud].cpu(), fi))
    parent = dict(semantic_neighbor_rank8=torch.stack(sem), semantic_neighbor_distance_rank8=torch.stack(sd),
                  geometry_neighbor_rank8=torch.stack(geo), geometry_neighbor_distance_rank8=torch.stack(gd))
    graph = apply_full_mutual_geometry(parent, dict(geometry_neighbor_rank8_full_mutual=torch.stack(full),
                                                  geometry_distance_rank8_full_mutual=torch.stack(fd)))
    probabilities = []
    for cloud in range(2):
        probability, prediction, _ = ExclusiveRingMultiscaleDualGraph().dual(
            -raw[cloud], graph["semantic_neighbor_rank8"][cloud].to(raw.device),
            graph["geometry_neighbor_rank8"][cloud].to(raw.device), 0.0, .25, .5)
        check(bool(probability.isfinite().all()), "Nonfinite A1 probability")
        probabilities.append(probability)
    return torch.stack(probabilities), graph


def run_fold(args):
    from tools import scannet_parallel_execution_v1 as execution
    from tools import scannet_execution_profiling_v2 as profiling
    profiling.validate_request(args)
    from tools import scannet_a1_topology_cache_v3 as topology_cache
    cache_mode = topology_cache.validate_options(args)
    profiler = profiling.StageProfiler() if getattr(args, "profile_stages", False) else None
    args._stage_profiler = profiler
    def timed(key, gpu=False):
        return profiler.scope(key, gpu) if profiler else nullcontext()
    backend, workers, inflight = execution.options(args)
    benchmark = getattr(args, 'benchmark_episodes', None)
    check(benchmark in (None,45,90,180), "Invalid benchmark episode count")
    check(not benchmark or args.episodes_per_pair == 1, "Benchmark cannot request Formal4500")
    check(args.fold in (0, 1) and args.seed == SEED and args.episodes_per_pair in (1, 100), "Fixed ScanNet protocol only")
    check(all(v is not None for v in (args.episode_bank, args.checkpoint, args.output)), "--episode-bank, --checkpoint, --output required")
    check(args.reference_root is not None, "--reference-root required")
    reference_root = args.reference_root.resolve()
    check(all(target != reference_root and reference_root not in target.parents and target not in reference_root.parents
              for target in (args.output.resolve(), args.output.resolve().with_name(args.output.name+".staging"))),
          "A2 output must be disjoint from frozen A0/A1 output")
    execution.protect_output(args.output, [reference_root, args.episode_bank, args.checkpoint,
        args.frozen_config, args.class_names, getattr(args, 'a2_reference_root',
        Path('/data/outputs/TaylorSeg/scannet_hierarchical_formal9000_seed52001_v1'))])
    execution_before = execution.execution_sources()
    algorithm_before = contract.algorithm_identity()
    bank, checkpoint, output = args.episode_bank.resolve(), args.checkpoint.resolve(), args.output.resolve()
    check(bank.name == "segpn_eval_S_%d_N_2_K_1_test_episodes_100_pts_2048" % args.fold,
          "Expected the original fold-specific 100-episode-per-pair H5 bank directory")
    staging = output.with_name(output.name+".staging")
    check(bank.is_dir() and not output.exists() and not staging.exists(), "Missing bank or existing output/staging")
    check(all(target != bank and bank not in target.parents and target not in bank.parents for target in (output, staging)), "Output must be disjoint from bank")
    check(sha256(checkpoint) == CHECKPOINTS[args.fold], "ScanNet checkpoint SHA256 mismatch")
    classes = test_classes(args.class_names, args.fold)
    config = frozen_config(args.frozen_config)
    source_before = source_hashes()
    class_sha = sha256(args.class_names)
    bank_manifest = discover_manifest(bank, args.bank_manifest)
    manifest_sha = sha256(bank_manifest) if bank_manifest else None
    if bank_manifest:
        historical = json.loads(bank_manifest.read_text("utf-8"))
        for key in ("seed", "bank_seed", "confirmatory_seed"):
            if key in historical:
                check(historical[key] == SEED, "Historical bank seed mismatch")
        if "dataset" in historical:
            check(str(historical["dataset"]).lower() == "scannet", "Historical dataset mismatch")
        for key in ("fold", "cvfold"):
            if key in historical:
                check(historical[key] in (args.fold, "S%d" % args.fold), "Historical bank fold mismatch")
    print("Indexing existing H5 bank and hashing all 4500 episodes", flush=True)
    all_rows, selected = inventory(bank, classes, 100 if benchmark else args.episodes_per_pair)
    if benchmark:
        selected = [row for row in selected if row['episode_index_within_pair'] < benchmark//45]
    args._effective_episodes_per_pair = benchmark//45 if benchmark else args.episodes_per_pair
    check(len(selected) == 45*args._effective_episodes_per_pair, "Selected episode coverage mismatch")
    references, reference_manifest, reference_hashes = contract.read_reference(
        reference_root, args.fold, all_rows, classes, class_sha)
    # Lazy runtime imports: --help/tests do not load Torch, CUDA, models or H5.
    import torch
    import h5py
    if profiler: profiler.torch = torch
    from tools.run_paired_laplacian_shot_evaluation import load_checkpoint, configure_model, resolve_checkpoint_fold, snapshot_state, state_equal
    from models import laplacian_normal_plane_geometry_audit as normal
    from models import laplacian_shot_refinement as refinement
    check(str(args.device).startswith("cuda"), "Original TaylorSeg checkpoint forward requires CUDA")
    torch.cuda.set_device(torch.device(args.device))
    metadata, model = load_checkpoint(checkpoint)
    resolve_checkpoint_fold(metadata, args.fold, args.fold)
    configure_model(model)
    model.to(args.device)
    model_before = snapshot_state(model)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    config.update(candidate_knn=normal.CANDIDATE_K, normal_scales=list(normal.AUDIT_SCALES),
                  output_neighbors=normal.OUTPUT_NEIGHBORS, normal_epsilon=normal.EPSILON,
                  max_iter=refinement.OFFICIAL_MAX_ITER, relative_tolerance=refinement.OFFICIAL_RELATIVE_TOLERANCE,
                  unary="negative_native_logits", graph_scope="per_query_cloud")
    runtime = execution.runtime_identity(torch,args.device)
    receipt_sha = None
    if backend == 'parallel' and args.episodes_per_pair == 100:
        if cache_mode == 'episode':
            from tools.scannet_cache_w2_formal_promotion_v1 import require_formal_receipt
            receipt_sha = require_formal_receipt(
                args.equivalence_receipt,args.fold,workers,inflight,algorithm_before,config,
                object_sha(all_rows),class_sha,runtime,execution_before)
        else:
            from tools.verify_scannet_parallel_equivalence_v1 import require_receipt
            receipt_sha = require_receipt(getattr(args,'equivalence_receipt',None),args.fold,workers,inflight,
                algorithm_before,config,object_sha(all_rows),class_sha,runtime,execution_before)
    args._execution_metadata = dict(execution_backend=backend,cpu_workers=workers,max_inflight=inflight,
        worker_thread_limits=dict(execution.THREAD_LIMITS,torch_num_threads=1,torch_num_interop_threads=1) if backend=='parallel' else {},
        parallel_backend_version=execution.VERSION,algorithm_changed=False,
        parallel_boundary='CPU micro/meso topology only; canonical probability refinement stays on original GPU',
        execution_source_sha256=execution_before,runtime_identity=runtime,equivalence_receipt_sha256=receipt_sha,
        equivalence_receipt_path=str(args.equivalence_receipt.resolve()) if receipt_sha else None,
        benchmark_episodes=benchmark, stage_profiling=bool(profiler), a1_topology_cache=cache_mode,
        a1_topology_cache_version=topology_cache.VERSION,
        a1_cache_frozen_config_sha256=object_sha(config),
        a1_cache_topology_source_sha256=topology_cache.topology_sources(),
        a1_cache_statistics=dict(hits=0,misses=0,episodes=0))
    staging.mkdir(parents=True)
    write(staging/"preflight_provenance.json", dict(
        fold=args.fold, seed=SEED, episodes_per_pair=args.episodes_per_pair,
        checkpoint_sha256=CHECKPOINTS[args.fold], class_names_sha256=class_sha,
        geometry_config=config, source_sha256=source_before,
        bank_inventory_sha256=object_sha(all_rows), bank_manifest_sha256=manifest_sha,
        torch=torch.__version__, algorithm_identity=algorithm_before,
        hierarchical_config=contract.HIERARCHICAL_CONFIG,
        hierarchical_config_sha256=contract.HIERARCHICAL_CONFIG_SHA256,
        reference_hashes=reference_hashes, execution=args._execution_metadata))
    preflight_sha = sha256(staging/"preflight_provenance.json")
    totals = {name: np.zeros((3, 21), dtype=np.int64) for name in ("A0", "A1", "A2")}
    started = time.monotonic()
    timings = dict(gpu_forward_seconds=0.,a1_seconds=0.,hierarchical_total_seconds=0.,
                   hierarchical_cpu_seconds=0.,serialization_seconds=0.,queue_wait_seconds=0.)
    active = [None]
    def produce():
        for index, row in enumerate(selected):
            active[0] = index
            path = bank/row["file"]
            check(sha256(path) == row["sha256"], "H5 changed before inference")
            with timed("h5_loading"), h5py.File(path, "r") as h5:
                support = np.asarray(h5["support_ptclouds"])
                masks = np.asarray(h5["support_masks"])
                query = np.asarray(h5["query_ptclouds"])
                sampled = np.asarray(h5["sampled_classes"]).tolist()
            check(support.shape == (2, 1, 2048, 9) and masks.shape == (2, 1, 2048) and query.shape == (2, 2048, 9), "Expected 2-way 1-shot xyzrgbXYZ H5")
            check(np.isfinite(support).all() and np.isfinite(query).all() and np.isin(masks, (0, 1)).all() and sampled == row["sampled_classes"], "Invalid input/ordered classes")
            with timed('A1.feature_logit_preparation', gpu=True):
                sx = torch.from_numpy(support).transpose(2, 3).contiguous().to(args.device)
                sy = torch.from_numpy(masks).to(args.device)
                qx = torch.from_numpy(query).transpose(1, 2).contiguous().to(args.device)
                # In baseline seg_pn.forward query_y is loss-only. Never pass query GT.
                dummy_y = torch.zeros((2, 2048), dtype=torch.long, device=args.device)
            with torch.no_grad():
                model.last_laplacian_shot_cache = None
                torch.cuda.synchronize(); tick=time.perf_counter()
                with timed('A1.model_forward', gpu=True):
                    logits, _ = model(sx, sy, qx, dummy_y, sampled_classes=sampled)
                torch.cuda.synchronize(); timings['gpu_forward_seconds']+=time.perf_counter()-tick
                with timed('A1.feature_logit_preparation', gpu=True):
                    captured = model.last_laplacian_shot_cache
                    check(captured is not None and torch.equal(captured["raw_logits"], logits), "Current TaylorSeg capture identity failed")
                    a0 = logits.softmax(-1).argmax(-1)
                    xyz = torch.from_numpy(query[...,:3]).to(args.device)
                torch.cuda.synchronize(); tick=time.perf_counter()
                cache = topology_cache.EpisodeTopologyCache(dict(row,episode_number=index),query[...,:3],config) if cache_mode == 'episode' else None
                with cache if cache else nullcontext():
                    a1 = original.geometry(logits, captured["query_features"], xyz)
                    probability, graph = geometry_inputs(logits, captured["query_features"], xyz)
                if cache:
                    stats = args._execution_metadata['a1_cache_statistics']
                    stats['hits'] += cache.hits; stats['misses'] += cache.misses; stats['episodes'] += 1
                    del cache
                check(torch.equal(probability.argmax(2), a1), "A1 probability adapter identity fail")
                torch.cuda.synchronize(); timings['a1_seconds']+=time.perf_counter()-tick
                if backend == 'serial':
                    # Unchanged canonical call, with CPU topology timing instrumentation only.
                    tick=time.perf_counter()
                    a2 = hierarchical(probability, graph, xyz)
                    torch.cuda.synchronize(); timings['hierarchical_total_seconds']+=time.perf_counter()-tick
                else:
                    a2 = None
            tick=time.perf_counter()
            payload = execution.prepare_topology(graph) if backend == 'parallel' else None
            timings['serialization_seconds']+=time.perf_counter()-tick
            yield index,payload,dict(row=row,path=path,sampled=sampled,a0=a0,a1=a1,a2=a2,
                                    probability=probability,graph=graph,xyz=xyz)


    pool = execution.OrderedPool(workers,inflight,worker=profiling.profiled_topology_worker) if backend == 'parallel' and profiler else (execution.OrderedPool(workers,inflight) if backend == 'parallel' else None)
    jobs = pool.map(produce()) if pool else ((number,context,None) for number,_,context in produce())
    try:
        with (profiler if profiler else nullcontext()), execution.serial_topology_timer(timings, hierarchical, enabled=backend=='serial'):
            with (staging/"episode_results.jsonl").open("w", encoding="utf-8") as stream, (staging/"run.log").open("w", encoding="utf-8") as log:
                for index,context,structures in jobs:
                    active[0]=index
                    row,path,sampled=context['row'],context['path'],context['sampled']
                    a0,a1,a2=context['a0'],context['a1'],context['a2']
                    if pool:
                        tick=time.perf_counter()
                        with torch.no_grad():
                            a2=execution.finish_hierarchical(context['probability'],context['graph'],context['xyz'],structures)
                        torch.cuda.synchronize();timings['hierarchical_total_seconds']+=time.perf_counter()-tick
                    predictions = {"A0": a0.cpu().numpy(), "A1": a1.cpu().numpy(), "A2": a2.cpu().numpy()}
                    with timed("h5_loading"), h5py.File(path, "r") as h5:
                        target = np.asarray(h5["query_labels"])
                    check(target.shape == (2, 2048), "Target shape mismatch")
                    episode = dict(row, episode_number=index, prediction_sha256={k: object_sha(v.tolist()) for k, v in predictions.items()})
                    for name, prediction in predictions.items():
                        count = counts(prediction, target, sampled)
                        totals[name] += count
                        episode[name+"_counts"] = count.tolist()
                    contract.replay_identity(episode, references[row["file"]])
                    stream.write(json.dumps(episode, sort_keys=True)+"\n"); stream.flush()
                    if (index+1) % args.log_interval == 0 or index+1 == len(selected):
                        message = "episodes=%d/%d fold=S%d elapsed=%.1fs" % (index+1, len(selected), args.fold, time.monotonic()-started)
                        print(message, flush=True); log.write(message+"\n"); log.flush()
                    del context,structures,a0,a1,a2,predictions

    except Exception as error:
        execution.failure(staging,active[0],error)
        raise
    finally:
        jobs.close()
    if pool:
        if profiler: profiler.merge_worker(pool.stage_profile_seconds)
        timings['hierarchical_cpu_seconds']=pool.hierarchical_cpu_seconds
        timings['serialization_seconds']+=pool.serialization_seconds
        timings['queue_wait_seconds']=pool.queue_wait_seconds
    elapsed=time.monotonic()-started
    if cache_mode == 'episode':
        expected_cache=dict(hits=2*len(selected),misses=2*len(selected),episodes=len(selected))
        check(args._execution_metadata['a1_cache_statistics']==expected_cache,
              'A1 episode cache hit/miss/lifecycle contract failure')
    args._execution_metadata['timing'] = dict(timings,episodes=len(selected),wall_seconds=elapsed,
        seconds_per_episode=elapsed/len(selected),episodes_per_second=len(selected)/elapsed,
        max_pending=pool.max_pending if pool else 1,
        max_rss_bytes=execution.peak_rss_bytes()+sum(pool.worker_peaks.values() if pool else []),
        max_rss_scope='sum of process lifetime peak RSS; upper bound, not simultaneous RSS',
        queue_wait_scope='parent wait for oldest future; worker service overlaps GPU work',
        serialization_scope='explicit input/output pickle and NumPy transfer; excludes executor IPC overhead')
    check(execution.execution_sources()==execution_before, "Execution source mutation")
    check(state_equal(model_before, snapshot_state(model)), "TaylorSeg parameters/buffers changed")
    check(sha256(checkpoint) == CHECKPOINTS[args.fold] and sha256(args.class_names) == class_sha and frozen_config(args.frozen_config)["source_config_sha256"] == config["source_config_sha256"], "Frozen asset mutation")
    check(source_hashes() == source_before, "Source mutation")
    check({p.name for p in bank.glob("*.h5")} == {r["file"] for r in all_rows} and all(sha256(bank/r["file"]) == r["sha256"] for r in all_rows), "H5 bank mutation")
    check(bank_manifest is None or sha256(bank_manifest) == manifest_sha, "Bank manifest mutation")
    check(sha256(staging/"preflight_provenance.json") == preflight_sha, "Preflight mutation")
    contract.verify_hashes(reference_hashes)
    check(contract.algorithm_identity() == algorithm_before, "A2 algorithm/config mutation")
    finish(args, staging, output, classes, config, totals, all_rows, source_before,
           algorithm_before, class_sha, reference_hashes, torch.__version__)


def region_structures(neighbors, distances):
    """Same NumPy builders and tensor conversion as the canonical sidecars."""
    import torch
    from models.laplacian_h_mnp_hierarchical_graph import build_region_topology
    from models.laplacian_h2_mnp_meso_region import build_meso_topology
    neighbors, distances = neighbors.cpu().numpy(), distances.cpu().numpy()
    mi = build_region_topology(neighbors, distances)
    me = build_meso_topology(mi['point_region_id'], mi['region_count'], mi['region_sizes'],
                             neighbors, distances, mi['region_edge_index_unit'])
    def tensors(value):
        return {key:torch.from_numpy(item).cpu().contiguous() if isinstance(item,np.ndarray) else item
                for key,item in value.items()}
    return tensors(mi), tensors(me)


def refine_cloud(probability, xyz, neighbors, mi, me):
    """Canonical P2..P5 orchestration; each kernel is the frozen implementation."""
    import torch
    from models.laplacian_h_mnp_hierarchical_graph import aggregate_region_unary, region_propagation
    from models.laplacian_h2_mnp_meso_region import h2reg_prediction
    from models.laplacian_h3_geometry_hypergraph import h3_geometry_hypergraph_prediction
    from models.laplacian_h3_incidence_weighted_hypergraph import incidence_weighted_hypergraph_prediction
    unary = aggregate_region_unary(-torch.log(probability.clamp_min(
        torch.finfo(probability.dtype).tiny)), mi['point_region_id'], mi['region_count'])
    post, _ = region_propagation(unary, mi['region_edge_index_unit'], mi['region_edge_weight_unit'])
    hreg = post[mi['point_region_id'].to(probability.device)]; hreg /= hreg.sum(1, keepdim=True)
    h2, _ = h2reg_prediction(hreg, mi['point_region_id'], me['micro_to_meso_region_id'],
                            me['meso_region_count'], me['meso_edge_index_unit'], me['meso_edge_weight_unit'])
    h3, _ = h3_geometry_hypergraph_prediction(h2, xyz, neighbors, mi['point_region_id'],
        me['micro_to_meso_region_id'], me['meso_region_count'], me['meso_edge_index_unit'], 'HGPLANE')
    isym, _ = incidence_weighted_hypergraph_prediction(h2, xyz, neighbors,
        mi['point_region_id'], me['micro_to_meso_region_id'], me['meso_region_count'],
        me['meso_edge_index_unit'], 'ISYM', h3)
    for value in (hreg, h2, h3, isym):
        check(tuple(value.shape) == tuple(probability.shape) and bool(value.isfinite().all()), 'Invalid A2 intermediate')
    return isym


def hierarchical(probability, graph, xyz):
    import torch
    check(tuple(probability.shape) == (2,2048,3) and tuple(xyz.shape) == (2,2048,3)
          and bool(probability.isfinite().all()) and bool(xyz.isfinite().all()), 'A2 local shape/finite contract')
    result = []
    for cloud in range(2):
        neighbors = graph['geometry_neighbor_rank8'][cloud]
        distances = graph['geometry_neighbor_distance_rank8'][cloud]
        mi, me = region_structures(neighbors, distances)
        value = refine_cloud(probability[cloud], xyz[cloud], neighbors.to(probability.device), mi, me)
        result.append(value.argmax(1))
    return torch.stack(result)


def profiled_summary(args, totals, classes):
    profiler = getattr(args, '_stage_profiler', None)
    with profiler if profiler else nullcontext():
        return contract.summarize(totals,classes,args.fold,getattr(args,'_effective_episodes_per_pair',args.episodes_per_pair))


def finish(args, staging, output, classes, config, totals, rows, sources, algorithms, class_sha, reference_hashes, torch_version):
    provenance.validate_geometry_config(config)
    summary = dict(dataset='scannet', fold=args.fold, seed=SEED, n_way=2, k_shot=1,
                   query=1, points=2048, episodes_per_pair=getattr(args,'_effective_episodes_per_pair',args.episodes_per_pair),
                   episode_count=45*getattr(args,'_effective_episodes_per_pair',args.episodes_per_pair), class_pair_count=45,
                   test_classes=classes, geometry_config=config,
                   algorithm_identity=algorithms['a1_metric_counts'], algorithm_identity_verified=True,
                   hierarchical_algorithm_identity=algorithms,
                   hierarchical_config=contract.HIERARCHICAL_CONFIG,
                   hierarchical_config_sha256=contract.HIERARCHICAL_CONFIG_SHA256,
                   **profiled_summary(args,totals,classes))
    manifest = dict(summary, status='complete',
                    evaluation_role='geometry_smoke' if args.episodes_per_pair==1 else 'fixed_formal_geometry_validation',
                    stage='A2=P5', checkpoint_sha256=CHECKPOINTS[args.fold], class_names_sha256=class_sha,
                    episode_bank=str(args.episode_bank.resolve()), bank_inventory_sha256=object_sha(rows),
                    source_sha256=sources, historical_inference_source_sha256=sources,
                    historical_source_snapshot_available=True, historical_config_snapshot_available=True,
                    historical_inference_config_sha256=config['source_config_sha256'],
                    reference_A0_A1_files_sha256=reference_hashes, A0_A1_pointwise_replay_identity_pass=True,
                    source_hash_scope='bounded relevant runtime files; no repository-wide expected hash',
                    parameter_tuning=False, episode_resampling=False, query_gt_used_for_prediction=False,
                    inputs_unchanged=True, metric=provenance.METRIC_REPORT_CONTRACT,
                    label_spaces={'global_0':'unannotated','episode_local_0':'background; excluded from mIoU',
                                  'refinement':'episode-local three-class probabilities only'},
                    python=sys.version, torch=torch_version, **getattr(args,'_execution_metadata',{}))
    write(staging/'bank_inventory.json', rows)
    write(staging/'summary.json', summary)
    manifest['summary_sha256'] = sha256(staging/'summary.json')
    manifest['episode_results_sha256'] = sha256(staging/'episode_results.jsonl')
    manifest['preflight_provenance_sha256'] = sha256(staging/'preflight_provenance.json')
    if getattr(args,'benchmark_episodes',None):
        write(staging/'benchmark_summary.json',dict(args._execution_metadata,fold=args.fold,
              status='single_run_complete; comparative speedup/equivalence requires benchmark driver'))
    profiler = getattr(args, '_stage_profiler', None)
    if profiler:
        write(staging/'profile_summary.json', profiler.summary(summary['episode_count'], args.execution_backend))
        manifest['profile_summary_sha256'] = sha256(staging/'profile_summary.json')
    write(staging/'run_manifest.json', manifest)
    check(json.loads((staging/'run_manifest.json').read_text('utf-8')) == manifest
          and sha256(staging/'summary.json') == manifest['summary_sha256']
          and object_sha(json.loads((staging/'bank_inventory.json').read_text('utf-8'))) == manifest['bank_inventory_sha256'],
          'A2 report hash mismatch')
    contract.verify_hashes(reference_hashes)
    check(source_hashes() == sources and contract.algorithm_identity() == algorithms, 'A2 source/config mutation')
    contract.verify_assets(args.episode_bank, rows, args.checkpoint, args.fold, args.class_names,
                           class_sha, args.frozen_config, config['source_config_sha256'])
    check(sha256(staging/'episode_results.jsonl') == manifest['episode_results_sha256'], 'Episode results mutation')
    if hasattr(args,'_execution_metadata'):
        from tools.scannet_parallel_execution_v1 import execution_sources
        check(execution_sources()==args._execution_metadata['execution_source_sha256'],'Execution source mutation')
        receipt_sha=args._execution_metadata.get('equivalence_receipt_sha256')
        if receipt_sha:
            check(sha256(args._execution_metadata['equivalence_receipt_path'])==receipt_sha,'Equivalence receipt mutation')
    if profiler:
        check(sha256(staging/'profile_summary.json') == manifest['profile_summary_sha256'], 'Profile report mutation')
    check(not output.exists(), 'Output appeared during run')
    os.replace(str(staging),str(output))
    print(json.dumps({k:v for k,v in summary.items() if k.endswith('_miou') or k.startswith('delta_')},sort_keys=True),flush=True)


def aggregate(root):
    root = root.resolve()
    check(not (root/'overall_summary.json').exists() and not (root/'run_manifest.json').exists(), 'Aggregate output exists')
    expected = contract.algorithm_identity()
    manifests = []
    for fold in (0,1):
        directory = root/('S%d'%fold)
        manifest = json.loads((directory/'run_manifest.json').read_text('utf-8'))
        provenance.validate_fold_manifest(manifest,fold)
        check(manifest.get('stage') == 'A2=P5' and manifest.get('query') == 1 and manifest.get('points') == 2048
              and manifest.get('A0_A1_pointwise_replay_identity_pass') is True
              and manifest.get('hierarchical_algorithm_identity') == expected
              and manifest.get('hierarchical_config') == contract.HIERARCHICAL_CONFIG
              and manifest.get('hierarchical_config_sha256') == contract.HIERARCHICAL_CONFIG_SHA256,
              'A2 aggregate algorithm/protocol/config mismatch')
        for name,key in (('summary.json','summary_sha256'),('episode_results.jsonl','episode_results_sha256'),
                         ('preflight_provenance.json','preflight_provenance_sha256')):
            check(sha256(directory/name) == manifest[key], 'A2 fold output hash mismatch')
        check(object_sha(json.loads((directory/'bank_inventory.json').read_text('utf-8'))) == manifest['bank_inventory_sha256'],
              'A2 inventory mismatch')
        summary = json.loads((directory/'summary.json').read_text('utf-8'))
        check(all(manifest.get(k) == v for k,v in summary.items()), 'A2 summary/manifest mismatch')
        value = np.asarray(manifest['metrics']['A2']['counts'])
        check(value.dtype.kind in 'iu' and value.shape == (3,21) and (value >= 0).all()
              and (value <= 4500*4096).all() and value[0].sum() == 4500*4096
              and np.array_equal(value[0],np.asarray(manifest['metrics']['A0']['counts'])[0]), 'A2 invalid counts')
        computed = contract.summarize({name:np.asarray(manifest['metrics'][name]['counts']) for name in ('A0','A1','A2')},
                                      manifest['test_classes'],fold,100)
        check(all(manifest.get(k) == v for k,v in computed.items()), 'A2 canonical report mismatch')
        manifests.append(manifest)
    check(manifests[0]['geometry_config'] == manifests[1]['geometry_config']
          and manifests[0]['class_names_sha256'] == manifests[1]['class_names_sha256'], 'Fold config/taxonomy mismatch')
    metrics = {name:metric(sum(np.asarray(m['metrics'][name]['counts']) for m in manifests),list(range(1,21)))
               for name in ('A0','A1','A2')}
    summary = dict(dataset='scannet',seed=SEED,episode_count=9000,metrics=metrics,
                   aggregation='Pooled counts over 20 disjoint global foreground classes',
                   **{name+'_miou':m['miou'] for name,m in metrics.items()})
    summary.update({'delta_'+left+'_'+right+'_pp':(metrics[left]['miou']-metrics[right]['miou'])*100
                    for left,right in (('A1','A0'),('A2','A1'),('A2','A0'))})
    write(root/'overall_summary.json',summary)
    write(root/'run_manifest.json',dict(summary,status='complete',fold_provenance={'S%d'%i:m for i,m in enumerate(manifests)},
          source_fold_manifests={'S%d'%i:sha256(root/('S%d'%i)/'run_manifest.json') for i in (0,1)}))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold',type=int,choices=(0,1))
    p.add_argument('--episodes-per-pair',type=int,choices=(1,100),default=1)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--episode-bank',type=Path)
    p.add_argument('--bank-manifest',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--reference-root',type=Path,default=Path('/data/outputs/TaylorSeg/scannet_geometry_formal9000_seed52001_v1'))
    p.add_argument('--class-names',type=Path,default=Path('datasets/ScanNet/meta/scannet_classnames.txt'))
    p.add_argument('--frozen-config',type=Path,default=Path('/data/outputs/TaylorSeg/laplacian_multiscale_dev_selection_dualseed/final/frozen_multiscale_config.json'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--log-interval',type=int,default=45)
    p.add_argument('--execution-backend',choices=('serial','parallel'),default='serial')
    p.add_argument('--cpu-workers',type=int,choices=(1,2,4,8),default=1)
    p.add_argument('--max-inflight',type=int)
    p.add_argument('--a1-topology-cache',choices=('off','episode'),default='off')
    p.add_argument('--profile-stages',action='store_true',help='Timing only: one S0 45-episode run; writes profile_summary.json')
    p.add_argument('--benchmark-episodes',type=int,choices=(45,90,180))
    p.add_argument('--equivalence-receipt',type=Path)
    p.add_argument('--formal-promotion-validation',action='store_true')
    p.add_argument('--a2-reference-root',type=Path,default=Path('/data/outputs/TaylorSeg/scannet_hierarchical_formal9000_seed52001_v1'))
    p.add_argument('--aggregate',type=Path)
    return p


def main():
    args = build_parser().parse_args()
    try:
        from tools.scannet_execution_profiling_v2 import validate_request
        validate_request(args)
        from tools.scannet_a1_topology_cache_v3 import validate_options
        validate_options(args)
        check(args.log_interval > 0, 'log interval must be positive')
        if args.aggregate:
            aggregate(args.aggregate)
        else:
            run_fold(args)
        return 0
    except Exception as error:
        print('SCANNET_A2_STOP: '+str(error),file=sys.stderr,flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
