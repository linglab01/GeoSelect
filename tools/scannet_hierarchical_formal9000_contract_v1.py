"""ScanNet A2 frozen dependency contract. No S3DIS orchestration imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
from tools import scannet_formal9000_contract_v1 as base
from tools import scannet_finalization_v1 as provenance

FROZEN_SOURCES = {'models/laplacian_h_mnp_hierarchical_graph.py': '3792fe08de101f81c9ea0a265dbd39b8220d509307e26cb3cc9f2dbdd788c1bc', 'models/laplacian_h2_mnp_meso_region.py': 'fa5345f9e33d203c66a53c157ebd9b829195666701fba5e92afe3389f619cea0', 'models/laplacian_h3_geometry_hypergraph.py': 'bcf1ba6aef235b5588d67d3f99a1494e08799e3eb627b27f8194c47f546eac40', 'models/laplacian_h3_incidence_weighted_hypergraph.py': '85e4728591b45433ea5d8f0f25e38ceece854226ce51efc9168d79b231593244', 'models/laplacian_shot_refinement.py': '5804fd171e8c576932fe67967b0f56a7ba3c31ccd2cf4d6fd9679b58b21d48cf', 'models/laplacian_shot_multiscale_dual_graph.py': 'fd7797c6ce90e25f5363c8e5d7bb29d7058de80a371c15b8928af4c8e6fdf6a0', 'models/laplacian_full_mutual_normal_plane_topology.py': 'c9ca1f1cb369f9ac246eb823e39fc6b4ae0a4164cf5ee73283c343ba4a43e38b', 'models/laplacian_normal_plane_geometry_audit.py': 'cdacde292aa775840f6c31606e2aebf9026cad394d0a62462fc149f6218710ed'}
HIERARCHICAL_CONFIG = {'chain': ['H-MNP', 'H2REG', 'HGPLANE', 'ISYM'], 'micro_edges': 'unit', 'meso_edges': 'unit', 'h_mnp': 'region_propagation_only', 'h2': 'h2reg_prediction', 'hypergraph': 'HGPLANE', 'incidence': 'ISYM', 'incidence_input': 'H2 probability; HGPLANE diagnostic argument', 'topology_device': 'cpu', 'graph_scope': 'per_query_cloud', 'local_classes': 3, 'micro_topology': 'h_mnp_strongest_reciprocal_basin_v1', 'meso_topology': 'h2_mnp_mutual_best_meso_region_v1', 'propagation_lambda': 1.0, 'propagation_max_iter': 20, 'propagation_relative_tolerance': 1e-06, 'plane_score_quantile': 0.5, 'minimum_structural_hyperedge_members': 3, 'singleton_identity_incidence': True, 'incidence_reliability': '1/(1+max(orientation_error,plane_error))'}
HIERARCHICAL_CONFIG_SHA256 = 'b6035fee1ebe8eacdbee0302a4954beb0bc60ff7f614008adb841f3a74742a0a'
REFERENCE_MIOU = {0: {"A0": .6869447522949466, "A1": .6979431639367135}, 1: {"A0": .7028795170634756, "A1": .7121223927381714}}


FROZEN_ADAPTER_FUNCTIONS = {'geometry_inputs': 'df8f82e0faae43e7d6b4380c40a522f69c822a658a320134055c16730f9f5e3e', 'region_structures': '1df58652fb68a507fac241ea097d767e1077e82d2345294afe95dc795821b338', 'refine_cloud': 'f6db4fa39227a4aa09114ac2d58743df7acffb2b28ee27f67874e147c67ee4ab', 'hierarchical': 'ef777570eb3716dffce4924d43f0aa60b8fbb24a779da376831c098dce6a3530'}


def algorithm_identity(repo=None):
    repo = Path(repo) if repo else Path(__file__).resolve().parents[1]
    identity = provenance.canonical_sources(repo)
    for name, expected in FROZEN_SOURCES.items():
        actual = hashlib.sha256((repo/name).read_text('utf-8').encode()).hexdigest()
        base.check(actual == expected, 'A2 frozen algorithm source mismatch: '+name)
    base.check(base.object_sha(HIERARCHICAL_CONFIG) == HIERARCHICAL_CONFIG_SHA256, 'A2 frozen config mismatch')
    for name, expected in FROZEN_ADAPTER_FUNCTIONS.items():
        base.check(provenance.function_sha(repo/'tools/run_scannet_hierarchical_formal9000_v1.py',name) == expected,
                   'A2 frozen orchestration mismatch: '+name)
    return dict(a1_metric_counts=identity, hierarchical_sources=dict(FROZEN_SOURCES),
                adapter_functions=dict(FROZEN_ADAPTER_FUNCTIONS),
                hierarchical_config_sha256=HIERARCHICAL_CONFIG_SHA256)


def source_snapshot():
    # Bounded runtime files only. No historical S3DIS runner/cache/sidecar reads.
    repo = Path(__file__).resolve().parents[1]
    files = list(FROZEN_SOURCES)+[
        'tools/run_scannet_hierarchical_formal9000_v1.py',
        'tools/scannet_hierarchical_formal9000_contract_v1.py',
        'tools/run_scannet_geometry_formal9000_v1.py',
        'tools/scannet_formal9000_contract_v1.py', 'tools/scannet_finalization_v1.py',
        'tools/run_paired_laplacian_shot_evaluation.py', 'dataloaders/scannet.py',
        'models/seg_pn.py']
    return {name:base.sha256(repo/name) for name in files}


def read_reference(root, fold, inventory, classes, class_sha):
    root = Path(root)/('S%d'%fold)
    files = [root/name for name in ('run_manifest.json','summary.json','episode_results.jsonl','bank_inventory.json')]
    hashes = {str(path):base.sha256(path) for path in files}
    manifest = json.loads(files[0].read_text('utf-8'))
    provenance.validate_fold_manifest(manifest, fold)
    base.check(base.sha256(files[1]) == manifest['summary_sha256'] and
               base.sha256(files[2]) == manifest['episode_results_sha256'], 'A0/A1 reference report hash mismatch')
    summary = json.loads(files[1].read_text('utf-8'))
    base.check(all(manifest.get(k) == v for k,v in summary.items()), 'Reference summary mismatch')
    base.check(manifest['class_names_sha256'] == class_sha and manifest['test_classes'] == classes,
               'Reference taxonomy identity mismatch')
    saved_inventory = json.loads(files[3].read_text('utf-8'))
    base.check(saved_inventory == inventory and base.object_sha(inventory) == manifest['bank_inventory_sha256'],
               'Reference H5 inventory identity mismatch')
    rows = [json.loads(line) for line in files[2].read_text('utf-8').splitlines()]
    expected = base.select_records(inventory, classes, 100)
    base.check(len(rows) == 4500, 'Reference must contain 4500 episodes')
    totals = {name:np.zeros((3,21), dtype=np.int64) for name in ('A0','A1')}
    for index,(row,record) in enumerate(zip(rows,expected)):
        base.check(type(row.get('episode_number')) is int and row['episode_number'] == index
                   and all(row.get(k) == v for k,v in record.items()), 'Reference episode identity mismatch')
        for name in totals:
            value = np.asarray(row[name+'_counts'])
            base.check(value.shape == (3,21) and value.dtype.kind in 'iu' and
                       (value >= 0).all() and (value <= 4096).all() and value[0].sum() == 4096,
                       'Reference counts invalid')
            base.metric(value,classes)
            digest = row['prediction_sha256'][name]
            base.check(isinstance(digest,str) and len(digest)==64 and all(x in '0123456789abcdef' for x in digest),
                       'Reference prediction SHA256 format')
            totals[name] += value
    for name,total in totals.items():
        base.check(base.metric(total,classes) == manifest['metrics'][name], 'Reference metric/count mismatch')
        base.check(abs(manifest[name+'_miou']-REFERENCE_MIOU[fold][name]) <= base.BASELINE_REPLAY_TOLERANCE,
                   'Reference frozen A0/A1 mIoU mismatch')
    verify_hashes(hashes)
    return {row['file']:row for row in rows}, manifest, hashes


def verify_hashes(hashes):
    base.check(all(base.sha256(path) == digest for path,digest in hashes.items()), 'Reference/input mutation')


def replay_identity(episode, reference):
    for name in ('A0','A1'):
        base.check(episode['prediction_sha256'][name] == reference['prediction_sha256'][name]
                   and episode[name+'_counts'] == reference[name+'_counts'], name+' pointwise/count replay identity fail')


def summarize(totals, classes, fold, episodes_per_pair):
    metrics = {name:base.metric(totals[name],classes) for name in ('A0','A1','A2')}
    identity = base.baseline_identity(metrics['A0']['miou'],fold)
    if episodes_per_pair == 100:
        base.check(identity['baseline_identity_pass'], 'A0 baseline identity fail')
        for name in ('A0','A1'):
            base.check(abs(metrics[name]['miou']-REFERENCE_MIOU[fold][name]) <= base.BASELINE_REPLAY_TOLERANCE,
                       name+' formal replay identity fail')
    result = dict(metrics=metrics, **identity)
    result.update({name+'_miou':value['miou'] for name,value in metrics.items()})
    result.update({'delta_'+left+'_'+right+'_pp':(metrics[left]['miou']-metrics[right]['miou'])*100
                   for left,right in (('A1','A0'),('A2','A1'),('A2','A0'))})
    result['delta_miou_pp'] = result['delta_A1_A0_pp']  # A1 report compatibility.
    return result


def verify_assets(bank, rows, checkpoint, fold, class_names, class_sha, config_path, config_sha):
    base.check(base.sha256(checkpoint) == base.CHECKPOINTS[fold]
               and base.sha256(class_names) == class_sha
               and base.frozen_config(config_path)['source_config_sha256'] == config_sha, 'Frozen asset mutation')
    base.check({p.name for p in Path(bank).glob('*.h5')} == {row['file'] for row in rows}
               and all(base.sha256(Path(bank)/row['file']) == row['sha256'] for row in rows), 'H5 bank mutation')
