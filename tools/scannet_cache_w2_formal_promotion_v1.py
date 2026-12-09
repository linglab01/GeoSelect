"""Machine-verifiable exact-equivalence receipt for ScanNet cache+w2 Formal promotion."""
import json
from pathlib import Path

from tools import verify_scannet_parallel_equivalence_v1 as exact
from tools.scannet_formal9000_contract_v1 import CHECKPOINTS, SEED, check, object_sha, sha256

VERSION = 'SCANNET_CACHE_W2_FORMAL_PROMOTION_V1'
SERIAL_BACKEND = dict(execution_backend='serial',cpu_workers=1,a1_topology_cache='off')
PROMOTED_BACKEND = dict(execution_backend='parallel',cpu_workers=2,a1_topology_cache='episode')
EXACT_FIELDS = ('episode_number','file','sha256','sampled_classes','class_pair',
                'episode_index_within_pair','A0_counts','A1_counts','A2_counts','prediction_sha256')


def _backend(manifest, expected, label):
    check(all(manifest.get(key) == value for key,value in expected.items()), label+' backend mismatch')


def verify_pair(fold, episode_count, serial_root, promoted_root):
    try:
        left, serial_rows = exact.load_run(serial_root)
        right, promoted_rows = exact.load_run(promoted_root)
    except Exception as error:
        raise RuntimeError('Invalid promotion input: '+str(error)) from error
    check(fold in (0,1) and left['fold'] == right['fold'] == fold, 'Fold mismatch')
    check(left['episode_count'] == right['episode_count'] == episode_count
          and episode_count in (45,180,450), 'Promotion coverage mismatch')
    _backend(left,SERIAL_BACKEND,'Serial');_backend(right,PROMOTED_BACKEND,'Promoted')
    for key in exact.PROTOCOL_KEYS:
        check(left.get(key) == right.get(key), 'Promotion protocol mismatch: '+key)
    exact.compare_rows(serial_rows,promoted_rows)
    check([row['episode_number'] for row in serial_rows] == list(range(episode_count)),
          'Episode order/missing/duplicate mismatch')
    return dict(fold=fold,episode_count=episode_count,serial_root=str(Path(serial_root).resolve()),
        promoted_root=str(Path(promoted_root).resolve()),
        serial_manifest_sha256=sha256(Path(serial_root)/'run_manifest.json'),
        promoted_manifest_sha256=sha256(Path(promoted_root)/'run_manifest.json'),
        max_inflight=right['max_inflight'],
        bank_inventory_sha256=left['bank_inventory_sha256'],checkpoint_sha256=left['checkpoint_sha256'],
        class_names_sha256=left['class_names_sha256'],
        config_sha256=object_sha(left['geometry_config']),source_sha256=left['execution_source_sha256'],
        function_sha256=left['hierarchical_algorithm_identity'],runtime_identity=left['runtime_identity'],
        A0_prediction_exact=True,A1_prediction_exact=True,A2_prediction_exact=True,
        counts_exact=True,foreground_iou_inputs_exact=True,jsonl_order_exact=True,all_exact=True,
        serial_wall_seconds=left.get('timing',{}).get('wall_seconds'),
        promoted_wall_seconds=right.get('timing',{}).get('wall_seconds'),
        speedup_vs_serial=(left.get('timing',{}).get('wall_seconds') /
            right.get('timing',{}).get('wall_seconds') if left.get('timing',{}).get('wall_seconds')
            and right.get('timing',{}).get('wall_seconds') else None),
        promoted_timing={key:right.get('timing',{}).get(key) for key in
            ('gpu_forward_seconds','a1_seconds','hierarchical_cpu_seconds','queue_wait_seconds','serialization_seconds')})


def verify_a3_pair(fold, serial_root, promoted_root):
    loaded=[]
    for root in (serial_root,promoted_root):
        root=Path(root).resolve();manifest=json.loads((root/'run_manifest.json').read_text('utf-8'))
        check(manifest.get('status')=='complete' and manifest.get('dataset')=='scannet'
              and manifest.get('fold')==fold and manifest.get('stage')=='A3=P6'
              and manifest.get('episode_count')==45, 'Invalid A3 smoke output')
        for name,key in (('summary.json','summary_sha256'),('episode_results.jsonl','episode_results_sha256'),
                         ('preflight_provenance.json','preflight_provenance_sha256')):
            check(sha256(root/name)==manifest[key], 'A3 output hash mismatch: '+name)
        rows=[json.loads(line) for line in (root/'episode_results.jsonl').read_text('utf-8').splitlines()]
        check(len(rows)==45 and [row.get('episode_number') for row in rows]==list(range(45)),
              'A3 episode order/missing/duplicate mismatch')
        loaded.append((root,manifest,rows))
    left,right=loaded
    _backend(left[1],SERIAL_BACKEND,'A3 serial');_backend(right[1],PROMOTED_BACKEND,'A3 promoted')
    fields=('file','h5_sha256','sampled_classes','a2_prediction_sha256',
            'semantic_prediction_sha256','gusr_gate_sha256','a3_prediction_sha256')
    for number,(a,b) in enumerate(zip(left[2],right[2])):
        check(all(a.get(key)==b.get(key) for key in fields),
              'A3 exact equivalence failure episode_number=%d'%number)
    return dict(fold=fold,episode_count=45,serial_root=str(left[0]),promoted_root=str(right[0]),
        serial_manifest_sha256=sha256(left[0]/'run_manifest.json'),
        promoted_manifest_sha256=sha256(right[0]/'run_manifest.json'),
        semantic_prediction_exact=True,gusr_gate_exact=True,A3_prediction_exact=True,
        jsonl_order_exact=True,all_exact=True)


def build_receipt(specifications, a3_specifications=()):
    stages=[verify_pair(*specification) for specification in specifications]
    a3_stages=[verify_a3_pair(*specification) for specification in a3_specifications]
    coverage={(stage['fold'],stage['episode_count']) for stage in stages}
    check(all((fold,45) in coverage and any(fold==f and count>=180 for f,count in coverage)
              for fold in (0,1)), 'Promotion requires 45 and >=180 exact runs for both folds')
    check(all(stage['all_exact'] for stage in stages), 'Promotion exact equality failure')
    bindings={}
    for fold in (0,1):
        values=[stage for stage in stages if stage['fold']==fold]
        keys=('bank_inventory_sha256','checkpoint_sha256','class_names_sha256','config_sha256','source_sha256',
              'function_sha256','runtime_identity')
        check(all(all(value[key]==values[0][key] for value in values) for key in keys),
              'Per-fold promotion binding mismatch')
        bindings['S%d'%fold]={key:values[0][key] for key in keys}
    value=dict(version=VERSION,status='complete',dataset='scannet',seed=SEED,
        serial_backend=SERIAL_BACKEND,promoted_backend=PROMOTED_BACKEND,
        tested_folds=[0,1],tested_episode_count=sum(x['episode_count'] for x in stages),
        stages=stages,a3_stages=a3_stages,fold_bindings=bindings,
        per_stage_equality=dict(A0_prediction_exact=True,A1_prediction_exact=True,
            A2_prediction_exact=True,semantic_prediction_exact=True if a3_stages else None,
            gusr_gate_exact=True if a3_stages else None,A3_prediction_exact=True if a3_stages else None,
            counts_exact=True,jsonl_order_exact=True),all_exact=True,
        A3_backend_verified=bool(a3_stages))
    check(not a3_stages or {row['fold'] for row in a3_stages}=={0,1},
          'A3 backend verification requires both folds')
    value['receipt_sha256']=object_sha(value)
    return value


def verify_receipt(value):
    check(value.get('receipt_sha256') is not None,'Receipt SHA256 missing')
    payload=dict(value);stored=payload.pop('receipt_sha256')
    check(stored==object_sha(payload),'Receipt mutation')
    rebuilt=build_receipt([(x['fold'],x['episode_count'],x['serial_root'],x['promoted_root'])
                           for x in value.get('stages',[])],
                          [(x['fold'],x['serial_root'],x['promoted_root'])
                           for x in value.get('a3_stages',[])])
    check(rebuilt==value,'Stale or handwritten promotion receipt')
    return value


def require_formal_receipt(path,fold,workers,inflight,algorithms,config,bank_sha,class_sha,runtime,sources):
    check(path is not None and Path(path).is_file(),'Formal cache+w2 requires promotion receipt')
    value=verify_receipt(json.loads(Path(path).read_text('utf-8')))
    check(workers==2 and value['promoted_backend']==PROMOTED_BACKEND,'Formal promotion is w2 only')
    binding=value['fold_bindings']['S%d'%fold]
    expected=dict(bank_inventory_sha256=bank_sha,checkpoint_sha256=CHECKPOINTS[fold],
        class_names_sha256=class_sha,config_sha256=object_sha(config),source_sha256=sources,function_sha256=algorithms,
        runtime_identity=runtime)
    check(all(binding.get(key)==item for key,item in expected.items()),
          'Receipt does not cover current fold/runtime/assets/source/config')
    check(any(stage['fold']==fold and stage['all_exact'] for stage in value['stages']),
          'Receipt does not cover requested fold')
    check(any(stage['fold']==fold and stage['max_inflight']==inflight
              for stage in value['stages']), 'Receipt does not cover requested max-inflight')
    return sha256(path)
