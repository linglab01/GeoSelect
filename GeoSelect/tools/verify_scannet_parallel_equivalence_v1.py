"""Exact episode/count/hash verifier. No Torch/model imports or tolerances."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tools import scannet_formal9000_contract_v1 as b

IDENTITY_KEYS = ('episode_number','file','sha256','sampled_classes','class_pair','episode_index_within_pair')
PROTOCOL_KEYS = ('dataset','fold','seed','n_way','k_shot','query','points','episode_count','episodes_per_pair',
                 'test_classes','checkpoint_sha256','class_names_sha256','bank_inventory_sha256','geometry_config',
                 'hierarchical_algorithm_identity','hierarchical_config','hierarchical_config_sha256',
                 'execution_source_sha256','runtime_identity')


def load_run(root):
    root=Path(root).resolve()
    m=json.loads((root/'run_manifest.json').read_text('utf-8'))
    b.check(m.get('status')=='complete' and m.get('dataset')=='scannet' and m.get('seed')==b.SEED
            and m.get('n_way')==2 and m.get('k_shot')==1 and m.get('query')==1 and m.get('points')==2048,
            'Incomplete or invalid ScanNet run')
    for file,key in (('summary.json','summary_sha256'),('episode_results.jsonl','episode_results_sha256'),
                     ('preflight_provenance.json','preflight_provenance_sha256')):
        b.check(b.sha256(root/file)==m[key], 'Output hash mismatch: '+file)
    summary=json.loads((root/'summary.json').read_text('utf-8'))
    b.check(all(m.get(k)==v for k,v in summary.items()), 'Summary/manifest mismatch')
    inventory=json.loads((root/'bank_inventory.json').read_text('utf-8'))
    b.check(b.object_sha(inventory)==m['bank_inventory_sha256'], 'Inventory hash mismatch')
    b.check(m.get('fold') in (0,1) and m.get('checkpoint_sha256')==b.CHECKPOINTS[m['fold']]
            and len(m['test_classes'])==10 and len(set(m['test_classes']))==10
            and set(m['test_classes']).issubset(set(range(1,21))), 'Checkpoint/global label contract mismatch')
    per_pair=m['episodes_per_pair']
    b.check(per_pair in (1,2,4,100) and m['episode_count']==45*per_pair,'Invalid benchmark/formal coverage')
    selected=[row for row in b.select_records(inventory,m['test_classes'],100) if row['episode_index_within_pair']<per_pair]
    rows=[json.loads(line) for line in (root/'episode_results.jsonl').read_text('utf-8').splitlines()]
    b.check(len(rows)==len(selected)==m['episode_count'],'Incomplete episode rows')
    totals={name:np.zeros((3,21),dtype=np.int64) for name in ('A0','A1','A2')}
    for number,(row,expected) in enumerate(zip(rows,selected)):
        b.check(type(row.get('episode_number')) is int and row['episode_number']==number
                and all(row.get(k)==v for k,v in expected.items()),'Episode identity/order mismatch')
        for name in totals:
            value=np.asarray(row[name+'_counts'])
            b.check(value.shape==(3,21) and value.dtype.kind in 'iu' and (value>=0).all()
                    and (value<=4096).all() and value[0].sum()==4096,'Invalid counts')
            b.check(not np.any(value[:,[i for i in range(21) if i not in [0]+row['sampled_classes']]]),
                    'Counts contain classes outside this episode')
            b.metric(value,m['test_classes'])
            digest=row['prediction_sha256'][name]
            b.check(isinstance(digest,str) and len(digest)==64 and all(x in '0123456789abcdef' for x in digest),'Invalid prediction digest')
            totals[name]+=value
        b.check(row['A0_counts'][0]==row['A1_counts'][0]==row['A2_counts'][0],'Ground-truth count mismatch')
    for name,total in totals.items():
        b.check(b.metric(total,m['test_classes'])==m['metrics'][name] and m[name+'_miou']==m['metrics'][name]['miou'],
                'Canonical metric replay mismatch')
    return m,rows


def compare_rows(serial,parallel):
    b.check(len(serial)==len(parallel),'Episode count mismatch')
    for number,(left,right) in enumerate(zip(serial,parallel)):
        for key in IDENTITY_KEYS+('A0_counts','A1_counts','A2_counts','prediction_sha256'):
            b.check(left.get(key)==right.get(key),'NUMERICAL_EQUIVALENCE_FAIL episode_number=%d field=%s'%(number,key))


def verify(serial_root,parallel_roots):
    serial,rows=load_run(serial_root)
    b.check(serial.get('execution_backend')=='serial' and serial.get('cpu_workers')==1,'Serial control required')
    candidates=[]
    for root in parallel_roots:
        m,other=load_run(root)
        b.check(m.get('execution_backend')=='parallel','Parallel candidate required')
        for key in PROTOCOL_KEYS:
            b.check(key in serial and m.get(key)==serial[key], 'Equivalence protocol mismatch: '+key)
        compare_rows(rows,other)
        candidates.append(dict(root=str(Path(root).resolve()),manifest_sha256=b.sha256(Path(root)/'run_manifest.json'),
                               cpu_workers=m['cpu_workers'],max_inflight=m['max_inflight']))
    b.check(bool(candidates),'At least one parallel candidate required')
    return dict(NUMERICAL_EQUIVALENCE_PASS=True,comparison='exact identity/counts/prediction SHA256; no tolerance',
                serial_root=str(Path(serial_root).resolve()),serial_manifest_sha256=b.sha256(Path(serial_root)/'run_manifest.json'),
                protocol={key:serial[key] for key in PROTOCOL_KEYS},candidates=candidates)


def require_receipt(path,fold,workers,inflight,algorithms,config,bank_sha,class_sha,runtime,sources):
    b.check(path is not None,'Formal parallel execution requires --equivalence-receipt')
    value=json.loads(Path(path).read_text('utf-8'))
    b.check(value.get('NUMERICAL_EQUIVALENCE_PASS') is True,'Missing exact equivalence PASS')
    # Reverify all referenced assets and comparisons; a handwritten true flag is insufficient.
    current=verify(value['serial_root'],[x['root'] for x in value['candidates']])
    b.check(current==value,'Stale or altered equivalence receipt')
    protocol=value['protocol']
    expected=dict(fold=fold,hierarchical_algorithm_identity=algorithms,geometry_config=config,
                  bank_inventory_sha256=bank_sha,class_names_sha256=class_sha,runtime_identity=runtime,
                  execution_source_sha256=sources,checkpoint_sha256=b.CHECKPOINTS[fold])
    b.check(all(protocol.get(k)==v for k,v in expected.items()),'Receipt does not cover current fold/runtime/assets/source')
    b.check(any(x['cpu_workers']==workers and x['max_inflight']==inflight for x in value['candidates']),
            'Receipt does not cover requested worker/inflight settings')
    return b.sha256(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial',type=Path,required=True)
    parser.add_argument('--parallel',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        b.check(not args.output.exists(),'Receipt output exists')
        value=verify(args.serial,args.parallel)
        with args.output.open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)
        print('NUMERICAL_EQUIVALENCE_PASS = true')
        return 0
    except Exception as error:
        print('NUMERICAL_EQUIVALENCE_PASS = false: '+str(error),file=sys.stderr)
        return 2


if __name__=='__main__':raise SystemExit(main())
