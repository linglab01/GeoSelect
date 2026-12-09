"""Fixed-bank A2/A3 wrapper. Calls historical kernels, never a sampler."""
import os,sys,json,hashlib,random,time,traceback,inspect,ast,shutil,importlib.util
from pathlib import Path
from types import SimpleNamespace
P=Path('/data/projects/TaylorSeg-semantic-v1');O=Path('/data/outputs/TaylorSeg/s3dis_2w5s_official_style_fixed_protocol_v1')
sys.path.insert(0,str(P));sys.path.insert(0,'/data/tmp');os.chdir(P)
import numpy as np,torch,h5py
from build_5shot_official_style_v1 import counts,miou,Logger,seed,model_audit
from dataloaders.loader import read_episode,batch_task_collate
from models.seg_learner import Learner
from utils.checkpoint_util import load_model_checkpoint
from utils.cuda_util import cast_cuda
from runs.training_free import evaluate_metric
from models.mmse_gusr import frozen_gusr_gate,apply_frozen_gusr,FROZEN_GUSR_THRESHOLD
from models.mmse_phasea import MMFSSSemanticExpert,tensor_fingerprint
from models.laplacian_shot_multiscale_dual_graph import build_exclusive_rank8
from models.laplacian_full_mutual_normal_plane_topology import build_full_mutual_topology,formal_geometry_distances,apply_full_mutual_geometry
from models.laplacian_h_mnp_hierarchical_graph import build_region_topology,aggregate_region_unary,region_propagation
from models.laplacian_h2_mnp_meso_region import build_meso_topology,h2reg_prediction
from models.laplacian_h3_geometry_hypergraph import h3_geometry_hypergraph_prediction
from models.laplacian_h3_incidence_weighted_hypergraph import incidence_weighted_hypergraph_prediction
from tools.run_laplacian_h_mnp_smoke20 import mnp_probability
HIST=Path('/data/outputs/TaylorSeg/formal3000_ablation_stage_cache_v1.staging/manifest.json')
MROOT=Path('/data/projects/Multimodality-3D-Few-Shot-main');MCFG=MROOT/'config/s3dis_COSeg_fs.yaml'
MCK={0:Path('/data/checkpoints/MMFSS/s30_2w1s/s30_2w1s.pth'),1:Path('/data/checkpoints/MMFSS/s31_2w1s/s31_2w1s.pth')}
ONE=Path('/data/outputs/TaylorSeg/s3dis_official_style_fixed_protocol_v1')
OLD_EXPECTED={
 'protocol/protocol_manifest.json':'a01bce6459b01a904142c65f8cfe18591ac0a53f0279971aa9591bd7d465e5bf',
 'protocol/bank_inventory.json':'c982992b4bb81d801b0ca3cc6b79cf4c22ad3d6e326e5ba5b25ac02630a34479',
 'protocol/S0_bank_inventory.json':'d515474f3264116c2c1ef15f8b42677d57049f209d8dfef01e1953168f06d9c5',
 'protocol/S1_bank_inventory.json':'1528b1e9d40ffb54be9936b1b5b5a67e166d67b200dc2f5894e159a332166210',
 'protocol/evaluator_identity.json':'8e893efa82c168610914504d0dce9e863b20748aa07b0c79b67203fba7aab04a',
 'S0/A0/episode_results.jsonl':'4abeeb43d722e44228c3d310dc8da0989ee404cd65c014976b20f735ff0d1416',
 'S1/A0/episode_results.jsonl':'7bea30bfc2fbdb035137ce00fd55e13859a8cb0464d285ab9d8b25a004d77789'}
RECEIPT=json.loads((O/'protocol/PROTOCOL_FROZEN.json').read_text())
EXPECTED={ 'protocol/'+n+'.json':RECEIPT[k] for n,k in [('protocol_manifest','protocol_manifest_sha256'),('bank_inventory','bank_inventory_sha256'),('evaluator_identity','evaluator_identity_sha256')]}
for f in ['S0','S1']:
 EXPECTED['protocol/'+f+'_bank_inventory.json']=RECEIPT['fold_bank_inventory_sha256'][f]
 EXPECTED[f+'/A0/episode_results.jsonl']=RECEIPT['A0_episode_results_sha256'][f]
 EXPECTED[f+'/A0/run_manifest.json']=RECEIPT['A0_manifests_sha256'][f]
 EXPECTED[f+'/A0/summary.json']=json.loads((O/'aggregate/final_A0_reproduction_provenance.json').read_text())['summary_sha256'][f]

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads((O/p).read_text())
def put(p,v,frozen=False):
 p=O/p;p.parent.mkdir(parents=True,exist_ok=True);s=json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)
 if frozen:
  with p.open('x',encoding='utf-8') as f:f.write(s)
  p.chmod(0o444)
 else:
  q=p.with_suffix(p.suffix+'.tmp');q.write_text(s,encoding='utf-8');os.replace(q,p)
 return sha(p)
def status(stage,**kw):
 put(Path('paired_status.json'),dict(stage=stage,time=time.time(),pid=os.getpid(),**kw));print(stage,json.dumps(kw),flush=True)
def digest_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def rng():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
def restore(s):random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])
def geometry(raw,features,xyz):
 sem,geo,sd,gd,full,fd=[],[],[],[],[],[]
 for c in range(2):
  si,ds=build_exclusive_rank8(features[c]);gi,dg=build_exclusive_rank8(xyz[c]);fi,_=build_full_mutual_topology(xyz[c].detach().cpu().numpy());fi=torch.as_tensor(fi,dtype=torch.long)
  sem.append(si.cpu());sd.append(ds.cpu());geo.append(gi.cpu());gd.append(dg.cpu());full.append(fi);fd.append(formal_geometry_distances(xyz[c].cpu(),fi))
 parent=dict(semantic_neighbor_rank8=torch.stack(sem),semantic_neighbor_distance_rank8=torch.stack(sd),geometry_neighbor_rank8=torch.stack(geo),geometry_neighbor_distance_rank8=torch.stack(gd))
 graph=apply_full_mutual_geometry(parent,dict(geometry_neighbor_rank8_full_mutual=torch.stack(full),geometry_distance_rank8_full_mutual=torch.stack(fd)))
 probability=mnp_probability(raw,graph,'cuda');result=[]
 for c in range(2):
  n=graph['geometry_neighbor_rank8'][c];d=graph['geometry_neighbor_distance_rank8'][c]
  mi=build_region_topology(n.numpy(),d.numpy());me=build_meso_topology(mi['point_region_id'],mi['region_count'],mi['region_sizes'],n.numpy(),d.numpy(),mi['region_edge_index_unit'])
  mi={k:torch.from_numpy(v).cpu().contiguous() if isinstance(v,np.ndarray) else v for k,v in mi.items()};me={k:torch.from_numpy(v).cpu().contiguous() if isinstance(v,np.ndarray) else v for k,v in me.items()}
  unary=aggregate_region_unary(-torch.log(probability[c].clamp_min(torch.finfo(probability.dtype).tiny)),mi['point_region_id'],mi['region_count'])
  post,_=region_propagation(unary,mi['region_edge_index_unit'],mi['region_edge_weight_unit']);hreg=post[mi['point_region_id'].to(raw.device)];hreg/=hreg.sum(1,keepdim=True)
  h2,_=h2reg_prediction(hreg,mi['point_region_id'],me['micro_to_meso_region_id'],me['meso_region_count'],me['meso_edge_index_unit'],me['meso_edge_weight_unit'])
  h3,_=h3_geometry_hypergraph_prediction(h2,xyz[c],n.to(raw.device),mi['point_region_id'],me['micro_to_meso_region_id'],me['meso_region_count'],me['meso_edge_index_unit'],'HGPLANE')
  final,_=incidence_weighted_hypergraph_prediction(h2,xyz[c],n.to(raw.device),mi['point_region_id'],me['micro_to_meso_region_id'],me['meso_region_count'],me['meso_edge_index_unit'],'ISYM',h3);result.append(final)
 return torch.stack(result)
def identity_check():
 for f,h in EXPECTED.items():assert sha(O/f)==h,('FROZEN_PROTOCOL_IDENTITY_MISMATCH',f)
 m=read('protocol/protocol_manifest.json');pre=read('protocol/preflight.json');receipt=read('protocol/PROTOCOL_FROZEN.json')
 assert pre['contract_pass'] and receipt['status']=='READY_FOR_PAIRED_A2_A3_2W5S_ABLATION'
 for k in ['protocol_manifest_sha256','bank_inventory_sha256','evaluator_identity_sha256']:assert receipt[k]==pre[k]
 for e in read('protocol/evaluator_identity.json')['files']:assert sha(e['file'])==e['sha256'],('FROZEN_PROTOCOL_IDENTITY_MISMATCH',e['file'])
 for e in m['checkpoint_identity'].values():assert sha(e['path'])==e['sha256']
 assert m['seed']==1 and m['total_episode_count']==3000 and m['shot']==5 and m['way']==2
 return m
def historical_method_audit():
 global build_region_topology,aggregate_region_unary,region_propagation,build_meso_topology,h2reg_prediction,h3_geometry_hypergraph_prediction,incidence_weighted_hypergraph_prediction,MMFSSSemanticExpert,MROOT,MCFG
 d=json.loads(HIST.read_text());snap=d['source_snapshot'];assert d['method_frozen'] and not d['parameter_tuning_allowed']
 names=['models/laplacian_shot_refinement.py','models/laplacian_shot_multiscale_dual_graph.py','models/laplacian_full_mutual_normal_plane_topology.py','models/laplacian_normal_plane_geometry_audit.py','models/laplacian_h_mnp_hierarchical_graph.py','models/laplacian_h2_mnp_meso_region.py','models/laplacian_h3_geometry_hypergraph.py','models/laplacian_h3_incidence_weighted_hypergraph.py','models/mmse_phasea.py','models/mmse_gusr.py','tools/run_laplacian_h_mnp_smoke20.py','tools/run_laplacian_full_mutual_np_smoke20.py','tools/run_mmse_phasea5_separability_audit.py','tools/run_nmsv_fha_h0_v1.py']
 identity=[];selected={};migration=Path('/data/migration/TaylorSeg_CORE_MIGRATION_20260831/01_TaylorSeg_Code/TaylorSeg-semantic-v1')
 for n in names:
  p=P/n;assert str(p) in snap,('historical source missing',n);expected=snap[str(p)]['sha256'];current_h=sha(p)
  chosen=p if current_h==expected else migration/n
  assert chosen.is_file() and sha(chosen)==expected,('historical method identity mismatch; no exact preserved source',n)
  selected[n]=chosen
  identity.append({'source_file':str(chosen),'source_sha256':sha(chosen),'historical_source_sha256':expected,'current_evaluator_source_file':str(p),'current_evaluator_source_sha256':current_h,'historical_source_recovered_from_migration':chosen!=p})
 # Exact historical modules are isolated objects. Never replace project modules
 # or modify their files; rebind only these isolated modules' imported kernels.
 isolated={}
 for name in ['laplacian_h_mnp_hierarchical_graph','laplacian_h2_mnp_meso_region','laplacian_h3_geometry_hypergraph','laplacian_h3_incidence_weighted_hypergraph','mmse_phasea']:
  path=selected['models/'+name+'.py'];spec=importlib.util.spec_from_file_location('paired_historical_'+name,str(path));module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);isolated[name]=module
 for module in isolated.values():
  for key,value in list(vars(module).items()):
   if inspect.isfunction(value):
    origin=value.__module__.split('.')[-1]
    if origin in isolated and origin!=module.__name__:setattr(module,key,getattr(isolated[origin],value.__name__))
 h=isolated['laplacian_h_mnp_hierarchical_graph'];h2=isolated['laplacian_h2_mnp_meso_region'];h3=isolated['laplacian_h3_geometry_hypergraph'];hy=isolated['laplacian_h3_incidence_weighted_hypergraph']
 build_region_topology=h.build_region_topology;aggregate_region_unary=h.aggregate_region_unary;region_propagation=h.region_propagation
 build_meso_topology=h2.build_meso_topology;h2reg_prediction=h2.h2reg_prediction;h3_geometry_hypergraph_prediction=h3.h3_geometry_hypergraph_prediction;incidence_weighted_hypergraph_prediction=hy.incidence_weighted_hypergraph_prediction;MMFSSSemanticExpert=isolated['mmse_phasea'].MMFSSSemanticExpert
 assets=[MCFG,MCK[0],MCK[1],Path('/root/.cache/clip/ViT-B-32.pt')]
 assets+=list((MROOT/'model').rglob('*.py'))+list((MROOT/'util').rglob('*.py'))+list((MROOT/'lib').rglob('*.py'))+list((MROOT/'lib').rglob('*.so'))
 runtime_root=Path('/data/tmp/s3dis_2w5s_paired_semantic_runtime_v1');assert not runtime_root.exists(),'existing isolated semantic runtime; refuse overwrite'
 semantic_original_root=MROOT;semantic_backup=Path('/data/migration/TaylorSeg_CORE_MIGRATION_20260831/02_MMFSS/Multimodality-3D-Few-Shot-main')
 for p in assets:
  assert str(p) in snap,('historical semantic asset missing',str(p));expected=snap[str(p)]['sha256'];current_h=sha(p)
  chosen=p
  if current_h!=expected:
   assert semantic_original_root in p.parents,('semantic weight mismatch',str(p));chosen=semantic_backup/p.relative_to(semantic_original_root)
  assert chosen.is_file() and sha(chosen)==expected,('historical semantic identity mismatch; no exact preserved file',str(p))
  identity.append({'source_file':str(chosen),'source_sha256':expected,'historical_source_sha256':expected,'current_evaluator_source_file':str(p),'current_evaluator_source_sha256':current_h})
  if semantic_original_root in p.parents:
   dest=runtime_root/p.relative_to(semantic_original_root);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(chosen,dest)
   identity.append({'source_file':str(dest),'source_sha256':expected,'historical_source_sha256':expected,'role':'isolated exact historical runtime copy'})
 MROOT=runtime_root;MCFG=MROOT/'config/s3dis_COSeg_fs.yaml'
 cfg=Path('/data/outputs/TaylorSeg/laplacian_multiscale_dev_selection_dualseed/final/frozen_multiscale_config.json')
 assert sha(cfg)==snap[str(cfg)]['sha256'];config=json.loads(cfg.read_text())
 assert [config[k] for k in ['selected_alpha_s','selected_alpha_g','selected_beta']]==[0.,.25,.5]
 assert FROZEN_GUSR_THRESHOLD==.5264238119125366
 return identity,{'historical_manifest':str(HIST),'historical_manifest_sha256':sha(HIST),'geometry_frozen_config':str(cfg),'geometry_frozen_config_sha256':sha(cfg),'alpha_s':0.,'alpha_g':.25,'beta':.5,'chain':['HREG region propagation','H2REG','HGPLANE','ISYM'],'micro_edges':'unit','meso_edges':'unit','all_other_parameters':'unchanged source defaults verified against historical source_snapshot','GUSR_score':'G_entropy_minus_S_entropy','GUSR_threshold':FROZEN_GUSR_THRESHOLD,'semantic_expert':'original MMFSSSemanticExpert','semantic_config':str(MCFG),'semantic_checkpoints':{str(f):str(p) for f,p in MCK.items()},'HGGR_recomputed_for_A3':False,'A3_uses_saved_A2_probability':True,'new_tuning':False}
def preflight():
 assert os.environ.get('PYTHONHASHSEED')=='1'
 assert not any((O/('S%d/%s'%(f,a))).exists() for f in [0,1] for a in ['A2','A3']), 'existing A2/A3 output; refuse overwrite'
 m=identity_check();inventory=read('protocol/bank_inventory.json');assert len(inventory)==3000
 assert read('aggregate/A0_summary.json')['decision']=='PASS_BASELINE_REPRODUCTION'
 rows={f:[json.loads(l) for l in (O/('S%d/A0/episode_results.jsonl'%f)).read_text().splitlines()] for f in [0,1]}
 from collections import Counter
 for f in [0,1]:
  entries=[e for e in inventory if e['fold']==f];assert len(entries)==len(rows[f])==1500
  assert list(Counter(tuple(e['class_pair']) for e in entries).values())==[100]*15
  for i,(e,r) in enumerate(zip(entries,rows[f])):
   assert e['episode_number']==r['episode_number']==i and e['file']==r['file'] and e['sha256']==r['h5_sha256']==sha(e['file'])
   assert e['sampled_classes']==r['sampled_classes'] and e['class_pair']==r['class_pair']
   with h5py.File(e['file'],'r') as h,np.load(O/('S%d/A0/predictions/%d.npz'%(f,i))) as a:
    assert np.array_equal(h['query_labels'][:],a['ground_truth']) and np.array_equal(h['sampled_classes'][:],a['sampled_classes'])
    assert digest_array(a['prediction'])==r['prediction_sha256']
 methods,parameters=historical_method_audit()
 for a in ['A2','A3']:
  original=json.loads((ONE/('protocol/method_identity_%s.json'%a)).read_text())
  old=original['parameters']
  for k in old:
   if k not in ['semantic_config']:assert parameters[k]==old[k],('CROSS_SHOT_PARAMETER_CHANGE',k)
  allowed={e['source_sha256'] for e in original['source_files']}
  assert all(e['source_sha256'] in allowed for e in methods)
 for k in ['five_shot_tensor_contract_pass','support_audit_pass','one_shot_five_shot_isolation_pass']:assert read('protocol/preflight.json')[k]
 put(Path('aggregate/semantic_expert_cross_shot_audit.json'),dict(semantic_expert_architecture_same_as_frozen_1shot=True,semantic_weights_same=True,class_text_construction_same=True,query_preprocessing_same=True,confidence_entropy_computation_same=True,disagreement_rule_same=True,gate_thresholds_same=True,semantic_expert_receives_support=False,semantic_interface='query information + class text; shot-independent',method_parameters_same_as_1shot=True,semantic_constructor_k_shot=1,five_shot_specific_semantic_calibration=False,parameter_tuning=False),True)
 for a in ['A2','A3']:
  put(Path('methods/%s_method_identity.json'%a),{'method':a,'definition':'TaylorSeg + Full HGGR'+(' + GUSR' if a=='A3' else ''),'source_files':methods,'parameters':parameters,'historical_source':str(HIST),'historical_manifest_reference':parameters['historical_manifest_sha256'],'same_HGGR_for_A2_A3':True,'GT_free_decision':True,'new_tuning':False,'origin':'frozen_1shot_confirmatory_method','5shot_parameter_tuning':False,'wrapper':str(Path(__file__).resolve()),'wrapper_sha256':sha(__file__)},True)
 guard_files=[(Path(e['file']),e['sha256']) for e in read('protocol/evaluator_identity.json')['files']]+[(Path(c['path']),c['sha256']) for c in m['checkpoint_identity'].values()]+[(ONE/'protocol/method_identity_A2.json',sha(ONE/'protocol/method_identity_A2.json')),(ONE/'protocol/method_identity_A3.json',sha(ONE/'protocol/method_identity_A3.json'))]+[(O/k,h) for k,h in EXPECTED.items()]+[(Path(e['source_file']),e['source_sha256']) for e in methods]+[(Path(__file__),sha(__file__))]
 def guard():
  for p,h in guard_files:assert sha(p)==h,('identity changed',str(p))
 # Unit tests for historical gate with GT absent, and label mapping/counts.
 gp=np.tile([.34,.33,.33],(2,1));sl=np.array([[0.,20.,0.],[20.,0.,0.]])
 gate,_=frozen_gusr_gate(np.array([0,0]),np.array([1,0]),gp,sl);assert gate.tolist()==[True,False]
 assert apply_frozen_gusr(np.array([0,0]),np.array([1,0]),gate).tolist()==[1,0]
 assert len(inspect.signature(frozen_gusr_gate).parameters)==4
 put(Path('paired_A2_A3/preflight.json'),{'contract_pass':True,'frozen_protocol_identity_pass':True,'bank_identity_pass':True,'five_shot_contract_pass':True,'A0_results_present':True,'A0_not_rerun':True,'A2_identity_pass':True,'A3_identity_pass':True,'nonrequested_modules_disabled':True,'parameter_tuning':False,'method_selection':False,'query_GT_used_for_inference':False,'protocol_identity_pass':True,'H5_identity_pass':True,'H5_count':3000,'A0_results_identity_pass':True,'checkpoint_identity_pass':True,'evaluator_identity_pass':True,'A2_method_identity_pass':True,'A3_method_identity_pass':True,'historical_source_match_pass':True,'gate_unit_test_pass':True,'no_tuning':True,'no_A4':True,'no_bank_regeneration':True,'seed':1,'inference_started':False,'method_order':['A2 S0','A2 S1','A2 aggregate','A3 S0','A3 S1','A3 aggregate'],'bootstrap_seed':20261010,'bootstrap_resamples':10000,'bootstrap_definition':'resample matched episodes within each fold, sum foreground intersection/union, recompute metric; combined arithmetic mean of independently resampled folds'},True)
 return m,inventory,rows,guard
def write_episode(out,e,pred,gt,foldclasses,extra):
 c=counts(pred,gt,e['sampled_classes'],foldclasses)
 rec={'episode_number':e['episode_number'],'file':e['file'],'h5_sha256':e['sha256'],'sampled_classes':e['sampled_classes'],'class_pair':e['class_pair'],'GT_sha256':digest_array(gt),'prediction_sha256':digest_array(pred),'prediction_dtype':str(pred.dtype),'counts':c,**extra}
 with (out/'episode_results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
 return rec
def finish(fold,a,start,m,peak):
 out=O/('S%d/%s'%(fold,a));rows=[json.loads(l) for l in (out/'episode_results.jsonl').read_text().splitlines()];assert len(rows)==1500
 totals={k:np.sum([r['counts'][k] for r in rows],axis=0).tolist() for k in ['gt','predicted','intersection','union']}
 p=[];g=[];l=[]
 for r in rows:
  with np.load(out/('predictions/%d.npz'%r['episode_number'])) as d:p.append(d['prediction']);g.append(d['ground_truth']);l.append(d['sampled_classes'])
 official=float(evaluate_metric(Logger(),p,g,l,m['S%d_test_classes'%fold])*100);assert abs(official-miou(totals))<1e-10
 summary={'method':a,'fold':fold,'episodes':1500,'counts':totals,'mIoU_percent':official,'foreground_IoU_percent':(np.array(totals['intersection'])[1:]/(np.array(totals['union'])[1:]+.001)*100).tolist(),'elapsed_seconds':time.time()-start,'peak_gpu_memory_bytes':peak,'episode_results_sha256':sha(out/'episode_results.jsonl'),'original_metric_recomputed':True}
 put(Path('S%d/%s/summary.json'%(fold,a)),summary,True);status('FOLD_COMPLETE',method=a,fold=fold,mIoU_percent=official)
 return summary
def run(m,inventory,a0,guard):
 for a in ['A2','A3']:
  summaries={}
  for fold in [0,1]:
   guard();entries=[e for e in inventory if e['fold']==fold];out=O/('S%d/%s'%(fold,a));out.mkdir();(out/'predictions').mkdir()
   put(Path('S%d/%s/run_manifest.json'%(fold,a)),{'method':a,'fold':fold,'seed':1,'started':time.time(),'protocol_manifest_sha256':EXPECTED['protocol/protocol_manifest.json'],'bank_inventory_sha256':EXPECTED['protocol/bank_inventory.json'],'evaluator_identity_sha256':EXPECTED['protocol/evaluator_identity.json'],'method_identity_sha256':sha(O/('methods/%s_method_identity.json'%a)),'query_gt_used_for_decision':False,'parameter_tuning':False,'protocol_changed':False,'pid':os.getpid()},True)
   start=time.time();seed();torch.cuda.reset_peak_memory_stats()
   if a=='A2':
    assert read('aggregate/base_forward_identity_audit.json')['base_forward_identity_pass']
    (out/'probabilities').mkdir()
    for i,e in enumerate(entries):
     path=O/('paired_A2_A3/base_cache/S%d/%d.pt'%(fold,i))
     cache=torch.load(path,map_location='cpu');assert sha(path)==BASE_CACHE_HASHES[fold,i]
     raw=cache['raw_logits'].cuda();features=cache['query_features'].cuda();xyz=cache['xyz'].cuda();bp=cache['base_prediction']
     with np.load(O/('S%d/A0/predictions/%d.npz'%(fold,i))) as previous:gt=previous['ground_truth'];classes=previous['sampled_classes'];assert np.array_equal(bp,previous['prediction'])
     restore(cache['rng'])
     with torch.no_grad():prob=geometry(raw,features,xyz)
     assert tuple(prob.shape)==(2,2048,3) and bool(prob.isfinite().all());pred=prob.argmax(2).cpu().numpy()
     entries[i]=e
     np.save(out/'probabilities'/('%d.npy'%i),prob.detach().cpu().numpy())
     np.savez_compressed(out/'predictions'/('%d.npz'%i),prediction=pred,ground_truth=gt,sampled_classes=classes)
     before=bp==gt;after=pred==gt
     write_episode(out,entries[i],pred,gt,m['S%d_test_classes'%fold],{'A0_prediction_sha256':digest_array(bp),'A2_probability_sha256':sha(out/'probabilities'/('%d.npy'%i)),'diagnostics':{'changed_predictions':int((bp!=pred).sum()),'rescue':int((~before&after).sum()),'damage':int((before&~after).sum()),'points':gt.size}})
     if (i+1)%25==0:status('RUNNING',method=a,fold=fold,completed=i+1,total=1500,elapsed_seconds=time.time()-start)
    torch.cuda.empty_cache()
   else:
    expert=MMFSSSemanticExpert.from_checkpoint(MROOT,MCFG,MCK[fold],2,1,1,fold)
    a2rows=[json.loads(l) for l in (O/('S%d/A2/episode_results.jsonl'%fold)).read_text().splitlines()]
    for i,e in enumerate(entries):
     assert sha(e['file'])==e['sha256'];_,_,q,gt,classes=read_episode(e['file']);query=torch.from_numpy(q)
     a2row=a2rows[i]
     probpath=O/('S%d/A2/probabilities/%d.npy'%(fold,i));assert sha(probpath)==a2row['A2_probability_sha256'];gp=np.load(probpath);g=gp.argmax(2)
     assert digest_array(g)==a2row['prediction_sha256']
     meta={'episode_id':'S%d/%d'%(fold,i),'fold':fold,'class_ids':classes.tolist(),'cell_id':'S%d_classes_%s'%(fold,'-'.join(map(str,classes))),'support_query_identity':tensor_fingerprint(query)}
     with torch.no_grad():sl,_=expert(query[...,:3],query[...,3:6],classes.tolist(),meta)
     sl=sl.detach().cpu().numpy();assert sl.shape==(4096,3) and np.isfinite(sl).all();s=sl.argmax(1);gate,signals=frozen_gusr_gate(g.reshape(-1),s,gp.reshape(-1,3),sl);pred=apply_frozen_gusr(g.reshape(-1),s,gate).reshape(2,2048)
     np.savez_compressed(out/'predictions'/('%d.npz'%i),prediction=pred,ground_truth=gt,sampled_classes=classes,semantic_prediction=s.reshape(2,2048),gusr_gate=gate.reshape(2,2048),semantic_logits=sl)
     before=g==gt;after=pred==gt;rescue=int((~before&after).sum());damage=int((before&~after).sum())
     write_episode(out,e,pred,gt,m['S%d_test_classes'%fold],{'A2_prediction_sha256':digest_array(g),'diagnostics':{'disagreement_count':int((g.reshape(-1)!=s).sum()),'gate_candidate_count':int((g.reshape(-1)!=s).sum()),'agreement_count':int((g.reshape(-1)==s).sum()),'selected_count':int(gate.sum()),'rescue':rescue,'damage':damage,'net':rescue-damage,'points':gt.size}})
     if (i+1)%25==0:status('RUNNING',method=a,fold=fold,completed=i+1,total=1500,elapsed_seconds=time.time()-start)
    del expert;torch.cuda.empty_cache()
   summaries['S%d'%fold]=finish(fold,a,start,m,int(torch.cuda.max_memory_allocated()))
  agg={'method':a,'S0_mIoU':summaries['S0']['mIoU_percent'],'S1_mIoU':summaries['S1']['mIoU_percent'],'arithmetic_mean_mIoU':sum(v['mIoU_percent'] for v in summaries.values())/2,'unit':'percent'}
  put(Path('aggregate/%s_summary.json'%a),agg,True);guard()
 aggregate(m,guard)
def aggregate(m,guard):
 methods=['A0','A2','A3'];comparisons=[('A2','A0'),('A3','A2'),('A3','A0')];records={};scores={};main={};perclass={};mechanism={}
 for a in methods:
  agg=read('aggregate/%s_summary.json'%a);main[a]={'S0':agg['S0_mIoU'],'S1':agg['S1_mIoU'],'Avg':agg['arithmetic_mean_mIoU']}
  for f in [0,1]:records[a,f]=[json.loads(l) for l in (O/('S%d/%s/episode_results.jsonl'%(f,a))).read_text().splitlines()]
 pairing={'A0_A2_pairing_pass':True,'A2_A3_pairing_pass':True,'A0_A3_pairing_pass':True,'matched_episode_count':{'S0':1500,'S1':1500,'total':3000}}
 for f in [0,1]:
  for i in range(1500):
   rows=[records[a,f][i] for a in methods]
   for field in ['episode_number','file','h5_sha256','sampled_classes','class_pair']:assert all(r[field]==rows[0][field] for r in rows)
   for a in ['A2','A3']:
    with np.load(O/('S%d/A0/predictions/%d.npz'%(f,i))) as base,np.load(O/('S%d/%s/predictions/%d.npz'%(f,a,i))) as other:assert np.array_equal(base['ground_truth'],other['ground_truth'])
  perclass['S%d'%f]=[]
  for j,c in enumerate(m['S%d_test_classes'%f]):
   v={a:read('S%d/%s/summary.json'%(f,a))['foreground_IoU_percent'][j] for a in methods};perclass['S%d'%f].append({'class_id':c,**v,**{n+'-'+o:v[n]-v[o] for n,o in comparisons}})
  for a in methods:
   vals=[]
   for r in records[a,f]:
    indices=[m['S%d_test_classes'%f].index(c)+1 for c in r['sampled_classes']];vals.append(float(np.mean(np.array(r['counts']['intersection'])[indices]/(np.array(r['counts']['union'])[indices]+.001))*100))
   scores[a,f]=np.array(vals)
 delta={n+'-'+o:{scope:main[n][scope]-main[o][scope] for scope in ['S0','S1','Avg']} for n,o in comparisons}
 put(Path('aggregate/paired_identity_audit.json'),pairing,True);put(Path('aggregate/main_ablation.json'),{'results':main,'delta_percentage_points':delta,'primary_metric':'global foreground counts per fold, arithmetic fold mean'},True);put(Path('aggregate/per_class_ablation.json'),perclass,True)
 diagnostic={}
 for n,o in comparisons:
  diagnostic[n+'-'+o]={}
  for scope in ['S0','S1','combined']:
   d=scores[n,int(scope[-1])]-scores[o,int(scope[-1])] if scope!='combined' else np.concatenate([scores[n,f]-scores[o,f] for f in [0,1]])
   diagnostic[n+'-'+o][scope]={'improved':int((d>0).sum()),'equal':int((d==0).sum()),'degraded':int((d<0).sum()),'mean_paired_delta_pp':float(d.mean()),'median_paired_delta_pp':float(np.median(d))}
 put(Path('aggregate/paired_episode_analysis.json'),{'role':'secondary diagnostic only','score':'episode-local two foreground class mIoU; union+0.001','results':diagnostic},True)
 status('BOOTSTRAP',resamples=10000,seed=20261010)
 generator=np.random.RandomState(20261010);bootstrap={f:{a:[] for a in methods} for f in [0,1]}
 for f in [0,1]:
  arrays={a:np.array([[r['counts']['intersection'][1:],r['counts']['union'][1:]] for r in records[a,f]],dtype=np.float64) for a in methods}
  for b in range(100):
   idx=generator.randint(0,1500,size=(100,1500))
   for a in methods:
    count=arrays[a][idx].sum(1);bootstrap[f][a].extend((count[:,0,:]/(count[:,1,:]+.001)).mean(1)*100)
 ci={}
 for n,o in comparisons:
  d0=np.array(bootstrap[0][n])-np.array(bootstrap[0][o]);d1=np.array(bootstrap[1][n])-np.array(bootstrap[1][o]);ci[n+'-'+o]={}
  for scope,d in [('S0',d0),('S1',d1),('combined',(d0+d1)/2)]:ci[n+'-'+o][scope]={'estimate_pp':delta[n+'-'+o]['Avg' if scope=='combined' else scope],'CI95_pp':np.percentile(d,[2.5,97.5]).tolist()}
 put(Path('aggregate/paired_bootstrap_CI.json'),{'seed':20261010,'resamples':10000,'method':'percentile paired cluster bootstrap over episodes within fold; aggregate intersection/union and recompute foreground mIoU; combined arithmetic fold mean','results':ci,'not_used_for_method_selection':True},True)
 for a in ['A2','A3']:
  mechanism[a]={}
  for scope in ['S0','S1','Overall']:
   rr=records[a,int(scope[-1])] if scope!='Overall' else records[a,0]+records[a,1];keys=list(rr[0]['diagnostics']);v={k:sum(r['diagnostics'][k] for r in rr) for k in keys}
   v['net']=v['rescue']-v['damage'];v['rescue_damage_ratio']=v['rescue']/max(v['damage'],1);v['coverage']=v.get('selected_count',v.get('changed_predictions'))/v['points'];v['precision_among_changed_points']=v['rescue']/max(v.get('selected_count',v.get('changed_predictions')),1);mechanism[a][scope]=v
 put(Path('aggregate/mechanism_diagnostics.json'),{'posthoc_only':True,'rescue_definition':'previous wrong, new correct','damage_definition':'previous correct, new wrong','results':mechanism},True)
 leakage={'query_gt_used_for_inference':False,'query_gt_used_for_threshold_selection':False,'query_gt_used_for_method_selection':False,'query_gt_used_for_decision':False,'TaylorSeg_forward_labels':'zeros; real query GT passed only to post-hoc counting','A0_capture_exact_prediction_match':True,'semantic_API_inputs':['xyz','rgb','ordered class IDs','GT-free metadata'],'GUSR_API_inputs':list(inspect.signature(frozen_gusr_gate).parameters),'query_gt_leakage_pass':True}
 put(Path('aggregate/leakage_audit.json'),leakage,True)
 put(Path('aggregate/efficiency_raw.json'),{'measurement':'fold wall time includes I/O, diagnostics, official metric recomputation; A3 consumes cached A2 probabilities; incremental rather than full end-to-end A3 cost','folds':{a:{'S%d'%f:{k:read('S%d/%s/summary.json'%(f,a)).get(k) for k in ['elapsed_seconds','peak_gpu_memory_bytes']} for f in [0,1]} for a in methods}},True)
 table='S3DIS 2-way 5-shot; Official-style Fixed Protocol V1; 1500 episodes/fold\nMethod | S0 | S1 | Avg | Δprev(pp) | Δbase(pp)\n'
 for a,prev in [('A0',None),('A2','A0'),('A3','A2')]:
  v=main[a];table+=f"{a} | {v['S0']:.4f} | {v['S1']:.4f} | {v['Avg']:.4f} | "+(f"{v['Avg']-main[prev]['Avg']:+.4f}" if prev else '—')+' | '+(f"{v['Avg']-main['A0']['Avg']:+.4f}" if prev else '—')+'\n'
 (O/'aggregate/paper_2w5s_main_ablation.txt').write_text(table,encoding='utf-8')
 (O/'aggregate/paper_baseline_context.txt').write_text('Paper TaylorSeg: 70.44 / 72.23 / 71.34\nNew fixed A0: 69.94721819889443 / 72.40965963202002 / 71.17843891545724\nAvg gap=-0.16156108454276819 pp\nAll module deltas use new fixed A0, not paper baseline.\n',encoding='utf-8')
 provenance={**EXPECTED,'A2_method_SHA':sha(O/'methods/A2_method_identity.json'),'A3_method_SHA':sha(O/'methods/A3_method_identity.json'),'paired_audit_SHA':sha(O/'aggregate/paired_identity_audit.json'),'leakage_audit_SHA':sha(O/'aggregate/leakage_audit.json')}
 for a in ['A2','A3']:
  for f in [0,1]:provenance['%s_S%d_result_SHA'%(a,f)]=sha(O/('S%d/%s/episode_results.jsonl'%(f,a)))
 put(Path('aggregate/final_ablation_provenance.json'),provenance,True);guard()
 finalize_extra(m,main,delta,mechanism,guard)
 final={'status':'COMPLETED_PAIRED_A2_A3_2W5S_ABLATION','main':main,'delta_pp':delta,'bootstrap':ci,'GUSR':mechanism['A3']['Overall'],'paired_identity_pass':True,'query_gt_leakage_pass':True,'method_tuning':False,'protocol_changed':False}
 put(Path('aggregate/final_paired_ablation_report.json'),final,True);status('COMPLETED_PAIRED_A2_A3_2W5S_ABLATION',results=main)
 print(table+'\n'+json.dumps(final,ensure_ascii=False,indent=2),flush=True)
BASE_CACHE_HASHES={}
def extract_base(m,inventory,guard):
 matched={};timing={};cache_records=[]
 for fold in [0,1]:
  guard();seed();torch.cuda.reset_peak_memory_stats();start=time.time()
  entries=[e for e in inventory if e['fold']==fold]
  dest=O/('paired_A2_A3/base_cache/S%d'%fold);dest.mkdir(parents=True)
  learner=Learner(SimpleNamespace(model='segpn_eval',n_way=2,k_shot=5,pc_npts=2048))
  learner.model=load_model_checkpoint(str(Path(m['checkpoint_identity']['S%d'%fold]['path']).parent));learner.model.cuda();learner.model.eval();model_audit(learner.model)
  learner.model.capture_laplacian_shot_inputs=True
  class Bank(torch.utils.data.Dataset):
   def __len__(self):return len(entries)
   def __getitem__(self,i):assert sha(entries[i]['file'])==entries[i]['sha256'];return read_episode(entries[i]['file'])
  loader=torch.utils.data.DataLoader(Bank(),batch_size=1,shuffle=False,num_workers=0,collate_fn=batch_task_collate)
  for i,(data,classes) in enumerate(loader):
   data[-1]=torch.zeros_like(data[-1])
   with torch.no_grad():base,_=learner.test(cast_cuda(data),sampled_classes=classes)
   bp=base.detach().cpu().numpy()
   with np.load(O/('S%d/A0/predictions/%d.npz'%(fold,i))) as d:
    old=d['prediction'];assert bp.shape==old.shape and bp.dtype==old.dtype and digest_array(bp)==digest_array(old) and np.array_equal(bp,old),('BASE_FORWARD_IDENTITY_FAILURE',fold,i)
   c=learner.model.last_laplacian_shot_cache
   out={'raw_logits':c['raw_logits'].detach().cpu().clone(),'query_features':c['query_features'].detach().cpu().clone(),'xyz':data[2].transpose(1,2)[...,:3].cpu().clone(),'base_prediction':bp,'rng':rng()}
   path=dest/('%d.pt'%i);torch.save(out,path);BASE_CACHE_HASHES[fold,i]=sha(path)
   cache_records.append({'fold':fold,'episode_number':i,'file':str(path),'sha256':BASE_CACHE_HASHES[fold,i],'base_prediction_sha256':digest_array(bp),'shape':list(bp.shape),'dtype':str(bp.dtype),'pointwise_exact_match':True})
   if (i+1)%25==0:status('BASE_FORWARD_IDENTITY_AUDIT',fold=fold,completed=i+1,total=1500,overall_completed=fold*1500+i+1,overall_total=3000,elapsed_seconds=time.time()-start)
  matched['S%d'%fold]=1500;timing['S%d'%fold]={'elapsed_seconds':time.time()-start,'peak_gpu_memory_bytes':int(torch.cuda.max_memory_allocated())}
  del learner;torch.cuda.empty_cache()
 guard()
 put(Path('paired_A2_A3/base_cache_inventory.json'),cache_records,True)
 put(Path('aggregate/base_forward_identity_audit.json'),dict(purpose='intermediate feature extraction for A2/A3',constitutes_new_A0_evaluation=False,frozen_A0_files_modified=False,frozen_A0_summary_modified=False,S0_episode_count=1500,S1_episode_count=1500,total_episode_count=3000,S0_exact_prediction_matches=1500,S1_exact_prediction_matches=1500,total_exact_prediction_matches=3000,pointwise_exact_match=True,prediction_shape_pass=True,prediction_dtype_pass=True,prediction_SHA256_pass=True,checkpoint_identity_pass=True,bank_identity_pass=True,evaluator_identity_pass=True,base_forward_identity_pass=True,timing=timing),True)
 status('BASE_FORWARD_IDENTITY_PASS',exact_matches=3000,total=3000)

def finalize_extra(m,main,delta,mechanism,guard):
 names=['ceiling','floor','wall','beam','column','window','door','table','chair','sofa','bookcase','board','clutter']
 per=read('aggregate/per_class_ablation.json');allclasses=[]
 for f in [0,1]:
  for r in per['S%d'%f]:allclasses.append(dict(r,fold=f,class_name=names[r['class_id']]))
 put(Path('aggregate/per_class_analysis.json'),allclasses,True)
 fold={k:dict(v,both_folds_positive=v['S0']>0 and v['S1']>0) for k,v in delta.items()}
 put(Path('aggregate/fold_consistency.json'),fold,True)
 mech={}
 for scope,v in mechanism['A3'].items():
  v=dict(v);v['total_points']=v['points'];v['precision_among_changed']=v['rescue']/(v['rescue']+v['damage']) if v['rescue']+v['damage'] else None
  mech['combined' if scope=='Overall' else scope]=v
 put(Path('aggregate/GUSR_mechanism_analysis.json'),{'posthoc_only':True,'results':mech,'precision_definition':'rescue / (rescue + damage); changes remaining wrong excluded from denominator'},True)
 leak=read('aggregate/leakage_audit.json');leak['leakage_pass']=leak['query_gt_leakage_pass']
 put(Path('aggregate/query_GT_leakage_audit.json'),leak,True)
 old={a:json.loads((ONE/('aggregate/%s_summary.json'%a)).read_text()) for a in ['A0','A2','A3']}
 cross={'one_shot':{a:old[a]['arithmetic_mean_mIoU'] for a in old},'five_shot':{a:main[a]['Avg'] for a in main},'parameter_selection':False}
 for shot,v in cross.items():
  if isinstance(v,dict):v.update(HGGR_gain_pp=v['A2']-v['A0'],SGSC_gain_pp=v['A3']-v['A2'],Total_gain_pp=v['A3']-v['A0'])
 put(Path('aggregate/cross_shot_summary.json'),cross,True)
 eff=read('aggregate/efficiency_raw.json');eff['base_feature_extraction']=read('aggregate/base_forward_identity_audit.json')['timing'];eff['A2_timing_note']='A2 recorded elapsed is cached-geometry stage only; full A2 includes baseline feature extraction';eff['A3_timing_note']='A3 incremental semantic correction using A2 cached probabilities; full A3 includes full A2 cost'
 put(Path('aggregate/efficiency_2w5s.json'),eff,True)
 guard();prov=read('aggregate/final_ablation_provenance.json')
 prov.update(parameter_tuning=False,method_selection=False,protocol_changed=False,bootstrap_seed=20261010,bootstrap_resamples=10000,A0_formal_evaluation_rerun=False,A0_frozen_artifacts_modified=False,TaylorSeg_forward_for_intermediate_features=True,base_forward_exact_identity=True,base_matched_episodes=3000,one_shot_method_inherited=True)
 for n in ['base_forward_identity_audit','semantic_expert_cross_shot_audit','query_GT_leakage_audit']:prov[n+'_sha256']=sha(O/('aggregate/'+n+'.json'))
 put(Path('aggregate/final_2w5s_A2_A3_provenance.json'),prov,True)

def main():
 status('PREFLIGHT_RUNNING');m,inventory,a0,guard=preflight();status('PREFLIGHT_PASS');extract_base(m,inventory,guard);run(m,inventory,a0,guard)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  status('BASE_FORWARD_IDENTITY_FAILURE' if 'BASE_FORWARD_IDENTITY_FAILURE' in str(e) else 'FAILED',error=str(e))
  put(Path('paired_failure.json'),{'error':type(e).__name__,'message':str(e),'traceback':traceback.format_exc(),'protocol_changed':False,'new_tuning':False});traceback.print_exc();sys.exit(1)
