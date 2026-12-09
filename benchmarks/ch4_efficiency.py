import os,sys,json,time,hashlib,csv,traceback,importlib.util,inspect,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
P=Path('/data/projects/TaylorSeg-semantic-v1');O=Path('/data/outputs/TaylorSeg/s3dis_official_style_fixed_protocol_v1');F=Path('/data/outputs/GeoSelect_chapter4_finalization_v1')
sys.path.insert(0,str(P));sys.path.insert(0,'/data/tmp');os.chdir(P)
from dataloaders.loader import read_episode,batch_task_collate
from models.seg_learner import Learner
from utils.checkpoint_util import load_model_checkpoint
from utils.cuda_util import cast_cuda
import run_official_paired_a2_a3_v1 as K
def read(p):return json.loads(Path(p).read_text())
def put(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')
def guard():
 for p,h in read(F/'audit/frozen_guards.json').items():assert K.sha(p)==h,('FROZEN_ASSET_CHANGED',p)
def progress(stage,**kw):put(F/'efficiency/status.json',dict(stage=stage,time=time.time(),pid=os.getpid(),**kw));print(stage,kw,flush=True)
def setup(f):
 K.seed();m=read(O/'protocol/protocol_manifest.json');l=Learner(SimpleNamespace(model='segpn_eval',n_way=2,k_shot=1,pc_npts=2048));l.model=load_model_checkpoint(str(Path(m['checkpoint_identity']['S%d'%f]['path']).parent));l.model.cuda().eval();return l
def kernels():
 identity=read(O/'protocol/method_identity_A3.json');selected={Path(e['source_file']).name:e['source_file'] for e in identity['source_files']};isolated={}
 for name in ['laplacian_h_mnp_hierarchical_graph','laplacian_h2_mnp_meso_region','laplacian_h3_geometry_hypergraph','laplacian_h3_incidence_weighted_hypergraph','mmse_phasea']:
  spec=importlib.util.spec_from_file_location('eff_historical_'+name,selected[name+'.py']);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);isolated[name]=module
 for module in isolated.values():
  for key,value in list(vars(module).items()):
   if inspect.isfunction(value):
    origin=value.__module__.split('.')[-1]
    if origin in isolated and origin!=module.__name__:setattr(module,key,getattr(isolated[origin],value.__name__))
 for name,methods in {'laplacian_h_mnp_hierarchical_graph':['build_region_topology','aggregate_region_unary','region_propagation'],'laplacian_h2_mnp_meso_region':['build_meso_topology','h2reg_prediction'],'laplacian_h3_geometry_hypergraph':['h3_geometry_hypergraph_prediction'],'laplacian_h3_incidence_weighted_hypergraph':['incidence_weighted_hypergraph_prediction']}.items():
  for method in methods:setattr(K,method,getattr(isolated[name],method))
 return isolated['mmse_phasea'].MMFSSSemanticExpert
def entries(f):return [e for e in read(O/'protocol/bank_inventory.json') if e['fold']==f]
def warm_ids(f):
 measured={e['episode_number'] for e in read(F/'efficiency/benchmark_selection.json')['episodes'] if e['fold']==f}
 return [i for i in range(1500) if i not in measured][:10]
def actual_external_parameters(expert):
 if expert is None:return 0,0,0,{}
 registered={id(p):p for p in expert.model.parameters()};found=dict(registered);seen=set();graphs=[];assets={}
 for name,module in expert.model.named_modules():
  for key,value in vars(module).items():
   if torch.is_tensor(value) and value.grad_fn is not None:
    graphs.append(value.grad_fn);assets[name+'.'+key]={'shape':list(value.shape),'requires_grad':value.requires_grad,'autograd_graph_retained':True}
 while graphs:
  node=graphs.pop()
  if node in seen:continue
  seen.add(node)
  v=getattr(node,'variable',None)
  if v is not None and isinstance(v,torch.nn.Parameter):found[id(v)]=v
  for child,_ in getattr(node,'next_functions',()):
   if child is not None:graphs.append(child)
 total=sum(v.numel() for v in found.values());ordinary=sum(v.numel() for v in registered.values())
 return total,ordinary,total-ordinary,assets
def prepare():
 guard();assert read(F/'audit/status.json')['stage']=='ASSET_AND_QUALITATIVE_EXPORT_COMPLETE'
 rngdir=F/'efficiency/rng';rngdir.mkdir(exist_ok=True)
 for f in [0,1]:
  l=setup(f);l.model.capture_laplacian_shot_inputs=True;ee=entries(f)
  selected={e['episode_number'] for e in read(F/'efficiency/benchmark_selection.json')['episodes'] if e['fold']==f}|set(warm_ids(f))
  class Bank(torch.utils.data.Dataset):
   def __len__(self):return len(ee)
   def __getitem__(self,i):return read_episode(ee[i]['file'])
  loader=torch.utils.data.DataLoader(Bank(),batch_size=1,shuffle=False,num_workers=0,collate_fn=batch_task_collate)
  for i,(data,classes) in enumerate(loader):
   data[-1]=torch.zeros_like(data[-1]);state=K.rng()
   with torch.no_grad():pred,_=l.test(cast_cuda(data),sampled_classes=classes)
   with np.load(O/('S%d/A0/predictions/%d.npz'%(f,i))) as d:assert np.array_equal(pred.cpu().numpy(),d['prediction']),('BASE_FORWARD_IDENTITY_FAILURE',f,i)
   if i in selected:torch.save(state,rngdir/('S%d_%d.pt'%(f,i)))
   if (i+1)%100==0:progress('RNG_TRAJECTORY_IDENTITY',fold=f,completed=i+1,total=1500)
  del l;torch.cuda.empty_cache()
 guard();put(F/'efficiency/base_forward_audit.json',{'exact_matched_episodes':3000,'A0_formal_evaluation_rerun':False,'frozen_A0_modified':False,'purpose':'recover only native RNG trajectories for timed exact replay; no logits/features/probabilities supplied to measurement','passed':True})
def run(strategy,f):
 guard();Expert=kernels();l=setup(f);l.model.capture_laplacian_shot_inputs=(strategy!='Native')
 expert=None
 if strategy=='GeoSelect':
  runtime=Path('/data/tmp/s3dis_official_paired_semantic_runtime_v1')
  expert=Expert.from_checkpoint(runtime,runtime/'config/s3dis_COSeg_fs.yaml',K.MCK[f],2,1,1,f)
  expert_state=K.rng()
 native_total=sum(p.numel() for p in l.model.parameters());native_trainable=sum(p.numel() for p in l.model.parameters() if p.requires_grad)
 external,registered,retained,assets=actual_external_parameters(expert)
 put(F/('efficiency/params_%s_S%d.json'%(strategy,f)),{'native_trainable_capacity':native_trainable,'additional_trainable':0,'frozen_external_loaded':external,'total_loaded_parameters':native_total+external,'semantic_registered_parameters':registered,'unregistered_retained_CLIP_parameters':retained,'text_assets_autograd_retention':assets,'all_models_eval':True,'training_performed':False,'semantic_named_modules':[name for name,_ in expert.model.named_children()] if expert else [],'semantic_registered_buffers_numel':sum(p.numel() for p in expert.model.buffers()) if expert else 0})
 ee=entries(f);selection=[e['episode_number'] for e in read(F/'efficiency/benchmark_selection.json')['episodes'] if e['fold']==f]
 logs=[]
 def infer(i):
  sample=read_episode(ee[i]['file']);data,classes=batch_task_collate([sample]);data[-1]=torch.zeros_like(data[-1]);q=sample[2]
  K.restore(torch.load(F/('efficiency/rng/S%d_%d.pt'%(f,i))));torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
  with torch.no_grad():
   base,_=l.test(cast_cuda(data),sampled_classes=classes);result=base.cpu().numpy();outputs={'A0':result}
   if strategy!='Native':
    cache=l.model.last_laplacian_shot_cache;raw=cache['raw_logits'];xyz=data[2].transpose(1,2)[...,:3].to(raw.device)
    prob=K.geometry(raw,cache['query_features'],xyz);g=prob.argmax(2).cpu().numpy();outputs['A2']=g;result=g
   if expert:
    K.restore(expert_state);query=torch.from_numpy(q);meta={'episode_id':'S%d/%d'%(f,i),'fold':f,'class_ids':classes.tolist(),'cell_id':'S%d_classes_%s'%(f,'-'.join(map(str,classes))),'support_query_identity':K.tensor_fingerprint(query)}
    sl,_=expert(query[...,:3],query[...,3:6],classes.tolist(),meta);sl=sl.detach().cpu().numpy();gp=prob.detach().cpu().numpy();s=sl.argmax(1);gate,_=K.frozen_gusr_gate(g.reshape(-1),s,gp.reshape(-1,3),sl);result=K.apply_frozen_gusr(g.reshape(-1),s,gate).reshape(2,2048);outputs['A3']=result
  torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000;allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
  for a,pred in outputs.items():
   with np.load(O/('S%d/%s/predictions/%d.npz'%(f,a,i))) as d:
    assert pred.shape==d['prediction'].shape and pred.dtype==d['prediction'].dtype and np.array_equal(pred,d['prediction']),('PREDICTION_IDENTITY_FAILURE',strategy,f,i,a)
  return dict(episode_id='S%d/%d'%(f,i),fold=f,strategy=strategy,latency_ms=elapsed,peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,exact_identity=True)
 for i in warm_ids(f):infer(i)
 for repeat in range(3):
  for pos,i in enumerate(selection):
   row=infer(i);row['repeat']=repeat;logs.append(row)
   if (pos+1)%10==0:progress('BENCHMARK_RUNNING',strategy=strategy,fold=f,repeat=repeat+1,completed=pos+1,total=100)
  with (F/('efficiency/raw_%s_S%d.csv'%(strategy,f))).open('w') as out:
   w=csv.DictWriter(out,fieldnames=list(logs[0]));w.writeheader();w.writerows(logs)
 guard();progress('STRATEGY_FOLD_COMPLETE',strategy=strategy,fold=f,measurements=len(logs))
def finalize():
 rows=[];summary=[]
 for strategy in ['Native','Geometry','GeoSelect']:
  sr=[]
  for f in [0,1]:
   with (F/('efficiency/raw_%s_S%d.csv'%(strategy,f))).open() as src:sr.extend(csv.DictReader(src))
  assert len(sr)==600;rows.extend(sr);v=np.array([float(e['latency_ms']) for e in sr]);p=read(F/('efficiency/params_%s_S0.json'%strategy))
  summary.append(dict(strategy=strategy,unique_episodes=200,repeat_runs=3,measurements=600,mean_ms=float(v.mean()),std_ms=float(v.std(ddof=1)),median_ms=float(np.median(v)),p25_ms=float(np.percentile(v,25)),p75_ms=float(np.percentile(v,75)),min_ms=float(v.min()),max_ms=float(v.max()),peak_allocated_GB=max(int(e['peak_allocated_bytes']) for e in sr)/1e9,peak_reserved_GB=max(int(e['peak_reserved_bytes']) for e in sr)/1e9,**p))
 for name in ['efficiency_raw.csv','per_episode_latency.csv']:
  with (F/'efficiency'/name).open('w') as out:w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 put(F/'efficiency/summary.json',summary)
 with (F/'efficiency/efficiency_summary.csv').open('w') as out:
  w=csv.DictWriter(out,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 (F/'efficiency/EFFICIENCY_METHOD.txt').write_text('S3DIS 2-way 1-shot, same RTX4090/Python3.8/PyTorch1.13.1 CUDA11.7, 200 evenly spaced canonical episodes (100/fold), 3 repeats, batch1, 10 extra warmup episodes per fold/strategy. Separate process per strategy/fold. Inputs loaded/collated on CPU before timer; all H2D/native/capture (for geometry)/graph construction/HGGR/semantic/selection/D2H final hard labels timed with CUDA synchronization. Model loading and disk IO excluded. No cached native logits or A2 probabilities used. RNG-only trajectories reused for exact frozen replay. Text features are the frozen deployment-time precomputed class-text asset used by the official expert, not recomputed CLIP text forward per episode. All live expert parameters and registered buffers are reported; peak allocated/reserved includes resident models. Parameters denote native trainable capacity, additional correction capacity=0, and actual loaded frozen expert. inference-only eval/no-grad throughout.',encoding='utf8')
 (F/'efficiency/EFFICIENCY_VERIFICATION.txt').write_text('PASS: 3000 native trajectory matches; all measured Native/A2/A3 outputs exact shape/dtype/hard-label equality to formal archives. All frozen guards unchanged.',encoding='utf8')
 (F/'final/TABLE5_EFFICIENCY.txt').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
 guard();progress('EFFICIENCY_COMPLETE',episodes=200,repeat_runs=3,measurements=1800)
def main():
 if len(sys.argv)>1:run(sys.argv[1],int(sys.argv[2]));return
 prepare()
 for strategy in ['Native','Geometry','GeoSelect']:
  for f in [0,1]:
   subprocess.check_call([sys.executable,__file__,strategy,str(f)])
 finalize()
if __name__=='__main__':
 try:main()
 except Exception as e:
  put(F/'efficiency/FAIL_CLOSED.json',{'stage':'EFFICIENCY','reason':str(e),'traceback':traceback.format_exc(),'affected_strategy':sys.argv[1:] or 'preparation','next_safe_action':'inspect identity or implementation problem; do not publish affected numbers'});raise
