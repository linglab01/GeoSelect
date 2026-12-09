"""Bounded ordered CPU-topology process backend. Canonical GPU math stays in parent."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import time

VERSION='scannet_cpu_topology_parallel_v1'
THREAD_LIMITS={name:'1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}


def execution_sources():
    from tools.scannet_formal9000_contract_v1 import sha256
    root=Path(__file__).resolve().parents[1]
    return {name:sha256(root/name) for name in (
        'tools/scannet_parallel_execution_v1.py','tools/run_scannet_hierarchical_formal9000_v1.py',
        'tools/verify_scannet_parallel_equivalence_v1.py','tools/benchmark_scannet_parallel_execution_v1.py',
        'tools/scannet_execution_profiling_v2.py','tools/scannet_a1_topology_cache_v3.py',
        'tools/benchmark_scannet_a1_topology_cache_v3.py',
        'tools/scannet_cache_w2_formal_promotion_v1.py',
        'tools/verify_scannet_cache_w2_formal_promotion_v1.py')}


def worker_init():
    os.environ.update(THREAD_LIMITS)
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():raise RuntimeError('CPU worker has a CUDA context')


@contextmanager
def child_environment():
    # spawn imports __main__ before initializer: set limits before creating children.
    desired=dict(THREAD_LIMITS,CUDA_VISIBLE_DEVICES='-1')
    previous={key:os.environ.get(key) for key in desired}
    os.environ.update(desired)
    try:yield
    finally:
        for key,value in previous.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def peak_rss_bytes():
    if sys.platform=='win32':
        import ctypes
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in (
                'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
                'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        memory=Memory();memory.cb=ctypes.sizeof(memory)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi=ctypes.WinDLL('psapi',use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(memory),memory.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(memory.PeakWorkingSetSize)
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=='darwin' else value*1024)


def topology_worker(payload):
    """Inputs and outputs are private NumPy copies serialized as bytes; no GPU/model."""
    from tools.run_scannet_hierarchical_formal9000_v1 import region_structures
    import torch
    if torch.cuda.is_initialized():raise RuntimeError('Worker must remain CPU-only')
    started=time.perf_counter();inputs=pickle.loads(payload);serialization=time.perf_counter()-started
    started=time.perf_counter()
    clouds=[]
    for neighbors,distances in inputs:
        micro,meso=region_structures(torch.from_numpy(neighbors),torch.from_numpy(distances))
        clouds.append(tuple({key:value.numpy() if torch.is_tensor(value) else value for key,value in structure.items()}
                            for structure in (micro,meso)))
    cpu_seconds=time.perf_counter()-started
    started=time.perf_counter();result=pickle.dumps(clouds,protocol=4);serialization+=time.perf_counter()-started
    return result,dict(hierarchical_cpu_seconds=cpu_seconds,serialization_seconds=serialization,
                       pid=os.getpid(),peak_rss_bytes=peak_rss_bytes())


class EpisodeFailure(RuntimeError):
    def __init__(self,number,error):
        self.episode_number=number
        super().__init__('episode_number=%d: %s'%(number,error))


class OrderedPool:
    """Consume (number, CPU-input, parent-context), retaining at most max_inflight."""
    def __init__(self,workers,max_inflight,worker=topology_worker,initializer=worker_init):
        if workers not in (1,2,4,8) or max_inflight<1:raise ValueError('Invalid workers/max_inflight')
        self.workers=workers;self.max_inflight=max_inflight;self.worker=worker;self.initializer=initializer
        self.max_pending=0;self.queue_wait_seconds=0.;self.serialization_seconds=0.
        self.hierarchical_cpu_seconds=0.;self.worker_peaks={}
        self.stage_profile_seconds={}

    def map(self,jobs):
        pending=deque();iterator=iter(jobs);exhausted=False;next_number=0
        with child_environment():
            executor=ProcessPoolExecutor(max_workers=self.workers,mp_context=multiprocessing.get_context('spawn'),initializer=self.initializer)
            try:
                while pending or not exhausted:
                    while not exhausted and len(pending)<self.max_inflight:
                        try:number,cpu_input,context=next(iterator)
                        except StopIteration:exhausted=True;break
                        if number!=next_number:raise EpisodeFailure(number,'Producer order is not contiguous')
                        next_number+=1
                        started=time.perf_counter();payload=pickle.dumps(cpu_input,protocol=4)
                        self.serialization_seconds+=time.perf_counter()-started
                        pending.append((number,executor.submit(self.worker,payload),context))
                        self.max_pending=max(self.max_pending,len(pending))
                    if not pending:break
                    number,future,context=pending.popleft();started=time.perf_counter()
                    try:payload,stats=future.result()
                    except Exception as error:raise EpisodeFailure(number,error) from error
                    self.queue_wait_seconds+=time.perf_counter()-started
                    started=time.perf_counter();result=pickle.loads(payload)
                    self.serialization_seconds+=time.perf_counter()-started+stats['serialization_seconds']
                    self.hierarchical_cpu_seconds+=stats['hierarchical_cpu_seconds']
                    for key,value in stats.get('stage_profile_seconds',{}).items():
                        self.stage_profile_seconds[key]=self.stage_profile_seconds.get(key,0.)+value
                    self.worker_peaks[stats['pid']]=max(self.worker_peaks.get(stats['pid'],0),stats['peak_rss_bytes'])
                    yield number,context,result
                    del context,result,payload,future
            finally:
                for _,future,_ in pending:future.cancel()
                iterator.close() if hasattr(iterator,'close') else None
                executor.shutdown(wait=True)


def prepare_topology(graph):
    return [(graph['geometry_neighbor_rank8'][cloud].cpu().numpy().copy(),
             graph['geometry_neighbor_distance_rank8'][cloud].cpu().numpy().copy()) for cloud in range(2)]


def finish_hierarchical(probability,graph,xyz,structures):
    import numpy as np
    import torch
    from tools.run_scannet_hierarchical_formal9000_v1 import refine_cloud
    from tools.scannet_formal9000_contract_v1 import check
    check(tuple(probability.shape)==(2,2048,3) and tuple(xyz.shape)==(2,2048,3)
          and bool(probability.isfinite().all()) and bool(xyz.isfinite().all()),'A2 local shape/finite contract')
    predictions=[]
    for cloud,(micro,meso) in enumerate(structures):
        converted=[{key:torch.from_numpy(value).cpu().contiguous() if isinstance(value,np.ndarray) else value
                    for key,value in structure.items()} for structure in (micro,meso)]
        result=refine_cloud(probability[cloud],xyz[cloud],graph['geometry_neighbor_rank8'][cloud].to(probability.device),*converted)
        predictions.append(result.argmax(1))
    return torch.stack(predictions)


def options(args):
    backend=getattr(args,'execution_backend','serial');workers=getattr(args,'cpu_workers',1)
    if backend not in ('serial','parallel') or workers not in (1,2,4,8):raise ValueError('Invalid execution settings')
    if backend=='serial' and workers!=1:raise ValueError('serial requires --cpu-workers 1')
    inflight=getattr(args,'max_inflight',None) or 2*workers
    if getattr(args,'max_inflight',None) is not None and args.max_inflight<1:raise ValueError('max-inflight must be positive')
    return backend,workers,inflight


def protect_output(output,protected):
    output=Path(output).resolve()
    for source in protected:
        source=Path(source).resolve()
        for target in (output,output.with_name(output.name+'.staging')):
            if target==source or source in target.parents or target in source.parents:
                raise RuntimeError('Execution output overlaps immutable asset: '+str(source))


def runtime_identity(torch,device):
    import platform
    import numpy as np
    return dict(numpy=np.__version__,platform=platform.platform(),machine=platform.machine(),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_tf32=torch.backends.cudnn.allow_tf32,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device),capability=list(torch.cuda.get_device_capability(device)),
                torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def failure(staging,number,error):
    path=Path(staging)
    if path.is_dir():
        value=dict(status='failed',failing_episode_number=getattr(error,'episode_number',number),error=str(error))
        (path/'execution_failure.json').write_text(json.dumps(value,indent=2),encoding='utf-8')


@contextmanager
def serial_topology_timer(timings,canonical_hierarchical,enabled=True):
    """Time the original CPU builder calls without changing canonical hierarchical()."""
    if not enabled:
        yield
        return
    namespace=canonical_hierarchical.__globals__
    original=namespace['region_structures']
    def timed(*args,**kwargs):
        started=time.perf_counter()
        try:return original(*args,**kwargs)
        finally:timings['hierarchical_cpu_seconds']+=time.perf_counter()-started
    namespace['region_structures']=timed
    try:yield
    finally:namespace['region_structures']=original
