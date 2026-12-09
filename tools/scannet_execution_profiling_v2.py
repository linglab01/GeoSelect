"""Opt-in observational probes. Never rewrite/wrap frozen algorithm functions."""
import ast
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import sys
import time

VERSION = 'scannet_execution_profiling_v2'
NORMAL = 'laplacian_normal_plane_geometry_audit.py'
H1 = 'laplacian_h_mnp_hierarchical_graph.py'
H2 = 'laplacian_h2_mnp_meso_region.py'
H3 = 'laplacian_h3_geometry_hypergraph.py'
ISYM = 'laplacian_h3_incidence_weighted_hypergraph.py'
REQUIRED = (
    'A1.model_forward', 'A1.feature_logit_preparation',
    'A1.normal_estimation_k8', 'A1.normal_estimation_k16', 'A1.normal_estimation_k32',
    'A1.normal_shared_preparation', 'A1.candidate_knn_construction',
    'A1.fullmutual_topology_construction', 'A1.geometry_scoring',
    'A1.propagation_refinement', 'A1.cpu_gpu_transfer', 'A1.tensor_numpy_conversion',
    'counts_metric', 'h5_loading', 'A2.hmnp_topology', 'A2.hmnp_propagation',
    'A2.h2reg_topology', 'A2.h2reg_refinement', 'A2.hgplane_construction',
    'A2.isym_incidence', 'A2.final_refinement',
)


def validate_request(args):
    if getattr(args, 'profile_stages', False):
        if (args.fold != 0 or args.episodes_per_pair != 1 or
                getattr(args, 'benchmark_episodes', None) not in (None, 45) or
                getattr(args, 'aggregate', None)):
            raise ValueError('Stage profiling is restricted to one S0 / 45-episode run')


class StageProfiler:
    def __init__(self, torch=None, clock=time.perf_counter, cuda_sync=True):
        self.cuda_sync = cuda_sync
        self.torch = torch
        self.clock = clock
        self.totals = defaultdict(float)
        self.calls = defaultdict(int)
        self.details = defaultdict(float)
        self.frames = {}
        self.c_frames = {}
        self.cache = {}
        self.passes = []
        self.wall_seconds = 0.0
        self.active = False
        source = Path(__file__).resolve().parents[1] / 'models' / NORMAL
        tree = ast.parse(source.read_text('utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'multiscale_local_geometry')
        loop = next(n for n in function.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'scale')
        self.normal_loop = loop.lineno
        self.normal_body = loop.body[0].lineno

    def sync(self):
        if self.torch is not None and self.cuda_sync:
            self.torch.cuda.synchronize()

    def add(self, key, seconds):
        self.totals[key] += seconds
        self.calls[key] += 1
        if self.passes and key.startswith('A1.'):
            self.details[self.passes[-1] + '/' + key] += seconds

    @contextmanager
    def scope(self, key, gpu=False):
        if gpu: self.sync()
        started = self.clock()
        try:
            yield
        finally:
            if gpu: self.sync()
            self.add(key, self.clock() - started)

    def classify(self, frame):
        code = frame.f_code
        if code not in self.cache:
            self.cache[code] = (Path(code.co_filename).name, code.co_name)
        file, name = self.cache[code]
        parent = frame.f_back.f_code.co_name if frame.f_back else ''
        if file == NORMAL:
            if name == 'deterministic_knn32': return 'A1.candidate_knn_construction', False
            if name in ('normal_stability', 'edge_geometry'): return 'A1.geometry_scoring', False
            if name == 'mutual_np8': return 'A1.fullmutual_selection', False
        if file == 'laplacian_full_mutual_normal_plane_topology.py':
            if name == 'build_full_mutual_topology': return 'A1.fullmutual_topology_construction', False
            if name == 'formal_geometry_distances': return 'A1.formal_geometry_distances', False
        if file == 'laplacian_shot_multiscale_dual_graph.py':
            if name == 'dual': return 'A1.propagation_refinement', True
            if name == 'build_exclusive_rank8': return 'A1.exclusive_rank8_construction', True
        if file == H1:
            if name == 'build_region_topology': return 'A2.hmnp_topology', False
            if name in ('aggregate_region_unary', 'region_propagation') and parent == 'refine_cloud':
                return 'A2.hmnp_propagation', True
        if file == H2:
            if name == 'build_meso_topology': return 'A2.h2reg_topology', False
            if name == 'h2reg_prediction': return 'A2.h2reg_refinement', True
            if parent == 'incidence_weighted_hypergraph_prediction' and name in ('aggregate_meso_probability', 'hierarchical_residual'):
                return 'A2.final_refinement', True
        construction = ('estimate_point_normals_frozen', 'aggregate_meso_orientation_and_centroid',
                        'canonical_meso_adjacency', 'build_plane_hyperedges', 'canonicalize_hyperedges')
        if file == H3:
            if name in construction and parent == 'h3_geometry_hypergraph_prediction':
                return 'A2.hgplane_construction', True
            if name in construction and parent == 'incidence_weighted_hypergraph_prediction':
                return 'A2.isym_incidence', True
            if name == 'normalized_incidence_propagation': return 'A2.hgplane_propagation', True
            if name == 'h3_geometry_hypergraph_prediction': return 'A2.hgplane_total', True
        if file == ISYM:
            if name in ('compute_incidence_geometry_errors', 'compute_incidence_reliability'):
                return 'A2.isym_incidence', True
            if name == 'symmetric_incidence_propagation': return 'A2.final_refinement', True
            if name == 'incidence_weighted_hypergraph_prediction': return 'A2.isym_total', True
        if file == 'scannet_formal9000_contract_v1.py' and name in ('counts', 'metric'):
            return 'counts_metric', False
        if file == 'run_scannet_geometry_formal9000_v1.py' and name == 'geometry':
            return 'A1.original_total', True
        if file == 'run_scannet_hierarchical_formal9000_v1.py' and name == 'geometry_inputs':
            return 'A1.adapter_total', True
        return None

    def profile(self, frame, event, arg):
        fid = id(frame)
        if event == 'call':
            match = self.classify(frame)
            if match:
                key, gpu = match
                if key in ('A1.original_total', 'A1.adapter_total'): self.passes.append(key)
                if gpu: self.sync()
                self.frames[fid] = (key, gpu, self.clock())
        elif event == 'return' and fid in self.frames:
            key, gpu, started = self.frames.pop(fid)
            if gpu: self.sync()
            self.add(key, self.clock() - started)
            if key in ('A1.original_total', 'A1.adapter_total'): self.passes.pop()
        elif event == 'c_call' and self.torch is not None:
            name = getattr(arg, '__name__', '')
            owner = getattr(arg, '__self__', None)
            tensor = isinstance(owner, self.torch.Tensor)
            prefix = 'A1.' if self.passes else 'runtime.'
            key = None
            if tensor and name in ('cpu', 'cuda', 'to'):
                key = prefix + 'cpu_gpu_transfer'
            elif (tensor and name == 'numpy') or (name in ('from_numpy', 'as_tensor') and getattr(arg, '__module__', '') == 'torch'):
                key = prefix + 'tensor_numpy_conversion'
            if key:
                gpu = key.endswith('cpu_gpu_transfer')
                if gpu: self.sync()
                self.c_frames[fid] = (key, gpu, self.clock())
        elif event in ('c_return', 'c_exception') and fid in self.c_frames:
            key, gpu, started = self.c_frames.pop(fid)
            if gpu: self.sync()
            self.add(key, self.clock() - started)

    def trace(self, frame, event, arg):
        if event != 'call' or frame.f_code.co_name != 'multiscale_local_geometry' or Path(frame.f_code.co_filename).name != NORMAL:
            return None
        state = ['A1.normal_shared_preparation', self.clock()]
        def local(current, kind, unused):
            if kind == 'line' and current.f_lineno in (self.normal_loop, self.normal_body):
                if current.f_lineno == self.normal_loop:
                    if state[0]: self.add(state[0], self.clock() - state[1])
                    state[:] = [None, self.clock()]
                else:
                    state[:] = ['A1.normal_estimation_k%d' % current.f_locals['scale'], self.clock()]
            elif kind == 'return':
                if state[0]: self.add(state[0], self.clock() - state[1])
            return local
        return local

    def __enter__(self):
        if self.active or sys.getprofile() is not None or sys.gettrace() is not None:
            raise RuntimeError('Profiling requires no existing Python profiler/debugger')
        self.active = True
        self.started = self.clock()
        sys.settrace(self.trace)
        sys.setprofile(self.profile)
        return self

    def __exit__(self, *exc):
        sys.setprofile(None)
        sys.settrace(None)
        self.wall_seconds += self.clock() - self.started
        self.active = False
        self.frames.clear(); self.c_frames.clear(); self.passes.clear()

    def merge_worker(self, totals):
        for key, value in totals.items():
            self.totals[key] += value

    def summary(self, episodes, backend):
        if episodes != 45: raise ValueError('Expected exactly 45 episodes')
        def rows(values):
            return {key: dict(total_seconds=value, mean_ms_per_episode=1000*value/episodes,
                              percentage_of_wall=100*value/self.wall_seconds if self.wall_seconds else 0.0)
                    for key, value in sorted(values.items())}
        totals = dict.fromkeys(REQUIRED, 0.0); totals.update(self.totals)
        return dict(version=VERSION, episodes=episodes, fold=0, execution_backend=backend,
                    wall_seconds=self.wall_seconds, stages=rows(totals), a1_pass_breakdown=rows(self.details),
                    algorithm_changed=False, timing_only=True,
                    wall_scope='parent episode pipeline including worker startup/join plus canonical summary metric calculation; excludes asset audits/model load/report writes',
                    timing_scope='inclusive probes; nested stages and worker service overlap, percentages MUST NOT be summed; worker time is summed process service',
                    synchronization='CUDA synchronize at GPU stage and tensor transfer API boundaries; instrumented wall includes probe/synchronization overhead, not a speed benchmark',
                    transfer_scope='cpu/cuda/to API duration including no-op and dtype-only calls; not a byte-copy-only measurement',
                    conversion_scope='Tensor.numpy, torch.from_numpy/as_tensor API duration; zero-copy conversions included',
                    a1_scope='both original geometry and probability adapter executed unchanged; per-pass breakdown provided',
                    construction_scope='HGPLANE/ISYM construction sums direct geometry helper calls; final_refinement sums ISYM meso aggregation, symmetric propagation and residual (including diagnostic aggregation)',
                    zero_scope='zero means no observed invocation or below clock resolution; never an inferred GPU measurement')


def profiled_topology_worker(payload):
    # Same worker function, payload, numerical operations, and thread/device initializer.
    from tools.scannet_parallel_execution_v1 import topology_worker
    import torch
    profiler = StageProfiler(torch, cuda_sync=False)
    with profiler:
        result, stats = topology_worker(payload)
    stats['stage_profile_seconds'] = dict(profiler.totals)
    return result, stats
