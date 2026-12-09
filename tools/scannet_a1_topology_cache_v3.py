"""Single-episode FullMutual memoization; no prediction/refinement cache."""
import hashlib
from pathlib import Path
import threading
import numpy as np
from tools.scannet_formal9000_contract_v1 import check, object_sha, sha256

VERSION = 'scannet_a1_episode_topology_cache_v3'
_ACTIVE = None
SOURCE_FILES = ('models/laplacian_full_mutual_normal_plane_topology.py',
                'models/laplacian_normal_plane_geometry_audit.py')


def array_identity(value):
    value = np.asarray(value)
    return dict(dtype=value.dtype.str, shape=list(value.shape),
                sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest())


def cache_key(episode, geometry, config_sha, sources):
    return object_sha(dict(version=VERSION, episode=episode, geometry=geometry,
                           frozen_config_sha256=config_sha, topology_source_sha256=sources))


def topology_sources(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return {name:sha256(root/name) for name in SOURCE_FILES}


def validate_options(args):
    mode = getattr(args, 'a1_topology_cache', 'off')
    check(mode in ('off','episode'), 'Invalid A1 cache mode')
    validation = (args.episodes_per_pair == 1 and
        ((args.fold == 0 and getattr(args,'benchmark_episodes',None) in (None,45)) or
         (getattr(args,'formal_promotion_validation',False) and args.fold in (0,1) and
          getattr(args,'benchmark_episodes',None) in (None,45,180) and
          getattr(args,'execution_backend','serial') == 'parallel' and
          getattr(args,'cpu_workers',1) == 2)) and not getattr(args,'aggregate',None))
    formal = (args.fold in (0,1) and args.episodes_per_pair == 100 and
              getattr(args,'benchmark_episodes',None) is None and
              getattr(args,'execution_backend','serial') == 'parallel' and
              getattr(args,'cpu_workers',1) == 2 and
              getattr(args,'equivalence_receipt',None) is not None and
              not getattr(args,'aggregate',None))
    check(mode == 'off' or validation or formal,
          'Episode cache requires validation protocol or promoted Formal w2 receipt')
    return mode


class EpisodeTopologyCache:
    def __init__(self, episode, query_xyz, config):
        from models import laplacian_full_mutual_normal_plane_topology as full
        from models import laplacian_normal_plane_geometry_audit as normal
        from tools.scannet_hierarchical_formal9000_contract_v1 import FROZEN_SOURCES
        self.full, self.normal = full, normal
        self.root = Path(__file__).resolve().parents[1]
        for name in SOURCE_FILES:
            content = (self.root/name).read_bytes().replace(b'\r\n',b'\n')
            check(hashlib.sha256(content).hexdigest() == FROZEN_SOURCES[name], 'Topology source identity mismatch: '+name)
        check(query_xyz.shape == (2,2048,3) and np.isfinite(query_xyz).all(), 'Invalid episode geometry')
        check(all(k in episode for k in ('file','sha256','sampled_classes','episode_number')), 'Incomplete episode identity')
        self.episode = episode
        self.episode_sha = object_sha(episode)
        self.expected = [array_identity(cloud) for cloud in query_xyz]
        self.config = config
        self.config_sha = object_sha(config)
        self.sources = self.source_snapshot()
        self.constants = self.constant_snapshot()
        check(self.constants == dict(candidate_knn=32,normal_scales=[8,16,32],output_neighbors=8,epsilon=1e-12), 'Frozen topology constants mismatch')
        check(all(config.get(k) == v for k,v in dict(selected_alpha_s=0.0,selected_alpha_g=0.25,selected_beta=0.5,candidate_knn=32,normal_scales=[8,16,32],output_neighbors=8,normal_epsilon=1e-12,graph_scope='per_query_cloud').items()), 'Frozen Geometry config mismatch')
        self.original = full.build_full_mutual_topology
        self.bindings = [(module,name,value) for module in (full,normal) for name,value in vars(module).items()
                         if callable(value) and hasattr(value,'__code__')]
        self.codes = [(value,value.__code__) for _,_,value in self.bindings]
        self.entries = {}
        self.calls = self.hits = self.misses = 0
        self.closed = False
        self.active = False
        self.wrapper = None

    def source_snapshot(self):
        return topology_sources(self.root)

    def constant_snapshot(self):
        return dict(candidate_knn=self.normal.CANDIDATE_K, normal_scales=list(self.normal.AUDIT_SCALES),
                    output_neighbors=self.normal.OUTPUT_NEIGHBORS, epsilon=self.normal.EPSILON)

    def verify(self):
        check(object_sha(self.episode) == self.episode_sha, 'Episode identity mutation')
        check(object_sha(self.config) == self.config_sha, 'Frozen config mutation')
        check(self.source_snapshot() == self.sources and self.constant_snapshot() == self.constants, 'Topology dependency mutation')
        for module,name,value in self.bindings:
            expected = self.wrapper if module is self.full and name == 'build_full_mutual_topology' else value
            check(getattr(module,name) is expected, 'Topology callable mutation: '+name)
        check(all(value.__code__ is code for value,code in self.codes), 'Topology code mutation')

    def build(self, xyz):
        check(self.active and not self.closed and threading.get_ident() == self.owner, 'Cache lifecycle/thread violation')
        self.verify()
        check(self.calls < 4, 'Unexpected extra topology call')
        identity = array_identity(xyz)
        check(identity == self.expected[self.calls % 2], 'Original/adapter geometry byte identity mismatch')
        key = cache_key(self.episode,identity,self.config_sha,self.sources)
        if key not in self.entries:
            result = self.original(xyz)
            self.verify()
            check(array_identity(xyz) == identity, 'Topology mutated geometry input')
            # Immutable bytes, never shared with torch.as_tensor or caller arrays.
            self.entries[key] = tuple((value.dtype.str,value.shape,value.tobytes(order='C')) for value in result)
            self.misses += 1
        else:
            self.hits += 1
        self.calls += 1
        return tuple(np.frombuffer(data,dtype=np.dtype(dtype)).reshape(shape).copy()
                     for dtype,shape,data in self.entries[key])

    def __enter__(self):
        global _ACTIVE
        check(_ACTIVE is None, "Nested episode cache forbidden")
        check(not self.closed and not self.active and self.full.build_full_mutual_topology is self.original,
              'Nested or reused episode cache')
        _ACTIVE = self
        self.active = True
        self.owner = threading.get_ident()
        self.wrapper = self.build
        self.full.build_full_mutual_topology = self.wrapper
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE
        try:
            if exc_type is None:
                self.verify()
                check(self.calls == 4, 'Expected original/adapter x two clouds')
        finally:
            self.full.build_full_mutual_topology = self.original
            self.entries.clear()
            self.active = False
            self.closed = True
            _ACTIVE = None
