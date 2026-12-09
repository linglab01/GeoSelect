"""Read-only Frozen ISYM geometry expert for MMSE Phase-A V2.

Graph mathematics is not implemented here.  The tensor flow and calls are the
frozen source of truth from
``tools/run_laplacian_h3_incidence_weighted_hypergraph_confirmatory.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from models.mmse_phasea import complementarity_counts, episode_miou


PROBE_WITHIN_PAIR = frozenset((0, 5, 10, 15, 20, 25, 30, 35, 40, 45))
GRAPH_ALIGNMENT_ERROR = "GRAPH_EPISODE_ALIGNMENT_NOT_PROVEN"


def canonicalize_isym_probability(probability, num_clouds, points_per_cloud, n_way):
    shape = tuple(probability.shape)
    expected = (num_clouds, points_per_cloud, n_way + 1)
    if shape != expected:
        raise ValueError("ISYM probability must be %r; got %r" % (expected, shape))
    result = probability.reshape(-1, n_way + 1)
    finite = np.isfinite(result.detach().cpu().numpy() if hasattr(result, "detach") else result)
    if not bool(finite.all()):
        raise ValueError("ISYM probability contains NaN or Inf")
    return result


def validate_graph_episode_identity(record, live_xyz, live_labels, live_raw_prediction,
                                    ordered_class_ids, fold, bank_seed):
    """Prove live/cache identity; episode index alone is never sufficient."""
    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

    failures = []
    checks = (
        ("fold", int(record.get("cvfold", -1)) == int(fold)),
        ("bank_seed", int(record.get("bank_seed", -1)) == int(bank_seed)),
        ("ordered classes", np.array_equal(array(record.get("sampled_classes")),
                                            np.asarray(ordered_class_ids))),
        ("query xyz", np.array_equal(array(record.get("query_xyz_raw")), array(live_xyz))),
        ("ground truth", np.array_equal(array(record.get("query_y")), array(live_labels))),
    )
    failures.extend(name for name, passed in checks if not passed)
    if "raw_logits" not in record:
        failures.append("raw logits missing")
    else:
        cached_raw = array(record["raw_logits"]).argmax(axis=2)
        if not np.array_equal(cached_raw, array(live_raw_prediction)):
            failures.append("native raw prediction")
    required_metadata = ("episode_index", "episode_seed", "class_pair_id",
                         "class_pair_index", "episode_index_within_pair", "batch_sha256_v3")
    failures.extend(name for name in required_metadata if name not in record)
    if failures:
        raise RuntimeError("%s: %s" % (GRAPH_ALIGNMENT_ERROR, ", ".join(failures)))


def triple_expert_counts(ground_truth, raw, geometry, semantic):
    y, a, g, s = [np.asarray(value).reshape(-1) for value in
                  (ground_truth, raw, geometry, semantic)]
    if not (y.shape == a.shape == g.shape == s.shape):
        raise ValueError("triple-expert labels must have identical shapes")
    ar, gr, sr = a == y, g == y, s == y
    return {
        "num_points": int(y.size),
        "A_wrong_G_wrong_S_right": int((~ar & ~gr & sr).sum()),
        "A_wrong_G_right_S_wrong": int((~ar & gr & ~sr).sum()),
        "A_wrong_G_right_S_right": int((~ar & gr & sr).sum()),
        "A_right_G_wrong_S_right": int((ar & ~gr & sr).sum()),
        "G_wrong_S_right": int((~gr & sr).sum()),
        "G_right_S_wrong": int((gr & ~sr).sum()),
    }


class FrozenISYMGeometryExpert:
    """Load one validated development bank and replay frozen ISYM read-only."""

    def __init__(self, cache, parent_graph, full_mutual, h_mnp, h2_meso,
                 frozen_multiscale_config, fold, bank_seed, device="cuda"):
        from tools.laplacian_h_mnp_io import load_bank_v2, load_frozen_multiscale, snapshot
        self.paths = {name: Path(value).resolve() for name, value in {
            "cache": cache, "parent_graph_sidecar": parent_graph,
            "full_mutual_sidecar": full_mutual, "h_mnp_region_sidecar": h_mnp,
            "h2_meso_sidecar": h2_meso,
            "frozen_multiscale_config": frozen_multiscale_config}.items()}
        self.fold, self.bank_seed, self.device = int(fold), int(bank_seed), device
        load_frozen_multiscale(self.paths["frozen_multiscale_config"])
        self.bank = load_bank_v2(self.paths["cache"], self.paths["parent_graph_sidecar"],
                                 self.fold, self.bank_seed)
        self.before = {str(path): snapshot(path) for path in self.paths.values()}
        sidecar_manifests = {}
        for name in ("full_mutual_sidecar", "h_mnp_region_sidecar", "h2_meso_sidecar"):
            manifest = json.loads((self.paths[name] / "manifest.json").read_text("utf-8"))
            if (manifest.get("evaluation_role") != "development"
                    or manifest.get("cvfold") != self.fold
                    or manifest.get("bank_seed") != self.bank_seed
                    or manifest.get("episode_count") != 750):
                raise RuntimeError("development graph manifest mismatch: %s" % name)
            sidecar_manifests[name] = manifest.get("manifest_sha256")
        self.provenance = {
            "fold": self.fold, "bank_seed": self.bank_seed, "graph_candidate": "ISYM",
            "paths": {key: str(value) for key, value in self.paths.items()},
            "cache_manifest_sha256": self.bank["manifest"]["manifest_sha256"],
            "parent_graph_manifest_sha256": self.bank["graph_manifest"]["manifest_sha256"],
            "sidecar_manifest_sha256": sidecar_manifests,
        }

    @property
    def probe_episode_indices(self):
        return [int(record["episode_index"]) for record in self.bank["records"]
                if int(record["episode_index_within_pair"]) in PROBE_WITHIN_PAIR]

    def _load_sidecars(self, index, record, parent):
        from tools.laplacian_h_mnp_io import torch_load
        values = [torch_load(self.paths[name] / ("episode_%06d.pt" % index))
                  for name in ("full_mutual_sidecar", "h_mnp_region_sidecar", "h2_meso_sidecar")]
        for value in values:
            for key, expected in (("cvfold", self.fold), ("bank_seed", self.bank_seed),
                                  ("episode_index", int(record["episode_index"]))):
                if key in value and value[key] != expected:
                    raise RuntimeError("%s: sidecar %s" % (GRAPH_ALIGNMENT_ERROR, key))
        mnp, micro, meso = values
        if mnp.get("cache_v3_batch_sha256") != record["batch_sha256_v3"]:
            raise RuntimeError("%s: full-mutual/cache hash" % GRAPH_ALIGNMENT_ERROR)
        if mnp.get("parent_graph_sha256") != parent.get("graph_sha256"):
            raise RuntimeError("%s: full-mutual/parent hash" % GRAPH_ALIGNMENT_ERROR)
        if (micro.get("cache_v3_batch_sha256") != record["batch_sha256_v3"]
                or micro.get("parent_graph_sha256") != parent.get("graph_sha256")
                or micro.get("full_mutual_topology_sha256") != mnp.get("topology_sha256")):
            raise RuntimeError("%s: HREG parent linkage" % GRAPH_ALIGNMENT_ERROR)
        if (meso.get("parent_h_mnp_sidecar_sha256") != micro.get("sidecar_sha256")
                or meso.get("parent_mnp_graph_sha256") != mnp.get("topology_sha256")):
            raise RuntimeError("%s: H2REG parent linkage" % GRAPH_ALIGNMENT_ERROR)
        return values

    def predict(self, episode_index, live_xyz, live_labels, live_raw_prediction,
                ordered_class_ids):
        import torch
        from models.laplacian_full_mutual_normal_plane_topology import apply_full_mutual_geometry
        from models.laplacian_h_mnp_hierarchical_graph import aggregate_region_unary, region_propagation
        from models.laplacian_h2_mnp_meso_region import h2reg_prediction
        from models.laplacian_h3_geometry_hypergraph import h3_geometry_hypergraph_prediction
        from models.laplacian_h3_incidence_weighted_hypergraph import incidence_weighted_hypergraph_prediction
        from tools.run_laplacian_h_mnp_smoke20 import mnp_probability
        from tools.laplacian_h_mnp_io import snapshot

        index = int(episode_index)
        record, parent = self.bank["records"][index], self.bank["graphs"][index]
        if int(record["episode_index_within_pair"]) not in PROBE_WITHIN_PAIR:
            raise RuntimeError("episode is not in the frozen Probe600 protocol")
        validate_graph_episode_identity(record, live_xyz, live_labels, live_raw_prediction,
                                        ordered_class_ids, self.fold, self.bank_seed)
        mnp, micro, meso = self._load_sidecars(index, record, parent)
        logits = record["raw_logits"].to(self.device)
        geometry = mnp_probability(logits, apply_full_mutual_geometry(parent, mnp), self.device)
        isym = []
        for cloud in range(logits.shape[0]):
            mi, me = micro["clouds"][cloud], meso["clouds"][cloud]
            unary = aggregate_region_unary(
                -torch.log(geometry[cloud].clamp_min(torch.finfo(geometry.dtype).tiny)),
                mi["point_region_id"], mi["region_count"])
            post, _ = region_propagation(unary, mi["region_edge_index_unit"],
                                         mi["region_edge_weight_unit"])
            hreg = post[mi["point_region_id"].to(self.device)]
            hreg = hreg / hreg.sum(1, keepdim=True)
            h2, _ = h2reg_prediction(hreg, mi["point_region_id"],
                me["micro_to_meso_region_id"], me["meso_region_count"],
                me["meso_edge_index_unit"], me["meso_edge_weight_unit"])
            h3, _ = h3_geometry_hypergraph_prediction(h2,
                record["query_xyz_raw"][cloud].to(self.device),
                mnp["geometry_neighbor_rank8_full_mutual"][cloud].to(self.device),
                mi["point_region_id"], me["micro_to_meso_region_id"],
                me["meso_region_count"], me["meso_edge_index_unit"], "HGPLANE")
            final, _ = incidence_weighted_hypergraph_prediction(h2,
                record["query_xyz_raw"][cloud].to(self.device),
                mnp["geometry_neighbor_rank8_full_mutual"][cloud].to(self.device),
                mi["point_region_id"], me["micro_to_meso_region_id"],
                me["meso_region_count"], me["meso_edge_index_unit"], "ISYM", h3)
            isym.append(final)
        probability = torch.stack(isym)
        canonical = canonicalize_isym_probability(probability, logits.shape[0],
                                                   logits.shape[1], logits.shape[2] - 1)
        if {str(path): snapshot(path) for path in self.paths.values()} != self.before:
            raise RuntimeError("frozen graph asset changed during read-only inference")
        return canonical.argmax(1), canonical, record


class PhaseAV2Audit:
    """Separate V2 outputs: raw-vs-semantic, ISYM-vs-semantic, and triples."""

    def __init__(self, output_dir, provenance):
        self.output_dir, self.provenance = Path(output_dir), provenance
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episodes = self.output_dir / "mmse_phasea_v2_episode_results.jsonl"
        self.episodes.write_text("", encoding="utf-8")
        self.records = []

    def add(self, metadata, ground_truth, raw, isym, semantic):
        n_way = len(metadata["class_ids"])
        raw_pair = complementarity_counts(ground_truth, raw, semantic)
        final_pair = complementarity_counts(ground_truth, isym, semantic)
        for pair, geometry in ((raw_pair, raw), (final_pair, isym)):
            pair["geometry_miou"] = episode_miou(ground_truth, geometry, n_way)
            pair["semantic_miou"] = episode_miou(ground_truth, semantic, n_way)
        row = dict(metadata, phase="MMSE_PHASEA_GRAPH_GEOMETRY_V2",
                   raw_geometry_vs_semantic=raw_pair,
                   final_isym_vs_semantic=final_pair,
                   triple_expert_diagnostics=triple_expert_counts(
                       ground_truth, raw, isym, semantic))
        self.records.append(row)
        with self.episodes.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    @staticmethod
    def _sum(records, field):
        keys = records[0][field].keys()
        return {key: sum(row[field][key] for row in records)
                for key in keys if isinstance(records[0][field][key], int)}

    @classmethod
    def _pair_aggregate(cls, records, field):
        result = cls._sum(records, field)
        points = max(result["num_points"], 1)
        result["disagreement_ratio"] = result["disagreement_count"] / points
        result["geometry_accuracy"] = result["geometry_correct"] / points
        result["semantic_accuracy"] = result["semantic_correct"] / points
        for key in ("geometry_wrong_semantic_right", "geometry_right_semantic_wrong",
                    "both_right", "both_wrong", "corrected", "harmed"):
            result[key + "_ratio"] = result[key] / points
        result["geometry_miou"] = float(np.mean([row[field]["geometry_miou"] for row in records]))
        result["semantic_miou"] = float(np.mean([row[field]["semantic_miou"] for row in records]))
        return result

    def finalize(self):
        if not self.records:
            raise RuntimeError("cannot finalize empty V2 audit")
        summary = {
            "phase": "MMSE_PHASEA_GRAPH_GEOMETRY_V2",
            "geometry_expert": "TaylorSeg + Frozen ISYM",
            "semantic_expert": "MM-FSS IF-text correlation",
            "num_episodes": len(self.records),
            "raw_geometry_vs_semantic": self._pair_aggregate(self.records, "raw_geometry_vs_semantic"),
            "final_isym_vs_semantic": self._pair_aggregate(self.records, "final_isym_vs_semantic"),
            "triple_expert_diagnostics": self._sum(self.records, "triple_expert_diagnostics"),
            "graph_asset_provenance": self.provenance,
        }
        groups = {}
        for row in self.records:
            groups.setdefault((row["fold"], row["cell_id"]), []).append(row)
        cells = {"S%d/%s" % key: {
            "raw_geometry_vs_semantic": self._pair_aggregate(value, "raw_geometry_vs_semantic"),
            "final_isym_vs_semantic": self._pair_aggregate(value, "final_isym_vs_semantic"),
            "triple_expert_diagnostics": self._sum(value, "triple_expert_diagnostics")
        } for key, value in groups.items()}
        folds = {}
        for fold in sorted(set(row["fold"] for row in self.records)):
            selected = [row for row in self.records if row["fold"] == fold]
            folds["S%d" % fold] = {
                "raw_geometry_vs_semantic": self._pair_aggregate(selected, "raw_geometry_vs_semantic"),
                "final_isym_vs_semantic": self._pair_aggregate(selected, "final_isym_vs_semantic"),
                "triple_expert_diagnostics": self._sum(selected, "triple_expert_diagnostics")}
        outputs = {
            "mmse_phasea_v2_cell_results.json": cells,
            "mmse_phasea_v2_fold_results.json": folds,
            "mmse_phasea_v2_summary.json": summary,
        }
        for name, value in outputs.items():
            (self.output_dir / name).write_text(json.dumps(value, indent=2, sort_keys=True), "utf-8")
        return self.output_dir / "mmse_phasea_v2_summary.json"
