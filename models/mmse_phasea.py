"""MMSE Phase-A semantic sidecar and paired complementarity audit.

The semantic score path is intentionally limited to the official MM-FSS
implementation in ``../Multimodality-3D-Few-Shot-main/model/mm_fss.py``:
``MM_FSS.getFeatures`` -> IF head features -> the text correlation used by
``MM_FSS.forward``.  No TaylorSeg feature fusion is performed here.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PHASE = "MMSE_PHASEA_COMPLEMENTARITY"


def canonicalize_semantic_logits(logits, num_points, n_way):
    """Return semantic logits as [N, way+1], rejecting ambiguous layouts."""
    shape = tuple(logits.shape)
    expected_classes = n_way + 1
    if shape == (num_points, expected_classes):
        return logits
    if shape == (1, expected_classes, num_points):
        squeezed = logits.squeeze(0)
        result = squeezed.transpose(0, 1) if hasattr(squeezed, "contiguous") else squeezed.swapaxes(0, 1)
        return result.contiguous() if hasattr(result, "contiguous") else np.ascontiguousarray(result)
    raise ValueError(
        f"semantic logits must be [N, way+1] or [1, way+1, N]; got {shape}"
    )


def episode_local_to_global(labels, episode_class_ids):
    """Map local 0=background, 1..way labels to global ids (-1 for background)."""
    labels = np.asarray(labels, dtype=np.int64)
    class_ids = np.asarray(episode_class_ids, dtype=np.int64)
    if np.any(labels < 0) or np.any(labels > len(class_ids)):
        raise ValueError("episode-local label is outside [0, way]")
    result = np.full(labels.shape, -1, dtype=np.int64)
    foreground = labels > 0
    result[foreground] = class_ids[labels[foreground] - 1]
    return result


def mmfss_text_indices(episode_class_ids, data_name):
    """Map global episode classes to the frozen MM-FSS text-bank schema."""
    class_ids = np.asarray(episode_class_ids)
    if class_ids.ndim != 1 or class_ids.size == 0 or class_ids.dtype.kind not in "iu":
        raise ValueError("MM-FSS episode class IDs must be a non-empty integer vector")
    class_ids = class_ids.astype(np.int64, copy=False)
    if len(np.unique(class_ids)) != len(class_ids):
        raise ValueError("MM-FSS episode class IDs must be ordered and unique")
    if data_name == "scannetv2":
        if np.any(class_ids < 1) or np.any(class_ids > 20):
            raise ValueError("ScanNet MM-FSS global class IDs must be in 1..20")
        return class_ids - 1
    if data_name == "s3dis":
        if np.any(class_ids < 0) or np.any(class_ids >= 12):
            raise ValueError("S3DIS MM-FSS global class IDs must be in 0..11")
        return class_ids.copy()
    raise ValueError("unsupported MM-FSS dataset schema: %s" % data_name)


def tensor_fingerprint(*arrays):
    """Stable identity for the exact support/query tensors passed to both experts."""
    digest = hashlib.sha256()
    for value in arrays:
        array = value.detach().cpu().contiguous().numpy() if hasattr(value, "detach") else np.asarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def assert_point_identity(expected_xyz, actual_xyz, expected_metadata, actual_metadata):
    """Fail fast unless point order and episode provenance are exactly identical."""
    exp = expected_xyz.detach().cpu().numpy() if hasattr(expected_xyz, "detach") else np.asarray(expected_xyz)
    act = actual_xyz.detach().cpu().numpy() if hasattr(actual_xyz, "detach") else np.asarray(actual_xyz)
    if exp.shape != act.shape:
        raise AssertionError(f"query point count/shape changed: {exp.shape} != {act.shape}")
    if not np.array_equal(exp, act):
        raise AssertionError("query xyz values or ordering changed")
    for key in ("episode_id", "fold", "class_ids", "support_query_identity"):
        if expected_metadata.get(key) != actual_metadata.get(key):
            raise AssertionError(f"episode identity mismatch for {key}")


def complementarity_counts(ground_truth, geometry, semantic):
    """Compute the exhaustive paired point outcomes for one aligned episode."""
    y = np.asarray(ground_truth).reshape(-1)
    y_g = np.asarray(geometry).reshape(-1)
    y_s = np.asarray(semantic).reshape(-1)
    if not (y.shape == y_g.shape == y_s.shape):
        raise ValueError(f"paired labels must have equal shapes: {y.shape}, {y_g.shape}, {y_s.shape}")
    g_right, s_right = y_g == y, y_s == y
    disagreement = y_g != y_s
    result = {
        "num_points": int(y.size),
        "geometry_correct": int(g_right.sum()),
        "semantic_correct": int(s_right.sum()),
        "geometry_wrong_semantic_right": int((~g_right & s_right).sum()),
        "geometry_right_semantic_wrong": int((g_right & ~s_right).sum()),
        "both_right": int((g_right & s_right).sum()),
        "both_wrong": int((~g_right & ~s_right).sum()),
        "disagreement_count": int(disagreement.sum()),
    }
    result["corrected"] = result["geometry_wrong_semantic_right"]
    result["harmed"] = result["geometry_right_semantic_wrong"]
    result["net"] = result["corrected"] - result["harmed"]
    result["disagreement_ratio"] = result["disagreement_count"] / max(result["num_points"], 1)
    result["geometry_accuracy"] = result["geometry_correct"] / max(result["num_points"], 1)
    result["semantic_accuracy"] = result["semantic_correct"] / max(result["num_points"], 1)
    for key in ("geometry_wrong_semantic_right", "geometry_right_semantic_wrong",
                "both_right", "both_wrong", "corrected", "harmed"):
        result[key + "_ratio"] = result[key] / max(result["num_points"], 1)
    return result


def episode_miou(ground_truth, prediction, n_way):
    y, pred = np.asarray(ground_truth).reshape(-1), np.asarray(prediction).reshape(-1)
    ious = []
    for label in range(1, n_way + 1):
        intersection = np.logical_and(y == label, pred == label).sum()
        union = np.logical_or(y == label, pred == label).sum()
        ious.append(float(intersection / union) if union else 0.0)
    return float(np.mean(ious)) if ious else 0.0


class ComplementarityAudit:
    """Write episode JSONL plus cell/fold/overall aggregate JSON."""

    def __init__(self, output_dir, geometry_expert="TaylorSeg", semantic_expert="MM-FSS IF-text correlation"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episode_path = self.output_dir / "mmse_phasea_episodes.jsonl"
        self.episode_path.write_text("", encoding="utf-8")
        self.geometry_expert, self.semantic_expert = geometry_expert, semantic_expert
        self.records = []

    def add(self, metadata, ground_truth, geometry, semantic):
        counts = complementarity_counts(ground_truth, geometry, semantic)
        record = dict(metadata, phase=PHASE, **counts)
        record["geometry_miou"] = episode_miou(ground_truth, geometry, len(metadata["class_ids"]))
        record["semantic_miou"] = episode_miou(ground_truth, semantic, len(metadata["class_ids"]))
        self.records.append(record)
        with self.episode_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _aggregate(self, records):
        count_keys = ("num_points", "geometry_correct", "semantic_correct",
                      "geometry_wrong_semantic_right", "geometry_right_semantic_wrong",
                      "both_right", "both_wrong", "disagreement_count", "corrected", "harmed", "net")
        out = {key: sum(r[key] for r in records) for key in count_keys}
        out.update(phase=PHASE, geometry_expert=self.geometry_expert,
                   semantic_expert=self.semantic_expert, num_episodes=len(records))
        out["disagreement_ratio"] = out["disagreement_count"] / max(out["num_points"], 1)
        out["geometry_accuracy"] = out["geometry_correct"] / max(out["num_points"], 1)
        out["semantic_accuracy"] = out["semantic_correct"] / max(out["num_points"], 1)
        for key in ("geometry_wrong_semantic_right", "geometry_right_semantic_wrong",
                    "both_right", "both_wrong", "corrected", "harmed"):
            out[key + "_ratio"] = out[key] / max(out["num_points"], 1)
        out["geometry_miou_mean"] = float(np.mean([r["geometry_miou"] for r in records]))
        out["semantic_miou_mean"] = float(np.mean([r["semantic_miou"] for r in records]))
        return out

    def finalize(self):
        if not self.records:
            raise RuntimeError("cannot finalize an empty Phase-A audit")
        groups = {"cell": defaultdict(list), "fold": defaultdict(list)}
        for record in self.records:
            groups["cell"][record["cell_id"]].append(record)
            groups["fold"][str(record["fold"])].append(record)
        summary = self._aggregate(self.records)
        summary["per_cell"] = {key: self._aggregate(value) for key, value in groups["cell"].items()}
        summary["per_fold"] = {key: self._aggregate(value) for key, value in groups["fold"].items()}
        path = self.output_dir / "mmse_phasea_summary.json"
        path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        return path


class MMFSSSemanticExpert:
    """Adapter around the official MM-FSS IF-head/text-correlation inference path."""

    def __init__(self, official_model, official_root, data_name):
        self.model = official_model.eval()
        self.official_root = Path(official_root).resolve()
        if data_name not in ("s3dis", "scannetv2"):
            raise ValueError("unsupported MM-FSS dataset schema: %s" % data_name)
        self.data_name = data_name

    @classmethod
    def from_checkpoint(cls, official_root, config_path, checkpoint_path, n_way, k_shot,
                        n_queries, cvfold):
        """Instantiate official MM_FSS and load its meta-learning checkpoint strictly."""
        import torch
        root = str(Path(official_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)  # centralized boundary for official absolute imports
        config_module = importlib.import_module("util.config")
        args = config_module.load_cfg_from_cfg_file(str(config_path))
        if args.data_name not in ("s3dis", "scannetv2"):
            raise ValueError("unsupported MM-FSS config data_name: %s" % args.data_name)
        args.n_way, args.k_shot, args.n_queries, args.cvfold = n_way, k_shot, n_queries, cvfold
        args.multiprocessing_distributed = False
        args.rank, args.ngpus_per_node = 0, 1
        # Compatibility boundary for MM-FSS upstream:
        # the official Stratified Transformer uses the legacy
        # voxel_grid(pos, batch, size, ...) calling convention,
        # while PyG >= 2.1 exposes voxel_grid(pos, size, batch=None, ...).
        import inspect
        pyg_nn = importlib.import_module("torch_geometric.nn")
        stratified_module = importlib.import_module("model.stratified_transformer")
        pyg_voxel_grid = pyg_nn.voxel_grid
        voxel_params = tuple(inspect.signature(pyg_voxel_grid).parameters)

        if voxel_params[:3] == ("pos", "size", "batch"):
            def _legacy_voxel_grid(pos, batch, size, start=None, end=None):
                return pyg_voxel_grid(
                    pos,
                    size=size,
                    batch=batch,
                    start=start,
                    end=end,
                )
            stratified_module.voxel_grid = _legacy_voxel_grid
        elif voxel_params[:3] != ("pos", "batch", "size"):
            raise RuntimeError(
                "Unsupported torch_geometric voxel_grid signature: %r"
                % (voxel_params,)
            )

        module = importlib.import_module("model.mm_fss")
        model = module.MM_FSS(args)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = checkpoint["state_dict"]
        state = {key.replace("module.", ""): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        return cls(model.cuda(), official_root, args.data_name)

    def __call__(self, query_xyz, query_rgb, episode_class_ids, metadata):
        import torch
        from lib.pointops2.functions import pointops
        xyz = query_xyz.contiguous()
        rgb = query_rgb.contiguous()
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or rgb.shape != xyz.shape:
            raise ValueError("query_xyz/query_rgb must both be [num_scenes, N, 3]")
        original_xyz = xyz.clone()
        num_scenes, points_per_scene = xyz.shape[:2]
        query_x = (
            torch.cat([xyz, rgb], dim=-1)
            .reshape(-1, 6)
            .cuda()
            .contiguous()
        )
        offsets = (
            torch.arange(
                1,
                num_scenes + 1,
                device=query_x.device,
                dtype=torch.int32,
            )
            * int(points_per_scene)
        ).contiguous()
        dummy_labels = torch.zeros(query_x.shape[0], dtype=torch.long, device=query_x.device)
        with torch.no_grad():
            _, low_xyz, low_offsets, _, _, _, intermodal = self.model.getFeatures(
                query_x, offsets, dummy_labels, None
            )
            text_indices = mmfss_text_indices(episode_class_ids, self.data_name)
            class_ids = torch.as_tensor(text_indices, dtype=torch.long, device=self.model.label_feats.device)
            texts = self.model.label_feats[class_ids]
            text_bank = torch.cat([self.model.background, texts], dim=0)
            low_logits = intermodal.to(text_bank.dtype) @ text_bank.T
            logits = pointops.interpolation(low_xyz, query_x[:, :3].contiguous(), low_logits.contiguous(),
                                            low_offsets, offsets)
        logits = canonicalize_semantic_logits(logits, query_x.shape[0], len(episode_class_ids))
        actual_metadata = dict(metadata)
        actual_metadata["class_ids"] = list(map(int, episode_class_ids))
        assert_point_identity(original_xyz, query_x[:, :3].reshape_as(original_xyz).cpu(), metadata, actual_metadata)
        return logits, intermodal
