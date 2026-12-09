"""ScanNet-only fixed-bank contract and exact TaylorSeg class-IoU counts.

Slot zero below is EPISODE BACKGROUND, not ScanNet's global unannotated class.
The metric is the vectorized counting equivalent of runs/training_free.py:
global test-class IoU, denominator +0.001, background excluded from mIoU.
"""
import ast
import hashlib
import itertools
import json
from pathlib import Path
import re

import numpy as np

SEED = 52001
CHECKPOINTS = {
    0: "53251cc5e8967debf1b4eccea6a6f4c418c6f392f343cf8c657e228b6df5214b",
    1: "26e178ef54eaf031871e67be03215d149cfa72033f25b512366e895a6b220c6c",
}
BASELINE = {0: .686950, 1: .702881}
# Frozen replay identity tolerance, in mIoU units (not percentage points).
BASELINE_REPLAY_TOLERANCE = 1e-5
CONFIG = {"selected_alpha_s": 0.0, "selected_alpha_g": .25, "selected_beta": .5}
CONFIG_SHA256 = "c07a13f41e0549b0502a2f0ac386e465563ee0767ba8abe041864ec8d85bf4fd"


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def test_classes(class_names, fold):
    """Read canonical fold literals without constructing dataset/index caches."""
    check(fold in (0, 1), "ScanNet fold must be 0 or 1")
    names = Path(class_names).read_text("utf-8").splitlines()
    names = [name.strip() for name in names]
    check(len(names) == 21 and len(set(names)) == 21 and names[0] == "unannotated", "Expected ScanNet global IDs 0..20")
    source = Path(__file__).resolve().parents[1] / "dataloaders" / "scannet.py"
    folds = {}
    for node in ast.walk(ast.parse(source.read_text("utf-8"))):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr in ("fold_0", "fold_1"):
                    folds[int(target.attr[-1])] = [names.index(name) for name in ast.literal_eval(node.value)]
    check(set(folds) == {0, 1} and all(len(set(v)) == 10 for v in folds.values()), "Expected 10 test classes per fold")
    check(set(folds[0]).isdisjoint(folds[1]) and set(folds[0]+folds[1]) == set(range(1, 21)), "Invalid two-fold ScanNet partition")
    return folds[fold]


def frozen_config(path):
    value = json.loads(Path(path).read_text("utf-8"))
    clean = dict(value)
    stored = clean.pop("frozen_config_sha256", None)
    actual = hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()
    check(stored == actual == CONFIG_SHA256 and all(value.get(k) == v for k, v in CONFIG.items()), "Frozen S3DIS Geometry config mismatch")
    return dict(CONFIG, source_config_sha256=sha256(path), canonical_config_sha256=actual)


def natural_key(path):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", Path(path).name)]


def select_records(records, classes, episodes_per_pair):
    check(episodes_per_pair in (1, 100), "Only fixed smoke=1 or formal=100 episodes per pair")
    expected = set(itertools.combinations(sorted(classes), 2))
    check(len(expected) == 45, "Expected 45 ScanNet class pairs")
    groups, seen = {}, set()
    for row in records:
        sampled = row["sampled_classes"]
        check(len(sampled) == 2 and all(type(c) is int for c in sampled), "Invalid sampled classes")
        pair = tuple(sorted(sampled))
        check(pair in expected and row["file"] not in seen, "Wrong class pair or duplicate episode")
        seen.add(row["file"])
        groups.setdefault(pair, []).append(row)
    check(set(groups) == expected and all(len(v) == 100 for v in groups.values()), "Original bank must contain exactly 45 x 100 existing episodes")
    selected = [dict(row, class_pair=list(pair), episode_index_within_pair=i)
                for pair in sorted(groups) for i, row in enumerate(sorted(groups[pair], key=lambda r: natural_key(r["file"]))[:episodes_per_pair])]
    return sorted(selected, key=lambda r: natural_key(r["file"]))


def inventory(bank, classes, episodes_per_pair):
    """Open existing H5 only in read mode; inspect all pairs before selecting smoke."""
    import h5py
    bank = Path(bank).resolve()
    files = sorted(bank.glob("*.h5"), key=natural_key)
    check(len(files) == 4500, "Expected original 4500 H5 files per fold; no generation fallback")
    rows = []
    for path in files:
        check(path.resolve().parent == bank, "H5 symlink escapes immutable episode bank")
        before = sha256(path)
        with h5py.File(path, "r") as h5:
            sampled = np.asarray(h5["sampled_classes"])
            check(sampled.shape == (2,) and sampled.dtype.kind in "iu", "Invalid ordered H5 class IDs")
        check(sha256(path) == before, "H5 changed while indexing")
        rows.append(dict(file=path.name, sha256=before, sampled_classes=sampled.tolist()))
    selected = select_records(rows, classes, episodes_per_pair)
    return rows, selected


def counts(prediction, target, sampled):
    p, y = np.asarray(prediction), np.asarray(target)
    check(p.shape == y.shape and p.size > 0 and np.isin(p, (0, 1, 2)).all() and np.isin(y, (0, 1, 2)).all(), "Expected episode-local labels 0/1/2, not ScanNet global labels")
    check(len(sampled) == 2 and len(set(sampled)) == 2 and all(1 <= c <= 20 for c in sampled), "Foreground global IDs must be in 1..20")
    mapping = np.array([0]+list(sampled), dtype=np.int64)
    gp, gy = mapping[p.astype(np.int64)], mapping[y.astype(np.int64)]
    return np.stack((np.bincount(gy.ravel(), minlength=21), np.bincount(gp.ravel(), minlength=21),
                     np.bincount(gy[p == y].ravel(), minlength=21)))


def metric(total, classes):
    total = np.asarray(total, dtype=np.int64)
    check(total.shape == (3, 21), "Invalid TaylorSeg count shape")
    check((total >= 0).all() and (total[2] <= total[0]).all() and (total[2] <= total[1]).all()
          and total[0].sum() == total[1].sum(), "Invalid sufficient counts")
    iou = total[2] / (total[0]+total[1]-total[2]+.001)
    return dict(miou=float(iou[classes].mean()), foreground_class_iou={str(c): float(iou[c]) for c in classes},
                episode_background_iou=float(iou[0]), counts=total.tolist())


def baseline_identity(observed, fold):
    difference = abs(observed - BASELINE[fold])
    return dict(baseline_reference_miou=BASELINE[fold],
                baseline_observed_miou=observed, baseline_abs_diff=difference,
                baseline_replay_tolerance=BASELINE_REPLAY_TOLERANCE,
                baseline_identity_pass=bool(difference <= BASELINE_REPLAY_TOLERANCE))
