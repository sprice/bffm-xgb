"""Shared scoring and persistence for the compact study."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from lib.constants import DOMAINS, ITEM_COLUMNS


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_checkpoint(path: Path) -> Any:
    """Treat missing, incomplete or changed intermediate results as cache misses."""
    witness = path.with_suffix(".sha256")
    if path.is_file() and witness.is_file():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest().encode() == witness.read_bytes():
            return json.loads(data)
    return None


def write_checkpoint(path: Path, data: Any) -> None:
    atomic_json(path, data)
    path.with_suffix(".sha256").write_text(sha(path))


def bind_checkpoints(directory: Path, **inputs) -> None:
    """Prevent direct stage retries from reusing results for different inputs."""
    path = directory / "inputs.json"
    if path.is_file():
        if json.loads(path.read_text()) == inputs:
            return
    elif not any(p.name != "inputs.json.tmp" for p in directory.glob("*")):
        atomic_json(path, inputs)
        return
    raise ValueError(f"Incompatible checkpoints in {directory}. Use a fresh run directory.")


def fixed_form(frame, mapping):
    keep = {i for d in DOMAINS for i in mapping[d]}
    if len(keep) != 20 or not keep.issubset(frame.columns):
        raise ValueError("Expected the complete Mini-IPIP mapping")
    result = frame.astype(float).copy()
    result.loc[:, [i for i in ITEM_COLUMNS if i not in keep]] = np.nan
    return result


def item_centers(x):
    # Binary fractions keep the ten-term reductions exact across runtimes.
    means = np.nanmean(np.asarray(x, dtype=np.float64), axis=0)
    if not np.isfinite(means).all():
        raise ValueError("Missing fit observations for a feature")
    return (np.round(means * 1024) / 1024).astype(np.float32)


def features(x, centers):
    raw = np.asarray(x, dtype=np.float32, order="C")
    if centers is None:
        return raw
    z = raw.reshape(-1, 5, 10)
    count = np.sum(~np.isnan(z), axis=2, dtype=np.float32)
    total = np.nansum(z, axis=2)
    denom = np.maximum(1, count)
    deviation = np.nansum(z - centers.reshape(5, 10), axis=2)
    return np.column_stack((raw, count, total, total / denom, deviation / denom))


class CompactRegressor:
    """The same 50-column interface as the legacy joblib heads."""

    def __init__(self, estimator, centers):
        self.estimator = estimator
        self.centers = centers

    def predict(self, x):
        return self.estimator.predict(features(x, self.centers))


def add_features_to_graph(model, centers):
    """Prepend the 50 -> 70 transform to an individual converter graph."""
    import onnx
    from onnx import helper, numpy_helper

    g = model.graph
    tensor = g.input[0]
    source = tensor.name
    tensor.type.tensor_type.shape.dim[1].dim_value = 50
    for node in g.node:
        for i, name in enumerate(node.input):
            if name == source:
                node.input[i] = "enhanced"
    for name, value in [
        ("shape", np.array([-1, 5, 10], np.int64)),
        ("axis", np.array([2], np.int64)),
        ("zero", np.float32(0)),
        ("one", np.float32(1)),
        ("center", centers),
    ]:
        g.initializer.append(numpy_helper.from_array(np.asarray(value), name=name))
    nodes = []

    def op(kind, output, *args, **attrs):
        nodes.append(helper.make_node(kind, list(args), [output], **attrs))

    op("IsNaN", "missing", source)
    op("Where", "known", "missing", "zero", source)
    op("Where", "seen", "missing", "zero", "one")
    op("Sub", "delta", source, "center")
    op("Where", "dev", "missing", "zero", "delta")
    for label in ["known", "seen", "dev"]:
        op("Reshape", label + "3", label, "shape")
        op("ReduceSum", label + "Sum", label + "3", "axis", keepdims=0)
    op("Max", "denom", "seenSum", "one")
    op("Div", "mean", "knownSum", "denom")
    op("Div", "shift", "devSum", "denom")
    op("Concat", "enhanced", source, "seenSum", "knownSum", "mean", "shift", axis=1)
    original = list(g.node)
    del g.node[:]
    g.node.extend(nodes + original)
    if not any(o.domain == "" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("", 18))
    for o in model.opset_import:
        if o.domain == "":
            o.version = 18
    onnx.checker.check_model(model)


def fit_head(estimator, train, target, validation, val_target, centers, checkpoint=None):
    """Commit each early-stopped head separately. The runner isolates run identities."""
    import joblib

    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        witness = checkpoint.with_suffix(".sha256")
        if checkpoint.exists() and witness.exists() and sha(checkpoint) == witness.read_text():
            return joblib.load(checkpoint)
    estimator.fit(train, target, eval_set=[(validation, val_target)], verbose=False)
    # Match predict() exactly, including for ONNX converters that ignore early stopping.
    booster = estimator.get_booster()
    end = estimator.best_iteration + 1
    if end < booster.num_boosted_rounds():
        booster = booster[:end]
        booster.set_attr(best_iteration=None, best_score=None)
        estimator.load_model(booster.save_raw(raw_format="ubj"))
    model = CompactRegressor(estimator, centers)
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint.with_suffix(".tmp")
        joblib.dump(model, tmp)
        os.replace(tmp, checkpoint)
        checkpoint.with_suffix(".sha256").write_text(sha(checkpoint))
    return model
