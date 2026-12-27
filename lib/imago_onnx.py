"""Convert this Imago XGBoost export to ONNX-ML 5 without refitting."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from onnx import helper as h
from onnx import numpy_helper as nh


def convert(node):
    a = {k.name: h.get_attribute_value(k) for k in node.attribute}
    if (
        a["n_targets"] != 1
        or a["post_transform"] != b"NONE"
        or a.get("aggregate_function", b"SUM") != b"SUM"
        or set(a["target_ids"]) != {0}
        or not {b"LEAF"} <= set(a["nodes_modes"]) <= {b"BRANCH_LT", b"LEAF"}
        or len(a["base_values"]) != 1
    ):
        raise ValueError("Expected single-output less-than trees with a bias")
    roots, branches, leaves, indices = [], [], [], {}
    weights = dict(
        zip(
            zip(a["target_treeids"], a["target_nodeids"], strict=True),
            a["target_weights"],
            strict=True,
        )
    )
    for i, (t, k, mode) in enumerate(
        zip(a["nodes_treeids"], a["nodes_nodeids"], a["nodes_modes"], strict=True)
    ):
        if k == 0:
            if t != len(roots):
                raise ValueError("Unexpected tree root")
            roots.append(len(branches))
            if mode == b"LEAF":
                # ML 5 roots point at internal nodes. Route both outcomes to
                # the same leaf so constant trees retain their summation order.
                branches.append(i)
        if mode == b"LEAF":
            indices[t, k] = (1, len(leaves))
            leaves.append(weights.pop((t, k)))
        else:
            indices[t, k] = (0, len(branches))
            branches.append(i)
    if weights or len(indices) != len(a["nodes_treeids"]):
        raise ValueError("Expected one weight per leaf and unique nodes")
    attrs = {}
    for side in ("true", "false"):
        key = "nodes_" + side + "nodeids"
        flags, ids = zip(
            *(
                indices[a["nodes_treeids"][i], 0 if a["nodes_modes"][i] == b"LEAF" else a[key][i]]
                for i in branches
            )
        )
        attrs["nodes_" + side + "leafs"] = flags
        attrs[key] = ids
    for key in ("nodes_featureids", "nodes_missing_value_tracks_true"):
        attrs[key] = [a[key][i] for i in branches]
    attrs["nodes_splits"] = nh.from_array(np.asarray(a["nodes_values"], np.float32)[branches])
    attrs["nodes_modes"] = nh.from_array(np.ones(len(branches), np.uint8))
    attrs["leaf_weights"] = nh.from_array(np.asarray(leaves, np.float32))
    name = node.output[0]
    bias = nh.from_array(np.asarray(a["base_values"], np.float32), name=name + "/bias")
    ensemble = h.make_node(
        "TreeEnsemble",
        node.input,
        [name + "/sum"],
        domain="ai.onnx.ml",
        name=name + "/trees",
        n_targets=1,
        aggregate_function=1,
        leaf_targetids=[0] * len(leaves),
        tree_roots=roots,
        **attrs,
    )
    add = h.make_node("Add", [name + "/sum", bias.name], [name], name=name + "/offset")
    return ensemble, add, bias, len(roots)


def optimize(src: Path, dst: Path):
    if src.resolve() == dst.resolve() or dst.exists():
        raise ValueError("Use a new destination")
    model = onnx.load(src)
    graph = model.graph
    new_nodes = []
    heads = trees = 0
    for node in graph.node:
        if node.domain == "ai.onnx.ml":
            if node.op_type != "TreeEnsembleRegressor":
                raise ValueError(node.op_type)
            ensemble, add, bias, n = convert(node)
            graph.initializer.append(bias)
            new_nodes.extend([ensemble, add])
            heads += 1
            trees += n
        else:
            new_nodes.append(node)
    if heads != 15:
        raise ValueError("Expected all 15 heads")
    del graph.node[:]
    graph.node.extend(new_nodes)
    for opset in model.opset_import:
        if opset.domain == "ai.onnx.ml":
            opset.version = 5
    onnx.checker.check_model(model, full_check=True)
    if not all(node.input[0] == "input" for node in graph.node if node.op_type == "TreeEnsemble"):
        share(model)
    flip(model)
    dst.write_bytes(pack(model))
    print(f"{heads} heads, {trees} trees, {src.stat().st_size} -> {dst.stat().st_size} bytes")


def pack(m):
    # Use protobuf's packed encoding for repeated integers only. Parsers read
    # both encodings. Check the decoded graph with the normal ONNX schema.
    schema = descriptor_pb2.FileDescriptorProto.FromString(
        onnx.ModelProto.DESCRIPTOR.file.serialized_pb
    )
    for msg in schema.message_type:
        if msg.name == "AttributeProto":
            for field in msg.field:
                if field.name == "ints":
                    field.options.packed = True
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    model = message_factory.GetMessageClass(pool.FindMessageTypeByName("onnx.ModelProto"))
    raw = model.FromString(m.SerializeToString()).SerializeToString()
    decoded = onnx.load_model_from_string(raw)
    if decoded != m:
        raise ValueError("Decoded graph mismatch")
    onnx.checker.check_model(raw, full_check=True)
    return raw


def share(m):
    # Remove duplicate feature computations only when all constants and
    # operations match after stripping their per-head names.
    graph = m.graph
    trees = [n for n in graph.node if n.op_type == "TreeEnsemble"]
    prefixes = [n.input[0].removesuffix("/enhanced") + "/" for n in trees]
    if len(set(prefixes)) != 15:
        raise ValueError("Expected 15 independent heads")

    def parts(p):
        ops = [
            (
                n.op_type,
                tuple(x.removeprefix(p) for x in n.input),
                tuple(x.removeprefix(p) for x in n.output),
                list(n.attribute),
                n.domain,
            )
            for n in graph.node
            if n.output[0].startswith(p) and n.op_type != "TreeEnsemble"
        ]
        constants = {
            x.name.removeprefix(p): nh.to_array(x)
            for x in graph.initializer
            if x.name.startswith(p) and x.name != p + "bias"
        }
        return ops, constants

    ops, constants = parts(prefixes[0])
    for p in prefixes[1:]:
        other, c = parts(p)
        if (
            ops != other
            or c.keys() != constants.keys()
            or any(
                c[key].dtype != v.dtype or not np.array_equal(c[key], v)
                for key, v in constants.items()
            )
        ):
            raise ValueError("Feature mismatch")
    for n in trees:
        n.input[0] = trees[0].input[0]
    keep = [
        n
        for n in graph.node
        if n.op_type == "TreeEnsemble" or not n.output[0].startswith(tuple(prefixes[1:]))
    ]
    inits = [
        x
        for x in graph.initializer
        if x.name.endswith("/bias") or not x.name.startswith(tuple(prefixes[1:]))
    ]
    del graph.node[:]
    del graph.initializer[:]
    graph.node.extend(keep)
    graph.initializer.extend(inits)


def flip(m):
    # If NaN took the true branch of (x < threshold), switch to >=
    # and swap the children. NaN now takes the default false branch.
    # Numeric comparisons retain the same behavior, including equality.
    for n in m.graph.node:
        if n.op_type != "TreeEnsemble":
            continue
        a = {k.name: k for k in n.attribute}
        mask = np.asarray(a["nodes_missing_value_tracks_true"].ints, dtype=bool)
        modes = nh.to_array(a["nodes_modes"].t).copy()
        if not np.all(np.isfinite(nh.to_array(a["nodes_splits"].t))):
            raise ValueError("Expected finite thresholds")
        if not (modes == 1).all():
            raise ValueError("Expected BRANCH_LT")
        modes[mask] = 2
        a["nodes_modes"].t.CopyFrom(nh.from_array(modes))
        for suffix in ("nodeids", "leafs"):
            t = a["nodes_true" + suffix].ints
            f = a["nodes_false" + suffix].ints
            for i in np.flatnonzero(mask).tolist():
                t[i], f[i] = f[i], t[i]
        n.attribute.remove(a["nodes_missing_value_tracks_true"])


def session(path):
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def verify_structure(src, dst):
    if not __debug__:
        raise RuntimeError("Structural validation requires Python assertions enabled")

    def attributes(node):
        return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}

    old = onnx.load(src)
    new = onnx.load(dst)
    onnx.checker.check_model(new, full_check=True)
    nodes = {n.output[0]: n for n in new.graph.node}
    tensors = {t.name: t for t in new.graph.initializer}
    enhanced = any(
        n.op_type == "TreeEnsembleRegressor" and n.input[0] != "input" for n in old.graph.node
    )
    # All 15 feature transforms in the source must be copies of the
    # single transform still feeding every tree. Compare names without
    # per-head namespaces, and verify each constant's bytes.
    for t in old.graph.initializer:
        copy = onnx.TensorProto()
        copy.CopyFrom(t)
        if enhanced and not copy.name.endswith("/bias"):
            copy.name = "ext_q05/" + copy.name.split("/", 1)[1]
        assert copy == tensors[copy.name]
    heads = trees = branches = leaves = 0
    for n in old.graph.node:
        name = n.output[0]
        if n.op_type != "TreeEnsembleRegressor":
            copy = onnx.NodeProto()
            copy.CopyFrom(n)
            if enhanced and "/" in name:
                prefix = name.split("/", 1)[0] + "/"
                for names in [copy.input, copy.output]:
                    for i, original in enumerate(names):
                        names[i] = original.replace(prefix, "ext_q05/")
                copy.name = copy.name.replace(prefix, "ext_q05/")
            assert copy == nodes[copy.output[0]]
            continue
        heads += 1
        a = attributes(n)
        add = nodes[name]
        assert add.op_type == "Add" and list(add.input) == [name + "/sum", name + "/bias"]
        np.testing.assert_array_equal(
            onnx.numpy_helper.to_array(tensors[name + "/bias"]), a["base_values"]
        )
        tree = nodes[name + "/sum"]
        assert tree.op_type == "TreeEnsemble" and list(tree.input) == (
            ["ext_q05/enhanced"] if enhanced else ["input"]
        )
        b = attributes(tree)
        assert (
            b["aggregate_function"] == 1 and b["n_targets"] == 1 and set(b["leaf_targetids"]) == {0}
        )
        splits = onnx.numpy_helper.to_array(b["nodes_splits"])
        modes = onnx.numpy_helper.to_array(b["nodes_modes"])
        weights = onnx.numpy_helper.to_array(b["leaf_weights"])
        orig = dict(zip(zip(a["target_treeids"], a["target_nodeids"]), a["target_weights"]))
        loc = {(t, k): i for i, (t, k) in enumerate(zip(a["nodes_treeids"], a["nodes_nodeids"]))}
        assert len(b["tree_roots"]) == len(set(a["nodes_treeids"]))
        trees += len(b["tree_roots"])
        stack = [(t, 0, 0, root) for t, root in enumerate(b["tree_roots"])]
        count = constant_roots = 0
        while stack:
            t, k, isleaf, j = stack.pop()
            i = loc[t, k]
            count += 1
            if not isleaf and k == 0 and a["nodes_modes"][i] == b"LEAF":
                assert b["nodes_trueleafs"][j] == b["nodes_falseleafs"][j] == 1
                assert b["nodes_truenodeids"][j] == b["nodes_falsenodeids"][j]
                assert b["nodes_featureids"][j] == 0
                j = b["nodes_truenodeids"][j]
                constant_roots += 1
                isleaf = 1
            if isleaf:
                assert a["nodes_modes"][i] == b"LEAF" and float(weights[j]) == orig[t, k]
                leaves += 1
                continue
            assert (
                a["nodes_modes"][i] == b"BRANCH_LT"
                and modes[j] == (2 if a["nodes_missing_value_tracks_true"][i] else 1)
                and a["nodes_values"][i] == float(splits[j])
            )
            branches += 1
            assert "nodes_missing_value_tracks_true" not in b
            assert a["nodes_featureids"][i] == b["nodes_featureids"][j]
            for side in ["true", "false"]:
                key = "nodes_" + side + "nodeids"
                if modes[j] == 2:
                    side = "false" if side == "true" else "true"
                stack.append(
                    (
                        t,
                        a[key][i],
                        b["nodes_" + side + "leafs"][j],
                        b["nodes_" + side + "nodeids"][j],
                    )
                )
        assert count == len(loc) == len(weights) + len(splits) - constant_roots
    assert heads == 15
    return dict(heads=heads, trees=trees, branches=branches, leaves=leaves)
