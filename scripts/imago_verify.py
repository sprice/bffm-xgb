"""Parity and stress checks in a temporary workspace prepared by imago_release."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.constants import DOMAINS, ITEM_COLUMNS
from lib.imago import atomic_json, sha
from lib.imago_adaptive import allocate, conventional, extend, fit_policy, gains_for
from lib.imago_onnx import session, verify_structure
from lib.item_info import normalize_item_info
from lib.sparsity import apply_adaptive_sparsity_balanced
from scripts.imago_evidence import BUNDLE, DATA, Study, interval, read
from scripts.imago_evidence import metrics as point_metrics


def display_metrics(truth, q):
    """Round the predicted percentiles as displayed, keeping the benchmark fixed."""
    lo, mid, hi = np.moveaxis(np.round(q, 1), -1, 0)
    return {
        "mae": float(np.abs(mid - truth).mean()),
        "coverage": float(((lo <= truth) & (truth <= hi)).mean()),
    }


def compare(run: Path):
    source = run / "output/reference/model.onnx"
    candidate = BUNDLE / "model.onnx"
    structure = verify_structure(source, candidate)
    original = session(source)
    workers = min(os.cpu_count() or 1, 10)
    metrics = {}
    rounded = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        study = Study(pool, workers)
        optimized = study.session
        policy, evidence, mini_train = fit_policy(study, DATA)
        baseline = conventional(mini_train, study)
        metrics["conventional"] = point_metrics(study.truth, baseline)
        metrics["conventional_traits"] = {
            d: point_metrics(study.truth[:, i], baseline[:, i]) for i, d in enumerate(DOMAINS)
        }
        large_errors = {"conventional": float((np.abs(baseline - study.truth).max(1) > 20).mean())}
        balanced = apply_adaptive_sparsity_balanced(
            pd.DataFrame(study.full.copy(), columns=ITEM_COLUMNS),
            normalize_item_info(read(DATA / "item_info.json")),
            min_items_per_domain=4,
            min_total_items=20,
            max_total_items=20,
            rng=np.random.default_rng(42),
        ).to_numpy(np.float32)
        rows = len(study.full)

        def compare_form(label, x):
            print(f"Comparing {rows:,} {label} profiles", flush=True)
            study.session = original
            expected = study.predict(x)
            study.session = optimized
            actual = study.predict(x)
            if not np.array_equal(expected.view("uint64"), actual.view("uint64")):
                raise ValueError(f"Optimized outputs differ for {label}")
            regime = "full_50" if label == "full" else "sparse_20_balanced"
            study.scale = np.array(
                [study.config["calibration"][regime][d]["scale_factor"] for d in DOMAINS]
            )
            q = study.quantiles(actual)
            metrics[label] = interval(study.truth, q)
            if label == "full":
                metrics[label]["within1"] = float((np.abs(q[:, :, 1] - study.truth) <= 1).mean())
            if label != "balanced":
                rounded[label] = display_metrics(study.truth, q)
            large_errors[label] = float((np.abs(q[:, :, 1] - study.truth).max(1) > 20).mean())
            if label != "balanced":
                metrics["traits" if label == "mini" else label + "_traits"] = {
                    d: interval(study.truth[:, i], q[:, i]) for i, d in enumerate(DOMAINS)
                }
            return q

        compare_form("full", study.full)
        compare_form("balanced", balanced)
        initial = compare_form("mini", study.mini)
        counts = allocate(gains_for(policy, initial), policy["cap"])
        evidence["allocation_histogram"] = {
            d: np.bincount(counts[:, i], minlength=6).tolist() for i, d in enumerate(DOMAINS)
        }
        for label, n in (("fixed25", np.ones_like(counts)), ("adaptive25", counts)):
            masked = extend(study.full, study.mini, policy, n)
            if not np.all(np.isfinite(masked).sum(1) == 25):
                raise ValueError("Invalid adaptive mask")
            compare_form(label, masked)
        if metrics["mini"] != read(run / "analysis/scores.json")["overall"]:
            raise ValueError("Accepted Mini-IPIP metrics do not match")
        print("Checking stress suite against accepted aggregate results", flush=True)
        study.stress()
    stress = sha(Path("analysis/stress.json"))
    if stress != sha(run / "analysis/stress.json"):
        raise ValueError("Stress results differ from accepted graph")
    atomic_json(
        Path("verification.json"),
        dict(
            structure=structure,
            metrics=metrics,
            rounded_metrics=rounded,
            rows=rows,
            raw_values_checked=rows * 15 * 5,
            adaptive=policy,
            selection=evidence,
            any_error_over_20=large_errors,
            stress_sha256=stress,
            model_sha256=sha(candidate),
            source_sha256=sha(source),
        ),
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
