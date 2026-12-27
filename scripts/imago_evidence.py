"""Evaluate the actual ONNX bundle. Only aggregate diagnostics leave the run."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import LinearRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config import load_config_with_base
from lib.constants import DOMAINS, ITEM_COLUMNS
from lib.imago import atomic_json, bind_checkpoints, read_checkpoint, sha, write_checkpoint
from lib.imago_identity import DEVELOPER, DISPLAY_NAME
from lib.item_info import normalize_item_info
from lib.mini_ipip import flatten_mini_ipip_items, load_mini_ipip_mapping
from lib.models import load_domain_models
from lib.parallelism import imago_workers
from lib.sparsity import apply_adaptive_sparsity_balanced
from lib.splits import assign_splits
from python.inference import IPIPBFFMPredictor

DATA = Path("data/processed/canonical_v1")
BUNDLE = Path("output/reference")
REF = Path("artifacts/variants/reference")
MODEL = Path("models/reference")
FIXTURE = Path("tests/fixtures/golden")
MAPPING = Path("artifacts/mini_ipip_mapping.json")


def read(path):
    return json.loads(Path(path).read_text())


def correlation(t, p):
    # Empty-domain probes can produce constant predictions. Leave the
    # correlation undefined and let the acceptance check reject that case.
    if not np.ptp(t) or not np.ptp(p):
        return None
    return float(np.corrcoef(t.ravel(), p.ravel())[0, 1])


def matrix(x):
    return [[correlation(a, b) for a in x.T] for b in x.T]


def fmt(value):
    return "undefined" if value is None else f"{value:.4f}"


def metrics(t, p):
    e = np.abs(p - t)
    return dict(
        r=correlation(t, p),
        mae=float(e.mean()),
        within5=float((e <= 5).mean()),
        within10=float((e <= 10).mean()),
        p95_error=float(np.quantile(e, 0.95)),
    )


def interval(t, q):
    lo, p, hi = np.moveaxis(q, -1, 0)
    return dict(
        **metrics(t, p),
        coverage=float(((lo <= t) & (t <= hi)).mean()),
        low_misses=float((t < lo).mean()),
        high_misses=float((t > hi).mean()),
        width=float((hi - lo).mean()),
        bias=float((p - t).mean()),
        interval_score=float(
            (hi - lo + 20 * (np.maximum(lo - t, 0) + np.maximum(t - hi, 0))).mean()
        ),
    )


def bands(t, q, axis):
    out = []
    for i in range(5):
        mask = (axis >= 20 * i) & (axis < (20 * (i + 1) if i < 4 else 101))
        if mask.any():
            sub = q[mask]
            diff = sub[:, 1] - t[mask]
            out.append(
                dict(
                    lower=20 * i,
                    n=int(mask.sum()),
                    bias=float(diff.mean()),
                    mae=float(abs(diff).mean()),
                    coverage=float(((sub[:, 0] <= t[mask]) & (sub[:, 2] >= t[mask])).mean()),
                )
            )
    return out


class Study:
    def __init__(self, pool=None, workers=1):
        self.pool = pool
        self.workers = workers
        self.config = read(BUNDLE / "config.json")
        self.ids = flatten_mini_ipip_items(load_mini_ipip_mapping(MAPPING))
        if (
            self.ids != self.config["primary_form"]["items"]
            or self.config["input"]["feature_names"] != ITEM_COLUMNS
        ):
            raise ValueError("Questionnaire or feature ordering mismatch")
        self.cols = np.array([ITEM_COLUMNS.index(i) for i in self.ids])
        test = pd.read_parquet(DATA / "test.parquet")
        self.full = test[ITEM_COLUMNS].to_numpy(np.float32).copy(order="C")
        self.mini = np.full_like(self.full, np.nan)
        self.mini[:, self.cols] = self.full[:, self.cols]
        self.raw = self.full.reshape(-1, 5, 10).astype(float).mean(2)
        self.mu, self.sd = [
            np.array([self.config["norms"][d][k] for d in DOMAINS]) for k in ("mean", "sd")
        ]
        self.truth = self.pct(self.raw)
        np.testing.assert_allclose(
            test[[d + "_percentile" for d in DOMAINS]], self.truth, atol=0.0001
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(BUNDLE / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.scale = np.array(
            [self.config["calibration"]["sparse_20_balanced"][d]["scale_factor"] for d in DOMAINS]
        )

    def pct(self, y):
        return ndtr((y - self.mu) / self.sd) * 100

    def predict(self, x):
        # Keep ONNX reductions single-threaded within each independent batch.
        size = min(4096, max(64, (len(x) + self.workers - 1) // self.workers))

        def batch(i):
            return np.asarray(self.session.run(["scores"], {"input": x[i : i + size]})[0])

        starts = range(0, len(x), size)
        if self.pool is not None and len(starts) > 1:
            raw = np.vstack(list(self.pool.map(batch, starts)))
        else:
            raw = np.vstack(list(map(batch, starts)))
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite ONNX output")
        return raw.reshape(-1, 5, 3).astype(float)

    def quantiles(self, raw):
        q = np.sort(ndtr((raw - self.mu[:, None]) / self.sd[:, None]) * 100, axis=2)
        half = (q[:, :, 2] - q[:, :, 0]) * self.scale / 2
        for i, sign in [(0, -1), (2, 1)]:
            q[:, :, i] = np.where(
                self.scale == 1, q[:, :, i], np.clip(q[:, :, 1] + sign * half, 0, 100)
            )
        return q

    def score(self):
        raw = self.predict(self.mini)
        q = self.quantiles(raw)
        p = q[:, :, 1]
        t = self.truth
        # Reproduce stage 08's fixed balanced mask on the actual deployed graph.
        balanced = apply_adaptive_sparsity_balanced(
            pd.DataFrame(self.full, columns=ITEM_COLUMNS),
            normalize_item_info(read(DATA / "item_info.json")),
            min_items_per_domain=4,
            min_total_items=20,
            max_total_items=20,
            rng=np.random.default_rng(42),
        ).to_numpy(np.float32)
        balanced_q = self.quantiles(self.predict(balanced))
        # Verify joblib vs ONNX on complete and actual fixed responses.
        native = load_domain_models(MODEL)
        for x in [self.full[:256], self.mini[:256], balanced[:256]]:
            pred = np.column_stack(
                [native[d][k].predict(x) for d in DOMAINS for k in ("q05", "q50", "q95")]
            )
            np.testing.assert_allclose(self.predict(x).reshape(-1, 15), pred, rtol=5e-5, atol=1e-4)
        obs = self.full[:, self.cols].reshape(-1, 5, 4).sum(2)
        missing = (10 * self.raw - obs) / 6
        estimated = (10 * np.median(raw, axis=2) - obs) / 6
        out = dict(
            overall=interval(t, q),
            random20=interval(t, balanced_q),
            domains={},
            controls={},
            country={},
            crossing=float(np.any(np.diff(raw, axis=2) < 0, axis=2).mean()),
            joint_coverage=float(((q[:, :, 0] <= t) & (t <= q[:, :, 2])).all(1).mean()),
            any_error_over_20=float((abs(p - t) > 20).any(1).mean()),
            predicted_bands=bands(t, q, p),
            actual_bands=bands(t, q, t),
            correlations=dict(actual=matrix(t), predicted=matrix(p)),
            sd_ratio=(p.std(0) / t.std(0)).tolist(),
        )
        for i, d in enumerate(DOMAINS):
            out["domains"][d] = dict(
                **interval(t[:, i], q[:, i]),
                missing_six=metrics(missing[:, i], estimated[:, i]),
                observed_four_baseline=metrics(missing[:, i], obs[:, i] / 4),
                actual_bands=bands(t[:, i], q[:, i], t[:, i]),
                predicted_bands=bands(t[:, i], q[:, i], p[:, i]),
            )
        train = pd.read_parquet(DATA / "train.parquet")
        for name, model in [("ols", LinearRegression()), ("ridge", Ridge(alpha=100.0))]:
            model.fit(
                train[self.ids].to_numpy(float),
                train[[d + "_score" for d in DOMAINS]].to_numpy(float),
            )
            out["controls"][name] = metrics(t, self.pct(model.predict(self.full[:, self.cols])))
        del train
        with sqlite3.connect("file:data/processed/ipip_bffm.db?mode=ro", uri=True) as con:
            rows = pd.read_sql_query(
                "select respondent_id,country,"
                + ",".join(ITEM_COLUMNS)
                + " from responses order by respondent_id",
                con,
            )
        rows = rows.loc[assign_splits(rows.respondent_id.to_numpy()) == "test"]
        np.testing.assert_array_equal(rows[ITEM_COLUMNS].to_numpy(), self.full)
        for code, n in rows.country.value_counts().items():
            if n >= 1000 and isinstance(code, str) and len(code) == 2 and code.isalpha():
                mask = rows.country.eq(code).fillna(False).to_numpy(bool)
                out["country"][code] = dict(n=int(n), **interval(t[mask], q[mask]))
        atomic_json(Path("analysis/scores.json"), out)
        runtime = Path("runtime")
        runtime.mkdir(exist_ok=True)
        for name in ("config.json", "model.onnx"):
            path = runtime / name
            path.unlink(missing_ok=True)
            path.symlink_to(Path("..") / BUNDLE / name)
        shutil.copyfile(FIXTURE / "canonical_items.json", runtime / "canonical_items.json")
        golden = read(FIXTURE / "golden_vectors.json")
        predictor = IPIPBFFMPredictor(BUNDLE)
        for name, spec in golden["inputs"].items():
            if "items" in spec:
                result = predictor.predict(spec["items"])
            else:
                result = predictor.predict_array(
                    np.asarray(spec["array"], np.float32).reshape(1, 50)
                )
            golden["expected"][name] = result
        atomic_json(runtime / "golden_vectors.json", golden)

    def stress(self):
        bind_checkpoints(
            Path("checks"),
            model=sha(BUNDLE / "model.onnx"),
            config=sha(BUNDLE / "config.json"),
            mapping=sha(MAPPING),
            test=sha(DATA / "test.parquet"),
        )
        rng = np.random.default_rng(42)
        ids = rng.choice(len(self.full), min(1024, len(self.full)), replace=False)
        x = self.mini[ids]
        t = self.truth[ids]
        baseline = self.quantiles(self.predict(x))[:, :, 1]
        rows = {}

        def check(name, fn):
            path = Path("checks") / (name + ".json")
            result = read_checkpoint(path)
            if result is None:
                print("Stress", name, flush=True)
                result = fn()
                write_checkpoint(path, result)
            rows[name] = result

        def structure(a):
            raw = self.predict(a)
            q = self.quantiles(raw)
            if (np.diff(q, axis=2) < 0).any() or not np.isfinite(q).all():
                raise ValueError("Invalid reported intervals")
            return dict(
                n=len(a),
                crossing=float((np.diff(raw, axis=2) < 0).any(2).mean()),
                outside_raw=float(((raw < 1) | (raw > 5)).mean()),
                mean_scores=q[:, :, 1].mean(0).tolist(),
            )

        def form(vals):
            a = np.full((len(vals), 50), np.nan, np.float32)
            a[:, self.cols] = vals
            return a

        def random_profiles(seed, extreme):
            gen = np.random.default_rng(seed)
            return structure(form(gen.choice([1, 5] if extreme else [1, 2, 3, 4, 5], (100000, 20))))

        check("random", lambda: random_profiles(42, False))
        check("extreme", lambda: random_profiles(43, True))
        reverse = np.array([r["reverse_keyed"] for r in read(MAPPING)["items"]])
        for value in range(1, 6):
            check(
                f"straightline-{value}",
                lambda: structure(form(np.where(reverse, 6 - value, value)[None, :])),
            )
        bits = np.arange(20)
        for i in range(0, 2**20, 32768):

            def masks():
                indices = np.arange(i, i + 32768)
                present = (indices[:, None] >> bits) & 1
                return structure(form(np.where(present, x[indices % len(x)][:, self.cols], np.nan)))

            check(f"masks-{i}", masks)

        for mask in range(32):

            def dropped():
                v = x.copy()
                for j in range(5):
                    if mask & (1 << j):
                        v[:, 10 * j : 10 * j + 10] = np.nan
                return interval(t, self.quantiles(self.predict(v)))

            check(f"drop-{mask}", dropped)
        for sign in [-1, 1]:

            def biased():
                z = self.full[ids].reshape(-1, 5, 10)
                ranks = np.argsort(np.argsort(sign * z, axis=2), axis=2)
                return interval(
                    t, self.quantiles(self.predict(np.where(ranks < 4, z, np.nan).reshape(-1, 50)))
                )

            check(f"selection-{sign}", biased)
        for col in self.cols:

            def change():
                keep = x[:, col] < 5
                v = x[keep].copy()
                v[:, col] += 1
                delta = self.quantiles(self.predict(v))[:, :, 1] - baseline[keep]
                own = delta[:, col // 10]
                return dict(
                    n=len(v),
                    decreases=int((own < 0).sum()),
                    min=float(own.min()),
                    max=float(own.max()),
                    other_max=float(abs(np.delete(delta, col // 10, axis=1)).max()),
                )

            check("step-" + ITEM_COLUMNS[col], change)
        patterns = np.array(list(product(range(1, 6), repeat=4)), np.float32)
        for i, d in enumerate(DOMAINS):

            def sweep():
                v = np.repeat(x[:32], 625, axis=0)
                v[:, self.cols[4 * i : 4 * i + 4]] = np.tile(patterns, (min(len(x), 32), 1))
                return structure(v)

            check("patterns-" + d, sweep)
            for start in range(0, 210, 30):

                def subsets():
                    res = []
                    for cols in list(combinations(range(10 * i, 10 * i + 10), 4))[
                        start : start + 30
                    ]:
                        v = x.copy()
                        v[:, 10 * i : 10 * i + 10] = np.nan
                        v[:, cols] = self.full[ids][:, cols]
                        s = self.quantiles(self.predict(v))[:, i]
                        res.append(
                            dict(items=[ITEM_COLUMNS[j] for j in cols], **interval(t[:, i], s))
                        )
                    return res

                check(f"subsets-{d}-{start}", subsets)
        atomic_json(Path("analysis/stress.json"), rows)


def acceptance(policy, history, scores, paired, random_r, n_bytes, gates, signature) -> dict:
    m = scores["overall"]
    exported_random_r = scores["random20"]["r"]
    lo, hi = policy["coverage"]
    checks = {
        "same_split": signature == history["provenance"]["split_signature"],
        "training": gates["passed"] and gates["enforced"],
        "size": n_bytes <= policy["max_bytes"],
        "mini_r": m["r"] is not None and m["r"] >= policy["min_r"],
        "mini_mae": m["mae"] <= policy["max_mae"],
        "random_r": exported_random_r is not None and exported_random_r >= policy["min_random_r"],
        "coverage": lo <= m["coverage"] <= hi,
        "width": m["width"] <= policy["max_width"],
        "paired_r": paired["delta_r_ci"][0] > 0,
        "paired_mae": paired["delta_mae_ci"][1] < 0,
        "export_matches_estimates": m["r"] is not None
        and exported_random_r is not None
        and abs(exported_random_r - random_r) < 1e-4
        and abs(m["r"] - paired["ml_r"]) < 1e-4
        and abs(m["mae"] - paired["ml_mae"]) < 0.01,
    }
    for d in DOMAINS:
        checks[d] = (
            scores["domains"][d]["r"] is not None
            and scores["domains"][d]["r"]
            >= history["mini_ipip"]["ml_per_domain"][d] - policy["max_domain_loss"]
        )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        bytes=n_bytes,
        random_r=exported_random_r,
        policy=policy,
    )


def report():
    import matplotlib.pyplot as plt

    dest = Path("report")
    dest.mkdir(exist_ok=True)
    policy = load_config_with_base("configs/imago.yaml")["imago"]
    history = read("artifacts/historical_mini.json")
    scores = read("analysis/scores.json")
    validation = read(REF / "validation_results.json")
    paired = next(
        v
        for v in read(REF / "ml_vs_averaging_comparison.json")["comparisons"]
        if v["method"] == "mini_ipip" and v["n_items"] == 20
    )
    train = read(MODEL / "training_report.json")
    count = (BUNDLE / "model.onnx").stat().st_size
    decision = acceptance(
        policy,
        history,
        scores,
        paired,
        validation["sparse_20"]["metrics"]["overall"]["pearson_r"],
        count,
        train["quality_gates"],
        read(DATA / "split_metadata.json")["split_signature"],
    )
    state = read("state.json")
    decision["runtime_failures"] = state["runtime_failures"]
    decision["checks"]["runtime_parity"] = not state["runtime_failures"]
    decision["passed"] = all(decision["checks"].values())
    result = "PASS" if decision["passed"] else "FAIL"
    elapsed = time.time() - state["created"]
    timing = dict(
        elapsed_including_interruptions=elapsed,
        steps={k: v["seconds"] for k, v in state["done"].items()},
    )
    atomic_json(dest / "acceptance.json", decision)
    atomic_json(dest / "timing.json", timing)
    atomic_json(dest / "checksums.json", state["done"])
    m = scores["overall"]
    rows = []
    reliability = read(DATA / "reliability.json")["mini_ipip_20"]
    for d in DOMAINS:
        domain = scores["domains"][d]
        rows.append(
            f"| {d} | {fmt(domain['r'])} | {domain['mae']:.2f} | {domain['coverage']:.2%} | {fmt(domain['missing_six']['r'])} | {reliability[d]['alpha']:.3f} |"
        )
    table = "\n".join(rows)
    failed = ", ".join(k for k, v in decision["checks"].items() if not v) or "None"
    summary = f"""# {DISPLAY_NAME} by {DEVELOPER}

**{result}** on the frozen engineering criteria. Failed checks — {failed}.

The {count:,}-byte ONNX estimates ten-item domain means from partial answers.
On the fixed 20 Mini-IPIP questions, pooled percentile correlation was {fmt(m["r"])},
mean absolute error was {m["mae"]:.2f} percentile points and coverage was {m["coverage"]:.2%}.
Mean interval width was {m["width"]:.2f} points. All five intervals covered their
scores for {scores["joint_coverage"]:.2%} of people. At least one error exceeded
20 points for {scores["any_error_over_20"]:.2%}.

| Trait | r | MAE | Coverage | Unseen six r | Four-item alpha |
|---|---:|---:|---:|---:|---:|
{table}

The unseen-six column evaluates raw missing-item means after removing the known
four-item sum. Alpha describes the four responses on the training split.
The fourth trait is Emotional Stability, oriented opposite to Neuroticism.
All estimates concern scores on the same self-report occasion in an English-language
self-selected OSPP sample. The canonical test set has been examined in previous
studies. External validity, longitudinal reliability and measurement invariance
remain unverified. Unsuitable for diagnosis, hiring or other consequential decisions.
"""
    card = (
        summary
        + """
## Runtime

Load model.onnx with config.json. Supply a float32 matrix with 50 columns in
config.input.feature_names order. Reverse negative items once using 6 minus
the response. Use NaN for omissions. The primary IDs are in config.primary_form.
The scores tensor contains five triples of raw estimates. Apply the training
norm CDF, sort each triple and apply the configured interval scale as in the
Python and TypeScript wrappers. The sparse calibration is a fallback for all
partial patterns. Coverage varies with the form and response process.

Items from the [IPIP](https://ipip.ori.org/MiniIPIPKey.htm).
Mini-IPIP by Donnellan, Oswald, Baird and Lucas (2006).
"""
    )
    (BUNDLE / "README.md").write_text(card)
    stress = read("analysis/stress.json")
    mask_count = sum(row["n"] for name, row in stress.items() if name.startswith("masks-"))
    patterns = sum(row["n"] for name, row in stress.items() if name.startswith("patterns-"))
    subsets = sum(len(row) for name, row in stress.items() if name.startswith("subsets-"))
    steps = [row for name, row in stress.items() if name.startswith("step-")]
    reversals = sum(row["decreases"] for row in steps)
    total_steps = sum(row["n"] for row in steps)
    winner = read("optimization/winner.json")
    detail = (
        summary
        + f"""
## Scoring controls on identical questions

| Scorer | r | MAE |
|---|---:|---:|
| Conventional Mini-IPIP | {paired["avg_r"]:.4f} | {paired["avg_mae"]:.2f} |
| Ordinary linear regression | {fmt(scores["controls"]["ols"]["r"])} | {scores["controls"]["ols"]["mae"]:.2f} |
| Ridge regression | {fmt(scores["controls"]["ridge"]["r"])} | {scores["controls"]["ridge"]["mae"]:.2f} |
| Historical XGBoost | {history["mini_ipip"]["ml_r"]:.4f} | {history["mini_ipip"]["ml_mae"]:.2f} |
| {DISPLAY_NAME} ONNX | {fmt(m["r"])} | {m["mae"]:.2f} |

Paired respondent bootstrap against conventional scoring gave 95% intervals
of {paired["delta_r_ci"]} for the correlation change and {paired["delta_mae_ci"]}
for the MAE change. Historical XGBoost comparisons are descriptive.
Random balanced 20-item ONNX recovery was {fmt(decision["random_r"])}.
Sequential simulation and correlation-ranked item selection are separate
secondary comparisons. Neither defines the fixed Mini-IPIP form.

## Response patterns

The tests exercised {mask_count:,} distinct masks of the 20 questions, including
the empty form. They checked {patterns:,} profiles varying a single domain
and {subsets:,} four-question selections across domains. These probes measure
numerical behavior. Accuracy requires a known outcome. Every mask was tried
on one background, so the count does not describe all possible response values.

Raising one keyed response by one step lowered its own predicted percentile
in {reversals:,} of {total_steps:,} eligible comparisons. Check the step records
for the largest changes in other traits. Inspect the country slices descriptively.
Country codes alone cannot establish equivalence across cultures.

## Run record

The selected trial was {winner.get("trial")}. Runtime checks with failures were
{state["runtime_failures"] or "none"}.

Elapsed hours including interruptions were {elapsed / 3600:.2f}.
The trial plot uses estimated sizes for the sampled median search. The finalist
table records measured size on the tuning sample. Only the acceptance file
records the final full-data size. Selection used validation data only.
The fixed-parameter cross-validation reuses training-set item rankings.
See analysis/scores.json for tail and country diagnostics, analysis/stress.json
for synthetic checks, and training/training_report.json for all three folds.
"""
    )
    (dest / "REPORT.md").write_text(detail)
    (dest / "notes").mkdir(exist_ok=True)
    (dest / "notes/NOTES.md").write_text(
        detail
        + "\n## Configuration\n\n```json\n"
        + json.dumps(train["config"], indent=2)
        + "\n```\n"
    )
    trials = pd.read_csv("optimization/trials.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for flag, df in trials.groupby("params_enhanced"):
        ax.scatter(
            df.user_attrs_estimated_bytes / 1e6,
            df.user_attrs_mini_r,
            s=14,
            alpha=0.7,
            label="Enhanced" if flag else "Original",
        )
    ax.set(
        title=f"{DISPLAY_NAME} model selection",
        xlabel="Estimated ensemble size (MB)",
        ylabel="Mini-IPIP validation r",
    )
    ax.legend()
    (dest / "optimization").mkdir(exist_ok=True)
    fig.savefig(dest / "optimization/size_accuracy_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    # Explicit allowlist. In particular never collect per-person simulation traces.
    files = {
        "environment.json": "environment.json",
        "inputs.json": "inputs.json",
        "configs/imago.yaml": "imago.yaml",
        "artifacts/tuned_params.json": "optimization/parameters.json",
        "artifacts/historical_mini.json": "baselines/history.json",
        "artifacts/mini_ipip_mapping.json": "mini_ipip_mapping.json",
        MODEL / "training_report.json": "training/training_report.json",
        MODEL / "mini_validation.json": "validation/mini_ipip.json",
        DATA / "split_metadata.json": "provenance/split_metadata.json",
        "artifacts/ipip_bffm_norms.json": "provenance/norms.json",
        "configs/_base.yaml": "base.yaml",
        DATA / "reliability.json": "psychometrics/reliability.json",
        REF / "validation_results.json": "validation/results.json",
        REF / "baseline_comparison_results.json": "baselines/results.json",
        REF / "ml_vs_averaging_comparison.json": "baselines/paired.json",
        REF / "simulation_results.json": "simulations/results.json",
        BUNDLE / "provenance.json": "provenance/export.json",
        BUNDLE / "config.json": "provenance/config.json",
        BUNDLE / "README.md": "model-card.md",
    }
    for name in (
        "optimization/trials.csv",
        "optimization/finalists.json",
        "optimization/winner.json",
        "analysis/stress.json",
        "analysis/scores.json",
    ):
        files[name] = name
    for path in Path("figures").glob("*.png"):
        files[path] = str(path)
    for src, target in files.items():
        (dest / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / target)
    names = [
        *files.values(),
        "REPORT.md",
        "notes/NOTES.md",
        "timing.json",
        "checksums.json",
        "acceptance.json",
        "optimization/size_accuracy_curve.png",
    ]
    atomic_json(dest / "manifest.json", {name: sha(dest / name) for name in names})
    # A wrapper retry can regenerate an already linked diagnostic report.
    # Keep its last complete archive available until the new one is closed.
    archive = dest / "research-evidence.zip"
    staged = archive.with_suffix(".zip.tmp")
    with ZipFile(staged, "w", ZIP_DEFLATED) as z:
        for name in [*names, "manifest.json"]:
            z.write(dest / name, name)
    staged.replace(archive)
    print(detail)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] in {"score", "stress"}:
        workers = imago_workers()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            study = Study(pool, workers)
            if sys.argv[1] == "score":
                study.score()
            else:
                study.stress()
    else:
        raise SystemExit("Choose score, stress or report")
