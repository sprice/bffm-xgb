"""Two-stage model selection. Only the training and validation frames enter here."""

from __future__ import annotations

import importlib
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import optuna
from optuna.trial import TrialState

from lib.constants import DEFAULT_EARLY_STOPPING_ROUNDS, DOMAINS, QUANTILE_NAMES, QUANTILES
from lib.imago import atomic_json, bind_checkpoints, features, fit_head, fixed_form, item_centers
from lib.parallelism import imago_domains, ordered_map
from lib.scoring import raw_score_to_percentile, safe_pearson
from lib.sparsity import apply_adaptive_sparsity_balanced

log = logging.getLogger(__name__)


def proposal(trial, budget):
    depth = trial.suggest_int("max_depth", 2, 6)
    # Reserve space for graph metadata. Use worst-case tree shape at each depth.
    nodes = 2 ** (depth + 1) - 1
    ceiling = min(6000, (budget - 100_000) // (36 * nodes * 15))
    if ceiling < 1:
        raise ValueError("Budget too small for the search space")
    params = dict(
        max_depth=depth,
        enhanced=trial.suggest_categorical("enhanced", [False, True]),
        n_estimators=trial.suggest_int("n_estimators", min(60, ceiling), ceiling, log=True),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.30, log=True),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 100, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 0.0, 10.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
    )
    trial.set_user_attr("estimated_bytes", nodes * params["n_estimators"] * 15 * 33 + 100_000)
    return params


def select(rows, policy):
    eligible = [r for r in rows if r["bytes"] <= policy["max_bytes"]]
    if not eligible:
        # Keep the best diagnostic candidate. Acceptance still enforces actual size.
        return min(rows, key=lambda r: r["bytes"])
    best = max(eligible, key=lambda r: r["quality"])
    close = [
        r
        for r in eligible
        if r["quality"] >= best["quality"] - policy["tolerance_r"]
        and r["mini_r"] >= best["mini_r"] - policy["tolerance_r"]
        and r["mini_mae"] <= best["mini_mae"] + policy["tolerance_mae"]
        and r["interval_score"] <= 1.02 * best["interval_score"]
    ]
    return min(close, key=lambda r: r["bytes"])


def predict_percentiles(heads, frame, quantiles, workers=1):
    # Match the deployed median even when the fitted quantiles cross.
    def predict(pair):
        q, d = pair
        pred = heads[f"{d}_{QUANTILE_NAMES[q]}"].predict(frame)
        return raw_score_to_percentile(pred.astype(float), d)

    pairs = [(q, d) for q in quantiles for d in DOMAINS]
    predictions = np.array(list(ordered_map(predict, pairs, workers)))
    return np.sort(predictions.reshape(len(quantiles), len(DOMAINS), -1).transpose(0, 2, 1), axis=0)


def search(x, y, val, target, pct, config, info, mapping, trials, mask, create):
    policy = config["imago"]
    work = Path("optimization")
    work.mkdir(exist_ok=True)
    train = mask(x, info, config, np.random.default_rng(42), mini_ipip_items=mapping)
    early = mask(val, info, config, np.random.default_rng(43), mini_ipip_items=mapping)
    forms = {
        "mini": fixed_form(val, mapping),
        "random": apply_adaptive_sparsity_balanced(
            val.copy(),
            info,
            min_items_per_domain=4,
            min_total_items=20,
            max_total_items=20,
            rng=np.random.default_rng(9000),
        ),
        "full": val,
    }
    actual = pct[[d + "_percentile" for d in DOMAINS]].to_numpy(float)
    centers = item_centers(train)

    workers = min(config["_xgb_n_jobs"], imago_domains(), len(DOMAINS))
    threads = config["_xgb_n_jobs"] // workers
    log.info("Imago search: %d simultaneous fits, %d threads each", workers, threads)
    targets = {d: (y[d + "_score"], target[d + "_score"]) for d in DOMAINS}

    @lru_cache(maxsize=2)
    def matrices(enhanced):
        # Masks and centers are fixed across trials. Transform each form once.
        center = centers if enhanced else None
        return (
            features(train, center),
            features(early, center),
            {name: features(frame, center) for name, frame in forms.items()},
        )

    def evaluate(params, finalist=None):
        center = centers if params["enhanced"] else None
        a, b, inputs = matrices(params["enhanced"])
        quantiles = [0.5] if finalist is None else QUANTILES
        directory = None if finalist is None else work / f"trial-{finalist}"
        if directory is not None:
            # An interrupted study may lose or replace its SQLite trial history.
            # Never score saved heads under another parameter set with the same ID.
            bind_checkpoints(directory, params=params)

        def fit(pair):
            d, q = pair
            model = create(
                q, params, n_jobs=threads, early_stopping_rounds=DEFAULT_EARLY_STOPPING_ROUNDS
            )
            key = f"{d}_{QUANTILE_NAMES[q]}"
            path = None if directory is None else directory / (key + ".joblib")
            train_y, val_y = targets[d]
            return key, fit_head(model, a, train_y, b, val_y, center, path)

        pairs = [(d, q) for q in quantiles for d in DOMAINS]
        heads = dict(ordered_map(fit, pairs, workers))
        estimators = {key: head.estimator for key, head in heads.items()}
        result = {}
        worst = 1.0
        for name, frame in inputs.items():
            estimates = predict_percentiles(estimators, frame, quantiles, workers)
            pred = estimates[len(quantiles) // 2]
            result[name + "_r"] = safe_pearson(actual.ravel(), pred.ravel())
            result[name + "_mae"] = float(np.abs(pred - actual).mean())
            if name != "full":
                for truth, estimate in zip(actual.T, pred.T, strict=True):
                    worst = min(worst, safe_pearson(truth, estimate))
            if name == "mini" and finalist is not None:
                lo, _, hi = estimates
                result["coverage"] = float(np.mean((lo <= actual) & (actual <= hi)))
                result["interval_score"] = float(
                    np.mean(
                        hi - lo + 20 * (np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0))
                    )
                )
        score = (
            0.60 * result["mini_r"]
            + 0.30 * result["random_r"]
            + 0.10 * result["full_r"]
            - 2 * max(0.85 - worst, 0)
            - max(0.95 - result["full_r"], 0)
        )
        if finalist is not None:
            exporter = importlib.import_module("pipeline.11_export_onnx")
            parts = exporter.convert_to_onnx(heads)
            exporter.validate_parity(heads, parts)
            result["bytes"] = exporter.merge_onnx_models(parts).ByteSize()
            score -= 0.10 * abs(0.90 - result["coverage"]) + 0.0005 * result["interval_score"]
        if not np.isfinite(score):
            raise ValueError("Non-finite validation score")
        result["quality"] = score
        return result

    def objective(trial):
        trial.set_user_attr("sampler_seed", sampler_seed)
        result = evaluate(proposal(trial, policy["max_bytes"]))
        for k, v in result.items():
            trial.set_user_attr(k, v)
        log.info("Trial %s: %s", trial.number, result)
        return result["quality"]

    study = optuna.create_study(
        study_name="imago",
        direction="maximize",
        storage="sqlite:///" + str((work / "search.sqlite").resolve()),
        load_if_exists=True,
    )
    # The run lock guarantees there is no other live optimizer.
    for t in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(t.number, state=TrialState.FAIL)
    complete = study.get_trials(states=(TrialState.COMPLETE,))
    # SQLite persists trial history, but not the sampler's RNG. Resetting it
    # to 42 after a restart would replay earlier random startup proposals.
    sampler_seed = 42 + len(complete)
    study.sampler = optuna.samplers.TPESampler(seed=sampler_seed)
    # An interrupted seed trial becomes FAIL above. Restore its feature path
    # without duplicating seeds that are already queued or complete.
    seeded = {t.params["enhanced"] for t in complete}
    for waiting in study.get_trials(states=(TrialState.WAITING,)):
        seeded.add(waiting.system_attrs["fixed_params"]["enhanced"])
    for enhanced in (False, True):
        if enhanced not in seeded:
            study.enqueue_trial(
                {"enhanced": enhanced, "max_depth": 5, "n_estimators": 750, "learning_rate": 0.095}
            )
    study.optimize(
        objective, n_trials=max(0, trials - len(complete)), n_jobs=1, gc_after_trial=True
    )
    study.trials_dataframe().to_csv(work / "trials.csv", index=False)
    ranked = sorted(
        study.get_trials(states=(TrialState.COMPLETE,)),
        key=lambda t: float(t.value or 0),
        reverse=True,
    )
    # Ensure both feature paths receive a measured export.
    finalists = []
    for flag in [True, False]:
        finalists.extend([t for t in ranked if t.params["enhanced"] == flag][:1])
    finalists.extend(t for t in ranked if t not in finalists)
    rows = []
    for t in finalists[: policy["finalists"]]:
        row = dict(trial=t.number, params=t.params, **evaluate(t.params, t.number))
        rows.append(row)
        atomic_json(work / "finalists.json", rows)
    winner = select(rows, policy)
    atomic_json(work / "winner.json", winner)
    return winner["params"]
