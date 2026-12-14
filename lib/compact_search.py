"""Two-stage model selection. Only the training and validation frames enter here."""

from __future__ import annotations

import importlib
import logging
from pathlib import Path

import numpy as np
import optuna
from optuna.trial import TrialState

from lib.compact import atomic_json, features, fit_head, fixed_form, item_centers
from lib.constants import DEFAULT_EARLY_STOPPING_ROUNDS, DOMAINS, QUANTILE_NAMES
from lib.scoring import raw_score_to_percentile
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


def search(x, y, val, target, pct, config, info, mapping, trials, mask, create):
    policy = config["compact"]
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

    def evaluate(params, finalist=None):
        heads = {}
        center = centers if params["enhanced"] else None
        a, b = features(train, center), features(early, center)
        for d in DOMAINS:
            for q in [0.5] if finalist is None else [0.05, 0.5, 0.95]:
                model = create(
                    q,
                    params,
                    n_jobs=config["_xgb_n_jobs"],
                    early_stopping_rounds=DEFAULT_EARLY_STOPPING_ROUNDS,
                )
                key = f"{d}_{QUANTILE_NAMES[q]}"
                path = None if finalist is None else work / f"trial-{finalist}" / (key + ".joblib")
                heads[key] = fit_head(
                    model, a, y[d + "_score"], b, target[d + "_score"], center, path
                )
        result = {}
        worst = 1.0
        for name, frame in forms.items():
            pred = np.column_stack(
                [raw_score_to_percentile(heads[d + "_q50"].predict(frame), d) for d in DOMAINS]
            )
            result[name + "_r"] = float(np.corrcoef(pred.ravel(), actual.ravel())[0, 1])
            result[name + "_mae"] = float(np.abs(pred - actual).mean())
            if name != "full":
                worst = min(
                    worst,
                    *(
                        float(np.corrcoef(a, b)[0, 1])
                        for a, b in zip(pred.T, actual.T, strict=True)
                    ),
                )
            if name == "mini" and finalist is not None:
                lo, hi = (
                    np.column_stack(
                        [
                            raw_score_to_percentile(heads[d + "_" + key].predict(frame), d)
                            for d in DOMAINS
                        ]
                    )
                    for key in ["q05", "q95"]
                )
                lo, _, hi = np.sort([lo, pred, hi], axis=0)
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
        result = evaluate(proposal(trial, policy["max_bytes"]))
        for k, v in result.items():
            trial.set_user_attr(k, v)
        log.info("Trial %s: %s", trial.number, result)
        return result["quality"]

    study = optuna.create_study(
        study_name="compact",
        direction="maximize",
        storage="sqlite:///" + str((work / "search.sqlite").resolve()),
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    # The run lock guarantees there is no other live optimizer.
    for t in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(t.number, state=TrialState.FAIL)
    complete = study.get_trials(states=(TrialState.COMPLETE,))
    if not study.trials:
        for enhanced in (False, True):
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
