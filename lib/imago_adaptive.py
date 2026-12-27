"""Fit an ordered extension of the frozen Mini-IPIP and allocate five follow-ups."""

from itertools import combinations, permutations, product

import numpy as np
import pandas as pd
from scipy.special import ndtr

from lib.constants import DOMAINS, ITEM_COLUMNS

CAPS = (2, 3, 5)
BUDGET = 5


def allocations(cap: int):
    return np.array([a for a in product(range(cap + 1), repeat=5) if sum(a) == BUDGET])


def rank_order(remaining, losses):
    """Choose a nested sequence. Give shorter prefixes more weight, halving per step."""

    def cost(order):
        return sum(losses[frozenset(order[:n])] / 2 ** (n - 1) for n in range(1, 6))

    return min(permutations(remaining), key=cost)


def widths(q):
    # Use displayed interval endpoints, in tenths of a percentile point.
    return np.rint(q[:, :, 2] * 10).astype(int) - np.rint(q[:, :, 0] * 10).astype(int)


def gains_for(policy, q):
    values = []
    width = widths(q)
    for i, d in enumerate(DOMAINS):
        rule = policy["traits"][d]
        bins = np.searchsorted(rule["upper_bounds"], width[:, i])
        values.append(np.asarray(rule["gains"])[bins])
    return np.stack(values, axis=1)


def allocate(gains, cap):
    options = allocations(cap)
    # Bound temporary memory for large test sets.
    result = []
    for start in range(0, len(gains), 4096):
        block = gains[start : start + 4096]
        scores = np.zeros((len(block), len(options)), dtype=np.int64)
        for i in range(5):
            scores += block[:, i, options[:, i]]
        result.append(options[scores.argmax(axis=1)])
    return np.vstack(result)


def extend(x, mini, policy, counts):
    selected = mini.copy()
    for i, d in enumerate(DOMAINS):
        for j, key in enumerate(policy["traits"][d]["ranked"][:BUDGET]):
            col = ITEM_COLUMNS.index(key)
            rows = counts[:, i] > j
            selected[rows, col] = x[rows, col]
    return selected


def choose_cap(errors):
    """Prefer the smallest cap within one paired standard error of best validation MAE."""
    best = min(errors, key=lambda c: errors[c].mean())
    for cap in sorted(errors):
        delta = errors[cap] - errors[best]
        if delta.mean() <= delta.std(ddof=1) / np.sqrt(len(delta)):
            return cap
    return best


def fit_policy(study, data):
    rng = np.random.default_rng(20261214)

    def read(split):
        return pd.read_parquet(data / f"{split}.parquet", columns=ITEM_COLUMNS).to_numpy(np.float32)

    def prepare(x):
        mini = np.full_like(x, np.nan, order="C")
        mini[:, study.cols] = x[:, study.cols]
        truth = study.pct(x.reshape(-1, 5, 10).astype(float).mean(2))
        return mini, truth

    def predict(x):
        return study.quantiles(study.predict(x))

    train = read("train")
    mini_train = train[:, study.cols].reshape(-1, 5, 4).astype(float).mean(2)
    sample = train[rng.choice(len(train), 4096, replace=False)]
    start, target = prepare(sample)
    policy: dict = dict(version=1, initial_form="mini_ipip", budget=BUDGET, traits={})
    evidence: dict = dict(rank_rows=len(sample), prefix_mae={}, validation={})
    for i, d in enumerate(DOMAINS):
        print(f"Ranking all follow-up subsets for {d}", flush=True)
        remaining = [k for k in ITEM_COLUMNS if k.startswith(d) and k not in study.ids]
        losses = {}
        for n in range(1, 7):
            for keys in combinations(remaining, n):
                cols = [ITEM_COLUMNS.index(k) for k in keys]
                masked = start.copy()
                masked[:, cols] = sample[:, cols]
                err = predict(masked)[:, i, 1] - target[:, i]
                losses[frozenset(keys)] = float(np.abs(err).mean())
        order = rank_order(remaining, losses)
        policy["traits"][d] = {"ranked": list(order)}
        evidence["prefix_mae"][d] = [losses[frozenset(order[:n])] for n in range(1, 7)]

    print("Estimating gains and comparing validation caps", flush=True)
    val = rng.permutation(read("val"))
    fit, selection = np.split(val, [min(20000, len(val) // 2)])
    evidence.update(gain_rows=len(fit), selection_rows=len(selection))
    start, target = prepare(fit)
    initial = predict(start)
    width = widths(initial)
    for i, d in enumerate(DOMAINS):
        rule = policy["traits"][d]
        masked = start.copy()
        baseline = np.abs(initial[:, i, 1] - target[:, i])
        gains = [np.zeros(len(fit))]
        for key in rule["ranked"][:BUDGET]:
            col = ITEM_COLUMNS.index(key)
            masked[:, col] = fit[:, col]
            gains.append(baseline - np.abs(predict(masked)[:, i, 1] - target[:, i]))
        bounds = np.unique(np.quantile(width[:, i], np.arange(1, 10) / 10, method="lower"))
        bounds = bounds[bounds < width[:, i].max()]
        bins = np.searchsorted(bounds, width[:, i])
        # Integer units of 0.0001 percentile points give reproducible ties across runtimes.
        means = np.stack([np.bincount(bins, weights=g) / np.bincount(bins) for g in gains], axis=1)
        rule.update(upper_bounds=bounds.tolist(), gains=np.rint(means * 10000).astype(int).tolist())

    start, target = prepare(selection)
    gains = gains_for(policy, predict(start))
    errors = {}
    for cap in CAPS:
        counts = allocate(gains, cap)
        q = predict(extend(selection, start, policy, counts))
        err = np.abs(q[:, :, 1] - target)
        errors[cap] = err.mean(1)
        evidence["validation"][str(cap)] = dict(
            mae=float(err.mean()),
            traits=err.mean(0).tolist(),
            any_over20=float((err.max(1) > 20).mean()),
            mean_counts=counts.mean(0).tolist(),
        )
    policy["cap"] = choose_cap(errors)
    print(f"Selected cap {policy['cap']}: {evidence['validation']}", flush=True)
    return policy, evidence, mini_train


def conventional(mini_train, study):
    raw = study.full[:, study.cols].reshape(-1, 5, 4).astype(float).mean(2)
    return ndtr((raw - mini_train.mean(0)) / mini_train.std(0, ddof=1)) * 100
