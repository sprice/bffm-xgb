"""Regression coverage for the shared adaptive scoring contract."""

from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pytest

from examples.imago.example import Imago
from lib.constants import DOMAINS, ITEM_COLUMNS
from lib.imago_adaptive import allocate, choose_cap, extend, gains_for, rank_order
from lib.imago_release import validate_policy


def example_model():
    scorer = Imago.__new__(Imago)
    mini = [f"{d}{i}" for d in DOMAINS for i in range(1, 5)]
    scorer.questionnaire = dict(
        forms={"mini_ipip": dict(items=mini)},
        items={key: dict(reverse_keyed=key == "ext5") for key in ITEM_COLUMNS},
    )
    scorer.config = dict(
        input=dict(feature_names=ITEM_COLUMNS),
        domains=DOMAINS,
        norms={d: dict(mean=3, sd=1) for d in DOMAINS},
        interval_scales={k: dict.fromkeys(DOMAINS, 1) for k in ("mini_ipip", "adaptive_25")},
    )
    scorer.adaptive = dict(
        version=1,
        initial_form="mini_ipip",
        budget=5,
        cap=2,
        traits={
            d: dict(
                ranked=[f"{d}{i}" for i in range(5, 11)],
                upper_bounds=[0],
                gains=[[0, 1, 1, 1, 1, 1], [0, 3, 4, 4, 4, 4]],
            )
            for d in DOMAINS
        },
    )
    scorer.session = Mock()
    scorer.session.run.return_value = [np.array([[2, 3, 4] + [3, 3, 3] * 4], dtype="f")]
    return scorer, dict.fromkeys(mini, 3)


def test_route_uses_first_answers_and_requires_matching_followups():
    scorer, initial = example_model()
    validate_policy(scorer.adaptive, scorer.questionnaire)
    with pytest.raises(ValueError):
        scorer.start_adaptive({})
    scorer.adaptive["traits"]["ext"]["gains"][1][2] = 6
    ids, finish = scorer.start_adaptive(initial)
    assert ids == ("ext5", "csn5", "est5", "opn5", "ext6")
    initial["ext1"] = 1
    for invalid in ({}, dict.fromkeys(ids[:-1], 2) | {"agr5": 1}, dict.fromkeys(ids, True)):
        with pytest.raises(ValueError):
            finish(invalid)
    finish(dict.fromkeys(ids, 2))
    assert scorer.session.run.call_count == 2
    x = scorer.session.run.call_args.args[1]["input"][0]
    assert np.isfinite(x).sum() == 25 and x[0] == 3 and x[4] == 4


@pytest.mark.parametrize("cap", [2, 3, 5])
def test_batch_matches_example_and_ignores_hidden_answers(cap):
    scorer, initial = example_model()
    policy = scorer.adaptive
    policy["cap"] = cap
    rng = np.random.default_rng(55)
    for rule in policy["traits"].values():
        for row in rule["gains"]:
            row[1:] = rng.integers(-5, 10, 5).tolist()
    q = np.array([[[15.9, 50, 84.1]] + [[50, 50, 50]] * 4])
    counts = allocate(gains_for(policy, q), cap)
    assert counts.sum() == 5 and counts.max() <= cap
    x = np.ones((1, 50))
    mini = np.where(np.isin(ITEM_COLUMNS, list(initial)), 3, np.nan)[None, :]
    filled = extend(x, mini, policy, counts)
    ids, _ = scorer.start_adaptive(initial)
    assert set(np.array(ITEM_COLUMNS)[filled[0] == 1]) == set(ids)
    assert np.array_equal(np.isfinite(filled), np.isfinite(extend(x * 5, mini, policy, counts)))


def test_policy_rejects_reused_questions_and_bad_gain_tables():
    for key, value in [("ranked", ["ext1"] * 6), ("upper_bounds", [1, 0]), ("gains", [[1]])]:
        scorer, _ = example_model()
        scorer.adaptive["traits"]["ext"][key] = value
        with pytest.raises(ValueError):
            validate_policy(scorer.adaptive, scorer.questionnaire)


def test_joint_ranking_and_cap_selection():
    items = "abcdef"
    loss = {frozenset(c): 5 for size in range(1, 7) for c in combinations(items, size)}
    loss[frozenset("a")] = 4.9
    loss[frozenset("bc")] = 2
    assert rank_order(items, loss)[:2] == ("b", "c")
    assert (
        choose_cap({2: np.array([4.0, 6.1]), 3: np.array([5.0, 5.0]), 5: np.array([7.0, 7.0])}) == 2
    )
    assert (
        choose_cap({2: np.array([6.0, 6.0]), 3: np.array([5.0, 5.0]), 5: np.array([7.0, 7.0])}) == 3
    )
