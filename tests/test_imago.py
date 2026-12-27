"""Small synthetic regression checks. No OSPP files or pipeline commands."""

import importlib
import json
import sys

import numpy as np
import pytest
import xgboost as xgb

from lib.imago import bind_checkpoints, features, fit_head, item_centers


@pytest.mark.parametrize("stage", ["06_tune", "07_train"])
def test_direct_imago_stages_protect_research_checkout(stage, tmp_path, monkeypatch, caplog):
    module = importlib.import_module("pipeline." + stage)
    config = module.PACKAGE_ROOT / "configs/imago.yaml"
    monkeypatch.setattr(module, "PACKAGE_ROOT", tmp_path)
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(sys, "argv", [stage, "--config", str(config)])
    assert module.main() == 1
    assert "make all-imago" in caplog.text


def test_params_cannot_set_checkpoint_path(tmp_path):
    trainer = importlib.import_module("pipeline.07_train")
    path = tmp_path / "tuned_params.json"
    path.write_text(json.dumps({"hyperparameters": {"_checkpoint": "foreign"}}))
    with pytest.raises(ValueError, match="Checkpoint paths"):
        trainer._load_locked_params(path)


def test_original_joblib_class_still_resolves():
    from lib.compact import CompactRegressor
    from lib.imago import ImagoRegressor

    assert CompactRegressor is ImagoRegressor
    assert ImagoRegressor.__module__ == "lib.imago"


def test_checkpoint_identity(tmp_path):
    work = tmp_path / "checkpoints"
    bind_checkpoints(work, train="original", params={"enhanced": True})
    bind_checkpoints(work, train="original", params={"enhanced": True})
    with pytest.raises(ValueError, match="Incompatible checkpoints"):
        bind_checkpoints(work, train="different", params={"enhanced": True})
    with pytest.raises(ValueError, match="Incompatible checkpoints"):
        bind_checkpoints(work, train="original", params={"enhanced": False})


def test_finalists_score_the_sorted_median():
    from lib.constants import DOMAINS, QUANTILES
    from lib.imago_search import predict_percentiles
    from lib.scoring import raw_score_to_percentile

    class Head:
        def __init__(self, value):
            self.value = value

        def predict(self, x):
            return np.full(len(x), self.value)

    heads = {
        f"{d}_{key}": Head(value)
        for d in DOMAINS
        for key, value in [("q05", 3), ("q50", 2), ("q95", 4)]
    }
    result = predict_percentiles(heads, np.zeros((1, 50)), QUANTILES)
    expected = [raw_score_to_percentile(3, d) for d in DOMAINS]
    np.testing.assert_allclose(result[1, 0], expected)


@pytest.mark.parametrize("enhanced", [False, True])
def test_imago_export(enhanced, tmp_path):
    exporter = importlib.import_module("pipeline.11_export_onnx")
    rng = np.random.default_rng(759)
    x = rng.integers(1, 6, (256, 50)).astype(np.float32)
    y = x[:, :10].mean(1)
    x[rng.random(x.shape) < 0.4] = np.nan
    x[:2] = np.nan
    centers = item_centers(x) if enhanced else None
    arr = features(x, centers)

    def train():
        model = xgb.XGBRegressor(
            n_estimators=12,
            max_depth=3,
            objective="reg:quantileerror",
            quantile_alpha=0.5,
            n_jobs=1,
            early_stopping_rounds=2,
        )
        return fit_head(model, arr, y, arr, 6 - y, centers, tmp_path / "head.joblib")

    head = train()
    assert np.array_equal(train().predict(x), head.predict(x))
    heads = {"ext_q50": head}
    onnx = exporter.convert_to_onnx(heads)
    exporter.validate_parity(heads, onnx)
    import onnxruntime as ort

    session = ort.InferenceSession(onnx["ext_q50"].SerializeToString())
    np.testing.assert_allclose(
        session.run(None, {"input": x})[0].ravel(), head.predict(x), atol=1e-5
    )


def test_search_and_recovery(tmp_path, monkeypatch):
    from pathlib import Path

    import pandas as pd

    from lib.config import load_config_with_base
    from lib.constants import DOMAINS, ITEM_COLUMNS
    from lib.imago_search import search
    from lib.mini_ipip import load_mini_ipip_mapping
    from lib.scoring import raw_score_to_percentile

    tuner = importlib.import_module("pipeline.06_tune")
    config = load_config_with_base(Path("configs/imago.yaml"))
    config["_xgb_n_jobs"] = 10
    monkeypatch.setenv("BFFM_IMAGO_DOMAINS", "5")
    mapping = load_mini_ipip_mapping(Path("artifacts/mini_ipip_mapping.json"))
    x = np.random.default_rng(71).integers(1, 6, (1024, 50)).astype(np.float32)
    frame = pd.DataFrame(x, columns=ITEM_COLUMNS)
    scores = pd.DataFrame(x.reshape(-1, 5, 10).mean(2), columns=[d + "_score" for d in DOMAINS])
    pct = pd.DataFrame(
        {d + "_percentile": raw_score_to_percentile(scores[d + "_score"], d) for d in DOMAINS}
    )
    info = {"item_pool": [{"id": key, "rank": i} for i, key in enumerate(ITEM_COLUMNS)]}
    monkeypatch.chdir(tmp_path)

    def create(q, params, **kw):
        assert kw["n_jobs"] == 2
        return tuner._create_xgb_model(q, dict(params, n_estimators=5, min_child_weight=1), **kw)

    def run(n_trials=2):
        return search(
            frame[:800],
            scores[:800],
            frame[800:],
            scores[800:],
            pct[800:],
            config,
            info,
            mapping,
            n_trials,
            tuner._apply_sparsity_for_tuning,
            create,
        )

    import optuna

    # Simulate interruption during the first queued raw-feature trial.
    work = Path("optimization")
    work.mkdir()
    study = optuna.create_study(
        study_name="imago",
        direction="maximize",
        storage="sqlite:///" + str((work / "search.sqlite").resolve()),
    )
    study.enqueue_trial({"enhanced": False})
    study.enqueue_trial({"enhanced": True})
    study.ask()
    winner = run()
    results = json.loads(Path("optimization/finalists.json").read_text())
    assert {r["params"]["enhanced"] for r in results} == {False, True}
    assert all(0 < r["bytes"] <= 30_000_000 for r in results)
    assert run() == winner
    trials = pd.read_csv("optimization/trials.csv")
    assert trials.state.tolist() == ["FAIL", "COMPLETE", "COMPLETE"]
    run(5)
    run(9)
    complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    assert len(complete) == len({tuple(sorted(t.params.items())) for t in complete}) == 9
    assert [t.user_attrs["sampler_seed"] for t in complete] == [42] * 2 + [44] * 3 + [47] * 4
    finalist = json.loads((work / "finalists.json").read_text())[0]["trial"]
    trial_dir = work / f"trial-{finalist}"
    (trial_dir / "inputs.json").write_text('{"params": {}}')
    with pytest.raises(ValueError, match="Incompatible checkpoints"):
        run(9)

    # The new sparse-fold diagnostics must survive atomic JSON serialization.
    trainer = importlib.import_module("pipeline.07_train")
    fold_args = dict(
        fold=0,
        n_folds=3,
        train_idx=np.arange(800),
        test_idx=np.arange(800, 1024),
        X=frame,
        y=scores,
        y_pct=pct,
        item_info=info,
        config=config,
        params=dict(winner, _checkpoint="unused", n_estimators=5, min_child_weight=1),
        n_jobs=2,
        mini_ipip_items=mapping,
        parallel_domains=2,
        random_state=42,
        augment_sparsity=True,
        n_augmentation_passes=3,
        gpu=False,
    )
    fold = trainer._run_cv_fold(**fold_args)
    assert "mini_ipip" in fold and "random20" in fold
    directory = Path("checkpoints/fold-0")
    assert len(list(directory.glob("*.joblib"))) == 15
    (directory / "scores.json").write_text('{"fold": 99}')
    assert trainer._run_cv_fold(**fold_args) == fold
