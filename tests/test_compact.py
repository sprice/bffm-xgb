"""Small synthetic regression checks. No OSPP files or pipeline commands."""

import importlib

import numpy as np
import pytest
import xgboost as xgb

from lib.compact import features, fit_head, item_centers


@pytest.mark.parametrize("enhanced", [False, True])
def test_compact_export(enhanced, tmp_path):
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
    import json
    from pathlib import Path

    import pandas as pd

    from lib.compact_search import search
    from lib.config import load_config_with_base
    from lib.constants import DOMAINS, ITEM_COLUMNS
    from lib.mini_ipip import load_mini_ipip_mapping
    from lib.scoring import raw_score_to_percentile

    tuner = importlib.import_module("pipeline.06_tune")
    config = load_config_with_base(Path("configs/compact.yaml"))
    config["_xgb_n_jobs"] = 1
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
        return tuner._create_xgb_model(q, dict(params, n_estimators=5, min_child_weight=1), **kw)

    def run():
        return search(
            frame[:800],
            scores[:800],
            frame[800:],
            scores[800:],
            pct[800:],
            config,
            info,
            mapping,
            2,
            tuner._apply_sparsity_for_tuning,
            create,
        )

    winner = run()
    results = json.loads(Path("optimization/finalists.json").read_text())
    assert {r["params"]["enhanced"] for r in results} == {False, True}
    assert all(0 < r["bytes"] <= 30_000_000 for r in results)
    assert run() == winner
    assert len(pd.read_csv("optimization/trials.csv")) == 2

    # The new sparse-fold diagnostics must survive atomic JSON serialization.
    trainer = importlib.import_module("pipeline.07_train")
    fold = trainer._run_cv_fold(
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
        n_jobs=1,
        mini_ipip_items=mapping,
        parallel_domains=1,
        random_state=42,
        augment_sparsity=True,
        n_augmentation_passes=3,
        gpu=False,
    )
    assert "mini_ipip" in fold and "random20" in fold
    assert len(list(Path("checkpoints/fold-0").glob("*.sha256"))) == 15
