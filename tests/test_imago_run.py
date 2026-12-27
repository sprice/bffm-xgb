"""Exercise orchestration on throwaway files without invoking the research pipeline."""

import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import pytest

from lib.constants import DOMAINS
from lib.imago import atomic_json, sha
from scripts import imago_evidence as evidence
from scripts import imago_run as runner

ROOT = Path(__file__).resolve().parents[1]


def copy_inputs(tmp_path):
    for path in [
        "configs/imago.yaml",
        "configs/_base.yaml",
        "artifacts/historical_mini.json",
        "artifacts/mini_ipip_mapping.json",
    ]:
        (tmp_path / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / path, tmp_path / path)


def test_cpu_plan():
    assert runner.cpu_plan(10, 16 * 2**30) == dict(threads=10, domains=5, workers=10)
    assert runner.cpu_plan(1, 4 * 2**30) == dict(threads=1, domains=1, workers=1)
    assert runner.cpu_plan(10, 8 * 2**30) == dict(threads=10, domains=1, workers=2)


def test_runner_interrupt_resume_and_publish(tmp_path, monkeypatch):
    copy_inputs(tmp_path)

    def setup(base):
        if not (tmp_path / "installed").exists():
            raise RuntimeError("setup interrupted")

    monkeypatch.setattr(runner, "setup_js", setup)
    report = tmp_path / "scripts/imago_evidence.py"
    report.parent.mkdir()
    report.write_text("""import json
from pathlib import Path
Path("report").mkdir(exist_ok=True)
if Path("../../change").exists():
    Path("once").write_text("changed")
Path("report/acceptance.json").write_text(json.dumps({"passed":Path("../../pass").exists()}))
""")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "STORE", tmp_path / ".compact")
    monkeypatch.setattr(
        runner,
        "inputs",
        lambda: {
            str(p.relative_to(tmp_path)): sha(p)
            for d in ["configs", "scripts"]
            for p in (tmp_path / d).iterdir()
        },
    )
    monkeypatch.setattr(runner, "preflight", lambda: dict(threads=1, domains=1, workers=1))
    monkeypatch.setattr(runner, "resources", lambda: dict(threads=1, domains=1, workers=1))
    monkeypatch.setattr(
        runner,
        "plan",
        lambda env, policy: [
            ("first", [sys.executable, "-c", "open('once','x').write('ok')"], ["once"]),
            (
                "second",
                [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; assert Path('../../ready').exists(); Path('output/reference').mkdir(parents=True)",
                ],
                [],
            ),
        ],
    )
    with pytest.raises(RuntimeError, match="setup interrupted"):
        runner.execute("all")
    current = (tmp_path / ".compact/current").resolve(strict=True)
    assert runner.read(current / "state.json")["status"] == "interrupted"
    (tmp_path / "installed").touch()
    with pytest.raises(RuntimeError, match="exited"):
        runner.execute("resume")
    (tmp_path / "ready").touch()
    (tmp_path / "pass").touch()
    assert runner.execute("resume") == 0
    assert (tmp_path / ".compact/current").resolve() == current
    accepted = tmp_path / "reports/accepted"
    first = accepted.resolve(strict=True)
    # A completed study remains verifiable across renames in the checkout.
    (tmp_path / "scripts/new_name.py").touch()
    with monkeypatch.context() as patch:
        patch.setattr(runner, "preflight", lambda: pytest.fail("already complete"))
        assert runner.execute("resume") == 0
    (tmp_path / "scripts/new_name.py").unlink()
    (tmp_path / "change").touch()
    with pytest.raises(RuntimeError, match="Output changed after first"):
        runner.execute("all")
    assert accepted.resolve(strict=True) == first
    (tmp_path / "change").unlink()
    (tmp_path / "pass").unlink()
    assert runner.execute("all") == 1
    assert accepted.resolve(strict=True) == first
    assert not runner.read(tmp_path / "reports/latest/acceptance.json")["passed"]
    (tmp_path / ".compact/current/once").write_text("oops")
    with pytest.raises(RuntimeError, match="Output changed"):
        runner.execute("resume")
    report.write_text("# changed")
    with pytest.raises(RuntimeError, match="Source"):
        runner.execute("resume")


def test_interrupted_download_and_extraction_retry(tmp_path, monkeypatch):
    import importlib

    download = importlib.import_module("pipeline.01_download")
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("sample/data-final.csv", b"complete")
    raw = tmp_path / "raw"
    monkeypatch.setattr(download, "RAW_DIR", raw)
    monkeypatch.setattr(download, "ZIP_PATH", raw / "sample.zip")
    monkeypatch.setattr(download, "EXTRACT_DIR", raw / "sample")
    monkeypatch.setattr(download, "CSV_PATH", raw / "sample/data-final.csv")
    monkeypatch.setattr(download, "EXPECTED_ZIP_SHA256", sha(archive))

    def partial(url, path, reporthook):
        path.write_bytes(b"partial")
        raise OSError("connection lost")

    with monkeypatch.context() as patch:
        patch.setattr(download, "urlretrieve", partial)
        assert download.main() == 1
    assert not download.ZIP_PATH.exists()

    def interrupt(src, dest):
        dest.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(download, "URL", archive.as_uri())
    with monkeypatch.context() as patch:
        patch.setattr(download.shutil, "copyfileobj", interrupt)
        with pytest.raises(KeyboardInterrupt):
            download.main()
    assert not download.CSV_PATH.exists()
    assert download.main() == 0
    assert download.CSV_PATH.read_bytes() == b"complete"


def test_failed_candidate_report(tmp_path, monkeypatch):
    copy_inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    history = evidence.read("artifacts/historical_mini.json")
    paired = history["mini_ipip"]
    score = dict(r=paired["ml_r"], mae=paired["ml_mae"], coverage=0.9, width=35.0)
    scores = dict(
        overall=score,
        random20=dict(r=0.91),
        domains={d: dict(score, r=paired["ml_per_domain"][d], missing_six=score) for d in DOMAINS},
        controls=dict(ols=score, ridge=score),
        joint_coverage=0.6,
        any_error_over_20=0.15,
    )
    atomic_json(Path("analysis/scores.json"), scores)
    atomic_json(
        evidence.REF / "validation_results.json",
        dict(sparse_20=dict(metrics=dict(overall=dict(pearson_r=0.91)))),
    )
    atomic_json(evidence.REF / "ml_vs_averaging_comparison.json", dict(comparisons=[paired]))
    atomic_json(
        evidence.MODEL / "training_report.json",
        dict(quality_gates=dict(passed=False, enforced=True), config={}),
    )
    atomic_json(
        evidence.DATA / "split_metadata.json",
        dict(split_signature=history["provenance"]["split_signature"]),
    )
    atomic_json(
        evidence.DATA / "reliability.json",
        dict(mini_ipip_20={d: dict(alpha=0.75) for d in DOMAINS}),
    )
    atomic_json(Path("state.json"), dict(created=time.time(), done={}, runtime_failures=[]))
    for p in [
        "environment.json",
        "inputs.json",
        "artifacts/tuned_params.json",
        "artifacts/ipip_bffm_norms.json",
        "optimization/finalists.json",
        "optimization/winner.json",
        "analysis/stress.json",
        evidence.REF / "baseline_comparison_results.json",
        evidence.REF / "simulation_results.json",
        evidence.BUNDLE / "provenance.json",
        evidence.BUNDLE / "config.json",
        evidence.MODEL / "mini_validation.json",
    ]:
        atomic_json(Path(p), {})
    (evidence.REF / "simulation_detailed.json").write_text("private")
    (evidence.BUNDLE / "model.onnx").touch()
    Path("optimization/trials.csv").write_text(
        "params_enhanced,user_attrs_estimated_bytes,user_attrs_mini_r\nFalse,1000,0.9\n"
    )
    evidence.report()
    with ZipFile("report/research-evidence.zip") as z:
        result = json.loads(z.read("acceptance.json"))
        assert not result["passed"]
        assert [k for k, v in result["checks"].items() if not v] == ["training"]
        assert all("detailed" not in f and "onnx" not in f for f in z.namelist())
        assert b"FAIL" in z.read("REPORT.md")
        assert z.read("REPORT.md").startswith(b"# Imago by Superfive")
        assert "imago.yaml" in z.namelist()
        assert all(
            sha(Path("report") / f) == digest
            for f, digest in json.loads(z.read("manifest.json")).items()
        )
    gates = dict(passed=True, enforced=True)
    args = (result["policy"], history, scores, paired, 0.91)
    sig = history["provenance"]["split_signature"]
    assert evidence.acceptance(*args, 30_000_000, gates, sig)["passed"]
    assert not evidence.acceptance(*args, 30_000_001, gates, sig)["passed"]
    assert not evidence.acceptance(*args, 1, gates, "stale")["passed"]
    scores["random20"]["r"] = 0.90799
    decision = evidence.acceptance(*args, 1, gates, sig)
    assert not decision["checks"]["random_r"]
    assert not decision["checks"]["export_matches_estimates"]


def test_command_contract():
    """Catch typos in long-running subprocess invocations without launching them."""
    steps = runner.plan(dict(threads=8, domains=3), dict(trials=200))
    names = [name for name, _, _ in steps]
    assert names.count("train") == names.count("export") == 1
    for _, cmd, _ in steps:
        if cmd[0] == runner.PY and cmd[1].endswith(".py"):
            source = (ROOT / cmd[1]).read_text()
            for arg in cmd[2:]:
                if arg.startswith("--"):
                    assert f'"{arg}"' in source, (cmd[1], arg)


def test_snapshot_excludes_old_model():
    if not (ROOT / ".git").exists():
        pytest.skip("Source archive without a Git index")
    names = runner.inputs()
    assert {
        "lib/imago.py",
        "lib/imago_identity.py",
        "lib/imago_search.py",
        "configs/imago.yaml",
        "scripts/imago_run.py",
        "scripts/imago_evidence.py",
    } <= names.keys()
    assert "web/model" not in names
    assert not any(n.startswith(("data/", "output/", "models/")) for n in names)
    assert "tests/fixtures/golden/model.onnx" in names


def test_preflight_detects_form_drift(tmp_path, monkeypatch):
    copy_inputs(tmp_path)
    shutil.copytree(ROOT / evidence.FIXTURE, tmp_path / evidence.FIXTURE)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    runner.check_form()
    path = tmp_path / evidence.MAPPING
    mapping = runner.read(path)
    first = mapping["items"][0]
    prompt = first["text"]
    first["text"] = "Wrong prompt"
    atomic_json(path, mapping)
    with pytest.raises(ValueError, match="prompt mismatch"):
        runner.check_form()
    first["text"] = prompt
    first["reverse_keyed"] = not first["reverse_keyed"]
    atomic_json(path, mapping)
    with pytest.raises(ValueError, match="reverse scoring"):
        runner.check_form()


def test_export_evidence_on_synthetic_respondents(tmp_path, monkeypatch):
    import importlib
    import sqlite3

    import joblib
    import numpy as np
    import pandas as pd
    import xgboost as xgb

    from lib.constants import ITEM_COLUMNS, QUANTILE_NAME_LIST
    from lib.imago import ImagoRegressor, features, item_centers
    from lib.mini_ipip import flatten_mini_ipip_items, load_mini_ipip_mapping
    from lib.scoring import raw_score_to_percentile
    from lib.splits import assign_splits

    exporter = importlib.import_module("pipeline.11_export_onnx")
    copy_inputs(tmp_path)
    shutil.copytree(ROOT / evidence.FIXTURE, tmp_path / evidence.FIXTURE)
    monkeypatch.chdir(tmp_path)
    for path in [evidence.DATA, evidence.MODEL, evidence.BUNDLE]:
        path.mkdir(parents=True)
    atomic_json(evidence.DATA / "item_info.json", {"item_pool": []})
    ids = flatten_mini_ipip_items(load_mini_ipip_mapping(evidence.MAPPING))
    config = evidence.read(evidence.FIXTURE / "config.json")
    config["primary_form"] = {"items": ids}
    atomic_json(evidence.BUNDLE / "config.json", config)
    x = np.random.default_rng(445).integers(1, 6, (512, 50)).astype(np.float32)
    frame = pd.DataFrame(x, columns=ITEM_COLUMNS)
    frame["respondent_id"] = np.arange(len(x))
    frame["country"] = "AA"
    with sqlite3.connect("data/processed/ipip_bffm.db") as con:
        frame.to_sql("responses", con, index=False)
    labels = assign_splits(frame.respondent_id)
    ctr = item_centers(x[labels == "train"])
    models = {}
    for j, d in enumerate(DOMAINS):
        y = x[:, j * 10 : (j + 1) * 10].mean(1)
        frame[d + "_score"] = y
        frame[d + "_percentile"] = raw_score_to_percentile(y, d, config["norms"])
        fit = labels == "train"
        model = xgb.XGBRegressor(n_estimators=4, n_jobs=1, max_depth=2).fit(
            features(x[fit], ctr), y[fit]
        )
        for k in QUANTILE_NAME_LIST:
            key = d + "_" + k
            models[key] = ImagoRegressor(model, ctr)
            joblib.dump(models[key], evidence.MODEL / f"quantile_{key}.joblib")
    for label in ["train", "test"]:
        frame.loc[labels == label].to_parquet(evidence.DATA / f"{label}.parquet")
    parts = exporter.convert_to_onnx(models)
    merged = exporter.merge_onnx_models(parts)
    exporter.validate_merged_parity(merged, parts)
    (evidence.BUNDLE / "model.onnx").write_bytes(merged.SerializeToString())
    study = evidence.Study()
    with ThreadPoolExecutor(max_workers=3) as pool:
        parallel = evidence.Study(pool, 3)
        np.testing.assert_array_equal(parallel.predict(x), study.predict(x))
        parallel.score()
    assert evidence.read("runtime/golden_vectors.json")["expected"]
    assert evidence.read("analysis/scores.json")["overall"]["mae"] > 0
    assert evidence.read("analysis/scores.json")["random20"]["mae"] > 0

    # Spawn the same way the Mac runner does and check the sampled row order.
    simulator = importlib.import_module("pipeline.10_simulate")
    args = dict(
        test_df=frame.loc[labels == "test"],
        domain_models=evidence.load_domain_models(evidence.MODEL),
        models_dir=evidence.MODEL,
        item_info={"first_item": {"id": ids[0]}, "item_pool": []},
        config=simulator.AdaptiveConfig(min_items=1, max_items=1, use_sem_stopping=False),
        norms=config["norms"],
        n_sample=8,
    )
    monkeypatch.setenv("BFFM_IMAGO_WORKERS", "1")
    serial = simulator.run_simulation(**args)
    monkeypatch.setenv("BFFM_IMAGO_WORKERS", "2")
    assert simulator.run_simulation(**args) == serial

    # Exercise the complete enumeration logic on a trivial vectorized stand-in.
    def predict(v):
        raw = np.nan_to_num(v, nan=3).reshape(-1, 5, 10).mean(2)
        return np.stack([raw - 0.5, raw, raw + 0.5], axis=2)

    monkeypatch.setattr(study, "predict", predict)
    study.stress()
    stress = evidence.read("analysis/stress.json")
    assert sum(v["n"] for k, v in stress.items() if k.startswith("masks-")) == 2**20
    assert sum(len(v) for k, v in stress.items() if k.startswith("subsets-")) == 5 * 210
    assert stress["patterns-est"]["n"] == 625 * 32
    Path("checks/masks-0.json").write_text('{"n": 0}')
    study.stress()
    assert evidence.read("analysis/stress.json") == stress
    (evidence.BUNDLE / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Incompatible checkpoints"):
        study.stress()


def test_link_preserves_unrelated_files(tmp_path):
    destination = tmp_path / "accepted"
    sibling = tmp_path / "accepted.new"
    sibling.write_text("keep me")
    destination.write_text("user file")
    with pytest.raises(RuntimeError, match="non-link"):
        runner.link(tmp_path / "study", destination)
    assert destination.read_text() == "user file"
    destination.unlink()
    runner.link(tmp_path / "study", destination)
    assert destination.resolve() == tmp_path / "study"
    assert sibling.read_text() == "keep me"
