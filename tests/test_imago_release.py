"""Offline checks for graph packing, publication boundaries and standalone scoring."""

import importlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
import xgboost as xgb

from examples.imago.example import Imago
from lib.constants import DOMAINS, ITEM_COLUMNS, QUANTILE_NAME_LIST
from lib.imago import features, fit_head, item_centers
from lib.imago_identity import LEGACY_REPO, REPO
from lib.imago_onnx import optimize, session, verify_structure
from lib.imago_release import FILES, model_card, public_config, render
from scripts import imago_release as release
from scripts import publish_imago as publisher
from scripts.imago_verify import display_metrics


def test_display_metrics_round_predictions_only():
    # The first interval loses coverage when its upper limit rounds down.
    # The second contains the reference at its rounded lower limit.
    truth = np.array([[70.03, 20.0]])
    q = np.array([[[69.96, 70.01, 70.04], [20.02, 20.07, 20.15]]])
    original = q.copy()
    result = display_metrics(truth, q)
    assert result["coverage"] == 0.5
    assert result["mae"] == pytest.approx((0.03 + 0.1) / 2)
    np.testing.assert_array_equal(q, original)


@pytest.mark.parametrize("candidate", [None, 2])
def test_card_distinguishes_point_error_and_interval_coverage(monkeypatch, candidate):
    monkeypatch.setattr("lib.imago_release.RELEASE_CANDIDATE", candidate)
    forms = ("mini", "adaptive25", "fixed25", "full")
    metrics = {
        k: dict(mae=0.21, r=0.99, within10=1.0, coverage=0.91, width=1.2) for k in forms
    }
    metrics["full"]["within1"] = 0.9876
    metrics["conventional"] = dict(mae=9.0, r=0.9, within10=0.6)
    metrics["traits"] = {d: metrics["mini"] for d in ("ext", "agr", "est")}
    metrics["fixed25_traits"] = {d: dict(mae=0.20) for d in metrics["traits"]}
    metrics["adaptive25_traits"] = {
        "ext": dict(mae=0.17, coverage=0.92),
        "agr": dict(mae=0.23, coverage=0.89),
        "est": dict(mae=0.201, coverage=0.90),
    }
    checks = dict(
        metrics=metrics,
        rounded_metrics={k: dict(mae=0.22, coverage=0.89) for k in forms},
        rows=100,
        any_error_over_20=dict.fromkeys((*forms, "conventional"), 0.0),
        adaptive={"cap": 5},
    )
    config = dict(
        model_display_name="Imago",
        developer="Superfive",
        website="https://superfive.co",
        version="1.2.3",
    )
    digest = "6e8080885e4f87fc6f0dc91409c89ab08ad56c6a8b8c6a017f93077373aaa064"
    card = model_card(
        config, {"forms": {}}, [{"expected": {}}], checks, 500, 1000,
        training_inputs=digest if candidate else "other",
    )
    assert ("imago-training-20261214-121352-3b0cb5" in card) == (candidate is not None)
    tag = "imago-v1.2.3-rc.2" if candidate else "imago-v1.2.3"
    assert f"https://github.com/sprice/bffm-xgb/tree/{tag})" in card
    assert ("Release candidate 2" in card) == (candidate is not None)
    assert "estimates scores on the 50-item IPIP Big-Five Factor Markers questionnaire" in card
    assert "four-item scores in Imago's training sample" in card
    assert "| Mini-IPIP baseline (training sample norms) | 9.00 |" in card
    assert "| Extraversion | 0.21 | 0.20 | 0.17 | 92.00% |" in card
    assert "lower error for Extraversion but higher error for Agreeableness." in card
    assert "98.76% of Imago estimates were within one percentile point" in card
    assert "| Imago Full 50 | 1.20 | 91.00% | 89.00% | 0.22 |" in card
    assert "unrounded conventional scores" in card
    assert "https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip" in card
    assert "self-selected sample does not represent the general population" in card


@pytest.mark.parametrize("enhanced,constant", [(True, False), (False, False), (False, True)])
def test_pack_preserves_missing_routes_and_splits(tmp_path, enhanced, constant):
    exporter = importlib.import_module("pipeline.11_export_onnx")
    rng = np.random.default_rng(217)
    x = rng.integers(1, 6, (200, 50)).astype("f")
    y = np.full(len(x), 3.0) if constant else x[:, :10].mean(1)
    x[rng.random(x.shape) < 0.4] = np.nan
    x[0] = np.nan
    centers = item_centers(x) if enhanced else None
    a = features(x, centers)
    head = fit_head(
        xgb.XGBRegressor(n_estimators=6, max_depth=3, early_stopping_rounds=2, n_jobs=1),
        a,
        y,
        a,
        y,
        centers,
        tmp_path / "head.joblib",
    )
    tree = exporter.convert_to_onnx({"ext_q05": head})["ext_q05"]
    if constant:
        # Exercise a nonzero constant contribution in addition to the bias.
        attrs = {a.name: a for a in tree.graph.node[0].attribute}
        assert list(attrs["nodes_modes"].strings) == [b"LEAF"]
        attrs["target_weights"].floats[0] = 0.25
    graph = exporter.merge_onnx_models(
        {f"{d}_{q}": tree for d in DOMAINS for q in QUANTILE_NAME_LIST}
    )
    src = tmp_path / "before.onnx"
    dst = tmp_path / "after.onnx"
    src.write_bytes(graph.SerializeToString())
    optimize(src, dst)
    assert verify_structure(src, dst)["heads"] == 15
    predictions = [session(p).run(["scores"], {"input": x})[0] for p in (src, dst)]
    np.testing.assert_array_equal(*predictions)
    with pytest.raises(ValueError):
        optimize(src, dst)
    m = onnx.load(dst)
    n = next(n for n in m.graph.node if n.op_type == "TreeEnsemble")
    attr = next(a for a in n.attribute if a.name == "nodes_featureids")
    attr.ints[0] = (attr.ints[0] + 1) % 50
    onnx.save(m, dst)
    with pytest.raises(AssertionError):
        verify_structure(src, dst)


def test_examples_validate_and_reverse_once():
    scorer = Imago.__new__(Imago)
    scorer.config = dict(
        input=dict(feature_names=["ext1", "ext2"]),
        domains=DOMAINS,
        norms={d: dict(mean=3, sd=1) for d in DOMAINS},
        interval_scales={"mini_ipip": dict.fromkeys(DOMAINS, 1)},
    )
    scorer.questionnaire = dict(
        forms={"mini_ipip": dict(items=["ext1", "ext2"])},
        items={"ext1": dict(reverse_keyed=False), "ext2": dict(reverse_keyed=True)},
    )
    scorer.session = Mock()
    scorer.session.run.return_value = [np.array([[4, 2, 3] * 5], np.float32)]
    for bad in [True, 0, 6, 1.5, "2", None]:
        with pytest.raises(ValueError):
            scorer.predict("mini_ipip", {"ext1": bad, "ext2": 1})
    for bad_map in ({}, {"ext1": 2, "est2": 2}, {"ext1": 1, "ext2": 1, "ext3": 1}):
        with pytest.raises(ValueError):
            scorer.predict("mini_ipip", bad_map)
    scorer.session.run.assert_not_called()
    scores = scorer.predict("mini_ipip", {"ext2": 1, "ext1": 2})
    x = scorer.session.run.call_args.args[1]["input"]
    assert x[0, :2].tolist() == [2, 5] and np.isnan(x[0, 2:]).all()
    assert scores["ext"] == dict(percentile=50, lower=15.9, upper=84.1)


def test_public_identity_is_independent_of_frozen_export():
    source = dict(
        model_name="compact-xgboost",
        domains=DOMAINS,
        outputs=[f"{d}_{q}" for d in DOMAINS for q in QUANTILE_NAME_LIST],
        scores_output="scores",
        input=dict(feature_names=ITEM_COLUMNS),
        norms={},
        calibration={
            regime: {d: dict(scale_factor=1.0) for d in DOMAINS}
            for regime in ("sparse_20_balanced", "full_50")
        },
    )
    cfg = public_config(source, "1.0.0", "checksum")
    assert cfg["model_name"] == "imago"
    assert cfg["model_display_name"] == "Imago"
    assert cfg["developer"] == "Superfive"
    assert cfg["website"] == "https://superfive.co"
    assert cfg["model_file"] == "model.onnx"
    assert set(cfg["interval_scales"]) == {"mini_ipip", "adaptive_25", "bffm_50"}
    assert source["model_name"] == "compact-xgboost"


def test_release_resolution_is_pinned(tmp_path, monkeypatch):
    monkeypatch.delenv("RUN_ID", raising=False)
    monkeypatch.delenv("IMAGO_VERSION", raising=False)
    with pytest.raises(ValueError, match="No accepted"):
        release.inputs(tmp_path)
    run = tmp_path / ".compact/20261214-121352-3b0cb5"
    (run / release.SOURCE).mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/accepted").symlink_to(run / release.SOURCE)
    (tmp_path / "reports/latest").symlink_to(tmp_path / "other")
    assert release.inputs(tmp_path) == (
        run,
        "1.0.0",
        tmp_path / "output/imago",
        tmp_path / "reports/imago",
    )
    monkeypatch.setenv("RUN_ID", "../other")
    with pytest.raises(ValueError):
        release.inputs(tmp_path)
    monkeypatch.setenv("RUN_ID", run.name)
    monkeypatch.setenv("IMAGO_VERSION", "../1.0.0")
    with pytest.raises(ValueError):
        release.inputs(tmp_path)


def test_rejects_failed_study(tmp_path):
    (tmp_path / "state.json").write_text('{"status":"interrupted"}')
    (tmp_path / "report").mkdir()
    (tmp_path / "report/acceptance.json").write_text('{"passed":false}')
    with pytest.raises(ValueError, match="not passed"):
        release.check_source(tmp_path)


def test_whitelist_and_stale_template(tmp_path):
    for filename in FILES:
        (tmp_path / filename).write_bytes(b"content")
    assert len(release.snapshot(tmp_path)) == 10
    extra = tmp_path / "data.csv"
    extra.touch()
    with pytest.raises(ValueError):
        release.snapshot(tmp_path)
    extra.unlink()
    (tmp_path / "model.onnx").unlink()
    (tmp_path / "model.onnx").symlink_to(tmp_path / "LICENSE")
    with pytest.raises(ValueError):
        release.snapshot(tmp_path)
    tmpl = "<!-- BEGIN:thing -->\n<!-- END:thing -->"
    assert render(tmpl, {"thing": "OK"}) == "OK"
    for draft in [tmpl + tmpl, tmpl + "{{missing}}", tmpl.replace("thing", "other")]:
        with pytest.raises(ValueError):
            render(draft, {"thing": "OK"})


def test_candidate_rejected_before_authentication_or_network(monkeypatch):
    monkeypatch.setattr(publisher, "RELEASE_CANDIDATE", 2)
    token = Mock()
    api = Mock()
    monkeypatch.setattr(publisher, "get_token", token)
    with pytest.raises(ValueError, match="release candidate"):
        publisher.main()
    with pytest.raises(ValueError, match="release candidate"):
        publisher.publish(api, {})
    token.assert_not_called()
    assert not api.mock_calls


@pytest.fixture
def final_checkout(monkeypatch):
    monkeypatch.setattr(publisher, "RELEASE_CANDIDATE", None)
    git = Mock(side_effect=["a" * 40 + "\n", b""])
    remote = Mock(return_value=io.BytesIO(json.dumps({"sha": "a" * 40}).encode()))
    monkeypatch.setattr(publisher, "subprocess", SimpleNamespace(check_output=git))
    monkeypatch.setattr(publisher, "urlopen", remote)
    return git, remote


FINAL_CARD = b"[Source](https://github.com/sprice/bffm-xgb/tree/imago-v1.0.0)"


def test_final_source_resolves_exact_github_tag(final_checkout):
    _, remote = final_checkout
    publisher.check_final_source("1.0.0", FINAL_CARD)
    remote.assert_called_once_with(
        "https://api.github.com/repos/sprice/bffm-xgb/commits/refs/tags/imago-v1.0.0", timeout=15
    )


@pytest.mark.parametrize("problem", ["missing", "wrong", "dirty", "candidate", "stale"])
def test_upload_stops_before_hub_on_source_mismatch(final_checkout, problem):
    git, remote = final_checkout
    files = dict.fromkeys(FILES, b"test")
    files["config.json"] = b'{"model_name":"imago","version":"1.0.0"}'
    files["README.md"] = FINAL_CARD
    if problem == "missing":
        remote.side_effect = OSError("404")
    elif problem == "wrong":
        remote.return_value = io.BytesIO(b'{"sha":"other"}')
    elif problem == "dirty":
        git.side_effect = ["a" * 40, b"scripts/publish_imago.py"]
    elif problem == "candidate":
        files["README.md"] = b"Release candidate 2\n" + FINAL_CARD
    else:
        files["README.md"] = FINAL_CARD.replace(b"1.0.0", b"1.0.0-rc.2")
    api = Mock()
    with pytest.raises(ValueError, match="GitHub tag|tracked changes|final model card"):
        publisher.publish(api, files)
    assert not api.mock_calls


@pytest.fixture
def final_release(monkeypatch):
    monkeypatch.setattr(publisher, "RELEASE_CANDIDATE", None)
    monkeypatch.setattr(publisher, "check_final_source", Mock())


@pytest.fixture
def publication(tmp_path, final_release):
    files = dict.fromkeys(FILES, b"test")
    files["config.json"] = json.dumps(dict(model_name="imago", version="1.0.0")).encode()
    api = Mock()
    head = [".gitattributes"]
    committed = [".gitattributes", *files]
    api.model_info.side_effect = lambda _repo, *, revision, token: SimpleNamespace(
        id=REPO, sha=revision or "parent", private=False, gated=False
    )
    api.list_repo_files.side_effect = lambda _repo, *, revision, token: (
        committed if revision == "new" else head
    )
    api.create_commit.return_value = SimpleNamespace(oid="new")
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    api.hf_hub_download.side_effect = (
        lambda _repo, name, *, revision, token, force_download: str(tmp_path / name)
    )
    return api, files, head, committed


def test_upload_only_verified_bytes(publication, monkeypatch):
    monkeypatch.setenv("HF_REPO_ID", "shawnprice/bffm-xgb")
    monkeypatch.setenv("RESET", "1")
    api, files, head, _committed = publication
    with pytest.raises(ValueError):
        publisher.publish(api, {**files, "raw.csv": b"private"})
    with pytest.raises(ValueError, match="Expected an Imago"):
        publisher.publish(api, {**files, "config.json": b'{"model_name":"bffm-xgb"}'})
    api.create_repo.assert_not_called()
    assert publisher.publish(api, files) == "new"
    args = api.create_commit.call_args.kwargs
    assert args["repo_id"] == REPO == "slowworks/imago"
    assert args["parent_commit"] == "parent"
    assert {op.path_in_repo: op.path_or_fileobj for op in args["operations"]} == files
    api.model_info.assert_any_call(REPO, revision="new", token=False)
    api.list_repo_files.assert_any_call(REPO, revision="new", token=False)
    assert api.hf_hub_download.call_count == len(files)
    for name in files:
        api.hf_hub_download.assert_any_call(
            REPO, name, revision="new", token=False, force_download=True
        )
    head.extend(files)
    assert publisher.publish(api, files) == "parent"
    api.list_repo_files.assert_called_with(REPO, revision="parent", token=False)
    for name in files:
        api.hf_hub_download.assert_any_call(
            REPO, name, revision="parent", token=False, force_download=True
        )
    with pytest.raises(ValueError, match="example.py.*differs"):
        publisher.publish(api, {**files, "example.py": b"edited"})
    with pytest.raises(ValueError, match="newer"):
        publisher.publish(api, {**files, "config.json": b'{"model_name":"imago","version":"0.9.0"}'})
    head.append("reference/model.onnx")
    with pytest.raises(ValueError, match="Unexpected remote"):
        publisher.publish(api, files)
    api.create_commit.assert_called_once()
    api.create_repo.assert_not_called()
    api.delete_repo.assert_not_called()


@pytest.mark.parametrize("private,gated", [(True, False), (False, "auto"), (False, "manual"), (None, False)])
def test_upload_requires_public_ungated_destination(publication, private, gated):
    api, files, _head, _committed = publication
    api.model_info.side_effect = None
    api.model_info.return_value = SimpleNamespace(id=REPO, sha="parent", private=private, gated=gated)
    with pytest.raises(ValueError, match="public and ungated"):
        publisher.publish(api, files)
    api.create_commit.assert_not_called()


@pytest.mark.parametrize("bad_tree", ["missing", "extra"])
def test_upload_checks_exact_public_tree(publication, bad_tree):
    api, files, _head, committed = publication
    if bad_tree == "missing":
        committed.remove("README.md")
    else:
        committed.append("raw.csv")
    with pytest.raises(RuntimeError, match="Commit new was created but public verification failed"):
        publisher.publish(api, files)
    api.hf_hub_download.assert_not_called()


def test_retry_checks_anonymous_download_without_another_commit(publication, tmp_path):
    api, files, head, _committed = publication
    download = api.hf_hub_download.side_effect
    api.hf_hub_download.side_effect = OSError("Public download interrupted")
    with pytest.raises(RuntimeError, match="Commit new was created.*Public download interrupted"):
        publisher.publish(api, files)

    head.extend(files)
    api.hf_hub_download.side_effect = download
    (tmp_path / "model.onnx").write_bytes(b"unexpected bytes")
    with pytest.raises(ValueError, match="model.onnx.*differs"):
        publisher.publish(api, files)
    (tmp_path / "model.onnx").write_bytes(files["model.onnx"])
    assert publisher.publish(api, files) == "parent"
    api.create_commit.assert_called_once()


def test_personal_repo_is_never_a_publish_target(monkeypatch, final_release):
    api = Mock()
    files = dict.fromkeys(FILES, b"test")
    files["config.json"] = b'{"model_name":"imago","version":"1.0.0"}'
    api.model_info.return_value = SimpleNamespace(id="shawnprice/imago", sha="parent")
    with pytest.raises(ValueError, match="repository identity"):
        publisher.publish(api, files)
    api.create_commit.assert_not_called()
    api.reset_mock()
    monkeypatch.setattr(publisher, "REPO", "shawnprice/imago")
    with pytest.raises(ValueError, match="destination"):
        publisher.publish(api, files)
    assert not api.mock_calls


def test_no_token_no_network(monkeypatch, final_release):
    monkeypatch.setattr(publisher, "get_token", lambda: None)
    api = Mock()
    monkeypatch.setattr(publisher, "HfApi", api)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        publisher.main()
    api.assert_not_called()


def test_no_partial_package_on_error(tmp_path, monkeypatch):
    run = tmp_path / "run"
    output = tmp_path / "output/imago"
    reports = tmp_path / "reports/imago"
    output.mkdir(parents=True)
    reports.mkdir(parents=True)
    (run / "report").mkdir(parents=True)
    (run / "report/manifest.json").write_text("{}")
    (reports / "verification.json").write_text("{}")
    for name in FILES:
        (output / name).write_bytes(b"previous")
    previous = release.manifest(run, reports, "0.9.0", release.snapshot(output))
    release.atomic_json(reports / "release.json", previous)
    monkeypatch.setattr(release, "check_source", lambda p: None)
    monkeypatch.setattr(release, "optimize", lambda src, dst: dst.write_bytes(b"candidate"))
    monkeypatch.setattr(release, "evaluate", Mock(side_effect=ValueError("parity failed")))
    with pytest.raises(ValueError, match="parity failed"):
        release.package(run, "1.0.0", output, reports)
    assert release.current_release(output, reports)[0] == previous
    with pytest.raises(ValueError, match="downgrade"):
        release.package(run, "0.8.0", output, reports)
    with monkeypatch.context() as patch:
        patch.setattr(release, "build_hashes", lambda: {"template": "changed"})
        with pytest.raises(ValueError, match="parity failed"):
            release.package(run, "0.9.0", output, reports)
    assert release.current_release(output, reports)[0] == previous
    (output / "LICENSE").write_text("local edits")
    with pytest.raises(ValueError, match="Modified"):
        release.package(run, "1.0.0", output, reports)
    assert (output / "LICENSE").read_text() == "local edits"


def test_install_rolls_back_both_directories(tmp_path):
    output = tmp_path / "output/imago"
    reports = tmp_path / "reports/imago"
    for dest in (output, reports):
        dest.mkdir(parents=True)
        (dest / "old").touch()
    stage = tmp_path / "stage"
    (stage / "output").mkdir(parents=True)
    (stage / "output/new").touch()
    # Missing staged reports fail after the public directory has been replaced.
    with pytest.raises(FileNotFoundError):
        release.install(stage, output, reports)
    assert (output / "old").exists() and (reports / "old").exists()
    (stage / "reports").mkdir()
    (stage / "reports/new").touch()
    release.install(stage, output, reports)
    assert (output / "new").exists() and (reports / "new").exists()


def test_research_workflows_skip_imago(tmp_path, monkeypatch):
    from scripts import manage_backup

    monkeypatch.setattr(manage_backup, "PACKAGE_ROOT", tmp_path)
    output = tmp_path / "output"
    variants = ["ablation_focused", "ablation_none", "reference"]
    for name in (*variants, "imago", "compact"):
        (output / name).mkdir(parents=True)
        (output / name / "config.json").write_text("{}")
    for module in ("pipeline.11_export_onnx", "pipeline.13_upload_hf"):
        research = importlib.import_module(module)
        assert research._discover_variants(output) == [(v, output / v) for v in variants]
    assert manage_backup._relative_targets() == [
        (output / v).relative_to(tmp_path) for v in variants
    ]


@pytest.mark.parametrize(
    "args",
    [["--variant", "imago"], ["--repo-id", REPO], ["--repo-id", LEGACY_REPO], ["--repo-id", "Imago"], []],
)
def test_research_uploader_cannot_reset_imago(tmp_path, monkeypatch, args):
    import sys

    import huggingface_hub

    upload = importlib.import_module("pipeline.13_upload_hf")
    api = Mock()
    monkeypatch.setattr(huggingface_hub, "HfApi", api)
    monkeypatch.setenv("HF_TOKEN", "synthetic")
    monkeypatch.setenv("HF_REPO_ID", "shawnprice/bffm-xgb")
    if args:
        # Even a valid research export must not let --reset touch Imago.
        (tmp_path / "reference").mkdir()
        (tmp_path / "reference/config.json").write_text("{}")
        monkeypatch.setattr(upload, "_validate_output_bundle", lambda _: [])
    (tmp_path / "imago").mkdir()
    (tmp_path / "imago/config.json").write_text("{}")
    monkeypatch.setattr(
        sys, "argv", ["13_upload_hf.py", "--reset", "--output-dir", str(tmp_path), *args]
    )
    with pytest.raises(SystemExit):
        upload.main()
    api.assert_not_called()


def test_no_publication_when_local_verification_fails(tmp_path, monkeypatch, final_release):
    monkeypatch.setattr(publisher, "get_token", lambda: "synthetic")
    monkeypatch.setattr(publisher, "inputs", lambda: (tmp_path, "1.0.0", tmp_path, tmp_path))
    monkeypatch.setattr(publisher, "verify", Mock(side_effect=ValueError("modified file")))
    api = Mock()
    monkeypatch.setattr(publisher, "HfApi", api)
    with pytest.raises(ValueError, match="modified file"):
        publisher.main()
    api.assert_not_called()


def test_first_install_does_not_discard_files_created_during_build(tmp_path, monkeypatch):
    run = tmp_path / "run"
    output = tmp_path / "output/imago"
    reports = tmp_path / "reports/imago"
    (run / "report").mkdir(parents=True)
    (run / "report/manifest.json").write_text("{}")
    monkeypatch.setattr(release, "check_source", lambda p: None)
    monkeypatch.setattr(release, "optimize", lambda src, dst: dst.write_bytes(b"candidate"))
    monkeypatch.setattr(
        release, "evaluate", lambda r, m, p: (p / "verification.json").write_text("{}")
    )
    monkeypatch.setattr(release, "documents", lambda *args: dict.fromkeys(FILES, b"candidate"))

    def concurrent_change(*args):
        output.mkdir()
        (output / "local.txt").write_text("keep")

    monkeypatch.setattr(release, "verify", concurrent_change)
    with pytest.raises((ValueError, FileNotFoundError)):
        release.package(run, "1.0.0", output, reports)
    assert (output / "local.txt").read_text() == "keep"


def test_example_rejects_mismatched_model_before_loading(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"unrelated")
    (tmp_path / "config.json").write_text('{"model_sha256":"other"}')
    (tmp_path / "questionnaire.json").write_text("{}")
    with pytest.raises(ValueError, match="does not match"):
        Imago(tmp_path)


@pytest.mark.parametrize("personal", [False, True])
def test_previous_package_can_be_replaced_only_when_intact(tmp_path, monkeypatch, personal):
    run = tmp_path / "run"
    output = tmp_path / "output/imago"
    reports = tmp_path / "reports/imago"
    output.mkdir(parents=True)
    reports.mkdir(parents=True)
    (run / "report").mkdir(parents=True)
    (run / "report/manifest.json").write_text("{}")
    (reports / "verification.json").write_text("{}")
    previous = {k: b"previous" for k in FILES if personal or k != "adaptive.json"}
    for name, content in previous.items():
        (output / name).write_bytes(content)
    manifest = release.manifest(run, reports, "1.0.0", previous)
    if personal:
        manifest["repo_id"] = "shawnprice/imago"
    else:
        manifest["build_inputs"].pop("lib/imago_adaptive.py")
    release.atomic_json(reports / "release.json", manifest)
    monkeypatch.setattr(release, "check_source", lambda _: None)
    with pytest.raises(ValueError, match="Modified" if personal else "does not match"):
        release.verify(run, "1.0.0", output, reports)
    monkeypatch.setattr(release, "optimize", Mock(side_effect=ValueError("started rebuild")))
    with pytest.raises(ValueError, match="started rebuild"):
        release.package(run, "1.0.0", output, reports)
    (output / "README.md").write_text("keep this edit")
    with pytest.raises(ValueError, match="Modified"):
        release.package(run, "1.0.0", output, reports)
    assert (output / "README.md").read_text() == "keep this edit"


def test_research_export_preserves_standalone_and_accepted_study(tmp_path, monkeypatch):
    exporter = importlib.import_module("pipeline.11_export_onnx")
    monkeypatch.setattr(exporter, "PACKAGE_ROOT", tmp_path)
    output = tmp_path / "output"
    release_dir = output / "imago"
    release_dir.mkdir(parents=True)
    model = release_dir / "model.onnx"
    model.write_bytes(b"keep")
    study = tmp_path / ".compact/run/output/reference"
    study.mkdir(parents=True)
    (tmp_path / "alias").symlink_to(study)
    for path in (output, release_dir, tmp_path / "alias", tmp_path / "reports/imago"):
        with pytest.raises(ValueError, match="Imago|package-imago"):
            exporter.save_onnx_file(None, path)
    assert model.read_bytes() == b"keep"
    exporter._guard_research_destination(output, replace_tree=False)
    (output / "README.md").symlink_to(release_dir / "README.md")
    with pytest.raises(ValueError, match="linked README"):
        exporter._guard_research_destination(output, replace_tree=False)
    exporter._guard_research_destination(output / "reference", replace_tree=True)


def test_pre_imago_backup_cannot_replace_release(tmp_path, monkeypatch):
    from scripts import manage_backup as backup

    root = tmp_path / ".backup"
    manifest = root / "manifest.json"
    monkeypatch.setattr(backup, "PACKAGE_ROOT", tmp_path)
    monkeypatch.setattr(backup, "BACKUP_ROOT", root)
    monkeypatch.setattr(backup, "MANIFEST_PATH", manifest)
    for folder, content in ((root, "previous"), (tmp_path, "current")):
        (folder / "output/imago").mkdir(parents=True)
        (folder / "output/imago/config.json").write_text(content)
    (root / "output/README.md").write_text("restore")
    manifest.write_text(json.dumps({"paths": ["output/imago", "output/README.md"]}))
    assert backup.restore(force=True) == 0
    assert (tmp_path / "output/imago/config.json").read_text() == "current"
    assert (tmp_path / "output/README.md").read_text() == "restore"
    manifest.write_text(json.dumps({"paths": ["output"]}))
    assert backup.restore(force=True) == 1
    assert (tmp_path / "output/imago/config.json").read_text() == "current"


def test_importing_example_does_not_change_upload_contents(tmp_path):
    for filename in FILES:
        (tmp_path / filename).write_bytes(b"content")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "example.cpython-314.pyc").write_bytes(b"compiled")
    assert set(release.snapshot(tmp_path)) == set(FILES)
    (cache / "notes.md").write_text("keep")
    with pytest.raises(ValueError):
        release.snapshot(tmp_path)


def test_example_rejects_mixed_questionnaire(tmp_path):
    import hashlib

    (tmp_path / "model.onnx").write_bytes(b"example")
    (tmp_path / "questionnaire.json").write_text("{}")
    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(model_sha256=hashlib.sha256(b"example").hexdigest(), questionnaire_sha256="other")
        )
    )
    with pytest.raises(ValueError, match="questionnaire.json"):
        Imago(tmp_path)
