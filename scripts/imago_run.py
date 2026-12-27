"""Orchestrate one local Mini-IPIP study in an isolated, resumable directory."""

from __future__ import annotations

import fcntl
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lib.config import load_config_with_base
from lib.constants import DOMAIN_CSV_TO_INTERNAL, ITEM_TEXTS, REVERSE_KEYED
from lib.imago import atomic_json, sha
from lib.mini_ipip import flatten_mini_ipip_items, load_mini_ipip_mapping

STORE = ROOT / ".compact"
DATA = "data/processed/canonical_v1"
EVAL = "artifacts/variants/reference"
MODEL = "models/reference"
OUT = "output/reference"
PY = sys.executable


def read(path):
    return json.loads(path.read_text())


def link(target, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not dest.is_symlink():
        raise RuntimeError(f"Refusing to replace a non-link at {dest}")
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}")
    tmp.symlink_to(os.path.relpath(target, dest.parent))
    try:
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def inputs():
    # Whitelist source only. In particular never copy a prior split, tuning result
    # or release bundle from the checkout into a new study.
    dirs = [
        "lib",
        "pipeline",
        "scripts",
        "configs",
        "templates",
        "python",
        "typescript",
        "web",
        "tests/fixtures/golden",
    ]
    names = [
        ".python-version",
        "pyproject.toml",
        "uv.lock",
        "Makefile",
        "artifacts/mini_ipip_mapping.json",
        "artifacts/historical_mini.json",
    ]
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z", "--", *dirs, *names], cwd=ROOT)
        .decode()
        .split("\0")
    )
    # Include the training sources even in a checkout with unstaged renames.
    # Never sweep arbitrary untracked files into a study.
    required = {
        "configs/imago.yaml",
        "lib/imago.py",
        "lib/imago_identity.py",
        "lib/imago_search.py",
        "scripts/imago_run.py",
        "scripts/imago_evidence.py",
    }
    # web/model is a tracked symlink to the historical release directory.
    sources = {f for f in tracked if f and f != "web/model" and (ROOT / f).is_file()}
    return {f: sha(ROOT / f) for f in sorted(sources | required)}


def cpu_plan(cores: int, memory: int) -> dict[str, int]:
    # The augmented feature matrix is shared. Reserve 6 GiB for the OS,
    # shared data and Python, then budget 2 GiB per fit or 1 GiB per evaluator.
    spare_gib = max(1, memory // 2**30 - 6)
    domains = min(5, cores, max(1, spare_gib // 2))
    return dict(threads=cores, domains=domains, workers=min(cores, spare_gib))


def resources():
    cores = os.cpu_count() or 1
    if sys.platform == "darwin":
        memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    else:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return dict(
        cores=cores,
        **cpu_plan(cores, memory),
        memory=memory,
        python=platform.python_version(),
        platform=platform.platform(),
        node=subprocess.check_output(["node", "-v"], text=True).strip(),
        npm=subprocess.check_output(["npm", "-v"], text=True).strip(),
        expected_norms=sha(ROOT / "artifacts/ipip_bffm_norms.json"),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    )


def check_form():
    path = ROOT / "artifacts/mini_ipip_mapping.json"
    mapping = load_mini_ipip_mapping(path)
    items = read(path)["items"]
    canonical = read(ROOT / "tests/fixtures/golden/canonical_items.json")
    ids = flatten_mini_ipip_items(mapping)
    if ids != [item["id"] for item in items] or ids != canonical["mini_ipip_20"]:
        raise ValueError("Mini-IPIP training, questionnaire and fixture items disagree")
    reverse = {
        f"{DOMAIN_CSV_TO_INTERNAL[domain]}{number}"
        for domain, numbers in REVERSE_KEYED.items()
        for number in numbers
    }
    for item in items:
        key = item["id"]
        if item.get("text") != ITEM_TEXTS[key]:
            raise ValueError(f"Mini-IPIP prompt mismatch for {key}")
        expected = key in reverse
        if item["reverse_keyed"] != expected or canonical["reverse_keyed"][key] != expected:
            raise ValueError(f"Mini-IPIP reverse scoring mismatch for {key}")


def preflight():
    check_form()
    for tool in ["node", "npm", "git"]:
        if not shutil.which(tool):
            raise RuntimeError(f"Missing {tool}. See docs/imago.md for prerequisites.")
    env = resources()
    if tuple(map(int, str(env["node"]).lstrip("v").split(".")[:2])) < (22, 12):
        raise RuntimeError("Use Node.js 22.12 or newer")
    if shutil.disk_usage(ROOT).free < 8 * 2**30:
        raise RuntimeError("Free at least 8 GiB for data and checkpoints")
    # Check native libraries and JS builds before any expensive work.
    probe = subprocess.run(
        [
            PY,
            "-c",
            "import xgboost,onnxruntime,onnxmltools,pyarrow,optuna,matplotlib,pytest,sqlalchemy",
        ]
    )
    if probe.returncode:
        raise RuntimeError(
            "Python native library check failed. On macOS check libomp (brew install libomp)."
        )
    return env


def setup_js(base):
    for package in ("typescript", "web"):
        for cmd in [
            ["npm", "ci", "--include=dev", "--no-audit", "--no-fund"],
            ["npm", "run", "build"],
        ]:
            subprocess.run(cmd, cwd=base / package, check=True)
        fixture = str(base / "tests/fixtures/golden")
        subprocess.run(
            ["npm", "test", *(["--", "src/server"] if package == "web" else [])],
            cwd=base / package,
            check=True,
            env=dict(
                os.environ, MODEL_DIR=fixture, BFFM_FIXTURE_DIR=fixture, REQUIRE_ARTIFACTS="1"
            ),
        )


def plan(env, policy):
    cpu = ["--n-jobs", str(env["threads"])]
    config = ["--config", "configs/imago.yaml", "--data-dir", DATA]
    pred = ["--model-dir", MODEL, "--data-dir", DATA, "--artifacts-dir", EVAL]

    def stage(name, *args):
        return [PY, "pipeline/" + name + ".py", *args]

    return [
        (
            "download",
            stage("01_download"),
            [
                "data/raw/IPIP-FFM-data-8Nov2018.zip",
                "data/raw/IPIP-FFM-data-8Nov2018/data-final.csv",
            ],
        ),
        (
            "load",
            stage("02_load_sqlite"),
            ["data/processed/ipip_bffm.db", "data/processed/load_metadata.json"],
        ),
        (
            "norms",
            stage("03_compute_norms"),
            ["artifacts/ipip_bffm_norms.json", "artifacts/ipip_bffm_norms.meta.json"],
        ),
        # Check the computed values against the independent, committed train-only lock.
        (
            "norms-check",
            stage(
                "03_compute_norms",
                "--check",
                "--output",
                str(ROOT / "artifacts/ipip_bffm_norms.json"),
            ),
            [],
        ),
        (
            "prepare",
            stage("04_prepare_data", "--output-dir", DATA),
            [f"{DATA}/{s}.parquet" for s in ("train", "val", "test")]
            + [f"{DATA}/split_metadata.json"],
        ),
        (
            "correlations",
            stage("05_compute_correlations", "--data-dir", DATA),
            [
                f"{DATA}/{s}.json"
                for s in ("item_info", "item_correlations", "first_item", "reliability")
            ],
        ),
        (
            "tune",
            stage("06_tune", *config, *cpu, "--trials", str(policy["trials"])),
            [
                "artifacts/tuned_params.json",
                "artifacts/tuned_params.original.json",
                "optimization/*.json",
                "optimization/trials.csv",
            ],
        ),
        (
            "train",
            stage(
                "07_train",
                *config,
                *cpu,
                "--parallel-domains",
                str(env["domains"]),
                "--cv-parallel-folds",
                "1",
            ),
            [MODEL + "/*.joblib", MODEL + "/*.json"],
        ),
        ("validate", stage("08_validate", *pred), [EVAL + "/validation_results.json"]),
        (
            "baselines",
            stage("09_baselines", *pred, "--bootstrap-n", "1000"),
            [EVAL + "/baseline*.json", EVAL + "/*.csv", EVAL + "/ml_vs_averaging_comparison.json"],
        ),
        (
            "simulate",
            stage("10_simulate", *pred, "--n-sample", "5000"),
            [EVAL + "/simulation_results.json"],
        ),
        (
            "export",
            stage("11_export_onnx", *pred, "--output-dir", OUT),
            [OUT + "/model.onnx", OUT + "/*.json"],
        ),
        (
            "summary",
            [PY, "scripts/build_research_summary.py", "--strict", "--reference-only", "--imago"],
            ["artifacts/research_summary.json"],
        ),
        (
            "figures",
            stage("12_generate_figures", "--artifacts-dir", EVAL),
            ["figures/manifest.json", "figures/*.png", "figures/*.pdf"],
        ),
        (
            "provenance",
            [PY, "scripts/check_provenance.py", "--strict", "--full", "--reference-only"],
            [],
        ),
        (
            "validation-study",
            [PY, "scripts/imago_evidence.py", "score"],
            [
                "analysis/scores.json",
                "runtime/golden_vectors.json",
                "runtime/config.json",
                "runtime/model.onnx",
                "runtime/canonical_items.json",
            ],
        ),
        ("stress", [PY, "scripts/imago_evidence.py", "stress"], ["analysis/stress.json"]),
        ("python", [PY, "-m", "pytest", "python/test_inference.py", "-q"], []),
        ("typescript", ["npm", "--prefix", "typescript", "test"], []),
        ("web", ["npm", "--prefix", "web", "test", "--", "src/server"], []),
    ]


def fingerprints(base, patterns):
    hashes = {}
    for pattern in patterns:
        paths = list(base.glob(pattern))
        if not paths:
            raise RuntimeError(f"Missing output {pattern}")
        for p in paths:
            hashes[str(p.relative_to(base))] = sha(p)
    return hashes


def verify_outputs(base, state):
    for label, finished in state["done"].items():
        if fingerprints(base, finished["files"]) != finished["files"]:
            raise RuntimeError(f"Output changed after {label}. Refusing unsafe reuse.")


def run_step(base, state, step, runner):
    label, cmd, patterns = step
    if label in state["done"]:
        if fingerprints(base, patterns) != state["done"][label]["files"]:
            raise RuntimeError(f"Output changed since {label}. Refusing unsafe resume.")
        return
    state.update(stage=label, status="running", started=time.time())
    atomic_json(base / "state.json", state)
    print(f"\n--- {label} ({len(state['done']) + 1}/{state['count']})", flush=True)
    runner(cmd)
    state["done"][label] = dict(
        seconds=time.time() - state["started"], files=fingerprints(base, patterns)
    )
    atomic_json(base / "state.json", state)


def status(base):
    state = read(base / "state.json")
    print(
        f"{base.name}  {state['status']}  {state['stage']}   {len(state['done'])}/{state['count']} steps"
    )
    for label, done in state["done"].items():
        print(f"  {label:22} {done['seconds'] / 60:.1f} min")
    if state["status"] == "running":
        elapsed = time.time() - state["started"]
        print(f"Current stage {elapsed / 60:.1f} min. Log at {base}/run.log")
        db = base / "optimization/search.sqlite"
        if state["stage"] == "tune" and db.exists():
            with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
                n, seconds = con.execute(
                    "select count(*),sum((julianday(datetime_complete)-julianday(datetime_start))*86400) from trials where state='COMPLETE'"
                ).fetchone()
                print(f"Trials completed {n}/{state['trials']}")
                if n >= 3:
                    print(
                        f"Estimated remaining exploration {(state['trials'] - n) * seconds / n / 60:.1f} min, excluding finalists"
                    )
        if state["stage"] == "train":
            print(
                "Saved fold and final heads", len(list(base.glob("checkpoints/*/*.sha256"))), "/ 60"
            )


def execute(mode):
    if mode not in {"all", "resume", "status"}:
        raise ValueError("Expected all, resume or status")
    STORE.mkdir(exist_ok=True)
    current = STORE / "current"
    if mode == "status":
        if current.exists():
            status(current.resolve())
        else:
            print("No Imago run yet")
        return 0
    with (STORE / "run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another study is already active. Use make status-imago.") from None
        state: dict
        if mode == "resume":
            if not current.exists():
                raise RuntimeError("No Imago run found. Start with make all-imago.")
            base = current.resolve(strict=True)
            state = read(base / "state.json")
            # A completed study can be checked against its own snapshot after
            # a rename. Only an interrupted run will execute training code.
            frozen = read(base / "inputs.json")
            if fingerprints(base, frozen) != frozen:
                raise RuntimeError("Source files changed inside the saved study")
            if state["status"] == "passed":
                verify_outputs(base, state)
                print(f"Already passed. See {base / 'report/REPORT.md'}")
                return 0
            env = preflight()
            manifest = inputs()
            if read(base / "environment.json") != env or frozen != manifest:
                raise RuntimeError(
                    "Source, hardware or environment changed. Start a new make all-imago."
                )
        else:
            env = preflight()
            manifest = inputs()
            base = STORE / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
            for name in manifest:
                dest = base / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, dest)
            if fingerprints(base, manifest) != manifest:
                raise RuntimeError("Inputs changed while copying")
            atomic_json(base / "environment.json", env)
            atomic_json(base / "inputs.json", manifest)
            state = dict(done={}, created=time.time())
        policy = load_config_with_base(base / "configs/imago.yaml")["imago"]
        steps = plan(env, policy)
        state.update(count=len(steps), trials=policy["trials"], stage="setup", status="starting")
        atomic_json(base / "state.json", state)
        link(base, current)
        print(f"Run directory {base}. Use make status-imago or make resume-imago.", flush=True)
        print(
            f"Using {env['threads']} CPUs, {env['domains']} concurrent training domains "
            f"and up to {env['workers']} evaluation workers.",
            flush=True,
        )
        child_env = dict(
            os.environ,
            PYTHONPATH=str(base),
            MPLBACKEND="Agg",
            PYTHONUNBUFFERED="1",
            BFFM_IMAGO_WORKERS=str(env["workers"]),
            BFFM_IMAGO_DOMAINS=str(env["domains"]),
            VECLIB_MAXIMUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            BFFM_FIXTURE_DIR=str(base / "runtime"),
            MODEL_DIR=str(base / OUT),
            REQUIRE_ARTIFACTS="1",
        )
        child_env.pop("IPIP_BFFM_NORMS_PATH", None)
        child_env.pop("IPIP_BFFM_DATA_SNAPSHOT_ID", None)
        with (base / "run.log").open("a") as log:

            def run(cmd):
                # Match the OpenMP limit to each fit. Simulation workers each
                # predict one row at a time and never need nested threads.
                omp = int(env["threads"])
                if state["stage"] in {"tune", "train", "validate", "baselines", "validation-study"}:
                    omp //= int(env["domains"])
                elif state["stage"] == "simulate":
                    omp = 1
                print(" ".join(cmd), file=log, flush=True)
                with subprocess.Popen(
                    cmd,
                    cwd=base,
                    env=dict(child_env, OMP_NUM_THREADS=str(omp)),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    pass_fds=(lock.fileno(),),
                ) as proc:
                    assert proc.stdout
                    try:
                        for line in proc.stdout:
                            print(line, end="", flush=True)
                            print(line, end="", file=log, flush=True)
                    except BaseException:
                        proc.terminate()
                        raise
                    if proc.wait():
                        raise RuntimeError(f"{cmd[1]} exited {proc.returncode}. See {base}/run.log")

            try:
                setup_js(base)
                if inputs() != manifest or fingerprints(base, manifest) != manifest:
                    raise RuntimeError("Run inputs changed during setup")
                state["runtime_failures"] = []
                for step in steps:
                    try:
                        run_step(base, state, step, run)
                    except RuntimeError:
                        if step[0] not in {"python", "web", "typescript"}:
                            raise
                        # Preserve all scientific evidence if a wrapper fails.
                        # Failed runtime checks remain pending for make resume-imago.
                        state["runtime_failures"].append(step[0])
                if (
                    resources() != env
                    or inputs() != manifest
                    or fingerprints(base, manifest) != manifest
                ):
                    raise RuntimeError("Source or environment changed while running")
                state.update(stage="report", status="reporting")
                atomic_json(base / "state.json", state)
                run([PY, "scripts/imago_evidence.py", "report"])
                # A long study can outlive changes to the tested bundle or
                # evidence. Verify their recorded bytes before promotion.
                verify_outputs(base, state)
                passed = read(base / "report/acceptance.json")["passed"]
                link(base / "report", ROOT / "reports/latest")
                if passed:
                    link(base / OUT, ROOT / "reports/accepted")
                state["status"] = "passed" if passed else "failed acceptance"
                atomic_json(base / "state.json", state)
                print("Report at reports/latest/REPORT.md. Candidate at", base / OUT)
                return 0 if passed else 1
            except BaseException:
                state["status"] = "interrupted"
                atomic_json(base / "state.json", state)
                raise


if __name__ == "__main__":
    raise SystemExit(execute(sys.argv[1]))
