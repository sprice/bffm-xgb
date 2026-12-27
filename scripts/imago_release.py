"""Package or check a single accepted Imago study without changing that study."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.imago import atomic_json, sha
from lib.imago_identity import DEFAULT_VERSION, LEGACY_REPO, MODEL_ID, REPO
from lib.imago_onnx import optimize
from lib.imago_release import FILES, ROOT, documents, read
from scripts.imago_run import verify_outputs

SOURCE = Path("output/reference")
BUILD_INPUTS = (
    "Makefile",
    "scripts/publish_imago.py",
    "scripts/imago_release.py",
    "scripts/imago_verify.py",
    "scripts/imago_run.py",
    "scripts/imago_evidence.py",
    "lib/imago.py",
    "lib/imago_adaptive.py",
    "lib/imago_identity.py",
    "lib/imago_release.py",
    "lib/imago_onnx.py",
    "lib/constants.py",
    "lib/item_info.py",
    "lib/mini_ipip.py",
    "lib/sparsity.py",
    "python/inference.py",
    "uv.lock",
    "typescript/package-lock.json",
    "typescript/erf.ts",
    "templates/imago/README.md",
    "templates/imago/NOTICES.md",
    "LICENSE.md",
    "examples/imago/example.py",
    "examples/imago/example.ts",
)


def inputs(root: Path = ROOT) -> tuple[Path, str, Path, Path]:
    run_id = os.getenv("RUN_ID")
    if run_id is None:
        link = root / "reports/accepted"
        if not link.is_symlink() or not link.is_dir():
            raise ValueError("No accepted Imago study. Set RUN_ID to a passing run.")
        run_id = link.resolve().parents[1].name
    version = os.getenv("IMAGO_VERSION", DEFAULT_VERSION)
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{6}", run_id):
        raise ValueError("Invalid Imago RUN_ID")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Use a numeric IMAGO_VERSION such as 1.0.0")
    run = root / ".compact" / run_id
    if run.is_symlink() or not run.is_dir():
        raise ValueError(f"Missing local study {run_id}")
    if "RUN_ID" not in os.environ and (root / "reports/accepted").resolve() != run / SOURCE:
        raise ValueError("Unexpected accepted study location")
    return run, version, root / "output" / MODEL_ID, root / "reports" / MODEL_ID


def check_source(run: Path):
    state = read(run / "state.json")
    report = run / "report"
    decision = read(report / "acceptance.json")
    if (
        state["status"] != "passed"
        or state["count"] != len(state["done"])
        or state["runtime_failures"]
        or decision["passed"] is not True
        or decision["runtime_failures"]
        or decision["checks"].get("runtime_parity") is not True
        or any(value is not True for value in decision["checks"].values())
        or state["done"] != read(report / "checksums.json")
    ):
        raise ValueError(f"Study {run.name} has not passed all checks")
    verify_outputs(run, state)
    manifest = read(report / "manifest.json")
    required = {
        "checksums.json",
        "acceptance.json",
        "inputs.json",
        "mini_ipip_mapping.json",
        "provenance/export.json",
        "provenance/config.json",
        "analysis/scores.json",
        "analysis/stress.json",
    }
    if not required.issubset(manifest):
        raise ValueError("Incomplete study manifest")
    for name, digest in manifest.items():
        if sha(report / name) != digest:
            raise ValueError(f"Corrupt report file {name}")
    for src, target in {
        Path("inputs.json"): "inputs.json",
        SOURCE / "config.json": "provenance/config.json",
        SOURCE / "provenance.json": "provenance/export.json",
        Path("artifacts/mini_ipip_mapping.json"): "mini_ipip_mapping.json",
        Path("analysis/scores.json"): "analysis/scores.json",
        Path("analysis/stress.json"): "analysis/stress.json",
    }.items():
        if sha(run / src) != manifest[target]:
            raise ValueError(f"Mixed release sources for {target}")
    prov = read(run / SOURCE / "provenance.json")
    cfg = read(run / SOURCE / "config.json")["provenance"]
    model = run / SOURCE / "model.onnx"
    if (
        sha(model) != prov["artifacts"]["model_onnx_sha256"]
        or manifest["provenance/config.json"] != prov["artifacts"]["config_json_sha256"]
        or decision["bytes"] != model.stat().st_size
        or any(
            sha(run / "data/processed/canonical_v1" / f"{split}.parquet") != cfg[f"{split}_sha256"]
            for split in ("train", "val", "test")
        )
        or any(
            prov["export"][k] != cfg[k]
            for k in ("git_hash", "data_snapshot_id", "preprocessing_version")
        )
    ):
        raise ValueError("Imago source provenance mismatch")


def evaluate(run: Path, model: Path, stage: Path):
    # Study.stress writes relative checkpoints. Isolate it from both the checkout
    # and the existing run, including any cached results for the original model.
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        work = Path(tmp)
        (work / SOURCE).mkdir(parents=True)
        (work / "artifacts").mkdir()
        (work / SOURCE / "model.onnx").symlink_to(model)
        for name in ("data", "artifacts/mini_ipip_mapping.json", "output/reference/config.json"):
            (work / name).symlink_to(run / name)
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts/imago_verify.py"), str(run)],
            cwd=work,
            env=env,
            check=True,
        )
        (work / "verification.json").replace(stage / "verification.json")


def run_examples(files: dict[str, bytes]):
    """Execute only examples which have already matched the reviewed source."""
    modules = ROOT / "typescript/node_modules"
    if read(modules / "onnxruntime-node/package.json")["version"] != "1.24.1":
        raise ValueError("Run make setup-typescript with the checked-in lockfile first")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, content in files.items():
            (work / name).write_bytes(content)
        (work / "node_modules").symlink_to(modules, target_is_directory=True)
        (work / "package.json").write_text('{"type":"module"}')
        for command in (
            [sys.executable, "-I", "example.py"],
            ["node", "--experimental-strip-types", "example.ts"],
        ):
            result = subprocess.run(
                command, cwd=work, check=True, stdout=subprocess.PIPE, text=True
            )
            print(f"{command[-1]}: {result.stdout.strip().splitlines()[-1]}", flush=True)


def snapshot(output: Path, names=FILES):
    entries = {p.name for p in output.iterdir()}
    # Importing the sample scorer locally creates this interpreter cache.
    cache = output / "__pycache__"
    if (
        cache.is_dir()
        and not cache.is_symlink()
        and all(
            not p.is_symlink()
            and p.is_file()
            and re.fullmatch(r"example[.][a-zA-Z0-9.-]+[.]pyc", p.name)
            for p in cache.iterdir()
        )
    ):
        entries.discard(cache.name)
    if (
        output.is_symlink()
        or entries != set(names)
        or any((output / k).is_symlink() or not (output / k).is_file() for k in names)
    ):
        raise ValueError("Unexpected, missing or non-regular Imago release files")
    return {k: (output / k).read_bytes() for k in names}


def build_hashes() -> dict[str, str]:
    return {k: sha(ROOT / k) for k in BUILD_INPUTS}


def manifest(run: Path, stage: Path, version: str, files: dict[str, bytes]):
    return dict(
        repo_id=REPO,
        version=version,
        run_id=run.name,
        study_manifest_sha256=sha(run / "report/manifest.json"),
        verification_sha256=sha(stage / "verification.json"),
        build_inputs=build_hashes(),
        files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )


def current_release(
    output: Path, reports: Path, *, allow_legacy_repo: bool = False
) -> tuple[dict, dict[str, bytes]]:
    names = {"verification.json", "release.json"}
    if (
        reports.is_symlink()
        or {p.name for p in reports.iterdir()} != names
        or any((reports / k).is_symlink() or not (reports / k).is_file() for k in names)
    ):
        raise ValueError("Expected only the two Imago reports")
    release = read(reports / "release.json")
    # An intact pre-adaptive package can be upgraded by package-imago.
    legacy = tuple(k for k in FILES if k != "adaptive.json")
    files = snapshot(output, legacy if set(release["files"]) == set(legacy) else FILES)
    if (
        (release["repo_id"] != REPO and not (allow_legacy_repo and release["repo_id"] == LEGACY_REPO))
        or release["verification_sha256"] != sha(reports / "verification.json")
        or release["files"] != {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    ):
        raise ValueError("Modified Imago files. Move both folders aside before rebuilding.")
    return release, files


def verify(run: Path, version: str, output: Path, reports: Path) -> dict[str, bytes]:
    check_source(run)
    release, files = current_release(output, reports)
    if set(files) != set(FILES) or release != manifest(run, reports, version, files):
        raise ValueError(
            "Release does not match the requested run, version or source. Check RUN_ID and IMAGO_VERSION, then run make package-imago."
        )
    checks = read(reports / "verification.json")
    if (
        checks["model_sha256"] != release["files"]["model.onnx"]
        or checks["source_sha256"] != sha(run / SOURCE / "model.onnx")
        or checks["stress_sha256"] != sha(run / "analysis/stress.json")
        or checks["metrics"]["mini"] != read(run / "analysis/scores.json")["overall"]
        or checks["rows"] != read(run / SOURCE / "config.json")["provenance"]["n_test"]
        or checks["raw_values_checked"] != checks["rows"] * 75
    ):
        raise ValueError("Verification evidence is inconsistent with this release")
    expected = documents(run, version, output / "model.onnx", checks)
    for name, content in expected.items():
        if files[name] != content:
            raise ValueError(f"Stale release file {name}")
    run_examples(files)
    return files


def installed_manifest(output: Path, reports: Path):
    if any(p.exists() or p.is_symlink() for p in (output, reports)):
        # Only the rebuild path accepts an intact package made for the personal account.
        return current_release(output, reports, allow_legacy_repo=True)[0]
    return None


def install(stage: Path, output: Path, reports: Path):
    # Restore both directories if any of the renames fails.
    with ExitStack() as rollback:
        for dest in (output, reports):
            candidate = stage / dest.parent.name
            if dest.exists():
                backup = stage / f"old-{dest.parent.name}"
                dest.rename(backup)
                rollback.callback(backup.rename, dest)
            candidate.rename(dest)
            rollback.callback(dest.rename, candidate)
        rollback.pop_all()


def package(run: Path, version: str, output: Path, reports: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    reports.parent.mkdir(parents=True, exist_ok=True)
    with (reports.parent / ".imago.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original_inputs = build_hashes()
        existing = installed_manifest(output, reports)
        if existing is not None:
            if tuple(map(int, version.split("."))) < tuple(
                map(int, existing["version"].split("."))
            ):
                raise ValueError(
                    "Refusing to downgrade the local Imago release. Set IMAGO_VERSION."
                )
            same_release = (existing["repo_id"], existing["run_id"], existing["version"]) == (
                REPO, run.name, version
            )
            if same_release and existing["build_inputs"] == original_inputs:
                return verify(run, version, output, reports)

        check_source(run)
        with tempfile.TemporaryDirectory(dir=reports.parent) as tmp:
            stage = Path(tmp)
            public, evidence = stage / "output", stage / "reports"
            public.mkdir()
            evidence.mkdir()
            model = public / "model.onnx"
            print(f"Optimizing {run.name}", flush=True)
            optimize(run / SOURCE / "model.onnx", model)
            evaluate(run, model, evidence)
            checks = read(evidence / "verification.json")
            for name, data in documents(run, version, model, checks).items():
                (public / name).write_bytes(data)
            atomic_json(
                evidence / "release.json", manifest(run, evidence, version, snapshot(public))
            )
            files = verify(run, version, public, evidence)
            if original_inputs != build_hashes():
                raise ValueError("Imago build inputs changed during packaging. Retry the build.")
            if installed_manifest(output, reports) != existing:
                raise ValueError("Imago release changed during packaging")
            install(stage, output, reports)
            return files


def main(action: str):
    run, version, output, reports = inputs()
    operation = package if action == "package-imago" else verify
    files = operation(run, version, output, reports)
    print(f"Verified {output}")
    if action == "preview-hf-imago":
        print(f"Offline preview for {REPO} v{version} from {run.name}")
        for name, data in files.items():
            print(f"{hashlib.sha256(data).hexdigest()}  {len(data):>10,}  {name}")
        print(f"{len(files)} files, {sum(map(len, files.values())):,} bytes. Nothing uploaded.")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        BadZipFile,
        subprocess.CalledProcessError,
    ) as exc:
        raise SystemExit(f"Imago release failed: {exc}") from None
