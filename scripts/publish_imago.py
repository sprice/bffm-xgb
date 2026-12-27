"""Explicit publication of the verified Imago bundle to its dedicated model repo."""

import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import CommitOperationAdd, HfApi, get_token

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.imago_identity import MODEL_ID, RELEASE_CANDIDATE, REPO, SOURCE_REPO
from lib.imago_release import FILES, ROOT
from scripts.imago_release import inputs, verify


def require_final():
    if RELEASE_CANDIDATE is not None:
        raise ValueError("Cannot publish an Imago release candidate. Use make preview-hf-imago.")


def check_final_source(version: str, card: bytes):
    if not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version):
        raise ValueError("Expected a numeric Imago version")
    tag = f"imago-v{version}"
    link = f"(https://github.com/{SOURCE_REPO}/tree/{tag})"
    if link.encode() not in card or b"Release candidate" in card:
        raise ValueError(f"Expected a final model card linking to {tag}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "diff", "--name-only", head, "--"], cwd=ROOT):
        raise ValueError("Commit or set aside tracked changes before publishing Imago")
    # Resolve the exact public tag, including annotated tags, without local Git credentials.
    url = f"https://api.github.com/repos/{SOURCE_REPO}/commits/refs/tags/{tag}"
    try:
        with urlopen(url, timeout=15) as response:
            commit = json.load(response)["sha"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Cannot verify the public GitHub tag {tag}: {exc}") from exc
    if commit != head:
        raise ValueError(f"Public GitHub tag {tag} must point to the checked-out commit {head}")


def publish(api: HfApi, files: dict[str, bytes]) -> str:
    require_final()
    # The destination and the allowlist are independent of the research uploader.
    if REPO != "slowworks/imago" or set(files) != set(FILES):
        raise ValueError("Unexpected Imago destination or upload contents")
    config = json.loads(files["config.json"])
    if config["model_name"] != MODEL_ID:
        raise ValueError("Expected an Imago release")
    version = config["version"]
    check_final_source(version, files["README.md"])

    def public_revision(revision: str | None = None) -> str:
        info = api.model_info(REPO, revision=revision, token=False)
        if info.id.lower() != REPO or not info.sha or (revision and info.sha != revision):
            raise ValueError("Unexpected repository identity or revision")
        if info.private is not False or info.gated is not False:
            raise ValueError(f"{REPO} must be public and ungated")
        return info.sha

    def public_files(revision: str) -> set[str]:
        return set(api.list_repo_files(REPO, revision=revision, token=False)) - {".gitattributes"}

    def download_public_file(name: str, revision: str) -> bytes:
        # Force a fresh download so an authorized cache entry cannot prove public access.
        path = api.hf_hub_download(REPO, name, revision=revision, token=False, force_download=True)
        if not isinstance(path, str):
            raise ValueError("Expected a downloaded file")
        return Path(path).read_bytes()

    def verify_public_release(revision: str) -> None:
        public_revision(revision)
        names = public_files(revision)
        missing = sorted(set(files) - names)
        unexpected = sorted(names - set(files))
        if missing or unexpected:
            raise ValueError(f"Unexpected release file list at {revision} (missing {missing}, extra {unexpected})")
        for name, data in files.items():
            if download_public_file(name, revision) != data:
                raise ValueError(f"Remote file {name} at {revision} differs from the verified release")

    parent = public_revision()
    existing = public_files(parent)
    if existing - set(FILES):
        raise ValueError("Unexpected remote files. Refusing to overwrite or delete them.")

    if existing:
        if existing not in (set(FILES), set(FILES) - {"adaptive.json"}):
            raise ValueError("Expected an empty repository or a complete Imago release")
        previous = json.loads(download_public_file("config.json", parent))
        if previous["model_name"] != MODEL_ID:
            raise ValueError("Remote model is not Imago")
        if existing == set(FILES) and previous["version"] == version:
            verify_public_release(parent)
            return parent
        if tuple(map(int, previous["version"].split("."))) >= tuple(map(int, version.split("."))):
            raise ValueError("Choose a newer IMAGO_VERSION before replacing a release")

    # Send exactly the immutable bytes that passed local checks, in one commit.
    commit = api.create_commit(
        repo_id=REPO,
        repo_type="model",
        parent_commit=parent,
        commit_message=f"Release Imago by Superfive v{version}",
        operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=files[k]) for k in FILES],
    )
    print(f"Uploaded commit {commit.oid}. Checking public access on Hugging Face.")
    try:
        verify_public_release(commit.oid)
    except Exception as exc:
        raise RuntimeError(
            f"Commit {commit.oid} was created but public verification failed. "
            f"Check the reported error and retry with the same release. {exc}"
        ) from exc
    return commit.oid


def main():
    require_final()
    token = get_token()
    if not token:
        raise SystemExit("Authenticate with hf auth login or set HF_TOKEN before publication.")
    files = verify(*inputs())
    print(f"Publishing {len(files)} verified files to {REPO}")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    commit = publish(api, files)
    print(f"Verified https://huggingface.co/{REPO}/tree/{commit}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Imago publication stopped: {exc}") from None
