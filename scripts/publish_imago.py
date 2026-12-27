"""Explicit publication of the verified Imago bundle to its dedicated model repo."""

import json
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.imago_identity import MODEL_ID, REPO
from lib.imago_release import FILES
from scripts.imago_release import inputs, verify


def publish(api: HfApi, files: dict[str, bytes]) -> str:
    # The destination and the allowlist are independent of the research uploader.
    if REPO != "slowworks/imago" or set(files) != set(FILES):
        raise ValueError("Unexpected Imago destination or upload contents")
    config = json.loads(files["config.json"])
    if config["model_name"] != MODEL_ID:
        raise ValueError("Expected an Imago release")
    version = config["version"]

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
    token = get_token()
    if not token:
        raise SystemExit("Authenticate with hf auth login or set HF_TOKEN before publication.")
    files = verify(*inputs())
    print(f"Publishing {len(files)} verified files to {REPO}")
    api = HfApi(endpoint="https://huggingface.co", token=token)
    commit = publish(api, files)
    print(f"Verified https://huggingface.co/{REPO}/tree/{commit}")


if __name__ == "__main__":
    main()
