"""Upload a verified GGUF build and its model card to a separate Hugging Face repo."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from model_cards import gguf_card

TARGETS = {
    ("denglish", False): "phgrouptechs/Denglish-8B-Instruct-GGUF",
    ("hotel-agent", True): "phgrouptechs/hotel-agent-demo-GGUF",
}


def upload(folder: Path, *, confirm: bool = False, public: bool = False) -> str:
    manifest_path = folder / "gguf_build_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project = manifest.get("project")
    demo = manifest.get("demo_only") is True
    target = TARGETS.get((project, demo))
    if not target:
        raise ValueError("Only Denglish and isolated hotel-agent DEMO/SANDBOX GGUF uploads are supported")
    if demo and public:
        raise ValueError("DEMO/SANDBOX GGUF must stay private")
    if manifest.get("cpu_smoke_test") != "passed":
        raise ValueError("CPU smoke test must pass before upload")
    filename = manifest["gguf_file"]
    if Path(filename).name != filename or not filename.endswith(".gguf"):
        raise ValueError("Invalid GGUF filename in manifest")
    artifact = folder / filename
    if artifact.stat().st_size < 1024:
        raise ValueError("GGUF artifact is too small")
    with artifact.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF header")
        digest = hashlib.sha256()
        stream.seek(0)
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != manifest.get("sha256"):
        raise ValueError("GGUF SHA-256 does not match build manifest")
    card = gguf_card(manifest, target)
    if not confirm:
        print(f"Dry run: would upload {artifact} and README.md to {target}; private={not public}")
        return target
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN with write access is required")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        existing = api.repo_info(target, repo_type="model")
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and existing.private == public:
        raise ValueError("Existing repository visibility differs from requested visibility")
    try:
        api.create_repo(target, repo_type="model", private=not public, exist_ok=True)
        api.upload_file(path_or_fileobj=str(artifact), path_in_repo=filename,
                        repo_id=target, repo_type="model", commit_message="Upload verified CPU GGUF")
        api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md",
                        repo_id=target, repo_type="model", commit_message="Document GGUF build")
        api.upload_file(path_or_fileobj=str(manifest_path), path_in_repo="gguf_build_manifest.json",
                        repo_id=target, repo_type="model", commit_message="Record GGUF checksum")
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code == 403:
            raise PermissionError(f"HF_TOKEN cannot write to {target}") from None
        raise
    print(f"Uploaded {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--confirm-upload", action="store_true")
    parser.add_argument("--public", action="store_true", help="Only for reviewed Denglish GGUF")
    args = parser.parse_args()
    upload(args.folder, confirm=args.confirm_upload, public=args.public)
