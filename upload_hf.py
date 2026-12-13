"""Publish a trained adapter only after explicit review and --confirm-upload."""

import argparse
import json
import os
from pathlib import Path

from train import PROFILES, ROOT


def upload(project, local_path=None, confirm=False, private=True):
    folder = Path(local_path) if local_path else ROOT / "outputs" / project
    manifest_path = folder / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Training manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = PROFILES[project]["hub"]
    if manifest.get("project") != project or manifest.get("hub_target") != expected:
        raise ValueError("Training manifest does not match requested Hugging Face target")
    if not (folder / "adapter_config.json").is_file():
        raise FileNotFoundError("LoRA adapter_config.json missing; no complete adapter to upload")
    if not confirm:
        print(f"Dry run: would upload {folder} to {expected}. Pass --confirm-upload after review.")
        return
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    api = HfApi(token=token)
    try:
        existing = api.repo_info(expected, repo_type="model")
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and not existing.private and private:
        raise ValueError("Target repository is public. Review data rights, then pass --public explicitly")
    api.create_repo(expected, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=expected, repo_type="model",
                      commit_message=f"Update reviewed {project} LoRA adapter")
    print(f"Uploaded {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=PROFILES, required=True)
    parser.add_argument("--local-path", type=Path)
    parser.add_argument("--confirm-upload", action="store_true")
    parser.add_argument("--public", action="store_true", help="Only after reviewing data rights")
    options = parser.parse_args()
    upload(options.project, options.local_path, options.confirm_upload, not options.public)
