"""Publish a trained adapter only after explicit review and --confirm-upload."""

import argparse
import json
import os
from pathlib import Path

from train import PROFILES, ROOT

ADAPTER_FILES = {
    "adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
    "chat_template.jinja", "generation_config.json", "training_manifest.json",
}


def upload_files(folder):
    """Upload only final adapter/tokenizer files, never optimizer checkpoints."""
    files = sorted(path.name for path in folder.iterdir()
                   if path.is_file() and path.name in ADAPTER_FILES)
    if "adapter_config.json" not in files or not any(
        name in files for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError("Complete LoRA adapter weights are required before upload")
    return files


def upload(project, local_path=None, confirm=False, private=True):
    folder = Path(local_path) if local_path else ROOT / "outputs" / project
    manifest_path = folder / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Training manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("demo_only") is True:
        raise ValueError("DEMO/SANDBOX adapters cannot be uploaded to the production model repository")
    expected = PROFILES[project]["hub"]
    if manifest.get("project") != project or manifest.get("hub_target") != expected:
        raise ValueError("Training manifest does not match requested Hugging Face target")
    files = upload_files(folder)
    if not confirm:
        print(f"Dry run: would upload {files} from {folder} to {expected}. "
              "Pass --confirm-upload after review (and --public for a public target).")
        return
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
    api = HfApi(token=token)
    try:
        existing = api.repo_info(expected, repo_type="model")
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and not existing.private and private:
        raise ValueError("Target repository is public. Review data rights, then run "
                         f"python upload_hf.py --project {project} --confirm-upload --public")
    try:
        api.create_repo(expected, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=expected, repo_type="model",
                          allow_patterns=files,
                          commit_message=f"Update reviewed {project} LoRA adapter")
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code == 403:
            raise PermissionError(
                f"HF_TOKEN cannot write to {expected}. Use a Hugging Face write token "
                "or a fine-grained token with write access to this model repository, "
                "and check that its account can write in the repository namespace."
            ) from None
        raise
    print(f"Uploaded {expected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=PROFILES, required=True)
    parser.add_argument("--local-path", type=Path)
    parser.add_argument("--confirm-upload", action="store_true")
    parser.add_argument("--public", action="store_true", help="Only after reviewing data rights")
    options = parser.parse_args()
    upload(options.project, options.local_path, options.confirm_upload, not options.public)
