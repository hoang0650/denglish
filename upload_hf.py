"""Publish a trained adapter only after explicit review and --confirm-upload."""

import argparse
import json
import os
from pathlib import Path

from train import PROFILES, ROOT
from model_cards import adapter_card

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


DEMO_HUB = "phgrouptechs/hotel-agent-demo"


def upload(project, local_path=None, confirm=False, private=True, demo=False, card_only=False):
    if demo and project != "hotel-agent":
        raise ValueError("The demo upload route is only for hotel-agent")
    if demo and not private:
        raise ValueError("DEMO/SANDBOX artifacts must stay private")
    folder = Path(local_path) if local_path else ROOT / "outputs" / ("hotel-agent-demo" if demo else project)
    manifest_path = folder / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Training manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = DEMO_HUB if demo else PROFILES[project]["hub"]
    if manifest.get("project") != project or manifest.get("demo_only", False) is not demo:
        raise ValueError("Training manifest does not match requested project/demo mode")
    if manifest.get("hub_target") != (None if demo else expected):
        raise ValueError("Training manifest does not match requested Hugging Face target")
    files = upload_files(folder)
    card = adapter_card(project, manifest, folder, demo=demo)
    if not confirm:
        print(f"Dry run: would upload {['README.md'] if card_only else files + ['README.md']} from {folder} to {expected}. "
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
    if demo and existing is not None and not existing.private:
        raise ValueError("The demo target already exists publicly; refusing upload")
    try:
        api.create_repo(expected, repo_type="model", private=private, exist_ok=True)
        if not card_only:
            api.upload_folder(folder_path=str(folder), repo_id=expected, repo_type="model",
                              allow_patterns=files,
                              commit_message=f"Update reviewed {project} LoRA adapter")
        api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md",
                        repo_id=expected, repo_type="model",
                        commit_message=f"Document {project} {'demo ' if demo else ''}adapter")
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
    parser.add_argument("--demo", action="store_true", help="Private, isolated hotel-agent DEMO/SANDBOX repo")
    parser.add_argument("--card-only", action="store_true", help="Update README.md without uploading weights")
    options = parser.parse_args()
    upload(options.project, options.local_path, options.confirm_upload, not options.public,
           options.demo, options.card_only)
