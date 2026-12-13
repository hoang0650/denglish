"""Dry-run or upload a validated pronunciation model bundle to Hugging Face.

Example: python upload_pronunciation_hf.py --confirm-upload
Requires HF_TOKEN; defaults to private phgrouptechs/denglish-pronunciation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DEFAULT_REPO = "phgrouptechs/denglish-pronunciation"


def inspect_bundle(folder: Path) -> dict:
    required = ["training_manifest.json", "scoring_head.safetensors", "vocab.json",
                "pronunciation_model.py", "predict_pronunciation.py", "preprocessor_config.json", "README.md",
                "audio_encoder/config.json", "audio_encoder/model.safetensors"]
    missing = [name for name in required if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete model bundle: {missing}")
    manifest = json.loads((folder / "training_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("task") != "audio_reference_pronunciation_regression"
            or manifest.get("human_labels_only") is not True
            or manifest.get("speaker_disjoint") is not True
            or not isinstance(manifest.get("eval_mae"), (float, int))
            or not isinstance(manifest.get("baseline_mae"), (float, int))
            or manifest["eval_mae"] >= manifest["baseline_mae"]):
        raise ValueError("Model lacks validated human-scored evaluation")
    return manifest


def upload(folder: Path, repo_id: str, *, confirm: bool = False, public: bool = False):
    manifest = inspect_bundle(folder)
    print(f"Bundle: {folder.resolve()} -> {repo_id} | MAE {manifest['eval_mae']} "
          f"vs baseline {manifest['baseline_mae']}")
    if not confirm:
        print("Dry run only. Review model card, rights and evaluation; add --confirm-upload to publish.")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required for upload")
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        existing = api.repo_info(repo_id, repo_type="model")
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and not existing.private and not public:
        raise ValueError("Target repository is public; pass --public after reviewing data rights")
    api.create_repo(repo_id, repo_type="model", private=not public, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model",
                      ignore_patterns=["checkpoint-*", "*.log", ".cache/**"],
                      commit_message="Upload human-evaluated Denglish pronunciation assessor")
    print(f"Uploaded model to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).parent / "outputs" / "pronunciation")
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--confirm-upload", action="store_true")
    parser.add_argument("--public", action="store_true", help="Make repo public only after rights review")
    args = parser.parse_args()
    upload(args.folder, args.repo_id, confirm=args.confirm_upload, public=args.public)
