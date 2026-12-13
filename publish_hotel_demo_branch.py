"""Publish the synthetic Qwen hotel adapter to an isolated branch of hotel-agent.

The existing main revision is a Llama model. Never mix its files with a Qwen
adapter in one revision or replace main with the demo.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from model_cards import adapter_card
from upload_hf import ADAPTER_FILES, upload_files

REPO = "phgrouptechs/hotel-agent"
REVISION = "demo-qwen3-8b-20261214"


def prepare(folder: Path) -> tuple[list[str], str]:
    manifest = json.loads((folder / "training_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    if manifest.get("project") != "hotel-agent" or manifest.get("demo_only") is not True:
        raise ValueError("Only the synthetic hotel-agent DEMO adapter can use this branch")
    base = str(config.get("base_model_name_or_path") or "")
    if base != "Qwen/Qwen3-8B" or manifest.get("base_model") != base:
        raise ValueError("Expected the reviewed Qwen3-8B demo adapter and manifest")
    files = upload_files(folder)
    if not set(files) <= ADAPTER_FILES:
        raise ValueError("Unexpected upload files")
    card = adapter_card("hotel-agent", manifest, folder, demo=True).replace(
        "This is not the production hotel-agent",
        "This public, isolated branch is not the production hotel-agent",
    )
    card += ("\nThe `main` revision contains a separate Llama 3 model. "
             f"Always select `revision=\"{REVISION}\"` with `Qwen/Qwen3-8B` ")
    card += "for this adapter. Do not combine files from the two revisions.\n"
    return files, card


def publish(folder: Path, *, confirm: bool = False, card_only: bool = False) -> None:
    files, card = prepare(folder)
    if not confirm:
        if card_only:
            print(f"Dry run: update README.md only on {REPO}@{REVISION}; main stays unchanged")
            return
        print(f"Dry run: create {REPO}@{REVISION}, replacing inherited files "
              f"on that new branch with {files + ['README.md']}; main stays unchanged")
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN with write access is required")
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=token)
    branches = api.list_repo_refs(REPO, repo_type="model").branches
    exists = any(branch.name == REVISION for branch in branches)
    if card_only:
        if not exists:
            raise FileNotFoundError(f"DEMO branch missing: {REPO}@{REVISION}")
        api.create_commit(repo_id=REPO, repo_type="model", revision=REVISION,
                          operations=[CommitOperationAdd(path_in_repo="README.md",
                                                         path_or_fileobj=card.encode("utf-8"))],
                          commit_message="Document synthetic hotel demo adapter")
        print(f"Updated card https://huggingface.co/{REPO}/tree/{REVISION}")
        return
    if exists:
        raise FileExistsError(f"Branch already exists; review it before retrying: {REPO}@{REVISION}")
    api.create_branch(REPO, branch=REVISION, repo_type="model", revision="main")
    inherited = api.list_repo_files(REPO, repo_type="model", revision=REVISION)
    operations = [CommitOperationDelete(path_in_repo=name) for name in inherited
                  if name not in files and name != "README.md"]
    operations.extend(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name))
                      for name in files)
    operations.append(CommitOperationAdd(path_in_repo="README.md",
                                         path_or_fileobj=card.encode("utf-8")))
    api.create_commit(repo_id=REPO, repo_type="model", revision=REVISION,
                      operations=operations,
                      commit_message="Publish clearly labeled synthetic Qwen hotel demo")
    print(f"Published https://huggingface.co/{REPO}/tree/{REVISION}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent / "outputs/hotel-agent-demo")
    parser.add_argument("--confirm-upload", action="store_true")
    parser.add_argument("--card-only", action="store_true", help="Update only the existing DEMO branch README")
    args = parser.parse_args()
    publish(args.folder, confirm=args.confirm_upload, card_only=args.card_only)
