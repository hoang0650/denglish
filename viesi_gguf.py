"""Lossless Denglish VIESI GGUF interchange. Requires this reader, not llama.cpp."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import torch
import viesi
from tokenizers import Tokenizer

REPO = "phgrouptechs/Denglish-VIESI-DE-GGUF"
NAME = "denglish-viesi-de-f32.gguf"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(source, dest):
    info = json.loads((source / "training_manifest.json").read_text(encoding="utf-8"))
    if (info.get("architecture"), info.get("target_language"), info.get("stage"),
            info.get("demo_only")) != ("viesi", "de", "sft", False):
        raise ValueError("Expected a non-demo German VIESI SFT checkpoint")
    if digest(source / "tokenizer.json") != info["tokenizer_sha256"]:
        raise ValueError("Tokenizer SHA-256 mismatch")
    weights = torch.load(source / "viesi_weights.pt", weights_only=True, map_location="cpu", mmap=True)
    writer = gguf.GGUFWriter(dest, "viesi")
    try:
        writer.add_name("Denglish VIESI German tutor")
        for key in ("tokenizer", "viesi_config", "training_manifest"):
            writer.add_string("viesi." + key, (source / (key + ".json")).read_bytes().decode())
        for name, tensor in weights.items():
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"Expected finite F32 weights: {name}")
            writer.add_tensor(name, tensor.contiguous().numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    check(dest, weights)


@torch.inference_mode()
def check(path, original=None, prompt=None):
    reader = gguf.GGUFReader(path)
    def field(key):
        return reader.get_field(key).contents()

    if field("general.architecture") != "viesi":
        raise ValueError("Not a VIESI GGUF")
    info = json.loads(field("viesi.training_manifest"))
    raw = field("viesi.tokenizer")
    if hashlib.sha256(raw.encode()).hexdigest() != info["tokenizer_sha256"]:
        raise ValueError("Invalid embedded tokenizer")
    tok = Tokenizer.from_str(raw)
    cfg = viesi.ViesiConfig.from_dict(json.loads(field("viesi.viesi_config")))
    model = viesi.ViesiModel(cfg).cpu().eval()
    state = {t.name: torch.from_numpy(t.data.copy()) for t in reader.tensors}
    if original is not None:
        if state.keys() != original.keys() or any(
                not torch.equal(state[k], original[k]) for k in state):
            raise ValueError("GGUF tensor round trip failed")
    model.load_state_dict(state, strict=True)
    instruction = ("Bạn là gia sư tiếng Đức. Giải thích bằng tiếng Việt, đưa ví dụ tiếng Đức chính xác. "
                   "Chỉ nhận xét văn bản OCR/bản chép lời đã xác minh; không tự chấm phát âm.\n")
    ids = [tok.token_to_id("<|bos|>"), tok.token_to_id("<|user|>")]
    ids += tok.encode(instruction + (prompt or "Ich bin hier."), add_special_tokens=False).ids[-445:]
    ids.append(tok.token_to_id("<|assistant|>"))
    result = []
    for _ in range(48 if prompt else 1):
        logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
        if logits.numel() != tok.get_vocab_size() or not torch.isfinite(logits).all():
            raise ValueError("Invalid CPU logits")
        token = logits.argmax().item()
        if token == tok.token_to_id("<|eos|>"):
            break
        result.append(token)
        ids.append(token)
    print(f"CPU OK: {len(state)} tensors, SFT step {info['best_step']}, eval {info['best_eval_loss']:.4f}")
    if prompt:
        print(tok.decode(result))


def publish(path, sha):
    from huggingface_hub import HfApi, CommitOperationAdd
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN with write access")
    api = HfApi(token=token)
    api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)
    if api.model_info(REPO).private is not True:
        raise SystemExit("Refusing to upload to a public repo")
    card = f"""# Denglish VIESI DE · experimental German tutor

Custom VIESI F32 GGUF with embedded tokenizer, config and training manifest.
Requires Python 3.12, PyTorch, viesi==0.3.7, gguf==0.19.0 and tokenizers==0.22.2.
Run `python viesi_gguf.py --check {NAME} --prompt 'Ich bin hier.'`.
No llama.cpp or Ollama support claimed. Text only. Generated corrections and
CEFR exercises require teacher review. Trained from scratch with filtered
and synthetic examples. See [training data and limitations](https://github.com/hoang0650/denglish/blob/master/README_TRAINING.md).
SHA-256: {sha}
"""
    files = {NAME: str(path), "README.md": card.encode(),
             "viesi_gguf.py": str(Path(__file__).resolve()), "SHA256SUMS": f"{sha}  {NAME}\n".encode()}
    commit = api.create_commit(repo_id=REPO, repo_type="model",
                               operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
                                           for k, v in files.items()],
                               commit_message="Upload verified VIESI F32 GGUF and CPU reader")
    print(commit.commit_url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/denglish-viesi-de/sft"))
    parser.add_argument("--output", type=Path, default=Path("outputs/viesi-gguf"))
    parser.add_argument("--check", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--confirm-upload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.check:
        if args.confirm_upload:
            parser.error("--check is offline only")
        check(args.check, prompt=args.prompt)
        return
    if args.prompt:
        parser.error("--prompt requires --check")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / NAME
    with TemporaryDirectory(dir=args.output) as temp:
        candidate = Path(temp) / NAME
        build(args.source, candidate)
        sha = digest(candidate)
        os.replace(candidate, path)
    (args.output / "SHA256SUMS").write_text(f"{sha}  {NAME}\n", encoding="ascii")
    print(path, sha)
    if args.confirm_upload:
        publish(path, sha)
    else:
        print("Local only. Add --confirm-upload to build and upload privately to", REPO)


if __name__ == "__main__":
    main()
