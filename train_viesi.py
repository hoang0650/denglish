"""Pretrain VIESI from text, then teach reviewed German tutoring turns.

This is a new model, not a LoRA adapter for the existing Llama Denglish model.
No base-model weights or Transformer language-model classes are loaded.
"""

from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPECIAL = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_reviewed_split(folder: Path, split: str) -> list[dict]:
    manifest = json.loads((folder / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("architecture") != "viesi" or manifest.get("target_language") != "de":
        raise ValueError("Expected a German VIESI dataset from data_preparation.py")
    rows = [json.loads(line) for line in (folder / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != manifest[f"{split}_examples"]:
        raise ValueError(f"{split} count does not match dataset manifest")
    if any(row.get("target_language") != "de" for row in rows):
        raise ValueError("German dataset contains another target language")
    return rows


def train_tokenizer(corpus: Path, output: Path, vocab_size: int) -> None:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train([str(corpus)], trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.save(str(output))


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    if any(tokenizer.token_to_id(token) is None for token in SPECIAL):
        raise ValueError("Tokenizer is missing VIESI role/special tokens")
    return tokenizer


def corpus_to_tokens(corpus: Path, tokenizer, output: Path) -> int:
    count = 0
    eos = tokenizer.token_to_id("<|eos|>")
    with corpus.open(encoding="utf-8") as source, output.open("wb") as target:
        for line in source:
            if not line.strip():
                continue
            ids = array("I", tokenizer.encode(line.strip(), add_special_tokens=False).ids + [eos])
            ids.tofile(target)
            count += len(ids)
    return count


def encode_tutor_row(row: dict, tokenizer, seq_len: int) -> tuple[list[int], list[int]] | None:
    prompt = row["prompt"]
    answer = row["completion"]
    if not prompt or not answer:
        return None
    bos, eos, user, assistant = (tokenizer.token_to_id(token)
                                 for token in ("<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"))
    instruction = "Bạn là gia sư tiếng Đức. Giải thích bằng tiếng Việt, đưa ví dụ tiếng Đức chính xác. " \
                  "Chỉ nhận xét văn bản OCR/bản chép lời đã xác minh; không tự chấm phát âm.\n" + prompt
    prompt_ids = tokenizer.encode(instruction, add_special_tokens=False).ids
    answer_ids = tokenizer.encode(answer, add_special_tokens=False).ids
    if not answer_ids or len(answer_ids) + 4 > seq_len:
        return None  # Never train on a truncated correction or explanation.
    prompt_budget = seq_len - len(answer_ids) - 3
    prompt_ids = prompt_ids[-prompt_budget:]
    ids = [bos, user] + prompt_ids + [assistant] + answer_ids + [eos]
    labels = ids[1:].copy()
    labels[:len(prompt_ids) + 2] = [-100] * (len(prompt_ids) + 2)
    return ids[:-1], labels


def _batches_sft(rows: list[tuple[list[int], list[int]]], batch_size: int, pad: int, rng):
    import torch

    order = list(range(len(rows)))
    while True:
        rng.shuffle(order)
        for offset in range(0, len(order), batch_size):
            selected = [rows[index] for index in order[offset:offset + batch_size]]
            width = max(len(item[0]) for item in selected)
            x = [item[0] + [pad] * (width - len(item[0])) for item in selected]
            y = [item[1] + [-100] * (width - len(item[1])) for item in selected]
            yield torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def _batch_pretrain(tokens, start: int, end: int, batch_size: int, seq_len: int, rng):
    import torch

    if end - start <= seq_len + 1:
        raise ValueError("Corpus split is shorter than one training sequence")
    import numpy as np

    samples = [tokens[pos:pos + seq_len + 1].astype("int64")
               for pos in (rng.randrange(start, end - seq_len - 1) for _ in range(batch_size))]
    return torch.from_numpy(np.stack([sample[:-1] for sample in samples])), torch.from_numpy(
        np.stack([sample[1:] for sample in samples]))


def _save_model(folder: Path, model, config: dict, tokenizer_path: Path, manifest: dict) -> None:
    import shutil
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "viesi_weights.pt")
    (folder / "viesi_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if tokenizer_path.resolve() != (folder / "tokenizer.json").resolve():
        shutil.copy2(tokenizer_path, folder / "tokenizer.json")
    (folder / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def train(args) -> None:
    import numpy as np
    import torch
    import yaml
    import viesi

    if args.steps < 1 or args.seq_len < 32 or args.batch_size < 1 or args.accum < 1:
        raise ValueError("steps, batch_size and accum must be positive; seq_len >= 32")
    if args.stage == "pretrain" and not args.corpus:
        raise ValueError("--corpus is required to pretrain VIESI from scratch")
    if args.stage == "sft" and not (args.output / "pretrain" / "viesi_weights.pt").is_file():
        raise FileNotFoundError("Pretrain VIESI first; no Transformer checkpoint can initialize it")
    if not args.demo and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for a full VIESI training run")
    if args.demo and args.output.name != "denglish-viesi-de-demo":
        raise ValueError("--demo must use outputs/denglish-viesi-de-demo")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer_path = args.output / "tokenizer.json"

    if args.stage == "pretrain":
        if (args.output / "pretrain" / "viesi_weights.pt").exists() and not args.resume:
            raise FileExistsError("Pretrain weights already exist; use a new --output directory")
        corpus = args.corpus.resolve()
        if not corpus.is_file():
            raise FileNotFoundError(corpus)
        if not args.demo and corpus.stat().st_size < 20_000_000:
            raise ValueError("German/Vietnamese pretraining corpus is too small (<20 MB)")
        if not tokenizer_path.exists():
            train_tokenizer(corpus, tokenizer_path, args.vocab_size)
        tokenizer = load_tokenizer(tokenizer_path)
        token_path = args.output / "corpus.uint32"
        token_count = corpus_to_tokens(corpus, tokenizer, token_path)
        if not args.demo and token_count < 5_000_000:
            raise ValueError(f"Only {token_count} corpus tokens; need at least 5,000,000")
        tokens = np.memmap(token_path, mode="r", dtype=np.uint32)
        split = int(len(tokens) * 0.99)
        if len(tokens) - split <= args.seq_len + 1:
            raise ValueError("Corpus eval split is too small for seq_len")
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        config["model"]["vocab_size"] = tokenizer.get_vocab_size()
        model = viesi.ViesiModel(viesi.ViesiConfig.from_dict(config)).to(device)
        manifest = {"stage": "pretrain", "corpus_tokens": token_count,
                    "corpus_sha256": sha256_file(corpus),
                    "config_sha256": hashlib.sha256(
                        json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    "tokenizer_sha256": sha256_file(tokenizer_path)}
        eval_rng = random.Random(args.seed + 1)
        def train_batch():
            return _batch_pretrain(tokens, 0, split, args.batch_size, args.seq_len, rng)
        def eval_batch():
            return _batch_pretrain(tokens, split, len(tokens), args.batch_size, args.seq_len,
                                   eval_rng)
    else:
        tokenizer = load_tokenizer(tokenizer_path)
        config = json.loads((args.output / "pretrain" / "viesi_config.json").read_text())
        model = viesi.ViesiModel(viesi.ViesiConfig.from_dict(config)).to(device)
        model.load_state_dict(torch.load(args.output / "pretrain" / "viesi_weights.pt",
                                         map_location="cpu", weights_only=True))
        train_rows = read_reviewed_split(args.dataset, "train")
        eval_rows = read_reviewed_split(args.dataset, "eval")
        train_examples = [encoded for row in train_rows
                          if (encoded := encode_tutor_row(row, tokenizer, args.seq_len))]
        eval_examples = [encoded for row in eval_rows
                         if (encoded := encode_tutor_row(row, tokenizer, args.seq_len))]
        if not args.demo and (len(train_examples) < 100 or len(eval_examples) < 10):
            raise ValueError("Need >=100 selected German train and >=10 eval examples after tokenization")
        if not args.demo:
            levels = {"A1", "A2", "B1", "B2", "C1", "C2"}
            for split, rows in (("train", train_rows), ("eval", eval_rows)):
                present = {row.get("cefr_level") for row in rows}
                if not levels.issubset(present):
                    raise ValueError(f"{split} lacks CEFR levels: {sorted(levels - present)}")
            skills = {row.get("skill") for row in train_rows}
            if not {"vocabulary_exercise", "vocabulary_grading"}.issubset(skills):
                raise ValueError("Training split lacks level-tagged exercise and grading examples")
        if not train_examples or not eval_examples:
            raise ValueError("No usable German tutor examples")
        train_iter = _batches_sft(train_examples, args.batch_size,
                                   tokenizer.token_to_id("<|pad|>"), rng)
        eval_iter = _batches_sft(eval_examples, args.batch_size,
                                  tokenizer.token_to_id("<|pad|>"), random.Random(args.seed + 1))
        manifest = {"stage": "sft", "train_examples": len(train_examples),
                    "eval_examples": len(eval_examples),
                    "pretrain_sha256": sha256_file(args.output / "pretrain" / "viesi_weights.pt"),
                    "dataset_sha256": hashlib.sha256(
                        (args.dataset / "train.jsonl").read_bytes() +
                        (args.dataset / "eval.jsonl").read_bytes()).hexdigest()}
        def train_batch():
            return next(train_iter)
        def eval_batch():
            return next(eval_iter)

    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_loss = math.inf
    patience = 0
    checkpoint = args.output / args.stage / "last_checkpoint.pt"
    first_step = 1
    if args.resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No resumable checkpoint: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["stage"] != args.stage or state["source"] != manifest:
            raise ValueError("Checkpoint stage/source changed; refusing unsafe resume")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["random_state"])
        best_loss, patience = state["best_loss"], state["patience"]
        first_step = state["step"] + 1
    for step in range(first_step, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            x, y = train_batch()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(input_ids=x.to(device), labels=y.to(device))
                loss = out.loss / args.accum
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite VIESI loss; check data and learning rate")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        warmup = max(1, int(args.steps * 0.03))
        scale = min(step / warmup, 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * max(scale, 0.01)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            losses = []
            with torch.no_grad():
                for _ in range(args.eval_batches):
                    x, y = eval_batch()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                        losses.append(float(model(input_ids=x.to(device), labels=y.to(device)).loss))
            current = sum(losses) / len(losses)
            print(f"{args.stage} step={step} train={float(loss) * args.accum:.4f} eval={current:.4f}", flush=True)
            if current < best_loss - 1e-4:
                best_loss, patience = current, 0
                record = {"architecture": "viesi", "viesi_version": viesi.__version__,
                          "target_language": "de", "demo_only": args.demo,
                          "best_eval_loss": best_loss, "best_step": step,
                          "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                          **manifest}
                _save_model(args.output / args.stage, model, config, tokenizer_path, record)
            else:
                patience += 1
                if patience >= args.patience:
                    print("Early stopping: evaluation loss did not improve", flush=True)
                    break
        if step % args.save_every == 0 or step == args.steps:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"stage": args.stage, "source": manifest, "step": step,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "random_state": rng.getstate(), "best_loss": best_loss,
                        "patience": patience}, temporary)
            os.replace(temporary, checkpoint)
    print(f"Best {args.stage} checkpoint: {args.output / args.stage} (eval loss {best_loss:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--corpus", type=Path, help="Reviewed UTF-8 German/Vietnamese text; pretrain only")
    parser.add_argument("--dataset", type=Path, default=ROOT / "processed_dataset" / "denglish-viesi-de")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "viesi_denglish_de.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "denglish-viesi-de")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="Tiny sandbox only; isolate output from release models")
    parser.add_argument("--resume", action="store_true", help="Continue a matching checkpoint without rebuilding model weights")
    args = parser.parse_args()
    if min(args.eval_every, args.eval_batches, args.save_every, args.patience) < 1:
        parser.error("eval-every, eval-batches, save-every and patience must be positive")
    train(args)


if __name__ == "__main__":
    main()
