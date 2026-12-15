"""Prepare the Denglish tutor dataset; never mix hotel sales conversations in.

Usage: python data_preparation.py [--approved-jsonl reviewed_tutor.jsonl]
An optional JSONL row has instruction, input, output and approved_for_training=true.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEM = "Bạn là gia sư Denglish. Giải thích ngắn gọn bằng tiếng Việt; sửa câu tiếng Anh/Đức chính xác. Với OCR từ ảnh, chỉ nhận xét chữ nhìn thấy. Với bản chép lời âm thanh, có thể sửa ngữ pháp nhưng không chấm phát âm; việc đó do subagent âm thanh riêng thực hiện."


def normalize(row):
    instruction = str(row.get("instruction") or "").strip()
    extra = str(row.get("input") or "").strip()
    answer = str(row.get("output") or "").strip()
    if not instruction or not answer:
        return None
    modality = str(row.get("modality") or "text").lower()
    if modality not in {"text", "image_ocr", "audio_transcript"}:
        raise ValueError(f"Unsupported modality: {modality}")
    if modality != "audio_transcript" and "máy nghe nhầm" in answer.lower():
        return None
    if modality == "audio_transcript" and row.get("audio_verified") is not True:
        return None
    source = {"text": "Văn bản do người học nhập",
              "image_ocr": "Chữ trích từ ảnh bằng OCR; không có âm thanh",
              "audio_transcript": "Bản chép lời từ âm thanh đã được xác minh"}[modality]
    user = f"Nguồn đầu vào: {source}.\n{instruction}" + ("\n\n" + extra if extra else "")
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "completion": [{"role": "assistant", "content": answer}]}


def prepare_datasets(approved_jsonl=None, output=None, seed=42):
    from datasets import Dataset, DatasetDict
    # Generated STT/vocabulary/grammar rows contain unsupported hearing claims
    # and semantically broken examples (for example "The food is happy").
    # Keep hand-authored legacy rows plus reviewed curated rows only.
    rows = [r for r in json.loads((ROOT / "vn_mix_data.json").read_text(encoding="utf-8"))
            if r.get("type") is None or str(r.get("type", "")).startswith("curated_")]
    if approved_jsonl:
        for number, line in enumerate(Path(approved_jsonl).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                row = json.loads(line)
                if row.get("approved_for_training") is not True:
                    raise ValueError(f"line {number}: approved_for_training must be true")
                rows.append(row)
    examples = []
    seen = set()
    for row in rows:
        item = normalize(row)
        if item:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                examples.append(item)
    if len(examples) < 2:
        raise ValueError("Need at least two valid Denglish examples")
    random.Random(seed).shuffle(examples)
    cut = min(len(examples) - 1, max(1, round(len(examples) * .1)))
    data = DatasetDict({"train": Dataset.from_list(examples[cut:]), "eval": Dataset.from_list(examples[:cut])})
    target = Path(output) if output else ROOT / "processed_dataset" / "denglish"
    target.parent.mkdir(parents=True, exist_ok=True)
    data.save_to_disk(str(target))
    print(f"Denglish: {len(data['train'])} train / {len(data['eval'])} eval -> {target}")
    return data


def prepare_german_viesi(approved_jsonl=None, output=None, seed=42):
    """Prepare reviewed German tutor turns for a new VIESI model.

    Legacy generated English/STT rows are deliberately excluded.  The small
    built-in curated set is useful for a smoke test, not for a full model.
    """
    source = json.loads((ROOT / "vn_mix_data.json").read_text(encoding="utf-8"))
    rows = [(row, f"curated:{i}") for i, row in enumerate(source)
            if row.get("type") == "curated_german"]
    if approved_jsonl:
        with Path(approved_jsonl).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("approved_for_training") is not True:
                    raise ValueError(f"line {number}: approved_for_training must be true")
                if str(row.get("target_language", "")).lower() not in {"de", "german", "deutsch"}:
                    raise ValueError(f"line {number}: target_language must be de")
                rows.append((row, f"approved:{number}"))

    groups = {}
    answers = {}
    for row, origin in rows:
        modality = str(row.get("modality") or "text").lower()
        if modality == "image_ocr" and row.get("ocr_verified") is not True:
            raise ValueError(f"{origin}: OCR text must be checked against the image")
        if modality == "audio_transcript" and row.get("audio_verified") is not True:
            raise ValueError(f"{origin}: transcript must be checked against the audio")
        item = normalize(row)
        if item is None:
            continue
        prompt = item["prompt"][1]["content"]
        completion = item["completion"][0]["content"]
        key = " ".join(prompt.casefold().split())
        if key in answers:
            if answers[key] != completion:
                raise ValueError(f"{origin}: conflicting answers for the same prompt")
            continue
        answers[key] = completion
        group = str(row.get("conversation_id") or hashlib.sha256(key.encode()).hexdigest())
        groups.setdefault(group, []).append({"prompt": prompt, "completion": completion,
                                               "modality": modality, "target_language": "de"})

    if len(groups) < 2:
        raise ValueError("Need at least two distinct German conversations")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    eval_count = min(len(keys) - 1, max(1, round(len(keys) * 0.1)))
    eval_keys = set(keys[:eval_count])
    target = Path(output) if output else ROOT / "processed_dataset" / "denglish-viesi-de"
    target.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "eval"):
        selected = [row for key in keys if (key in eval_keys) == (split == "eval")
                    for row in groups[key]]
        counts[split] = len(selected)
        with (target / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"project": "denglish", "architecture": "viesi", "target_language": "de",
                "seed": seed, "train_examples": counts["train"],
                "eval_examples": counts["eval"], "reviewed_source": str(approved_jsonl) if approved_jsonl else None}
    (target / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"German VIESI: {counts['train']} train / {counts['eval']} eval -> {target}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-jsonl", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--viesi-german", action="store_true",
                        help="Prepare reviewed German-only JSONL for VIESI from scratch")
    args = parser.parse_args()
    if args.viesi_german:
        prepare_german_viesi(args.approved_jsonl, args.output)
    else:
        prepare_datasets(args.approved_jsonl, args.output)
