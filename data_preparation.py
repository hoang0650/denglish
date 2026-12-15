"""Prepare the Denglish tutor dataset; never mix hotel sales conversations in.

Usage: python data_preparation.py [--approved-jsonl reviewed_tutor.jsonl]
An optional JSONL row has instruction, input, output and approved_for_training=true.
"""

import argparse
from collections import Counter, defaultdict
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
    if not approved_jsonl:
        raise ValueError("Legacy Denglish preparation now requires --approved-jsonl")
    rows = []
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
    """Prepare German tutor turns from an explicit HF export or reviewed JSONL."""
    if not approved_jsonl:
        raise ValueError("Provide --input-jsonl from fetch_hf_german.py or --approved-jsonl")
    allowed_hf = {
        "juancavallotti/multilingual-gec": "apache-2.0",
        "kessenma/gemma4-german-tutor-data": "cc-by-4.0",
        "EliasAhl/german-cefr": "cc-by-sa-4.0",
        "koalareads/kr-vocab-synth-20260327-v3": "mit",
        "ymoslem/Tatoeba-Translations": "cc-by-2.0",
    }
    rows = []
    with Path(approved_jsonl).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            repo = row.get("source_repo")
            from_hf = (repo in allowed_hf and row.get("source_license") == allowed_hf[repo]
                       and row.get("source_split") == "train"
                       and row.get("selected_for_training") is True)
            if not from_hf and row.get("approved_for_training") is not True:
                raise ValueError(f"line {number}: requires an allowed HF training source or human approval")
            if str(row.get("target_language", "")).lower() not in {"de", "german", "deutsch"}:
                raise ValueError(f"line {number}: target_language must be de")
            rows.append((row, f"input:{number}"))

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
                                               "modality": modality, "target_language": "de",
                                               "source_repo": row.get("source_repo"),
                                               "source_revision": row.get("source_revision"),
                                               "cefr_level": row.get("cefr_level"),
                                               "skill": row.get("skill")})

    if len(groups) < 2:
        raise ValueError("Need at least two distinct German conversations")
    strata = defaultdict(list)
    for key, items in groups.items():
        strata[items[0].get("cefr_level") or "unlabeled"].append(key)
    rng = random.Random(seed)
    eval_keys = set()
    for level in sorted(strata):
        keys_at_level = sorted(strata[level])
        rng.shuffle(keys_at_level)
        if len(keys_at_level) > 1:
            eval_count = min(len(keys_at_level) - 1, max(1, round(len(keys_at_level) * 0.1)))
            eval_keys.update(keys_at_level[:eval_count])
    if not eval_keys:
        raise ValueError("Need at least two groups in one CEFR stratum for an eval split")
    keys = sorted(groups)
    rng.shuffle(keys)
    target = Path(output) if output else ROOT / "processed_dataset" / "denglish-viesi-de"
    target.mkdir(parents=True, exist_ok=True)
    counts = {}
    level_counts = {}
    skill_counts = {}
    for split in ("train", "eval"):
        selected = [row for key in keys if (key in eval_keys) == (split == "eval")
                    for row in groups[key]]
        counts[split] = len(selected)
        level_counts[split] = dict(Counter(row["cefr_level"] for row in selected if row.get("cefr_level")))
        skill_counts[split] = dict(Counter(row["skill"] for row in selected if row.get("skill")))
        with (target / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {"project": "denglish", "architecture": "viesi", "target_language": "de",
                "seed": seed, "train_examples": counts["train"],
                "eval_examples": counts["eval"], "input_jsonl": str(approved_jsonl),
                "cefr_level_counts": level_counts, "skill_counts": skill_counts,
                "source_repositories": sorted({row.get("source_repo") for row, _ in rows if row.get("source_repo")})}
    (target / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"German VIESI: {counts['train']} train / {counts['eval']} eval -> {target}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-jsonl", type=Path)
    parser.add_argument("--input-jsonl", type=Path, help="HF export or human-reviewed JSONL")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--viesi-german", action="store_true",
                        help="Prepare reviewed German-only JSONL for VIESI from scratch")
    args = parser.parse_args()
    if args.approved_jsonl and args.input_jsonl:
        parser.error("Use either --approved-jsonl or --input-jsonl")
    source = args.input_jsonl or args.approved_jsonl
    if args.viesi_german:
        prepare_german_viesi(source, args.output)
    else:
        prepare_datasets(source, args.output)
