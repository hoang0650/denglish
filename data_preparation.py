"""Prepare the Denglish tutor dataset; never mix hotel sales conversations in.

Usage: python data_preparation.py [--approved-jsonl reviewed_tutor.jsonl]
An optional JSONL row has instruction, input, output and approved_for_training=true.
"""

import argparse
import json
import random
from pathlib import Path

from datasets import Dataset, DatasetDict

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-jsonl", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare_datasets(args.approved_jsonl, args.output)
