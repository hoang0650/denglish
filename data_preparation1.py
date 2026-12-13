"""Prepare hotel-agent data from explicitly approved, anonymized conversations.

JSONL: {"approved_for_training": true, "anonymized_for_training": true,
"channel": "facebook|zalo|telegram",
"conversation_id": "stable-group-id", "messages": [{"role":"user","content":"..."},
{"role":"assistant","content":"..."}], "verified_booking_outcome": false}
Never use PHGroup-AI/hotel_dataset.json: it contains unverified deposit claims.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import Dataset, DatasetDict

ROOT = Path(__file__).resolve().parent
SYSTEM = (
    "Bạn là nhân viên tư vấn PHHotel trên Fanpage, Zalo OA hoặc Telegram. "
    "Đọc lịch sử, hỏi tối đa một thông tin còn thiếu mỗi lượt. Giá, phòng trống, "
    "chính sách và trạng thái cọc phải được xác minh qua công cụ. Không bịa giá "
    "hay xác nhận giữ phòng. Chỉ xác nhận khi thanh toán completed và booking "
    "đã tạo thành công; nếu không kiểm tra được, chuyển nhân viên."
)
PII = [(re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
       (re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.-]*\d){9,10}(?!\d)"), "[PHONE]"),
       (re.compile(r"\b\d{9,12}\b"), "[IDENTIFIER]")]
CONFIRMATION = re.compile(r"đã nhận (?:được )?cọc|đặt phòng thành công|đã giữ phòng", re.I)


def scrub(text):
    for pattern, replacement in PII:
        text = pattern.sub(replacement, text)
    return text.strip()


def normalize(row, number):
    if row.get("approved_for_training") is not True or row.get("anonymized_for_training") is not True:
        raise ValueError(f"line {number}: explicit approval and anonymization required")
    channel = str(row.get("channel", "")).lower()
    group = str(row.get("conversation_id", "")).strip()
    if channel not in {"facebook", "zalo", "telegram"} or not group:
        raise ValueError(f"line {number}: channel and conversation_id required")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"line {number}: expected conversation messages")
    clean = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"} or not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError(f"line {number}: invalid message")
        clean.append({"role": message["role"], "content": scrub(message["content"])})
    if clean[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in clean[:-1]):
        raise ValueError(f"line {number}: last message must be assistant, after user")
    if CONFIRMATION.search(clean[-1]["content"]) and row.get("verified_booking_outcome") is not True:
        raise ValueError(f"line {number}: booking confirmation needs verified outcome")
    return group, {"prompt": [{"role": "system", "content": SYSTEM + f" Kênh: {channel}."}] + clean[:-1],
                   "completion": [clean[-1]]}


def prepare_datasets(approved_jsonl, output=None, eval_percent=10):
    if not 1 <= eval_percent <= 50:
        raise ValueError("eval_percent must be between 1 and 50")
    source = Path(approved_jsonl)
    if not source.is_file():
        raise FileNotFoundError(f"Reviewed export missing: {source}")
    groups, seen = {}, set()
    for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            group, item = normalize(json.loads(line), number)
            digest = hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if digest not in seen:
                groups.setdefault(group, []).append(item)
                seen.add(digest)
    if len(groups) < 2:
        raise ValueError("Need at least two distinct conversations for train/eval")
    train, eval_set = [], []
    for group in sorted(groups):
        bucket = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100
        (eval_set if bucket < eval_percent else train).extend(groups[group])
    if not train or not eval_set:
        raise ValueError("Empty train/eval split; provide more conversations")
    data = DatasetDict({"train": Dataset.from_list(train), "eval": Dataset.from_list(eval_set)})
    target = Path(output) if output else ROOT / "processed_dataset" / "hotel-agent"
    target.parent.mkdir(parents=True, exist_ok=True)
    data.save_to_disk(str(target))
    print(f"Hotel-agent: {len(train)} train / {len(eval_set)} eval -> {target}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare_datasets(args.approved_jsonl, args.output)
