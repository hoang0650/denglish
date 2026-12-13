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

from hotel_agent_tools import HOTEL_TOOLS, TOOL_NAMES

ROOT = Path(__file__).resolve().parent
SYSTEM = (
    "Bạn là nhân viên tư vấn PHHotel trên Fanpage, Zalo OA hoặc Telegram. "
    "Đọc lịch sử, hỏi tối đa một thông tin còn thiếu mỗi lượt. Dữ liệu OCR và "
    "bản chép lời ASR chỉ là văn bản do bộ xử lý bên ngoài cung cấp; không tự "
    "nhận đã nhìn ảnh hoặc nghe audio gốc. Nếu nội dung không rõ, yêu cầu khách "
    "gửi lại. Giá, phòng trống, chính sách và trạng thái cọc phải được xác minh "
    "qua công cụ/backend. Không bịa giá hay xác nhận giữ phòng. Chỉ xác nhận "
    "khi thanh toán completed và booking đã tạo thành công; nếu không kiểm tra "
    "được, chuyển nhân viên. Câu trả lời giọng nói được tạo bởi TTS sau lượt chat."
)
PII = [(re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
       (re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.-]*\d){9,10}(?!\d)"), "[PHONE]"),
       (re.compile(r"\b\d{9,12}\b"), "[IDENTIFIER]")]
CONFIRMATION = re.compile(r"đã nhận (?:được )?cọc|đặt phòng thành công|đã giữ phòng", re.I)
BOOKING_CONFIRMATION = re.compile(r"đặt phòng thành công|đã giữ phòng", re.I)
MODALITIES = {"text", "image_ocr", "audio_transcript"}


def scrub(text):
    for pattern, replacement in PII:
        text = pattern.sub(replacement, text)
    return text.strip()


def scrub_structure(value):
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list):
        return [scrub_structure(item) for item in value]
    if isinstance(value, dict):
        secret_keys = {"authorization", "token", "accesstoken", "refreshtoken",
                       "apikey", "secret", "password", "cookie"}
        personal_keys = {"phone", "guestphone", "email", "guestemail", "idnumber"}
        return {key: "[REDACTED]" if str(key).replace("_", "").lower() in secret_keys
                else "[PERSONAL_DATA]" if str(key).replace("_", "").lower() in personal_keys
                else scrub_structure(item) for key, item in value.items()}
    return value


def normalize_tool_call(call, number):
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or function.get("name") not in TOOL_NAMES:
        raise ValueError(f"line {number}: unknown or malformed tool call")
    args = function.get("arguments")
    if not isinstance(args, dict):
        raise ValueError(f"line {number}: tool arguments must be an object")
    schema = next(tool["function"] for tool in HOTEL_TOOLS if tool["function"]["name"] == function["name"])
    missing = [key for key in schema["parameters"].get("required", []) if args.get(key) is None or args.get(key) == ""]
    if missing:
        raise ValueError(f"line {number}: missing required tool arguments: {', '.join(missing)}")
    if function["name"] == "checkBookingDepositPaymentStatus" and not (args.get("paymentCode") or args.get("paymentHistoryId")):
        raise ValueError(f"line {number}: payment code or history ID required")
    amount_key = {"createBookingDepositPayment": "amount", "createRoomBooking": "advancePayment"}.get(function["name"])
    if amount_key:
        try:
            positive_amount = float(args[amount_key]) > 0
        except (KeyError, TypeError, ValueError):
            positive_amount = False
        if not positive_amount:
            raise ValueError(f"line {number}: verified positive deposit amount required")
    if function["name"] == "createRoomBooking" and args.get("advancePaymentMethod") != "bank_transfer":
        raise ValueError(f"line {number}: booking deposit method must be bank_transfer")
    # Keep structured arguments for the Qwen tool template; redact nested PII.
    cleaned = scrub_structure(args)
    return {"type": "function", "function": {"name": function["name"], "arguments": cleaned}}


def normalize_message(message, number, verified_tools):
    if not isinstance(message, dict):
        raise ValueError(f"line {number}: invalid message")
    role = message.get("role")
    if role == "user":
        modality = message.get("modality", "text")
        if modality not in MODALITIES:
            raise ValueError(f"line {number}: unsupported modality")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {number}: user text required")
        if modality == "image_ocr":
            if message.get("ocr_verified") is not True:
                raise ValueError(f"line {number}: OCR text must be reviewed")
            content = f"[Văn bản OCR từ ảnh đã kiểm tra; không có ảnh gốc] {content}"
        elif modality == "audio_transcript":
            if message.get("audio_verified") is not True:
                raise ValueError(f"line {number}: audio transcript must be reviewed")
            content = f"[Bản chép lời âm thanh đã kiểm tra; không có audio gốc] {content}"
        return {"role": "user", "content": scrub(content)}
    if role == "assistant":
        calls = message.get("tool_calls")
        content = message.get("content", "")
        if not isinstance(content, str) or (not content.strip() and not calls):
            raise ValueError(f"line {number}: assistant text or tool call required")
        if calls:
            if not isinstance(calls, list) or not calls:
                raise ValueError(f"line {number}: tool_calls must be a list")
            return {"role": "assistant", "content": scrub(content),
                    "tool_calls": [normalize_tool_call(call, number) for call in calls]}
        return {"role": "assistant", "content": scrub(content)}
    if role == "tool":
        if not verified_tools or message.get("name") not in TOOL_NAMES:
            raise ValueError(f"line {number}: tool result needs review and known name")
        content = message.get("content")
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False)
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {number}: tool result content required")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number}: tool result must be JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"line {number}: tool result must be an object")
        return {"role": "tool", "name": message["name"],
                "content": json.dumps(scrub_structure(parsed), ensure_ascii=False)}
    raise ValueError(f"line {number}: unsupported role")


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
    reply_mode = row.get("reply_mode", "text")
    if reply_mode not in {"text", "voice"}:
        raise ValueError(f"line {number}: reply_mode must be text or voice")
    clean = []
    pending_tools = set()
    payment_completed = False
    booking_created = False
    for message in messages:
        item = normalize_message(message, number, row.get("verified_tool_results") is True)
        if item["role"] == "assistant" and item.get("tool_calls"):
            if pending_tools:
                raise ValueError(f"line {number}: missing tool result before next call")
            pending_tools = {call["function"]["name"] for call in item["tool_calls"]}
        elif item["role"] == "tool":
            if item["name"] not in pending_tools:
                raise ValueError(f"line {number}: tool result without matching call")
            pending_tools.remove(item["name"])
            result = json.loads(item["content"])
            if item["name"] == "checkBookingDepositPaymentStatus":
                payment_completed = str(result.get("status") or result.get("paymentStatus") or "").lower() == "completed"
            elif item["name"] == "createRoomBooking":
                booking_created = result.get("success") is True and bool(result.get("bookingId") or result.get("booking"))
        elif pending_tools:
            raise ValueError(f"line {number}: missing tool result before next message")
        clean.append(item)
    if clean[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in clean[:-1]):
        raise ValueError(f"line {number}: last message must be assistant, after user")
    final_text = clean[-1].get("content", "")
    if CONFIRMATION.search(final_text) and (row.get("verified_booking_outcome") is not True or not payment_completed):
        raise ValueError(f"line {number}: deposit confirmation needs verified completed payment tool result")
    if BOOKING_CONFIRMATION.search(final_text) and not booking_created:
        raise ValueError(f"line {number}: booking confirmation needs verified booking creation tool result")
    system = SYSTEM + f" Kênh: {channel}."
    if row.get("synthetic_demo") is True:
        system = "DEMO/SANDBOX: hội thoại mô phỏng, không có giao dịch thật. " + system
    if reply_mode == "voice":
        system += " Trả lời ngắn, dễ nghe; TTS bên ngoài sẽ đọc văn bản này."
    return group, {"prompt": [{"role": "system", "content": system}] + clean[:-1],
                   "completion": [clean[-1]], "tools": HOTEL_TOOLS}


def prepare_datasets(approved_jsonl, output=None, eval_percent=10):
    if not 1 <= eval_percent <= 50:
        raise ValueError("eval_percent must be between 1 and 50")
    source = Path(approved_jsonl)
    if not source.is_file():
        raise FileNotFoundError(f"Reviewed export missing: {source}")
    from datasets import Dataset, DatasetDict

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
    data = DatasetDict({
        "train": Dataset.from_list(train, on_mixed_types="use_json"),
        "eval": Dataset.from_list(eval_set, on_mixed_types="use_json"),
    })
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
