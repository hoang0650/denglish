"""Client contract for an independent audio pronunciation model.

The tutor never estimates pronunciation from ASR text or OCR. Deploy an
assessor trained/evaluated on labeled learner audio separately, then set
DENGLISH_PRONUNCIATION_URL to its HTTPS assessment endpoint.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def assess(audio_path: str | Path, reference_text: str, language: str) -> dict:
    """Send original audio and target text to the dedicated assessor.

    Expected response: {"score": 0..100, "feedback": str, "model": str}.
    The model must score the audio itself; an ASR transcript is insufficient.
    """
    endpoint = os.environ.get("DENGLISH_PRONUNCIATION_URL", "").strip()
    if not endpoint.startswith("https://"):
        raise RuntimeError("Chưa cấu hình HTTPS endpoint cho subagent chấm phát âm.")
    reference_text = reference_text.strip()
    if not reference_text or language not in {"en", "de"}:
        raise ValueError("Cần câu mẫu và ngôn ngữ en hoặc de để chấm phát âm.")
    path = Path(audio_path)
    if path.suffix.lower() not in {".wav", ".mp3", ".m4a", ".webm"}:
        raise ValueError("Định dạng âm thanh phải là WAV, MP3, M4A hoặc WebM.")
    audio = path.read_bytes()
    if not audio or len(audio) > 16 * 1024 * 1024:
        raise ValueError("Âm thanh phải có dữ liệu và không quá 16 MiB.")
    payload = json.dumps({
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "audio_format": path.suffix.lower().lstrip("."),
        "reference_text": reference_text,
        "language": language,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("DENGLISH_PRONUNCIATION_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(endpoint, data=payload, headers=headers, method="POST")
    with urlopen(request, timeout=45) as response:
        result = json.load(response)
    if not isinstance(result, dict) or not isinstance(result.get("score"), (int, float)):
        raise ValueError("Subagent trả kết quả chấm phát âm không hợp lệ.")
    if isinstance(result["score"], bool) or not 0 <= result["score"] <= 100:
        raise ValueError("Điểm phát âm phải nằm trong khoảng 0–100.")
    if not isinstance(result.get("feedback"), str) or not isinstance(result.get("model"), str):
        raise ValueError("Subagent phải trả phản hồi và tên model đã chấm.")
    return result
