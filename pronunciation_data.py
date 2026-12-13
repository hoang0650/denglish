"""Validate consented or licensed, human-scored pronunciation recordings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    audio: Path
    reference_text: str
    language: str
    score: float
    speaker_id: str
    split: str


def load_manifest(path: Path, *, min_train: int = 100, min_eval: int = 20,
                  required_languages: tuple[str, ...] = ("en", "de")) -> tuple[list[Example], list[Example]]:
    """Read JSONL; keep speaker-disjoint train/eval and audio within its folder."""
    import soundfile as sf

    path = path.resolve(strict=True)
    root = path.parent
    groups: dict[str, list[Example]] = {"train": [], "eval": []}
    seen_audio: set[Path] = set()
    speakers: dict[str, set[str]] = {"train": set(), "eval": set()}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {number}: expected JSON object")
            consent = row.get("consent_to_train") is True
            licensed = (row.get("permission_basis") == "CC-BY-4.0"
                        and row.get("source_dataset") == "OpenSLR SLR101")
            if not (consent or licensed):
                raise ValueError(f"line {number}: consent_to_train=true or documented CC-BY-4.0 source required")
            if row.get("score_source") != "human" or not str(row.get("rater_id") or "").strip():
                raise ValueError(f"line {number}: score_source=human and pseudonymous rater_id required")
            split = row.get("split")
            if split not in groups:
                raise ValueError(f"line {number}: split must be train or eval")
            language = row.get("language")
            if language not in {"en", "de"}:
                raise ValueError(f"line {number}: language must be en or de")
            reference = str(row.get("reference_text") or "").strip()
            speaker = str(row.get("speaker_id") or "").strip()
            score = row.get("score")
            if not reference or not speaker or len(reference) > 256:
                raise ValueError(f"line {number}: reference_text (<=256 chars) and speaker_id required")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
                raise ValueError(f"line {number}: human score must be 0..100")
            relative = Path(str(row.get("audio") or ""))
            if relative.is_absolute() or not relative.parts or ".." in relative.parts or relative.suffix.lower() not in {".wav", ".flac"}:
                raise ValueError(f"line {number}: audio must be a relative WAV/FLAC file")
            audio = (root / relative).resolve(strict=True)
            if not audio.is_relative_to(root) or audio in seen_audio:
                raise ValueError(f"line {number}: audio must be unique and inside the dataset folder")
            seen_audio.add(audio)
            info = sf.info(str(audio))
            if not 0.5 <= info.duration <= 20 or not 8000 <= info.samplerate <= 48000 or info.channels not in {1, 2}:
                raise ValueError(f"line {number}: expected 0.5–20s mono/stereo audio at 8–48 kHz")
            groups[split].append(Example(audio, reference, language, float(score), speaker, split))
            speakers[split].add(speaker)
    if len(groups["train"]) < min_train or len(groups["eval"]) < min_eval:
        raise ValueError(f"Need >= {min_train} train and >= {min_eval} eval human-scored recordings")
    if speakers["train"] & speakers["eval"]:
        raise ValueError("Train/eval speakers overlap; split by person to avoid leakage")
    if len(speakers["train"]) < 3 or len(speakers["eval"]) < 2:
        raise ValueError("Need >=3 train and >=2 eval speakers")
    if not required_languages or any(language not in {"en", "de"} for language in required_languages):
        raise ValueError("required_languages must contain en and/or de")
    for language in required_languages:
        train_count = sum(row.language == language for row in groups["train"])
        eval_count = sum(row.language == language for row in groups["eval"])
        if train_count < 20 or eval_count < 5:
            raise ValueError(f"Need >=20 train and >=5 eval recordings for {language}")
    return groups["train"], groups["eval"]
