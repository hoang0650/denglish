"""Small deterministic exercise selector and reference-answer grader.

This handles closed vocabulary exercises only. It never certifies a learner's CEFR
level or scores open writing, listening, or speaking from text alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unicodedata

LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")


def grade_reference(reference: str, answer: str) -> dict:
    normalized = lambda value: " ".join(unicodedata.normalize("NFC", value).casefold().split())
    match = normalized(reference) == normalized(answer)
    return {"matches_reference": match, "reference_answer": reference,
            "feedback": ("Đúng theo đáp án tham chiếu." if match else
                         "Chưa trùng đáp án tham chiếu; đáp án khác có thể hợp lệ và cần người chấm rà lại.")}


def recommend_level(attempts: list[dict], skill: str = "vocabulary") -> str:
    """Move at most one level after five actual attempts at the current level."""
    relevant = [item for item in attempts if item.get("skill") == skill and
                item.get("level") in LEVELS and isinstance(item.get("matches_reference"), bool)]
    if not relevant:
        return "A1"
    current = relevant[-1]["level"]
    recent = [item for item in relevant if item["level"] == current][-5:]
    if len(recent) < 5:
        return current
    accuracy = sum(item["matches_reference"] for item in recent) / len(recent)
    index = LEVELS.index(current)
    if accuracy >= 0.8:
        return LEVELS[min(index + 1, len(LEVELS) - 1)]
    if accuracy < 0.5:
        return LEVELS[max(index - 1, 0)]
    return current


def select_exercise(rows: list[dict], attempts: list[dict], skill: str = "vocabulary") -> dict:
    level = recommend_level(attempts, skill)
    for row in rows:
        if row.get("skill") == f"{skill}_exercise" and row.get("cefr_level") == level:
            exercise = json.loads(row["output"])
            if exercise.get("level") == level and exercise.get("skill") == skill:
                return exercise
    raise ValueError(f"No {skill} exercise at {level}; do not silently substitute another level")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("hf_data/german_tutor.jsonl"))
    parser.add_argument("--attempts", type=Path, help="Local JSONL of actual learner attempts")
    parser.add_argument("--answer", help="Grade this answer against the selected closed exercise")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    attempts = ([json.loads(line) for line in args.attempts.read_text(encoding="utf-8").splitlines() if line.strip()]
                if args.attempts else [])
    exercise = select_exercise(rows, attempts)
    result = {"exercise": exercise, "suggested_level_based_on_attempts": exercise["level"]}
    if args.answer is not None:
        result["grading"] = grade_reference(exercise["reference_answer"], args.answer)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
