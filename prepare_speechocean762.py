"""Convert the official Speechocean762 archive after the user downloads/unpacks it.

Official source: https://www.openslr.org/101/ (CC BY 4.0).
python prepare_speechocean762.py --source /data/speechocean762 \
    --output pronunciation_data/speechocean762
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def read_speakers(path: Path) -> dict[str, str]:
    mapping = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Invalid utt2spk row in {path}: {line!r}")
        mapping[fields[0]] = fields[1]
    return mapping


def convert(source: Path, output: Path) -> int:
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    scores = json.loads((source / "scores.json").read_text(encoding="utf-8"))
    paths = {}
    for audio in (source / "WAVE").rglob("*"):
        if audio.is_file() and audio.suffix.lower() == ".wav":
            if audio.stem in paths:
                raise ValueError(f"Duplicate utterance ID: {audio.stem}")
            paths[audio.stem] = audio
    if not paths:
        raise FileNotFoundError("No WAV recordings found under WAVE/")
    rows = []
    seen = set()
    for source_split, target_split in (("train", "train"), ("test", "eval")):
        speakers = read_speakers(source / source_split / "utt2spk")
        for utterance, speaker in speakers.items():
            if utterance in seen or utterance not in scores or utterance not in paths:
                raise ValueError(f"Missing or repeated utterance: {utterance}")
            seen.add(utterance)
            item = scores[utterance]
            original_score = item.get("total")
            if isinstance(original_score, bool) or not isinstance(original_score, (int, float)) or not 0 <= original_score <= 10:
                raise ValueError(f"Invalid expert total score: {utterance}")
            text = str(item.get("text") or "").strip()
            if not text:
                raise ValueError(f"Missing reference text: {utterance}")
            rows.append({"audio": f"audio/{utterance}.wav", "reference_text": text,
                         "language": "en", "score": round(original_score * 10, 2),
                         "score_source": "human", "rater_id": "speechocean762_five_experts",
                         "speaker_id": f"speechocean762_{speaker}", "split": target_split,
                         "permission_basis": "CC-BY-4.0", "source_dataset": "OpenSLR SLR101"})
    output.mkdir(parents=True, exist_ok=True)
    (output / "audio").mkdir()
    for row in rows:
        shutil.copy2(paths[Path(row["audio"]).stem], output / row["audio"])
    (output / "labels.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    (output / "SOURCE.txt").write_text(
        "speechocean762: Junbo Zhang et al., Interspeech 2021.\n"
        "Original source: https://www.openslr.org/101/\nLicense: CC BY 4.0.\n"
        "English L2 speech from Mandarin-speaking adults and children.\n",
        encoding="utf-8")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Unpacked official Speechocean762 folder")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "pronunciation_data" / "speechocean762")
    args = parser.parse_args()
    print(f"Prepared {convert(args.source, args.output)} human-scored English recordings at {args.output}")
