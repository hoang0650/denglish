"""Build a bounded German/Vietnamese VIESI training export from Hugging Face.

Only upstream training splits are read. This script selects public data; it does
not claim that third-party rows were individually reviewed by our team.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil


SOURCES = {
    "wiki_de": ("wikimedia/wikipedia", "20231101.de", "cc-by-sa-3.0 / gfdl"),
    "wiki_vi": ("wikimedia/wikipedia", "20231101.vi", "cc-by-sa-3.0 / gfdl"),
    "gec": ("juancavallotti/multilingual-gec", None, "apache-2.0"),
    "tutor": ("kessenma/gemma4-german-tutor-data", None, "cc-by-4.0"),
    "cefr": ("EliasAhl/german-cefr", None, "cc-by-sa-4.0"),
    "vocab": ("koalareads/kr-vocab-synth-20260327-v3", None, "mit"),
    "tatoeba": ("ymoslem/Tatoeba-Translations", None, "cc-by-2.0"),
}
LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}


def clean_text(value: object, minimum: int = 5, maximum: int = 4000) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    if "\ufffd" in text or len(text) < minimum or len(text) > maximum * 3:
        return ""
    return text[:maximum]


def gec_pair(row: dict) -> tuple[str, str] | None:
    if row.get("lang") != "de":
        return None
    correct = clean_text(row.get("sentence"), 8, 500)
    damaged = clean_text(row.get("modified"), 8, 500)
    damaged = re.sub(r"^fix grammar:\s*", "", damaged, flags=re.IGNORECASE)
    if not correct or not damaged or correct.casefold() == damaged.casefold():
        return None
    return damaged, correct


def tutor_pair(row: dict) -> tuple[str, str] | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    user = next((item.get("content") for item in messages
                 if isinstance(item, dict) and item.get("role") == "user"), None)
    answer = next((item.get("content") for item in reversed(messages)
                   if isinstance(item, dict) and item.get("role") == "assistant"), None)
    if not isinstance(user, str) or not isinstance(answer, str):
        return None
    # The source also contains unrelated general instruction and flashcard rows.
    # Keep only the German correction subset; do not train English WHY text as
    # though it were a Vietnamese explanation.
    answer = answer.strip()
    if answer == "OK":
        correction = "Câu tiếng Đức này đúng và tự nhiên."
    elif answer.startswith("FIX:"):
        correction = clean_text(answer.split("\n", 1)[0][4:], 4, 500)
    else:
        return None
    user = clean_text(user, 8, 1000)
    return (user, correction) if user and correction else None


def tatoeba_pair(row: dict) -> tuple[str, str] | None:
    src, tgt = row.get("lang_src"), row.get("lang_tgt")
    if (src, tgt) == ("vie", "deu"):
        vietnamese, german = row.get("sentence_src"), row.get("sentence_tgt")
    elif (src, tgt) == ("deu", "vie"):
        german, vietnamese = row.get("sentence_src"), row.get("sentence_tgt")
    else:
        return None
    vietnamese = clean_text(vietnamese, 5, 350)
    german = clean_text(german, 5, 350)
    return (vietnamese, german) if vietnamese and german else None


def cefr_pair(row: dict) -> tuple[str, str, str] | None:
    level = str(row.get("cefrLevel") or "").upper()
    text = clean_text(row.get("text"), 30, 1500)
    if level not in LEVELS or not text:
        return None
    return text, level, "writing_level"


def vocab_pair(row: dict) -> dict | None:
    metadata = row.get("metadata") or {}
    messages = row.get("messages") or []
    level = metadata.get("cefr")
    word = clean_text(metadata.get("target_word"), 2, 80)
    question = next((item.get("content") for item in messages
                     if isinstance(item, dict) and item.get("role") == "assistant"), None)
    question = clean_text(question, 8, 300)
    clue = re.fullmatch(r'How do you say "([^"]+)" in German\?', question)
    learner_answer = next((item.get("content") for item in messages
                           if isinstance(item, dict) and item.get("role") == "user"), None)
    if (level not in LEVELS or metadata.get("exercise_type") != "T1_direct_translation"
            or metadata.get("lexical_error_count") != 0 or not metadata.get("meaning_demonstrated")
            or not word or not clue or "\ufffd" in question + word
            or not isinstance(learner_answer, str) or learner_answer.strip() != word
            or clue.group(1)[0].isupper()
            or word.casefold() == clue.group(1).casefold()
            or word.casefold() in question.casefold()):
        return None
    return {"level": level, "skill": "vocabulary", "question": question,
            "reference_answer": word}


def export(args, load_dataset, download_file, dataset_revision, load_arrow) -> dict:
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    corpus_path = output / "pretrain_de_vi.txt"
    examples_path = output / "german_tutor.jsonl"
    corpus_tmp = corpus_path.with_suffix(".partial")
    examples_tmp = examples_path.with_suffix(".partial")
    counts = Counter()
    revisions = {repo: dataset_revision(repo) for repo, _, _ in SOURCES.values()
                 if repo != SOURCES["tatoeba"][0] or args.include_tatoeba}
    if any(not revision for revision in revisions.values()):
        raise RuntimeError("Could not pin every Hugging Face dataset revision")
    reuse = None
    if args.reuse_export:
        manifest_path = output / "source_manifest.json"
        if not (manifest_path.is_file() and corpus_path.is_file() and examples_path.is_file()):
            raise ValueError("--reuse-export needs an existing source manifest, corpus and JSONL")
        reuse = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior = {(item["repo"], item["config"]): item for item in reuse["sources"]}
        for key in ("wiki_de", "wiki_vi", "gec", "tutor", "cefr"):
            repo, config, license_id = SOURCES[key]
            item = prior.get((repo, config))
            if not item or item["revision"] != revisions[repo] or item["license"] != license_id:
                raise ValueError(f"Cannot reuse changed source {repo}/{config}")
        if corpus_path.stat().st_size < 20_000_000:
            raise ValueError("Existing pretrain corpus is incomplete")
    seen_corpus: set[str] = set()
    seen_pairs: set[str] = set()

    try:
        with corpus_tmp.open("w", encoding="utf-8") as corpus, examples_tmp.open("w", encoding="utf-8") as examples:
            if reuse:
                with corpus_path.open(encoding="utf-8") as previous:
                    shutil.copyfileobj(previous, corpus)
                for key in ("wiki_de", "wiki_vi"):
                    repo, config, _ = SOURCES[key]
                    counts[key] = prior[(repo, config)]["selected_rows"]
                with examples_path.open(encoding="utf-8") as previous:
                    for line in previous:
                        row = json.loads(line)
                        repo = row.get("source_repo")
                        keys = {SOURCES[key][0]: key for key in ("gec", "tutor", "cefr")}
                        key = keys.get(repo)
                        if not key or (key == "cefr" and row.get("skill") not in {"reading_level", "writing_level"}):
                            continue
                        if row.get("source_revision") != revisions[repo] or row.get("source_split") != "train":
                            raise ValueError(f"Cannot reuse unverified row from {repo}")
                        if key == "cefr":
                            row["skill"] = "writing_level"
                            row["instruction"] = "Phân loại mức CEFR được gắn cho đoạn viết của người học. Chỉ trả về A1, A2, B1, B2, C1 hoặc C2; không suy ra năng lực toàn diện."
                            line = json.dumps(row, ensure_ascii=False) + "\n"
                        examples.write(line)
                        counts[key] += 1
                        seen_pairs.add(hashlib.sha256((row["input"].casefold() + "\0" +
                                                       row["output"].casefold()).encode()).hexdigest())
            for key, limit in (() if reuse else (("wiki_de", args.max_wiki_de), ("wiki_vi", args.max_wiki_vi))):
                repo, config, _ = SOURCES[key]
                stream = load_dataset(repo, name=config, split="train", streaming=True,
                                      revision=revisions[repo])
                for row in stream:
                    text = clean_text(row.get("text"), 80, 4000)
                    fingerprint = hashlib.sha256(text.encode()).hexdigest() if text else ""
                    if not text or fingerprint in seen_corpus:
                        continue
                    seen_corpus.add(fingerprint)
                    corpus.write(text + "\n")
                    counts[key] += 1
                    if counts[key] >= limit:
                        break

            def add_pair(key: str, prompt: str, answer: str,
                         cefr_level: str | None = None, skill: str | None = None,
                         instruction_override: str | None = None,
                         group_id: str | None = None) -> bool:
                fingerprint = hashlib.sha256((prompt.casefold() + "\0" + answer.casefold()).encode()).hexdigest()
                if fingerprint in seen_pairs:
                    return False
                seen_pairs.add(fingerprint)
                repo, _, license_id = SOURCES[key]
                instruction = instruction_override or {"gec": "Sửa câu tiếng Đức này. Chỉ trả về câu đã sửa.",
                               "tutor": "Kiểm tra câu tiếng Đức của người học. Nếu đúng, nói câu đó đúng; nếu sai, trả về câu đã sửa.",
                               "cefr": "Phân loại mức CEFR được gắn cho đoạn viết của người học. Chỉ trả về A1, A2, B1, B2, C1 hoặc C2; không suy ra năng lực toàn diện.",
                               "vocab": "Luyện từ vựng tiếng Đức theo trình độ CEFR được chỉ định.",
                               "tatoeba": "Dịch câu tiếng Việt sau sang tiếng Đức."}[key]
                examples.write(json.dumps({"instruction": instruction, "input": prompt,
                                           "output": answer, "target_language": "de",
                                           "modality": "text", "source_repo": repo,
                                           "source_revision": revisions[repo],
                                           "source_license": license_id,
                                           "source_split": "train", "selected_for_training": True,
                                           "cefr_level": cefr_level, "skill": skill,
                                           "conversation_id": group_id or fingerprint}, ensure_ascii=False) + "\n")
                counts[key] += 1
                return True

            if not reuse:
                repo, _, _ = SOURCES["gec"]
                stream = load_dataset(repo, split="train", streaming=True, revision=revisions[repo])
                for row in stream:
                    pair = gec_pair(row)
                    if pair:
                        add_pair("gec", *pair)
                    if counts["gec"] >= args.max_gec:
                        break

            if not reuse:
                repo, _, _ = SOURCES["tutor"]
                path = download_file(repo, "packed/train.jsonl", revisions[repo])
                with Path(path).open(encoding="utf-8") as source:
                    for line in source:
                        if not line.strip():
                            continue
                        pair = tutor_pair(json.loads(line))
                        if pair:
                            add_pair("tutor", *pair)
                        if counts["tutor"] >= args.max_tutor:
                            break

            if not reuse:
                repo, _, _ = SOURCES["cefr"]
                stream = load_dataset(repo, split="train", streaming=True, revision=revisions[repo])
                for row in stream:
                    pair = cefr_pair(row)
                    if pair:
                        text, level, skill = pair
                        group_id = hashlib.sha256(text.casefold().encode()).hexdigest()
                        add_pair("cefr", text, level, level, skill, group_id=group_id)
                    if counts["cefr"] >= args.max_cefr:
                        break

            repo, _, _ = SOURCES["vocab"]
            arrow_path = download_file(repo, "data/train/data-00000-of-00001.arrow", revisions[repo])
            candidates = [exercise for row in load_arrow(arrow_path)
                          if (exercise := vocab_pair(row))]
            question_answers = {}
            for exercise in candidates:
                question_answers.setdefault(exercise["question"], set()).add(exercise["reference_answer"])
            for exercise in candidates:
                if len(question_answers[exercise["question"]]) != 1:
                    continue
                level, answer = exercise["level"], exercise["reference_answer"]
                group_id = hashlib.sha256((level + "\0" + exercise["question"]).encode()).hexdigest()
                if not add_pair("vocab", exercise["question"], json.dumps(exercise, ensure_ascii=False),
                                level, "vocabulary_exercise",
                                instruction_override=f"Tạo bài từ vựng Đức cấp {level} theo gợi ý sau. Trả JSON gồm level, skill, question, reference_answer.",
                                group_id=group_id):
                    continue
                instruction = (f"Chấm đáp án từ vựng Đức cấp {level} theo đáp án tham chiếu: {answer}. "
                               "Chỉ xác nhận khớp; đáp án khác có thể hợp lệ.")
                add_pair("vocab", exercise["question"] + "\nBài làm: " + answer,
                         "Đúng theo đáp án tham chiếu.", level, "vocabulary_grading",
                         instruction_override=instruction, group_id=group_id)
                add_pair("vocab", exercise["question"] + "\nBài làm: [bỏ trống]",
                         f"Chưa trùng đáp án tham chiếu: {answer}. Đáp án khác có thể hợp lệ và cần người chấm rà lại.",
                         level, "vocabulary_grading", instruction_override=instruction,
                         group_id=group_id)
                counts["generated_exercises"] += 1
                if counts["generated_exercises"] >= args.max_vocab:
                    break

            if args.include_tatoeba:
                repo, _, _ = SOURCES["tatoeba"]
                stream = load_dataset(repo, split="train", streaming=True, revision=revisions[repo])
                for scanned, row in enumerate(stream, 1):
                    pair = tatoeba_pair(row)
                    if pair:
                        add_pair("tatoeba", *pair)
                    if counts["tatoeba"] >= args.max_tatoeba or scanned >= args.max_tatoeba_scan:
                        break
                if not counts["tatoeba"]:
                    raise ValueError("No de/vi Tatoeba pairs within scan limit; output was not published")

        if min(counts["wiki_de"], counts["wiki_vi"], counts["gec"],
               counts["tutor"], counts["cefr"], counts["generated_exercises"]) == 0:
            raise ValueError(f"A required source yielded no usable rows: {dict(counts)}")
        corpus_tmp.replace(corpus_path)
        examples_tmp.replace(examples_path)
    finally:
        corpus_tmp.unlink(missing_ok=True)
        examples_tmp.unlink(missing_ok=True)

    manifest = {"purpose": "VIESI German tutor training candidates",
                "human_reviewed_by_project": False,
                "derived_closed_exercises": counts["generated_exercises"],
                "sources": [{"repo": repo, "config": config, "license": license_id,
                             "revision": revisions[repo],
                             "selected_rows": (counts["generated_exercises"] if key == "vocab" else counts[key])}
                            for key, (repo, config, license_id) in SOURCES.items()
                            if key != "tatoeba" or args.include_tatoeba],
                "pretrain_corpus": str(corpus_path), "sft_jsonl": str(examples_path)}
    (output / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("hf_data"))
    parser.add_argument("--reuse-export", action="store_true", help="Reuse a pinned local export and replace outdated derived exercises")
    parser.add_argument("--max-wiki-de", type=int, default=12000)
    parser.add_argument("--max-wiki-vi", type=int, default=12000)
    parser.add_argument("--max-gec", type=int, default=20000)
    parser.add_argument("--max-tutor", type=int, default=1500)
    parser.add_argument("--max-cefr", type=int, default=606)
    parser.add_argument("--max-vocab", type=int, default=1800)
    parser.add_argument("--include-tatoeba", action="store_true", help="Optional seventh source; may scan many rows")
    parser.add_argument("--max-tatoeba", type=int, default=5000)
    parser.add_argument("--max-tatoeba-scan", type=int, default=3000000)
    args = parser.parse_args()
    if min(args.max_wiki_de, args.max_wiki_vi, args.max_gec, args.max_tutor,
           args.max_cefr, args.max_vocab,
           args.max_tatoeba, args.max_tatoeba_scan) < 1:
        parser.error("All source limits must be positive")
    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    export(args, load_dataset,
           lambda repo, filename, revision: hf_hub_download(repo_id=repo, filename=filename,
                                                             revision=revision, repo_type="dataset"),
           lambda repo: api.dataset_info(repo).sha,
           Dataset.from_file)


if __name__ == "__main__":
    main()
