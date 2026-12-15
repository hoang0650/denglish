"""German-only data isolation and completion-loss alignment for VIESI."""

import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_preparation import prepare_german_viesi
from train_viesi import encode_tutor_row


class FakeTokenizer:
    ids = {"<|pad|>": 0, "<|unk|>": 1, "<|bos|>": 2, "<|eos|>": 3,
           "<|user|>": 4, "<|assistant|>": 5}

    def token_to_id(self, token):
        return self.ids[token]

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(char) + 6 for char in text])


class GermanViesiPreparationTest(unittest.TestCase):
    def test_curated_only_and_group_split(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "dataset"
            manifest = prepare_german_viesi(output=target)
            self.assertEqual(manifest["train_examples"] + manifest["eval_examples"], 23)
            self.assertEqual(manifest["target_language"], "de")
            rows = [json.loads(line) for split in ("train", "eval")
                    for line in (target / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(row["target_language"] == "de" for row in rows))
            self.assertFalse(any("Correct my English" in row["prompt"] for row in rows))

    def test_requires_review_and_verified_ocr(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "approved.jsonl"
            row = {"instruction": "Sửa câu tiếng Đức", "input": "Ich haben Zeit.",
                   "output": "Ich habe Zeit.", "target_language": "de",
                   "modality": "image_ocr", "approved_for_training": True}
            source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "OCR"):
                prepare_german_viesi(source, Path(temp) / "dataset")
            row["ocr_verified"] = True
            source.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            manifest = prepare_german_viesi(source, Path(temp) / "dataset")
            self.assertEqual(manifest["train_examples"] + manifest["eval_examples"], 24)

    def test_completion_only_labels_are_shifted_once(self):
        tokenizer = FakeTokenizer()
        item = encode_tutor_row({"prompt": "Ich bin hier", "completion": "Đúng."},
                                tokenizer, seq_len=256)
        self.assertIsNotNone(item)
        input_ids, labels = item
        answer_ids = tokenizer.encode("Đúng.").ids
        self.assertEqual(len(input_ids), len(labels))
        self.assertEqual(labels[-len(answer_ids) - 1:], answer_ids + [tokenizer.token_to_id("<|eos|>")])
        self.assertTrue(all(value == -100 for value in labels[:-len(answer_ids) - 1]))

    def test_answer_is_never_truncated_and_prompt_respects_limit(self):
        tokenizer = FakeTokenizer()
        long_answer = "Antwort" * 6
        row = {"prompt": "Eine lange Aufgabe", "completion": long_answer}
        self.assertIsNone(encode_tutor_row(row, tokenizer, seq_len=len(long_answer) + 3))
        encoded = encode_tutor_row(row, tokenizer, seq_len=len(long_answer) + 4)
        self.assertEqual(len(encoded[0]), len(long_answer) + 4)


if __name__ == "__main__":
    unittest.main()
