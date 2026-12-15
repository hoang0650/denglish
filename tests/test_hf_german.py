"""Schema, source selection and CEFR exercise safeguards."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fetch_hf_german import cefr_pair, export, gec_pair, tatoeba_pair, tutor_pair, vocab_pair


class HuggingFaceGermanTest(unittest.TestCase):
    def test_schema_conversions(self):
        self.assertEqual(gec_pair({"lang": "de", "modified": "fix grammar: Ich haben Zeit.",
                                   "sentence": "Ich habe Zeit."}),
                         ("Ich haben Zeit.", "Ich habe Zeit."))
        self.assertIsNone(gec_pair({"lang": "en", "modified": "bad", "sentence": "good"}))
        self.assertEqual(tutor_pair({"messages": [{"role": "user", "content": "Ich haben Zeit."},
                                                    {"role": "assistant", "content": "FIX: Ich habe Zeit.\nWHY: agreement"}]}),
                         ("Ich haben Zeit.", "Ich habe Zeit."))
        self.assertEqual(tatoeba_pair({"lang_src": "deu", "lang_tgt": "vie",
                                       "sentence_src": "Guten Morgen", "sentence_tgt": "Chào buổi sáng"}),
                         ("Chào buổi sáng", "Guten Morgen"))
        self.assertEqual(cefr_pair({"cefrLevel": "C2", "text": "Dies ist ein anspruchsvoller deutscher Text."})[1], "C2")
        self.assertIsNone(cefr_pair({"cefrLevel": "C2", "text": "Text mit � fehlerhafter Kodierung."}))

    def test_vocabulary_uses_canonical_target_not_synthetic_feedback(self):
        item = vocab_pair({"metadata": {"cefr": "A1", "target_word": "die Brücke",
                                          "exercise_type": "T1_direct_translation", "lexical_error_count": 0,
                                          "meaning_demonstrated": True},
                           "messages": [{"role": "assistant", "content": "How do you say bridge in German?"},
                                        {"role": "user", "content": "die Brücke"},
                                        {"role": "assistant", "content": "truncated feedback"}]})
        self.assertIsNone(item)
        item = vocab_pair({"metadata": {"cefr": "A1", "target_word": "die Brücke",
                                          "exercise_type": "T1_direct_translation", "lexical_error_count": 0,
                                          "meaning_demonstrated": True},
                           "messages": [{"role": "assistant", "content": "How do you say \"bridge\" in German?"},
                                        {"role": "user", "content": "die Brücke"},
                                        {"role": "assistant", "content": "truncated feedback"}]})
        self.assertEqual(item["level"], "A1")
        self.assertEqual(item["skill"], "vocabulary")
        self.assertEqual(item["reference_answer"], "die Brücke")
        self.assertNotIn("truncated", str(item))

    def test_export_uses_only_train_and_keeps_provenance(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            packed = path / "packed.jsonl"
            packed.write_text(json.dumps({"messages": [
                {"role": "user", "content": "Meine Freundin umzieht morgen nach Berlin."},
                {"role": "assistant", "content": "FIX: Meine Freundin zieht morgen nach Berlin um.\nWHY: separable"}]}) + "\n",
                encoding="utf-8")
            vocab = [{"metadata": {"cefr": "A1", "target_word": "die Brücke",
                                   "exercise_type": "T1_direct_translation", "lexical_error_count": 0,
                                   "meaning_demonstrated": True},
                      "messages": [{"role": "assistant", "content": "How do you say \"bridge\" in German?"},
                                   {"role": "user", "content": "die Brücke"}]}]
            calls = []

            def loader(repo, **kwargs):
                calls.append((repo, kwargs))
                if repo == "wikimedia/wikipedia":
                    language = kwargs["name"]
                    text = ("Ein gut dokumentierter deutscher Text über Alltag und Sprache." if language.endswith(".de")
                            else "Một bài viết tiếng Việt về đời sống và ngôn ngữ hằng ngày.")
                    return iter([{"text": text * 2}])
                if repo == "juancavallotti/multilingual-gec":
                    return iter([{"lang": "de", "modified": "fix grammar: Ich haben Zeit.",
                                  "sentence": "Ich habe Zeit."}])
                if repo == "EliasAhl/german-cefr":
                    return iter([{"cefrLevel": "A1", "text": "Heute besuche ich meine Familie in Berlin."},
                                 {"cefrLevel": "C2", "text": "Die gesellschaftlichen Veränderungen erfordern differenzierte Betrachtungen."}])
                raise AssertionError(repo)

            args = SimpleNamespace(output=path / "out", max_wiki_de=1, max_wiki_vi=1,
                                   max_gec=1, max_tutor=1, max_cefr=2, max_vocab=1,
                                   reuse_export=False,
                                   include_tatoeba=False, max_tatoeba=1, max_tatoeba_scan=10)
            manifest = export(args, loader, lambda repo, filename, revision: packed,
                              lambda repo: "a" * 40, lambda path: vocab)
            rows = [json.loads(line) for line in
                    (args.output / "german_tutor.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(manifest["sources"]), 6)
            self.assertEqual(manifest["derived_closed_exercises"], 1)
            self.assertTrue(all(call[1]["split"] == "train" for call in calls))
            self.assertTrue(all(row["source_revision"] == "a" * 40 for row in rows))
            self.assertFalse(any(row.get("approved_for_training") for row in rows))
            self.assertEqual({row["cefr_level"] for row in rows if row["source_repo"] == "EliasAhl/german-cefr"},
                             {"A1", "C2"})
            self.assertEqual({row["skill"] for row in rows if row["source_repo"] == "koalareads/kr-vocab-synth-20260327-v3"},
                             {"vocabulary_exercise", "vocabulary_grading"})


if __name__ == "__main__":
    unittest.main()
