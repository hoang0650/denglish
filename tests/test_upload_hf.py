"""The public model upload must contain only final inference artifacts."""

import tempfile
import unittest
import json
import hashlib
from pathlib import Path

from upload_hf import upload, upload_files
from model_cards import adapter_card
from upload_gguf_hf import upload as upload_gguf
from build_and_push_gguf import inspect_adapter, normalize_converter_tokenizer
from model_cards import gguf_card
from publish_hotel_demo_branch import prepare as prepare_hotel_demo_branch


class UploadFilesTest(unittest.TestCase):
    def test_excludes_training_checkpoints_and_unreviewed_files(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("adapter_config.json", "adapter_model.safetensors",
                         "tokenizer.json", "training_manifest.json", "trainer_state.json"):
                (folder / name).write_text("test", encoding="utf-8")
            checkpoint = folder / "checkpoint-48"
            checkpoint.mkdir()
            (checkpoint / "adapter_model.safetensors").write_text("test", encoding="utf-8")
            self.assertEqual(upload_files(folder), [
                "adapter_config.json", "adapter_model.safetensors",
                "tokenizer.json", "training_manifest.json",
            ])

    def test_requires_adapter_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "adapter_config.json").write_text("test", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                upload_files(Path(temp))

    def test_demo_card_discloses_synthetic_data_and_text_only(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Qwen3-8B"}), encoding="utf-8")
            card = adapter_card("hotel-agent", {"train_examples": 133, "eval_examples": 14},
                                folder, demo=True)
            self.assertIn("DEMO/SANDBOX", card)
            self.assertIn("133", card)
            self.assertIn("does not directly see images or hear audio", card)
            self.assertIn("rank 16", card)
            self.assertIn("revision=\"demo-qwen3-8b-20261214\"", card)

    def test_hotel_demo_branch_accepts_only_matching_qwen_adapter(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            config = {"base_model_name_or_path": "Qwen/Qwen3-8B"}
            (folder / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
            (folder / "adapter_model.safetensors").write_bytes(b"adapter")
            manifest = {"project": "hotel-agent", "demo_only": True,
                        "base_model": "Qwen/Qwen3-8B", "train_examples": 10}
            (folder / "training_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            files, card = prepare_hotel_demo_branch(folder)
            self.assertIn("adapter_model.safetensors", files)
            self.assertIn("public, isolated branch", card)
            self.assertIn("revision=\"demo-qwen3-8b-20261214\"", card)
            manifest["demo_only"] = False
            (folder / "training_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_hotel_demo_branch(folder)

    def test_legacy_denglish_manifest_without_demo_flag_can_update_card(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "unsloth/llama-3-8b-Instruct"}),
                encoding="utf-8")
            (folder / "adapter_model.safetensors").write_bytes(b"adapter")
            (folder / "training_manifest.json").write_text(json.dumps({
                "project": "denglish", "hub_target": "phgrouptechs/Denglish-8B-Instruct",
                "base_model": "unsloth/llama-3-8b-Instruct",
            }), encoding="utf-8")
            upload("denglish", local_path=folder, card_only=True)

    def test_gguf_upload_rejects_public_demo_and_bad_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            artifact = folder / "hotel-agent-8B-DEMO-Q4_K_M.gguf"
            artifact.write_bytes(b"GGUF" + b"x" * 2048)
            manifest = {
                "project": "hotel-agent", "demo_only": True,
                "merge_base": "Qwen/Qwen3-8B", "quantization": "Q4_K_M",
                "gguf_file": artifact.name, "cpu_smoke_test": "passed",
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
            (folder / "gguf_build_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                upload_gguf(folder, public=True)
            self.assertEqual(upload_gguf(folder), "phgrouptechs/hotel-agent-demo-GGUF")
            manifest["sha256"] = "0" * 64
            (folder / "gguf_build_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                upload_gguf(folder)

    def test_gguf_build_accepts_legacy_adapter_manifest_but_rejects_full_model(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "adapter_config.json").write_text(json.dumps({
                "peft_type": "LORA", "base_model_name_or_path": "unsloth/llama-3-8b-Instruct",
            }), encoding="utf-8")
            (folder / "adapter_model.safetensors").write_bytes(b"adapter")
            manifest_path = folder / "training_manifest.json"
            manifest = {"project": "denglish", "base_model": "unsloth/llama-3-8b-Instruct"}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(inspect_adapter(folder, "denglish")["merge_base"],
                             "unsloth/llama-3-8b-Instruct")
            manifest["adapter_only"] = False
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                inspect_adapter(folder, "denglish")

    def test_gguf_converter_uses_existing_fast_tokenizer(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
            config = folder / "tokenizer_config.json"
            config.write_text(json.dumps({"tokenizer_class": "TokenizersBackend",
                                          "eos_token": "<|eot_id|>"}), encoding="utf-8")
            normalize_converter_tokenizer(folder)
            data = json.loads(config.read_text(encoding="utf-8"))
            self.assertEqual(data["tokenizer_class"], "PreTrainedTokenizerFast")
            self.assertEqual(data["eos_token"], "<|eot_id|>")

    def test_gguf_converter_accepts_qwen_special_token_list(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
            config = folder / "tokenizer_config.json"
            config.write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer",
                                          "extra_special_tokens": ["<|im_start|>", "<|im_end|>"]}),
                              encoding="utf-8")
            normalize_converter_tokenizer(folder)
            data = json.loads(config.read_text(encoding="utf-8"))
            self.assertEqual(data["tokenizer_class"], "Qwen2Tokenizer")
            self.assertEqual(data["extra_special_tokens"], {})

    def test_gguf_card_lists_denglish_languages(self):
        card = gguf_card({
            "project": "denglish", "demo_only": False,
            "merge_base": "unsloth/llama-3-8b-Instruct", "quantization": "Q4_K_M",
            "gguf_file": "Denglish-8B-Instruct-Q4_K_M.gguf", "sha256": "0" * 64,
            "cpu_smoke_test": "passed",
        }, "phgrouptechs/Denglish-8B-Instruct-GGUF")
        self.assertIn("language: [vi, en, de]", card)


if __name__ == "__main__":
    unittest.main()
