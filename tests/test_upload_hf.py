"""The public model upload must contain only final inference artifacts."""

import tempfile
import unittest
import json
import hashlib
from pathlib import Path

from upload_hf import upload, upload_files
from model_cards import adapter_card
from upload_gguf_hf import upload as upload_gguf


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


if __name__ == "__main__":
    unittest.main()
