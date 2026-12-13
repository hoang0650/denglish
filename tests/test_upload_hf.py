"""The public model upload must contain only final inference artifacts."""

import tempfile
import unittest
from pathlib import Path

from upload_hf import upload_files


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


if __name__ == "__main__":
    unittest.main()
