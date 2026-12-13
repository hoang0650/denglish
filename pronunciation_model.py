"""Audio-and-reference-conditioned pronunciation score regressor."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import torch
from torch import nn
from transformers import Wav2Vec2Model


BASE_MODEL = "facebook/wav2vec2-xls-r-300m"


def build_vocab(references: list[str]) -> dict[str, int]:
    chars = sorted({char for sentence in references for char in unicodedata.normalize("NFKC", sentence).lower()})
    return {"<pad>": 0, "<unk>": 1, **{char: i + 2 for i, char in enumerate(chars)}}


def encode_reference(text: str, vocab: dict[str, int], max_chars: int = 256) -> list[int]:
    normalized = unicodedata.normalize("NFKC", text).lower()[:max_chars]
    return [vocab.get(char, 1) for char in normalized] or [1]


class PronunciationModel(nn.Module):
    def __init__(self, encoder: Wav2Vec2Model, vocab_size: int):
        super().__init__()
        self.encoder = encoder
        self.text_embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.text_rnn = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.audio_projection = nn.Linear(encoder.config.hidden_size, 256)
        self.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, input_values, attention_mask, reference_ids):
        hidden = self.encoder(input_values=input_values, attention_mask=attention_mask).last_hidden_state
        feature_mask = self.encoder._get_feature_vector_attention_mask(hidden.shape[1], attention_mask)
        weight = feature_mask.unsqueeze(-1).to(hidden.dtype)
        audio = (hidden * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1)
        audio = self.audio_projection(audio)
        lengths = reference_ids.ne(0).sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.text_embedding(reference_ids), lengths, batch_first=True, enforce_sorted=False
        )
        _, state = self.text_rnn(packed)
        text = torch.cat([state[-2], state[-1]], dim=-1)
        combined = torch.cat([audio, text, (audio - text).abs(), audio * text], dim=-1)
        return torch.sigmoid(self.head(combined).squeeze(-1)) * 100

    def save_bundle(self, folder: Path, *, vocab: dict[str, int], manifest: dict):
        from safetensors.torch import save_file

        folder.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(folder / "audio_encoder", safe_serialization=True)
        head_state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()
                      if not k.startswith("encoder.")}
        save_file(head_state, str(folder / "scoring_head.safetensors"))
        (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        (folder / "training_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load_bundle(cls, folder: Path):
        from safetensors.torch import load_file

        vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        encoder = Wav2Vec2Model.from_pretrained(folder / "audio_encoder")
        model = cls(encoder, len(vocab))
        missing, unexpected = model.load_state_dict(load_file(str(folder / "scoring_head.safetensors")), strict=False)
        if unexpected or any(not key.startswith("encoder.") for key in missing):
            raise ValueError(f"Invalid scoring head: missing={missing}, unexpected={unexpected}")
        return model, vocab
