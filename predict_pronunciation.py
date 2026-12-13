"""Run a saved pronunciation bundle on original learner audio and target text.

python predict_pronunciation.py --bundle outputs/pronunciation --audio learner.wav \
    --reference "Where is the hotel?" --language en
"""

from __future__ import annotations

import argparse
import json
from math import gcd
from pathlib import Path


def predict(bundle: Path, audio: Path, reference: str, language: str) -> dict:
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2FeatureExtractor
    from pronunciation_model import PronunciationModel, encode_reference

    manifest = json.loads((bundle / "training_manifest.json").read_text(encoding="utf-8"))
    if language not in manifest["languages"]:
        raise ValueError(f"Model was not trained for language {language}")
    if not reference.strip() or len(reference) > 256:
        raise ValueError("Reference text must contain 1–256 characters")
    info = sf.info(str(audio))
    if not 0.5 <= info.duration <= 20 or info.channels not in {1, 2}:
        raise ValueError("Expected 0.5–20s mono/stereo audio")
    samples, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if rate != 16000:
        divisor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor).astype("float32")
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite samples")
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(bundle)
    feature = extractor(samples, sampling_rate=16000, return_attention_mask=True, return_tensors="pt")
    model, vocab = PronunciationModel.load_bundle(bundle)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    text = torch.tensor([encode_reference(reference, vocab)], dtype=torch.long, device=device)
    with torch.inference_mode():
        score = model(feature.input_values.to(device), feature.attention_mask.to(device), text).item()
    return {"score": round(score, 1),
            "feedback": "Điểm phát âm tổng thể; model chưa phân tích lỗi theo từng âm vị.",
            "model": "denglish-pronunciation"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).parent / "outputs" / "pronunciation")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--language", choices=["en", "de"], required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.bundle, args.audio, args.reference, args.language), ensure_ascii=False))
