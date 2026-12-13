"""Train a separate pronunciation assessor on consented/licensed, human-scored audio.

Example: python train_pronunciation.py --manifest /data/pronunciation/labels.jsonl
Nothing is uploaded automatically. See upload_pronunciation_hf.py.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from pronunciation_data import load_manifest


def train(manifest_path: Path, output: Path, base_model: str, epochs: int, batch_size: int,
          seed: int, languages: tuple[str, ...]):
    training, evaluation = load_manifest(manifest_path, required_languages=languages)
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    from pronunciation_model import PronunciationModel, build_vocab, encode_reference

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; do not train a score model on an unverified CPU run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty to protect existing model: {output}")
    vocab = build_vocab([row.reference_text for row in training])
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(base_model)
    if extractor.sampling_rate != 16000:
        raise ValueError("Expected 16 kHz audio encoder")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    class AudioRows(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            samples, rate = sf.read(str(row.audio), dtype="float32", always_2d=True)
            mono = samples.mean(axis=1)
            if rate != 16000:
                from math import gcd
                divisor = gcd(rate, 16000)
                mono = resample_poly(mono, 16000 // divisor, rate // divisor).astype("float32")
            if not np.isfinite(mono).all():
                raise ValueError(f"Non-finite audio in {row.audio}")
            return mono, encode_reference(row.reference_text, vocab), row.score

    def collate(rows):
        audio, reference, scores = zip(*rows)
        features = extractor(list(audio), sampling_rate=16000, padding=True,
                             return_attention_mask=True, return_tensors="pt")
        text = torch.zeros((len(rows), max(map(len, reference))), dtype=torch.long)
        for index, ids in enumerate(reference):
            text[index, :len(ids)] = torch.tensor(ids)
        return features.input_values, features.attention_mask, text, torch.tensor(scores, dtype=torch.float32)

    train_loader = DataLoader(AudioRows(training), batch_size=batch_size, shuffle=True, collate_fn=collate)
    eval_loader = DataLoader(AudioRows(evaluation), batch_size=batch_size, collate_fn=collate)
    encoder = Wav2Vec2Model.from_pretrained(base_model)
    encoder.freeze_feature_encoder()
    encoder.gradient_checkpointing_enable()
    model = PronunciationModel(encoder, len(vocab)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    baseline = sum(abs(row.score - np.mean([item.score for item in training])) for row in evaluation) / len(evaluation)
    best_mae = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for audio, mask, reference, scores in train_loader:
            audio, mask, reference, scores = (tensor.cuda() for tensor in (audio, mask, reference, scores))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predicted = model(audio, mask, reference)
                loss = F.smooth_l1_loss(predicted.float() / 100, scores / 100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        absolute_error = 0.0
        with torch.no_grad():
            for audio, mask, reference, scores in eval_loader:
                audio, mask, reference, scores = (tensor.cuda() for tensor in (audio, mask, reference, scores))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predicted = model(audio, mask, reference)
                absolute_error += (predicted.float() - scores).abs().sum().item()
        mae = absolute_error / len(evaluation)
        print(f"epoch={epoch} eval_MAE={mae:.2f} baseline_MAE={baseline:.2f}", flush=True)
        if mae < best_mae:
            best_mae = mae
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_mae >= baseline:
        raise RuntimeError("Assessor did not beat the train-mean baseline; collect/review more labels before publishing")
    model.load_state_dict(best_state)
    model.save_bundle(output, vocab=vocab, manifest={
        "task": "audio_reference_pronunciation_regression", "base_model": base_model,
        "human_labels_only": True, "train_count": len(training), "eval_count": len(evaluation),
        "speaker_disjoint": True, "eval_mae": round(best_mae, 3),
        "baseline_mae": round(float(baseline), 3), "score_range": [0, 100],
        "languages": sorted({row.language for row in training + evaluation}), "sample_rate": 16000,
    })
    extractor.save_pretrained(output)
    shutil.copy2(Path(__file__).with_name("pronunciation_model.py"), output / "pronunciation_model.py")
    shutil.copy2(Path(__file__).with_name("predict_pronunciation.py"), output / "predict_pronunciation.py")
    data_credit = ("Training data includes Speechocean762 (OpenSLR SLR101), "
                   "CC BY 4.0, © original authors: Junbo Zhang et al. "
                   "See https://www.openslr.org/101/ . "
                   if any(json.loads(line).get("source_dataset") == "OpenSLR SLR101"
                          for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip())
                   else "")
    (output / "README.md").write_text(
        "---\nlanguage:\n" + "".join(f"- {lang}\n" for lang in languages) + "---\n"
        "# Denglish pronunciation assessor\n\n"
        "Reference-conditioned audio score regressor for learner English/German. "
        "Input requires original audio and a target sentence. Scores are experimental "
        "and require further human validation before user-facing deployment. "
        f"Held-out speaker MAE: {best_mae:.2f}; train-mean baseline MAE: {baseline:.2f}. "
        "Use `predict_pronunciation.py --bundle . --audio learner.wav --reference TEXT --language en`; "
        "this custom model is not a standard Transformers pipeline. "
        "Training recordings and labels are not included. " + data_credit + "\n",
        encoding="utf-8",
    )
    print(f"Saved model bundle to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "outputs" / "pronunciation")
    parser.add_argument("--base-model", default="facebook/wav2vec2-xls-r-300m")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--languages", nargs="+", choices=["en", "de"], default=["en", "de"],
                        help="Languages required in train/eval; use --languages en for Speechocean762 bootstrap")
    parser.add_argument("--validate-only", action="store_true", help="Check labels, audio and speaker split without GPU")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if args.validate_only:
        training, evaluation = load_manifest(args.manifest, required_languages=tuple(args.languages))
        print(f"Valid data: {len(training)} train / {len(evaluation)} eval recordings; "
              f"{len({row.speaker_id for row in training})} / "
              f"{len({row.speaker_id for row in evaluation})} speakers")
    else:
        train(args.manifest, args.output, args.base_model, args.epochs, args.batch_size,
              args.seed, tuple(args.languages))
