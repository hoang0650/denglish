"""Local / RunPod voice tutor — PhoWhisper STT + LLM + VieNeu TTS.

On RunPod, download models once onto the network volume so serverless workers
reuse the same files (same idea as llama3-base / denglish-model):

    /runpod-volume/vieneu-tts-v3-turbo
    /runpod-volume/phowhisper-large
    /runpod-volume/huggingface

Usage:
    python voice_assistant.py --ensure-tts          # VieNeu only
    python voice_assistant.py --ensure-stt          # PhoWhisper-large only
    python voice_assistant.py --ensure-models       # both volume caches
    python voice_assistant.py                       # full tutor demo
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps
from transformers import AutoModelForCausalLM, AutoTokenizer

import stt_phowhisper as phowhisper
import tts_vieneu as vieneu_tts

try:
    import pytesseract
except ImportError:
    pytesseract = None


class VoiceTutor:
    def __init__(self, *, ensure_tts: bool = True, ensure_stt: bool = True, download: bool = True):
        with open(Path(__file__).with_name("config.yaml"), "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.model_path = Path(__file__).parent / self.config["model"]["output_dir"]
        self.stt_model_name = self.config["voice"].get("stt_model", phowhisper.MODEL_ID)
        self.default_voice = self.config["voice"].get("default_voice", "Adam")
        self.tts_model = self.config["voice"].get("tts_model", vieneu_tts.MODEL_ID)
        self.tts_cache_dir = str(
            self.config["voice"].get("cache_dir")
            or os.environ.get("VIENEU_MODEL_DIR")
            or "/runpod-volume/vieneu-tts-v3-turbo"
        ).strip()
        self.stt_cache_dir = str(
            self.config["voice"].get("stt_cache_dir")
            or os.environ.get("PHOWHISPER_MODEL_DIR")
            or "/runpod-volume/phowhisper-large"
        ).strip()

        self.ocr_enabled = self.config["vision"]["ocr_enabled"]
        self.ocr_lang = self.config["vision"]["ocr_lang"]
        self.vision_preprocessing = self.config["vision"].get("preprocessing", {})
        self.analysis_prompt_template = self.config["vision"].get(
            "analysis_prompt", "Analyze this text: {text}"
        )

        if ensure_tts:
            self.tts_local_dir = self.mount_tts_model(download=download)
        else:
            self.tts_local_dir = vieneu_tts.resolve_local_model_dir([self.tts_cache_dir])

        if ensure_stt:
            self.stt_local_dir = self.mount_stt_model(download=download)
        else:
            self.stt_local_dir = phowhisper.resolve_local_model_dir([self.stt_cache_dir])

        print(f"STT ready: {self.stt_model_name} cache={self.stt_local_dir or 'hub'}")

        print("Loading LLM Model...")
        model_id = self.config["model"]["id"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path if (self.model_path / "tokenizer_config.json").is_file() else model_id
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
        if (self.model_path / "adapter_config.json").is_file():
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(base_model, self.model_path)
            print(f"Loaded Denglish adapter from {self.model_path}")
        else:
            self.model = base_model
            print(f"Denglish adapter absent at {self.model_path}; running base model")

    def mount_tts_model(self, *, download: bool = True) -> str:
        """Download pnnbao-ump/VieNeu-TTS-v3-Turbo onto the RunPod volume and reuse it."""
        if self.tts_cache_dir:
            os.environ["VIENEU_MODEL_DIR"] = self.tts_cache_dir
            os.makedirs(self.tts_cache_dir, exist_ok=True)
        path = vieneu_tts.ensure_model(
            repo_id=self.tts_model,
            download=download,
            extra_candidates=[self.tts_cache_dir] if self.tts_cache_dir else None,
        )
        print(f"[voice_assistant] VieNeu mounted at {path} (repo={self.tts_model})")
        return path

    def mount_stt_model(self, *, download: bool = True) -> str:
        """Download vinai/PhoWhisper-large onto the RunPod volume and reuse it."""
        if self.stt_cache_dir:
            os.environ["PHOWHISPER_MODEL_DIR"] = self.stt_cache_dir
            os.makedirs(self.stt_cache_dir, exist_ok=True)
        path = phowhisper.ensure_model(
            repo_id=self.stt_model_name,
            download=download,
            extra_candidates=[self.stt_cache_dir] if self.stt_cache_dir else None,
        )
        print(f"[voice_assistant] PhoWhisper mounted at {path} (repo={self.stt_model_name})")
        return path

    def transcribe(self, audio_path, language="auto"):
        # PhoWhisper is Vietnamese-focused. Use multilingual Whisper for the
        # English/German speaking exercises rather than forcing Vietnamese.
        if language == "vi":
            result = phowhisper.transcribe(audio_path, language="vi")
            return result.get("text") or "", "vi"
        from faster_whisper import WhisperModel

        if not hasattr(self, "_multilingual_stt"):
            self._multilingual_stt = WhisperModel(
                self.config["voice"].get("multilingual_stt_model", "large-v3-turbo"),
                device="cuda" if torch.cuda.is_available() else "cpu",
                compute_type="float16" if torch.cuda.is_available() else "int8",
            )
        segments, info = self._multilingual_stt.transcribe(
            audio_path, language=None if language == "auto" else language,
            beam_size=5, vad_filter=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip(), info.language

    def assess_pronunciation(self, audio_path, reference_text, language):
        """Delegate audio scoring; no score is inferred from the transcript."""
        from pronunciation_subagent import assess

        return assess(audio_path, reference_text, language)

    def preprocess_image(self, img):
        img = ImageOps.exif_transpose(img)
        if self.vision_preprocessing.get("grayscale", False):
            img = ImageOps.autocontrast(ImageOps.grayscale(img))
        if img.width < 1600:
            factor = min(2, 1600 / max(1, img.width))
            img = img.resize((round(img.width * factor), round(img.height * factor)))
        if self.vision_preprocessing.get("threshold", False):
            img = img.point(lambda p: 255 if p > 128 else 0)
        return img

    def process_image(self, image_path):
        if not self.ocr_enabled:
            return ""
        if pytesseract is None:
            print("pytesseract not installed")
            return ""
        try:
            with Image.open(image_path) as source:
                original = ImageOps.exif_transpose(source).convert("RGB")
                variants = [original, self.preprocess_image(original)]
            best_text, best_score = "", -1
            # OCR language packs vary by host. English/German fallback keeps
            # exercises usable if the Vietnamese pack is unavailable.
            for lang in dict.fromkeys((self.ocr_lang, "eng+deu", "eng")):
                for variant in variants:
                    try:
                        data = pytesseract.image_to_data(
                            variant, lang=lang, output_type=pytesseract.Output.DICT)
                    except Exception:
                        continue
                    words = [(str(word).strip(), float(conf)) for word, conf in
                             zip(data["text"], data["conf"]) if str(word).strip() and float(conf) >= 30]
                    text = " ".join(word for word, _ in words)
                    score = sum(conf for _, conf in words)
                    if score > best_score:
                        best_text, best_score = text, score
            return best_text.strip() if len(best_text.strip()) >= 3 else ""
        except Exception as e:
            print(f"Error processing image with OCR: {e}")
            return ""

    def generate_response(self, text_input, lang, image_text=""):
        system_prompt = (
            "You are a helpful English and German tutor. "
            "Explain grammar kindly in Vietnamese. Never score pronunciation from a transcript; "
            "a separate audio pronunciation assessor handles that task. "
            "Always encourage the user to practice more. "
        )
        full_input = text_input
        if image_text:
            system_prompt += (
                "The input is OCR text from an image, not audio. Never claim that the machine "
                "misheard a word or inferred a pronunciation. If OCR is unclear, say so."
            )
            analysis_request = self.analysis_prompt_template.format(text=image_text)
            full_input = analysis_request + (f"\n\nUser question: {text_input}" if text_input else "")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_input},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=512)
        response_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        response = self.tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
        if image_text:
            # Older adapters were trained on synthetic STT corrections. Do not
            # present their auditory claims as evidence about an uploaded image.
            response = re.sub(r"\s*\(Máy nghe nhầm[^)]*\)", "", response, flags=re.I)
            response = re.sub(r"(?:^|\n)\s*Máy nghe nhầm[^\n]*", "", response, flags=re.I).strip()
            if not response:
                response = "Mình chưa đọc được nội dung ảnh đủ rõ để sửa chính xác. Bạn vui lòng chụp lại ảnh rõ hơn nhé."
        return response

    async def speak(self, text, output_path="response.wav", voice="", ref_audio=""):
        loop = asyncio.get_event_loop()

        def _run():
            spoken = vieneu_tts.synthesize(
                text,
                voice=voice or self.default_voice,
                lang="vi",
                ref_audio=ref_audio,
            )
            if spoken.get("error"):
                raise RuntimeError(spoken["error"])
            raw = vieneu_tts.decode_audio_b64(spoken["audio_base64"])
            with open(output_path, "wb") as f:
                f.write(raw)
            return spoken

        spoken = await loop.run_in_executor(None, _run)
        print(
            f"Audio saved to {output_path} voice={spoken.get('voice')} "
            f"model={spoken.get('model')} cache={self.tts_local_dir or 'hub'}"
        )


def ensure_tts_only() -> str:
    """Pod / CI helper: pull VieNeu onto the volume without loading Whisper/LLM."""
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    voice = cfg.get("voice") or {}
    repo = str(voice.get("tts_model") or vieneu_tts.MODEL_ID)
    cache = str(
        voice.get("cache_dir")
        or os.environ.get("VIENEU_MODEL_DIR")
        or "/runpod-volume/vieneu-tts-v3-turbo"
    ).strip()
    if cache:
        os.environ["VIENEU_MODEL_DIR"] = cache
        os.makedirs(cache, exist_ok=True)
    path = vieneu_tts.ensure_model(repo_id=repo, download=True, extra_candidates=[cache])
    print(f"[voice_assistant] ensure-tts done → {path}")
    return path


def ensure_stt_only() -> str:
    """Pod / CI helper: pull vinai/PhoWhisper-large onto the volume without LLM."""
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    voice = cfg.get("voice") or {}
    repo = str(voice.get("stt_model") or phowhisper.MODEL_ID)
    cache = str(
        voice.get("stt_cache_dir")
        or os.environ.get("PHOWHISPER_MODEL_DIR")
        or "/runpod-volume/phowhisper-large"
    ).strip()
    if cache:
        os.environ["PHOWHISPER_MODEL_DIR"] = cache
        os.makedirs(cache, exist_ok=True)
    path = phowhisper.ensure_model(repo_id=repo, download=True, extra_candidates=[cache])
    print(f"[voice_assistant] ensure-stt done → {path}")
    return path


async def main():
    tutor = VoiceTutor()
    audio_input = "user_speech.wav"
    image_input = "grammar_exercise.png"
    user_text = ""
    user_lang = "en"

    if os.path.exists(audio_input):
        print("Transcribing audio...")
        user_text, user_lang = tutor.transcribe(audio_input, language="auto")
        print(f"User said ({user_lang}): {user_text}")

    image_text_content = ""
    if os.path.exists(image_input) and tutor.ocr_enabled:
        print("Processing image with OCR...")
        image_text_content = tutor.process_image(image_input)

    if os.path.exists(image_input) and not image_text_content and not user_text:
        print("Không đọc được chữ trong ảnh. Bạn vui lòng chụp lại ảnh rõ và đủ sáng.")
    elif user_text or image_text_content:
        print("Generating response...")
        response = tutor.generate_response(user_text, user_lang, image_text_content)
        print(f"Assistant: {response}")
        await tutor.speak(response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Denglish voice tutor / VieNeu + PhoWhisper volume bootstrap")
    parser.add_argument(
        "--ensure-tts",
        action="store_true",
        help="Download pnnbao-ump/VieNeu-TTS-v3-Turbo onto /runpod-volume and exit",
    )
    parser.add_argument(
        "--ensure-stt",
        action="store_true",
        help="Download vinai/PhoWhisper-large onto /runpod-volume and exit",
    )
    parser.add_argument(
        "--ensure-models",
        action="store_true",
        help="Download VieNeu TTS and PhoWhisper STT onto /runpod-volume and exit",
    )
    args = parser.parse_args()
    if args.ensure_models or args.ensure_tts:
        ensure_tts_only()
    if args.ensure_models or args.ensure_stt:
        ensure_stt_only()
    if args.ensure_models or args.ensure_tts or args.ensure_stt:
        sys.exit(0)
    asyncio.run(main())
