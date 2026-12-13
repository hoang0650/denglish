"""Model cards derived from the exact adapter/build manifests, without inferred results."""

import json
from pathlib import Path


def _base(folder: Path, manifest: dict) -> str:
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    return str(manifest.get("base_model") or config.get("base_model_name_or_path") or "unknown")


def adapter_card(project: str, manifest: dict, folder: Path, *, demo: bool) -> str:
    base = _base(folder, manifest)
    train = manifest.get("train_examples", "not recorded")
    evaluation = manifest.get("eval_examples", "not recorded")
    if demo:
        return f"""---
language: [vi, en]
pipeline_tag: text-generation
library_name: peft
base_model: {base}
license: apache-2.0
tags: [lora, hotel-agent, demo, sandbox, synthetic-data]
---

# Hotel agent — DEMO/SANDBOX LoRA adapter

**This model was trained only on synthetic conversations. It is a private pipeline demo, not the production hotel-agent or a validated booking assistant.**

- Base model: `{base}`. Artifact: LoRA adapter; load the base separately.
- Training split: {train} synthetic conversations; evaluation split: {evaluation} synthetic conversations. These counts and training loss do not establish real-world accuracy.
- Inputs: text, or text produced by separate reviewed OCR/STT components. This adapter does not directly see images or hear audio and does not synthesize speech.
- Tools: the model can propose tool calls. The application must authenticate the hotel/customer, validate parameters, execute tools and return results before the model answers. It has no direct booking, payment or messaging access.
- Do not treat generated availability, prices, reservations, identity checks, payments or customer messages as real. Human review and integration tests are required before any customer use.

See `training_manifest.json` for the recorded training configuration. No private customer conversations are included in this upload.
"""
    if project == "denglish":
        return f"""---
language: [vi, en, de]
pipeline_tag: text-generation
library_name: peft
base_model: {base}
license: llama3
tags: [lora, language-tutor, text-generation]
---

# Denglish — language tutor LoRA adapter

This repository contains an adapter trained for Vietnamese explanations of English and German learning tasks. It is **not** a standalone 8B checkpoint: load `{base}` and then apply this LoRA with PEFT. Base model access and the [Meta Llama 3 license](https://llama.meta.com/llama3/license/) apply.

## Scope and limits

The adapter accepts text. Image OCR, speech recognition, speech synthesis and pronunciation scoring require separate components; this adapter itself cannot see, hear, speak or measure pronunciation. Generated corrections and scores need review, particularly for handwriting, accents and high-stakes assessment. Training split: {train}; evaluation split: {evaluation}. These split sizes are not a quality benchmark.

## Load

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "{base}"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, device_map="auto")
model = PeftModel.from_pretrained(base, "phgrouptechs/Denglish-8B-Instruct")
```

Use the base tokenizer chat template. See `training_manifest.json` for the artifact's recorded base and splits. The associated GGUF build, if published, is a separate artifact.
"""
    raise ValueError(f"No reviewed public adapter card for {project}")


def gguf_card(manifest: dict, repo_id: str) -> str:
    project = manifest["project"]
    demo = manifest.get("demo_only") is True
    if demo and project != "hotel-agent":
        raise ValueError("Unexpected demo GGUF project")
    base = manifest["merge_base"]
    license_id = "apache-2.0" if project == "hotel-agent" else "llama3"
    title = "Hotel agent DEMO/SANDBOX" if demo else "Denglish language tutor"
    limitation = ("Synthetic hotel conversations only; no real booking or customer validation. "
                  "Keep this repo private and never use generated prices or availability without authenticated tools."
                  if demo else "Text tutor only. OCR, STT, TTS and pronunciation scoring need separate components.")
    return f"""---
language: [{"vi, en" if demo else "vi, en, de"}]
pipeline_tag: text-generation
library_name: gguf
base_model: {base}
license: {license_id}
tags: [gguf, cpu{', demo, sandbox, synthetic-data' if demo else ', language-tutor'}]
---

# {title} — GGUF

Quantized CPU build of a LoRA adapter merged into `{base}`. Source adapter: `{manifest.get('adapter_repo', 'local reviewed artifact')}`. Quantization: `{manifest['quantization']}`. File: `{manifest['gguf_file']}`. SHA-256: `{manifest['sha256']}`. A local CPU smoke test is recorded as `{manifest['cpu_smoke_test']}`; this is not an accuracy evaluation.

{limitation}

```bash
llama-cli -m {manifest['gguf_file']} -cnv -ngl 0
```

The model outputs text. External OCR, speech and validated tool execution remain separate. Follow the base model's license and usage conditions. Repository: `{repo_id}`.
"""
