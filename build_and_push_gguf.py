"""Merge a Denglish/hotel-agent LoRA and build a CPU GGUF locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from train import PROFILES, ROOT

NAMES = {"denglish": "Denglish-8B-Instruct", "hotel-agent": "hotel-agent-8B"}
QUANTS = ("Q4_K_M", "Q5_K_M", "Q8_0")


def full_precision_base(training_base: str) -> str:
    """Use the same upstream weights without the bitsandbytes wrapper."""
    if not training_base or any(tag in training_base.lower() for tag in ("gptq", "awq", "gguf")):
        raise ValueError(f"Unsupported quantized base for LoRA merge: {training_base}")
    if training_base.lower().endswith("-bnb-4bit"):
        return training_base[:-len("-bnb-4bit")]
    return training_base


def inspect_adapter(folder: Path, project: str) -> dict:
    config_file = folder / "adapter_config.json"
    if not config_file.is_file() or not any((folder / name).is_file() for name in
                                             ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"Expected a complete LoRA adapter at {folder}")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if str(config.get("peft_type", "")).upper() != "LORA":
        raise ValueError("Only LoRA adapters can be merged by this script")
    manifest_file = folder / "training_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
    if manifest and (manifest.get("project") != project or manifest.get("adapter_only") is False):
        raise ValueError("Training manifest does not match requested project/adapter")
    adapter_base = str(config.get("base_model_name_or_path") or "")
    training_base = str(manifest.get("base_model") or adapter_base)
    if adapter_base and full_precision_base(adapter_base).lower() != full_precision_base(training_base).lower():
        raise ValueError("Adapter config and training manifest disagree on the base model")
    if not training_base:
        raise ValueError("Adapter does not record its training base model")
    return {"training_base": training_base, "merge_base": full_precision_base(training_base),
            "demo_only": manifest.get("demo_only") is True}


def resolve_adapter(project: str, override: str | None, *, dry_run: bool) -> Path:
    local = Path(override) if override else ROOT / "outputs" / project
    if local.is_dir():
        return local.resolve()
    if override and ("/" not in override or Path(override).is_absolute()):
        raise FileNotFoundError(f"Adapter folder missing: {override}")
    repo = override or PROFILES[project]["hub"]
    if dry_run:
        raise FileNotFoundError(f"Adapter not cached at {local}; download {repo} first or pass --adapter-dir")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=repo, token=os.environ.get("HF_TOKEN"),
        allow_patterns=["adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                        "training_manifest.json", "tokenizer*", "special_tokens_map.json",
                        "generation_config.json"],
    ))


def llama_tools(folder: Path) -> tuple[Path, Path, Path]:
    converter = folder / "convert_hf_to_gguf.py"
    quantizers = [folder / "build/bin/llama-quantize", folder / "build/bin/llama-quantize.exe",
                  folder / "build/bin/Release/llama-quantize.exe", folder / "build/Release/llama-quantize.exe"]
    clients = [folder / "build/bin/llama-cli", folder / "build/bin/llama-cli.exe",
               folder / "build/bin/Release/llama-cli.exe", folder / "build/Release/llama-cli.exe"]
    quantizer = next((path for path in quantizers if path.is_file()), None)
    client = next((path for path in clients if path.is_file()), None)
    if not converter.is_file() or quantizer is None or client is None:
        raise FileNotFoundError("llama.cpp needs convert_hf_to_gguf.py, llama-quantize and llama-cli; build it first")
    return converter, quantizer, client


def assert_gguf(path: Path) -> None:
    if not path.is_file() or path.stat().st_size < 1024:
        raise RuntimeError(f"GGUF file missing or too small: {path}")
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise RuntimeError(f"Invalid GGUF header: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_converter_tokenizer(merged_dir: Path) -> None:
    """Keep the tokenizer.json while using a class understood by llama.cpp's venv.

    Transformers 5 serializes fast tokenizers as TokenizersBackend. The
    converter's supported Transformers 4 release cannot import that class.
    PreTrainedTokenizerFast reads the same BPE tokenizer.json without adding
    LlamaTokenizerFast's default special tokens beyond the model vocabulary.
    """
    config_path = merged_dir / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    changed = False
    if config.get("tokenizer_class") == "TokenizersBackend":
        if not (merged_dir / "tokenizer.json").is_file():
            raise FileNotFoundError("Fast tokenizer.json is required for GGUF conversion")
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
        changed = True
    # Transformers 5 writes Qwen's extra_special_tokens as a list, whereas
    # llama.cpp's supported Transformers 4 tokenizer expects a mapping.
    # The tokens remain in tokenizer.json and are still exported to GGUF.
    if isinstance(config.get("extra_special_tokens"), list):
        if not (merged_dir / "tokenizer.json").is_file():
            raise FileNotFoundError("tokenizer.json is required for GGUF conversion")
        config["extra_special_tokens"] = {}
        changed = True
    if changed:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def build(project: str, adapter: str | None, llama_cpp: Path, output_root: Path,
          quant: str, *, dry_run: bool = False, resume: bool = False) -> Path:
    folder = resolve_adapter(project, adapter, dry_run=dry_run)
    adapter_info = inspect_adapter(folder, project)
    converter, quantizer, client = llama_tools(llama_cpp)
    target = output_root / ("hotel-agent-demo" if adapter_info["demo_only"] else project)
    merged_dir = target / "merged-hf"
    name = NAMES[project] + ("-DEMO" if adapter_info["demo_only"] else "")
    f16_file = target / f"{name}-F16.gguf"
    gguf_file = target / f"{name}-{quant}.gguf"
    if target.exists() and any(target.iterdir()) and not resume:
        raise FileExistsError(f"Output is not empty; choose a new --output-root: {target}")
    print(f"{project}: {folder} + {adapter_info['merge_base']} -> {gguf_file}")
    if dry_run:
        return gguf_file

    target.mkdir(parents=True, exist_ok=True)
    if resume:
        required = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json")
        if not all((merged_dir / name).is_file() for name in required):
            raise FileNotFoundError("Cannot resume without a complete merged Hugging Face model")
        merged_config = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
        expected_type = "llama" if project == "denglish" else "qwen3"
        if merged_config.get("model_type") != expected_type:
            raise ValueError("Merged model architecture differs from the requested project")
    else:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        os.environ["USE_HUB_KERNELS"] = "0"
        base = AutoModelForCausalLM.from_pretrained(
            adapter_info["merge_base"], dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else "cpu",
            low_cpu_mem_usage=True, token=os.environ.get("HF_TOKEN"), use_kernels=False,
        )
        peft_model = PeftModel.from_pretrained(base, str(folder))
        merged = peft_model.merge_and_unload(safe_merge=True)
        merged.eval()
        merged.config.use_cache = True
        merged.save_pretrained(merged_dir, safe_serialization=True, max_shard_size="4GB")
        tokenizer_source = folder if (folder / "tokenizer_config.json").is_file() else adapter_info["merge_base"]
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, token=os.environ.get("HF_TOKEN"))
        tokenizer.save_pretrained(merged_dir)
        del merged, peft_model, base
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    normalize_converter_tokenizer(merged_dir)

    converter_python = os.environ.get("GGUF_CONVERTER_PYTHON") or sys.executable
    if not (resume and f16_file.is_file()):
        subprocess.run([converter_python, str(converter), str(merged_dir),
                        "--outfile", str(f16_file), "--outtype", "f16"], check=True)
    assert_gguf(f16_file)
    if not (resume and gguf_file.is_file()):
        subprocess.run([str(quantizer), str(f16_file), str(gguf_file), quant], check=True)
    assert_gguf(gguf_file)
    prompt = "Xin chào, tôi muốn luyện tiếng Anh." if project == "denglish" else "Tôi muốn hỏi phòng cho hai người."
    subprocess.run([str(client), "-m", str(gguf_file), "-p", prompt,
                    "-n", "16", "-ngl", "0", "-t", "4", "-st"],
                   stdin=subprocess.DEVNULL, check=True, timeout=600)
    (target / "gguf_build_manifest.json").write_text(json.dumps({
        "project": project, "adapter": str(folder), "training_base": adapter_info["training_base"],
        "merge_base": adapter_info["merge_base"], "quantization": quant,
        "demo_only": adapter_info["demo_only"],
        "gguf_file": gguf_file.name, "sha256": sha256(gguf_file),
        "cpu_smoke_test": "passed", "cpu_smoke_provenance": "build-time llama-cli single-turn CPU run",
        "llama_cpp": str(llama_cpp.resolve()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CPU GGUF ready: {gguf_file}")
    return gguf_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=[*PROFILES, "all"], required=True)
    parser.add_argument("--adapter-dir", help="Local adapter path or Hugging Face repo; only for one project")
    parser.add_argument("--llama-cpp-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "gguf")
    parser.add_argument("--quant", choices=QUANTS, default="Q4_K_M")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print build paths only")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted build from an existing merged model")
    args = parser.parse_args()
    if args.project == "all" and args.adapter_dir:
        parser.error("--adapter-dir requires a single --project")
    projects = PROFILES if args.project == "all" else [args.project]
    for project_name in projects:
        build(project_name, args.adapter_dir, args.llama_cpp_dir, args.output_root,
              args.quant, dry_run=args.dry_run, resume=args.resume)
