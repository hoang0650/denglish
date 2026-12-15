"""Train separate Denglish or hotel-agent LoRA adapters on reviewed data."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = {
    "denglish": {"base": "unsloth/llama-3-8b-Instruct", "hub": "phgrouptechs/Denglish-8B-Instruct"},
    "hotel-agent": {"base": "Qwen/Qwen3-8B", "hub": "phgrouptechs/hotel-agent"},
}


def train(project, base_model=None, dataset_path=None, output_dir=None, max_steps=-1,
          demo=False, legacy_llama=False):
    if project == "denglish" and not legacy_llama:
        raise ValueError("Denglish now trains with VIESI: run train_viesi.py --stage pretrain, "
                         "then --stage sft. Use --legacy-llama only to reproduce the old adapter.")
    # Transformers 5 may fetch executable Hub kernels while loading Qwen.
    # Training must work with the built-in PyTorch implementation instead.
    os.environ["USE_HUB_KERNELS"] = "0"
    profile = PROFILES[project]
    suffix = "-demo" if demo else ""
    source = Path(dataset_path) if dataset_path else ROOT / "processed_dataset" / (project + suffix)
    target = Path(output_dir) if output_dir else ROOT / "outputs" / (project + suffix)
    if not source.is_dir():
        raise FileNotFoundError(f"Prepare {project} data first: {source}")
    import torch
    from datasets import load_from_disk
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for QLoRA training")
    data = load_from_disk(str(source))
    if "train" not in data or "eval" not in data or len(data["train"]) < 100 or len(data["eval"]) < 10:
        raise ValueError("Need at least 100 reviewed train and 10 eval examples before training")
    demo_rows = [
        "DEMO/SANDBOX" in row["prompt"][0]["content"]
        for split in ("train", "eval") for row in data[split]
    ]
    if any(demo_rows) and not demo:
        raise ValueError("Synthetic conversations require --demo; production training is blocked")
    if demo and not all(demo_rows):
        raise ValueError("--demo requires a dataset containing only DEMO/SANDBOX conversations")
    model_id = base_model or profile["base"]
    if "bnb-4bit" in model_id.lower():
        raise ValueError(
            "Use a full-precision base checkpoint for training; the current "
            "Transformers loader can mistake saved 4-bit tensors for mismatched "
            "weights. This script quantizes the base to 4-bit while loading."
        )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if project == "hotel-agent":
        if "tools" not in data["train"].column_names:
            raise ValueError("Rebuild hotel-agent data with data_preparation1.py to include tool schemas")
        sample = data["train"][0]
        try:
            rendered = tokenizer.apply_chat_template(
                sample["prompt"] + sample["completion"],
                tools=sample["tools"], tokenize=False,
            )
        except Exception as exc:
            raise ValueError("Base model chat template cannot render hotel-agent tool calls") from exc
        if not rendered or "_fetch_available_rooms" not in rendered:
            raise ValueError("Base model chat template did not include hotel-agent tools")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto", quantization_config=quantization,
        use_kernels=False)
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM", target_modules="all-linear")
    args = SFTConfig(
        output_dir=str(target), per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1e-4,
        num_train_epochs=2, max_steps=max_steps,
        max_length=2048, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        completion_only_loss=True, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=2,
        logging_steps=10, report_to="none", push_to_hub=False)
    trainer = SFTTrainer(model=model, args=args, train_dataset=data["train"],
                         eval_dataset=data["eval"], peft_config=lora,
                         processing_class=tokenizer)
    trainer.train()
    trainer.save_model(str(target))
    tokenizer.save_pretrained(str(target))
    manifest = {
        "project": project, "base_model": model_id,
        "hub_target": None if demo else profile["hub"], "demo_only": demo,
        "train_examples": len(data["train"]), "eval_examples": len(data["eval"]),
        "adapter_only": True,
    }
    if project == "hotel-agent":
        manifest.update({
            "hotel_agent_inputs": ["text", "reviewed_image_ocr", "reviewed_audio_transcript"],
            "hotel_agent_tool_schemas": True,
            "audio_generation_in_model": False,
        })
    (target / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {project} adapter to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=PROFILES, required=True)
    parser.add_argument("--base-model")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override two epochs; -1 keeps epoch schedule")
    parser.add_argument("--demo", action="store_true", help="Isolate a sandbox adapter and forbid upload to the production target")
    parser.add_argument("--legacy-llama", action="store_true",
                        help="Explicitly reproduce the old Denglish Llama LoRA; not the VIESI model")
    options = parser.parse_args()
    train(options.project, options.base_model, options.dataset_path,
          options.output_dir, options.max_steps, options.demo, options.legacy_llama)
