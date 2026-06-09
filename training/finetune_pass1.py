"""
Pass 1: Fine-tune CodeLlama-7B with LoRA on CodeSearchNet for docstring generation.
Run:  python training/finetune_pass1.py [--config configs/config.yaml]
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from loguru import logger
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from mlops.tracking import run as mlops_run


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model_and_tokenizer(cfg: dict):
    model_id = cfg["model"]["base_model"]
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Do NOT pass device_map with 4-bit quantization — bitsandbytes handles placement
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["lora_dropout"],
        bias=lora_cfg["bias"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model, tokenizer


def tokenize_fn(example, tokenizer, max_length):
    result = tokenizer(
        example["text"],
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    result["labels"] = result["input_ids"].copy()
    return result


def load_data(cfg: dict):
    data_dir = Path("data/codesearchnet")
    if not (data_dir / "all_train.jsonl").exists():
        logger.error("Run data/download_codesearchnet.py first.")
        sys.exit(1)

    ds = load_dataset(
        "json",
        data_files={
            "train": str(data_dir / "all_train.jsonl"),
            "validation": str(data_dir / "all_validation.jsonl"),
        },
    )
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume_from", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["training"]["pass1"]
    max_length = cfg["model"]["max_length"]

    with mlops_run("pass1-docstring-finetune", params={**tcfg, **cfg["lora"]}, tags={"pass": "1"}):
        model, tokenizer = build_model_and_tokenizer(cfg)

        ds = load_data(cfg)
        tokenized = ds.map(
            lambda ex: tokenize_fn(ex, tokenizer, max_length),
            remove_columns=ds["train"].column_names,
            batched=False,
            num_proc=4,
        )

        output_dir = Path(tcfg["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=tcfg["num_train_epochs"],
            per_device_train_batch_size=tcfg["per_device_train_batch_size"],
            gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
            learning_rate=tcfg["learning_rate"],
            warmup_ratio=tcfg["warmup_ratio"],
            lr_scheduler_type=tcfg["lr_scheduler_type"],
            logging_steps=tcfg["logging_steps"],
            eval_strategy="steps",
            eval_steps=tcfg["eval_steps"],
            save_steps=tcfg["save_steps"],
            save_total_limit=3,
            load_best_model_at_end=True,
            bf16=tcfg["bf16"],
            max_grad_norm=tcfg["max_grad_norm"],
            group_by_length=tcfg["group_by_length"],
            report_to="none",
            run_name="pass1-docstring",
            dataloader_num_workers=2,
            remove_unused_columns=False,
            gradient_checkpointing=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized["validation"],
            data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
        )

        trainer.train(resume_from_checkpoint=args.resume_from)
        trainer.save_model(str(output_dir / "final"))
        tokenizer.save_pretrained(str(output_dir / "final"))
        logger.info(f"Pass 1 complete. Model saved to {output_dir}/final")


if __name__ == "__main__":
    main()
