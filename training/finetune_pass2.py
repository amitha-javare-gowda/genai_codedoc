"""
Pass 2: Continue fine-tuning from Pass 1 checkpoint on GitHub repo/README pairs
for onboarding guide generation.
Run:  python training/finetune_pass2.py [--config configs/config.yaml]
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from loguru import logger
from peft import PeftModel, prepare_model_for_kbit_training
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


def load_pass2_model(cfg: dict, pass1_checkpoint: str):
    model_id = cfg["model"]["base_model"]
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(pass1_checkpoint, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # No device_map — bitsandbytes handles placement
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, pass1_checkpoint, is_trainable=True)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--pass1_checkpoint",
        default="checkpoints/pass1/final",
        help="Path to the Pass 1 LoRA adapter directory",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["training"]["pass2"]
    max_length = cfg["model"]["max_length"]

    data_dir = Path("data/github_repos")
    if not (data_dir / "train.jsonl").exists():
        logger.error("Run data/prepare_github_repos.py first.")
        sys.exit(1)

    with mlops_run("pass2-onboarding-finetune", params={**tcfg, **cfg["lora"]}, tags={"pass": "2"}):
        model, tokenizer = load_pass2_model(cfg, args.pass1_checkpoint)

        ds = load_dataset(
            "json",
            data_files={
                "train": str(data_dir / "train.jsonl"),
                "validation": str(data_dir / "validation.jsonl"),
            },
        )
        tokenized = ds.map(
            lambda ex: tokenize_fn(ex, tokenizer, max_length),
            remove_columns=ds["train"].column_names,
            batched=False,
            num_proc=2,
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
            report_to="none",
            run_name="pass2-onboarding",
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

        trainer.train()
        trainer.save_model(str(output_dir / "final"))
        tokenizer.save_pretrained(str(output_dir / "final"))
        logger.info(f"Pass 2 complete. Model saved to {output_dir}/final")


if __name__ == "__main__":
    main()
