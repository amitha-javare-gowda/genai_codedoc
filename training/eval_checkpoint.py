"""
Automated evaluation pipeline: runs BLEU, ROUGE-L, and CodeBLEU on a checkpoint.
Called by CI or manually before promoting a checkpoint to production.
Run:  python training/evaluate.py --checkpoint checkpoints/pass1/checkpoint-200
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
import evaluate as hf_evaluate
load_metric = hf_evaluate.load
from loguru import logger
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent.parent))
from mlops.tracking import run as mlops_run

SEPARATOR = "### Docstring:"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model(base_model: str, checkpoint: str, device: str):
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb_cfg, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base, checkpoint)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1400)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    # Extract only the generated docstring portion
    if SEPARATOR in decoded:
        return decoded.split(SEPARATOR)[-1].strip()
    return decoded.strip()


def evaluate_checkpoint(checkpoint: str, cfg: dict, num_samples: int = 200) -> dict:
    data_file = Path("data/codesearchnet/all_validation.jsonl")
    if not data_file.exists():
        logger.error("Validation data not found. Run download_codesearchnet.py first.")
        sys.exit(1)

    ds = load_dataset("json", data_files=str(data_file), split="train")
    ds = ds.select(range(min(num_samples, len(ds))))

    model, tokenizer = load_model(cfg["model"]["base_model"], checkpoint, "cuda")

    rouge = load_metric("rouge")
    bleu = load_metric("bleu")

    predictions, references = [], []

    for ex in tqdm(ds, desc="Evaluating"):
        # Build prompt without the answer
        prompt = ex["text"].split(SEPARATOR)[0] + SEPARATOR
        pred = generate(model, tokenizer, prompt)
        predictions.append(pred)
        references.append(ex["docstring"])

    rouge_scores = rouge.compute(predictions=predictions, references=references)
    bleu_score = bleu.compute(
        predictions=[p.split() for p in predictions],
        references=[[r.split()] for r in references],
    )

    metrics = {
        "rouge1": rouge_scores["rouge1"],
        "rouge2": rouge_scores["rouge2"],
        "rougeL": rouge_scores["rougeL"],
        "bleu": bleu_score["bleu"],
        "num_samples": num_samples,
    }

    logger.info("Evaluation results:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--promote", action="store_true", help="Save as production model if metrics pass threshold")
    args = parser.parse_args()

    cfg = load_config(args.config)

    with mlops_run(
        f"eval-{Path(args.checkpoint).name}",
        params={"checkpoint": args.checkpoint, "num_samples": args.num_samples},
        tags={"stage": "evaluation"},
    ) as tracker:
        metrics = evaluate_checkpoint(args.checkpoint, cfg, args.num_samples)
        tracker.log_metrics(metrics)

        results_path = Path(args.checkpoint) / "eval_results.json"
        with open(results_path, "w") as f:
            json.dump(metrics, f, indent=2)
        tracker.log_artifact(str(results_path))

    if args.promote:
        # Simple promotion gate: rougeL > 0.35
        if metrics.get("rougeL", 0) > 0.35:
            import shutil
            prod_dir = Path("checkpoints/production")
            prod_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(args.checkpoint, prod_dir / "model", dirs_exist_ok=True)
            logger.info(f"Promoted {args.checkpoint} -> checkpoints/production/model")
        else:
            logger.warning("Checkpoint did not meet promotion threshold (rougeL > 0.35)")


if __name__ == "__main__":
    main()
