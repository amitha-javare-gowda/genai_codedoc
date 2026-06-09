"""
Download and preprocess CodeSearchNet from HuggingFace for Pass 1 fine-tuning.
Produces JSONL files with (code, docstring) pairs formatted as instruction prompts.
"""

import json
import os
from pathlib import Path

from datasets import load_dataset
from loguru import logger
from tqdm import tqdm

LANGUAGES = ["python", "java", "javascript", "go", "ruby", "php"]

PASS1_PROMPT_TEMPLATE = """\
### Instruction:
Generate a comprehensive docstring for the following {language} function.
Include: purpose, parameters with types, return value, and any raised exceptions.

### Code:
```{language}
{code}
```

### Docstring:
{docstring}"""


def format_example(example: dict, language: str) -> dict | None:
    code = example.get("whole_func_string", "").strip()
    docstring = example.get("func_documentation_string", "").strip()
    if not code or not docstring or len(code) > 3000:
        return None
    return {
        "text": PASS1_PROMPT_TEMPLATE.format(
            language=language, code=code, docstring=docstring
        ),
        "language": language,
        "code": code,
        "docstring": docstring,
    }


def download_language(language: str, out_dir: Path, max_samples: int = 50_000):
    logger.info(f"Downloading CodeSearchNet [{language}] ...")
    ds = load_dataset("code-search-net/code_search_net", language, trust_remote_code=True)

    for split in ["train", "validation", "test"]:
        if split not in ds:
            continue
        out_path = out_dir / f"{language}_{split}.jsonl"
        count = 0
        with out_path.open("w") as f:
            for ex in tqdm(ds[split], desc=f"{language}/{split}"):
                formatted = format_example(ex, language)
                if formatted is None:
                    continue
                f.write(json.dumps(formatted) + "\n")
                count += 1
                if count >= max_samples and split == "train":
                    break
        logger.info(f"  Wrote {count} examples -> {out_path}")


def merge_splits(out_dir: Path, languages: list[str]):
    for split in ["train", "validation", "test"]:
        merged_path = out_dir / f"all_{split}.jsonl"
        total = 0
        with merged_path.open("w") as out:
            for lang in languages:
                src = out_dir / f"{lang}_{split}.jsonl"
                if not src.exists():
                    continue
                for line in src.open():
                    out.write(line)
                    total += 1
        logger.info(f"Merged {total} {split} examples -> {merged_path}")


def main():
    out_dir = Path("data/codesearchnet")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_langs = os.environ.get("CSN_LANGUAGES", "python").split(",")
    max_samples = int(os.environ.get("CSN_MAX_SAMPLES", "50000"))

    for lang in target_langs:
        if lang not in LANGUAGES:
            logger.warning(f"Unknown language {lang}, skipping")
            continue
        download_language(lang, out_dir, max_samples=max_samples)

    merge_splits(out_dir, target_langs)
    logger.info("Done. Run training/finetune_pass1.py next.")


if __name__ == "__main__":
    main()
