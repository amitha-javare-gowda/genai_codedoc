"""
Model inference engine: loads the fine-tuned CodeLlama + LoRA adapter
and exposes generate_docstring() and generate_onboarding() methods.
"""

import re
from pathlib import Path

import torch
import yaml
from loguru import logger
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline

_cfg = yaml.safe_load(open("configs/config.yaml"))

DOCSTRING_PROMPT = """\
### Instruction:
Generate a comprehensive docstring for the following {language} function.
Include: purpose, parameters with types, return value, and any raised exceptions.

### Code:
```{language}
{code}
```

### Docstring:
"""

ONBOARDING_PROMPT = """\
### Instruction:
You are a senior software engineer. Based on the repository structure and key code snippets below,
generate a structured onboarding guide covering:
1. Project overview and purpose
2. Architecture overview (key components and how they interact)
3. Key files and their responsibilities
4. Data flow through the system
5. Setup and getting started steps
6. Common gotchas and important notes

### Repository Summary:
{repo_summary}

### Onboarding Guide:
"""

QA_PROMPT = """\
### Instruction:
You are a developer assistant with access to the following code context.
Answer the developer's question accurately and concisely.
Always cite the specific file and line numbers you used.

### Code Context:
{context}

### Question:
{question}

### Answer:
"""


class CodeDocGenerator:
    def __init__(self, checkpoint: str | None = None):
        self.checkpoint = checkpoint or self._find_checkpoint()
        self._pipe = None

    def _find_checkpoint(self) -> str:
        # Local checkpoints take priority
        candidates = [
            "checkpoints/production/model",
            "checkpoints/pass2/final",
            "checkpoints/pass1/final",
        ]
        for c in candidates:
            if Path(c).exists():
                return c
        # Fall back to HuggingFace hosted fine-tuned model
        hf_model = "gowdaamitha/codedoc-ai"
        logger.info(f"No local checkpoint found, using HuggingFace model: {hf_model}")
        return hf_model

    def _load_pipeline(self):
        if self._pipe is not None:
            return
        logger.info(f"Loading model from {self.checkpoint} ...")
        base_id = _cfg["model"]["base_model"]
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token

        # If checkpoint is a LoRA adapter dir, load on top of base
        if (Path(self.checkpoint) / "adapter_config.json").exists():
            base = AutoModelForCausalLM.from_pretrained(
                base_id, quantization_config=bnb_cfg, device_map="auto", torch_dtype=torch.bfloat16
            )
            model = PeftModel.from_pretrained(base, self.checkpoint)
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.checkpoint, quantization_config=bnb_cfg, device_map="auto", torch_dtype=torch.bfloat16
            )

        model.eval()
        self._pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            do_sample=False,
            temperature=1.0,
            return_full_text=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        logger.info("Model ready.")

    def _generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        self._load_pipeline()
        out = self._pipe(prompt, max_new_tokens=max_new_tokens)
        return out[0]["generated_text"].strip()

    def generate_docstring(self, code: str, language: str = "python") -> dict:
        prompt = DOCSTRING_PROMPT.format(language=language, code=code)
        raw = self._generate(prompt, max_new_tokens=300)
        docstring = self._clean_docstring(raw)
        confidence = self._score_docstring_confidence(code, docstring)
        return {
            "docstring": docstring,
            "confidence": confidence["level"],
            "confidence_score": confidence["score"],
            "confidence_explanation": confidence["explanation"],
        }

    def generate_onboarding(self, repo_summary: str) -> dict:
        # Fast path: if no GPU, generate guide directly from AST summary without model
        import torch
        if not torch.cuda.is_available():
            guide = self._template_onboarding(repo_summary)
            return {"guide": guide}
        prompt = ONBOARDING_PROMPT.format(repo_summary=repo_summary)
        guide = self._generate(prompt, max_new_tokens=800)
        return {"guide": guide}

    def _template_onboarding(self, repo_summary: str) -> str:
        """Fast CPU fallback: generate structured onboarding from AST summary without model."""
        lines = repo_summary.splitlines()
        return f"""# Onboarding Guide
*Generated via AST static analysis (CPU mode — no GPU inference)*

## Project Overview
This codebase was analyzed automatically using static analysis tools.

## Repository Summary
```
{repo_summary[:2000]}
```

## Key Observations
{chr(10).join(f"- {l}" for l in lines[:10] if l.strip())}

## Getting Started
1. Review the directory structure above to understand the project layout
2. Identify the main entry points (functions with no callers)
3. Follow the import graph to understand module dependencies
4. Check undocumented functions — use the **Generate Docstring** tab to document them

## Notes
- Run the app with a GPU to get full AI-generated onboarding guides
- Use the **Q&A** tab to ask specific questions about the codebase
"""

    def answer_question(self, question: str, context: str, citations: list[str]) -> dict:
        prompt = QA_PROMPT.format(context=context, question=question)
        answer = self._generate(prompt, max_new_tokens=400)
        confidence = self._score_qa_confidence(answer, context)
        return {
            "answer": answer,
            "citations": citations,
            "confidence": confidence["level"],
            "confidence_score": confidence["score"],
            "confidence_explanation": confidence["explanation"],
        }

    def _clean_docstring(self, text: str) -> str:
        # Strip any continuation prompt artifacts
        text = re.sub(r"###.*", "", text, flags=re.DOTALL)
        text = text.strip().strip('`"\'')
        return text

    def _score_docstring_confidence(self, code: str, docstring: str) -> dict:
        signals = []
        score = 0.5

        if len(docstring) > 100:
            score += 0.1
            signals.append("docstring is sufficiently detailed")
        if re.search(r"param|arg|:param|Args:", docstring, re.IGNORECASE):
            score += 0.1
            signals.append("parameter documentation present")
        if re.search(r"return|Returns:", docstring, re.IGNORECASE):
            score += 0.1
            signals.append("return value documented")
        if re.search(r"raises?|Raises:|except", docstring, re.IGNORECASE):
            score += 0.05
            signals.append("exceptions documented")

        # Check code complexity
        lines = code.count("\n")
        if lines > 50:
            score -= 0.1
            signals.append("long function — review recommended")
        if "# TODO" in code or "# FIXME" in code:
            score -= 0.1
            signals.append("TODO/FIXME markers in code")

        score = max(0.0, min(1.0, score))
        high = _cfg["confidence"]["high_threshold"]
        med = _cfg["confidence"]["medium_threshold"]
        level = "High" if score >= high else "Medium" if score >= med else "Low"

        return {
            "score": round(score, 2),
            "level": level,
            "explanation": "; ".join(signals) or "minimal signals available",
        }

    def _score_qa_confidence(self, answer: str, context: str) -> dict:
        signals = []
        score = 0.5

        # Check if answer references specific line numbers or file names
        if re.search(r"\w+\.py:\d+|line \d+|L\d+", answer):
            score += 0.2
            signals.append("answer cites specific file/line references")
        if len(answer) > 80:
            score += 0.1
            signals.append("answer is substantive")
        if "I don't know" in answer or "cannot" in answer.lower() or "unclear" in answer.lower():
            score -= 0.2
            signals.append("model expressed uncertainty")
        if len(context) > 500:
            score += 0.1
            signals.append("rich context provided")

        score = max(0.0, min(1.0, score))
        high = _cfg["confidence"]["high_threshold"]
        med = _cfg["confidence"]["medium_threshold"]
        level = "High" if score >= high else "Medium" if score >= med else "Low"

        return {
            "score": round(score, 2),
            "level": level,
            "explanation": "; ".join(signals) or "limited signals",
        }
