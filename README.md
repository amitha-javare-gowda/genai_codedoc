# CodeDoc AI

**Fine-Tuned CodeLlama for Codebase Documentation, Onboarding Guide Generation, and RAG-Powered Developer Q&A**

CodeDoc AI automates software documentation using a fine-tuned CodeLlama 7B model with LoRA, combined with a retrieval-augmented generation (RAG) pipeline that grounds every answer in the user's actual codebase.

---

## Features

- **Docstring Generation** — generates comprehensive docstrings for any function across Python, JavaScript, Java, Go, Ruby, and PHP
- **Onboarding Guide Generation** — produces structured onboarding documents from a codebase covering architecture, key files, data flow, and setup steps
- **RAG-Powered Q&A** — ask free-form questions about your codebase and get answers grounded in retrieved code with file and line citations
- **Code Graph Explorer** — AST-based static analysis showing call graphs, class hierarchies, and undocumented functions with inferred intent
- **Confidence Scoring** — every output includes a High/Medium/Low confidence score with a plain-English explanation

---

## Evaluation Results (Pass 1 — checkpoint-4600)

| Metric | Score |
|---|---|
| ROUGE-1 | 0.5357 |
| ROUGE-2 | 0.5211 |
| ROUGE-L | 0.5328 |
| BLEU | 0.3556 |

---

## Project Structure

```
codedoc-ai/
├── app/
│   ├── backend/
│   │   ├── main.py          # FastAPI backend
│   │   └── generator.py     # Model inference + confidence scoring
│   └── frontend/
│       └── streamlit_app.py # Streamlit web UI
├── ast_analysis/
│   └── analyzer.py          # AST call graph + intent inference
├── rag/
│   ├── chunker.py           # Hierarchical code chunker
│   ├── embedder.py          # CodeBERT embeddings + FAISS/ChromaDB
│   ├── reranker.py          # BGE cross-encoder reranker
│   └── retriever.py         # RAG orchestration
├── training/
│   ├── finetune_pass1.py    # Pass 1: docstring generation
│   ├── finetune_pass2.py    # Pass 2: onboarding guide generation
│   └── eval_checkpoint.py  # BLEU/ROUGE evaluation pipeline
├── data/
│   ├── download_codesearchnet.py  # Download Pass 1 training data
│   └── prepare_github_repos.py   # Prepare Pass 2 training data
├── mlops/
│   └── tracking.py          # W&B + MLflow unified tracker
├── configs/
│   └── config.yaml          # All hyperparameters and settings
└── scripts/
    ├── start_app.sh         # Launch backend + frontend
    ├── run_pipeline.sh      # SLURM training job
    └── run_eval.sh          # SLURM evaluation job
```

---

## Launching the App

### Prerequisites

```bash
# Clone the repository
git clone https://github.com/xas1117/codedoc-ai.git
cd codedoc-ai

# Create and activate conda environment
conda create -n codedoc python=3.11 -y
conda activate codedoc

# Install dependencies
pip install -r requirements.txt
```

### Start the App

```bash
bash scripts/start_app.sh
```

This launches:
- **Backend (FastAPI):** http://localhost:8000
- **Frontend (Streamlit):** http://localhost:8501
- **API Docs:** http://localhost:8000/docs

Or start manually in two separate terminals:

```bash
# Terminal 1 — Backend
cd codedoc-ai
PYTHONPATH=. python -m uvicorn app.backend.main:app --host 0.0.0.0 --port 8000 --reload --timeout-keep-alive 600

# Terminal 2 — Frontend
cd codedoc-ai
streamlit run app/frontend/streamlit_app.py --server.port 8501
```

---

## Using the App

### 1. Load a Codebase
In the sidebar, choose one of:
- **ZIP Upload** — upload a `.zip` of any codebase
- **GitHub URL** — paste a GitHub repo URL (e.g. `https://github.com/user/repo`)

Click **Index Codebase** / **Clone & Index**. The vector store will be built automatically.

### 2. Q&A Tab
Ask any question about the loaded codebase in plain English:
> *"Where is user authentication handled?"*
> *"What does the DataLoader class do?"*

Answers include file and line citations.

### 3. Generate Docstring Tab
Paste any function and select the language. The model generates a comprehensive docstring with confidence scoring.

### 4. Onboarding Guide Tab
Click **Generate Guide** to produce a structured onboarding document for the loaded codebase.

> **Note:** On CPU (no GPU), the onboarding guide uses AST-based fast generation. On GPU, the full CodeLlama model is used.

### 5. Code Graph Tab
Click **Refresh Graph** to see:
- File, function, and class counts
- Undocumented functions with inferred intent and confidence
- Call graph and import relationships

---

## Training (Quest HPC)

### Step 1: Prepare Data (login node — requires internet)
```bash
python data/download_codesearchnet.py   # CodeSearchNet (Pass 1)
python data/prepare_github_repos.py     # GitHub repos (Pass 2)
```

### Step 2: Submit Training Job
```bash
bash scripts/submit_jobs.sh
```

Monitor:
```bash
squeue -u $USER
tail -f logs/pipeline_<JOB_ID>.out
```

### Step 3: Evaluate Checkpoint
```bash
sbatch scripts/run_eval.sh
```

---

## Model Architecture

| Component | Details |
|---|---|
| Base model | CodeLlama 7B |
| Fine-tuning method | QLoRA (4-bit NF4 quantization + LoRA) |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Target modules | q_proj, v_proj, k_proj, o_proj, gate_proj, up_proj, down_proj |
| Pass 1 data | 50,000 CodeSearchNet Python pairs |
| Pass 2 data | 200 GitHub repo/README pairs |
| Embedding model | microsoft/codebert-base |
| Reranker | BAAI/bge-reranker-base |
| Vector store | FAISS (default) or ChromaDB |

---

## MLOps

All training runs are tracked with **MLflow** (local) and optionally **Weights & Biases**.

View MLflow dashboard:
```bash
mlflow ui --backend-store-uri mlruns/
```

Open http://localhost:5000 to see loss curves, ROUGE/BLEU scores, and hyperparameters for every run.

---

## Environment Variables

Copy `.env.example` to `.env` and fill in:

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `WANDB_API_KEY` | Weights & Biases API key (optional) |
| `GITHUB_TOKEN` | GitHub personal access token for data preparation |
| `HF_HOME` | HuggingFace cache directory |
