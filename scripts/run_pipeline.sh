#!/usr/bin/env bash
#SBATCH --job-name=codedoc-ai
#SBATCH --account=p32506
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1              # 1x A100 (80 GB); enough for 4-bit QLoRA on 7B
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00                # pass1 ~8h + pass2 ~6h + eval + data
#SBATCH --output=logs/pipeline_%j.out
#SBATCH --error=logs/pipeline_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=xas1117@u.northwestern.edu

# ── Environment ──────────────────────────────────────────────────────────────
module purge
module load cuda/12.4.1-gcc-12.3.0

ROOT="$SLURM_SUBMIT_DIR"
cd "$ROOT"

# Activate conda env — must use full path to python to be safe
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate codedoc
export PATH="$HOME/miniconda3/envs/codedoc/bin:$PATH"

# Verify the right python is being used
echo "Python: $(which python)"
echo "Python version: $(python --version)"

# Make sure logs dir exists
mkdir -p logs checkpoints

echo "======================================================"
echo " CodeDoc AI Training Pipeline"
echo " Job ID   : $SLURM_JOB_ID"
echo " Node     : $SLURMD_NODENAME"
echo " GPU      : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " Start    : $(date)"
echo "======================================================"

# ── HuggingFace cache → project dir (scratch not available on this cluster) ──
export HF_HOME="/gpfs/projects/p32506/hf_cache"
export TRANSFORMERS_CACHE="$HF_HOME"
mkdir -p "$HF_HOME"

# ── MLflow fix (file store deprecated warning suppressed) ────────────────────
export MLFLOW_ALLOW_FILE_STORE=true

# ── W&B (set your key in .env or Quest secrets) ───────────────────────────────
if [ -f "$ROOT/.env" ]; then
    set -a; source "$ROOT/.env"; set +a
fi

# ── Step 1: Download CodeSearchNet (CPU-only, but included here for atomicity)
echo ""
echo "--- Step 1: Download CodeSearchNet ---"
export CSN_LANGUAGES="${CSN_LANGUAGES:-python}"   # override: sbatch --export=CSN_LANGUAGES=python,java,...
export CSN_MAX_SAMPLES="${CSN_MAX_SAMPLES:-50000}"
python data/download_codesearchnet.py
echo "Step 1 done at $(date)"

# ── Step 2: Fine-tune Pass 1 ─────────────────────────────────────────────────
echo ""
echo "--- Step 2: Fine-tune Pass 1 (docstring generation) ---"
python training/finetune_pass1.py --config configs/config.yaml
echo "Step 2 done at $(date)"

# ── Step 3: Evaluate Pass 1 ──────────────────────────────────────────────────
echo ""
echo "--- Step 3: Evaluate Pass 1 ---"
if [ -d "checkpoints/pass1/final" ]; then
    python training/eval_checkpoint.py \
        --checkpoint checkpoints/pass1/final \
        --num_samples 500 \
        --promote
    echo "Step 3 done at $(date)"
else
    echo "ERROR: checkpoints/pass1/final not found — Pass 1 training failed."
    exit 1
fi

# ── Step 4: Prepare GitHub repo data ─────────────────────────────────────────
echo ""
echo "--- Step 4: Prepare GitHub repo data ---"
python data/prepare_github_repos.py
echo "Step 4 done at $(date)"

# ── Step 5: Fine-tune Pass 2 ─────────────────────────────────────────────────
echo ""
echo "--- Step 5: Fine-tune Pass 2 (onboarding guide generation) ---"
python training/finetune_pass2.py \
    --config configs/config.yaml \
    --pass1_checkpoint checkpoints/pass1/final
echo "Step 5 done at $(date)"

# ── Step 6: Evaluate Pass 2 + promote ────────────────────────────────────────
echo ""
echo "--- Step 6: Evaluate Pass 2 ---"
python training/eval_checkpoint.py \
    --checkpoint checkpoints/pass2/final \
    --num_samples 200 \
    --promote
echo "Step 6 done at $(date)"

echo ""
echo "======================================================"
echo " Pipeline complete — $(date)"
echo " Promoted model: checkpoints/production/model"
echo "======================================================"
