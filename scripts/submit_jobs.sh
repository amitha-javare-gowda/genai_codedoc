#!/usr/bin/env bash
# Submit data-prep and training as a dependency chain.
# Run this from the login node:  bash scripts/submit_jobs.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

echo "Submitting CodeDoc AI training job to Quest SLURM..."
echo ""
echo "NOTE: Data must already be downloaded before submitting."
echo "      If not done yet, run on the login node first:"
echo "        bash scripts/prep_data.sh"
echo ""

# Verify data exists before submitting
if [ ! -f "data/codesearchnet/all_train.jsonl" ]; then
    echo "ERROR: data/codesearchnet/all_train.jsonl not found."
    echo "       Run: bash scripts/prep_data.sh  first."
    exit 1
fi
if [ ! -f "data/github_repos/train.jsonl" ]; then
    echo "ERROR: data/github_repos/train.jsonl not found."
    echo "       Run: bash scripts/prep_data.sh  first."
    exit 1
fi

# Submit training job
TRAIN_JOB=$(sbatch --parsable scripts/run_pipeline.sh)
echo "  Training job : $TRAIN_JOB"
echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f logs/pipeline_${TRAIN_JOB}.out"
echo ""
echo "Cancel with:"
echo "  scancel $TRAIN_JOB"
