#!/usr/bin/env bash
# NOTE: Quest compute nodes have no internet. Run this script directly on the
# login node instead of submitting via sbatch:
#   bash scripts/prep_data.sh
# Only uncomment the #SBATCH lines if your cluster allows outbound internet
# from compute nodes (check with Quest support).
#
#SBATCH --job-name=codedoc-data
#SBATCH --account=p32506
#SBATCH --partition=short              # CPU-only partition, no GPU needed
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/data_prep_%j.out
#SBATCH --error=logs/data_prep_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=xas1117@u.northwestern.edu

module purge
module load python/3.11.5

ROOT="$SLURM_SUBMIT_DIR"
cd "$ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate codedoc

mkdir -p logs data/codesearchnet data/github_repos

export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

if [ -f "$ROOT/.env" ]; then
    set -a; source "$ROOT/.env"; set +a
fi

export CSN_LANGUAGES="${CSN_LANGUAGES:-python}"
export CSN_MAX_SAMPLES="${CSN_MAX_SAMPLES:-50000}"

echo "--- Downloading CodeSearchNet ---"
python data/download_codesearchnet.py

echo "--- Preparing GitHub repo data ---"
python data/prepare_github_repos.py

echo "Data prep complete at $(date)"
