#!/usr/bin/env bash
#SBATCH --job-name=codedoc-pass2
#SBATCH --account=p32506
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/pass2_%j.out
#SBATCH --error=logs/pass2_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=xas1117@u.northwestern.edu

module purge
module load cuda/12.4.1-gcc-12.3.0

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate codedoc
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MLFLOW_ALLOW_FILE_STORE=true
export GIT_PYTHON_REFRESH=quiet
export HF_HOME="/gpfs/projects/p32506/hf_cache"

cd /projects/p32506/codedoc-ai

python training/finetune_pass2.py \
    --config configs/config.yaml \
    --pass1_checkpoint checkpoints/pass1/checkpoint-4600
