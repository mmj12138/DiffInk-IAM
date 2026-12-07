#!/bin/bash
#SBATCH --job-name=dit_iam_reference
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=dit_reference_train_%j.out
#SBATCH --error=dit_reference_train_%j.err
set -euo pipefail
export DIFFINK_ROOT="${DIFFINK_ROOT:-/storage/homefs/mj24z011/DiffInk-IAM}"
source "$DIFFINK_ROOT/jobs/setup_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
args=(--config "${CONFIG:-configs/dit_iam_reference.yaml}")
if [ -n "${RESUME:-}" ]; then args+=(--resume "$RESUME"); fi
if [ -n "${EPOCHS_THIS_RUN:-}" ]; then args+=(--epochs-this-run "$EPOCHS_THIS_RUN"); fi
torchrun --standalone --nproc-per-node=1 train_dit_reference_iam.py "${args[@]}"
