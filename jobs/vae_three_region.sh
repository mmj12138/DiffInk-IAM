#!/bin/bash
#SBATCH --job-name=vae_three_region
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=vae_three_region_%j.out
#SBATCH --error=vae_three_region_%j.err
set -euo pipefail
export DIFFINK_ROOT="${DIFFINK_ROOT:-/storage/homefs/mj24z011/DiffInk-IAM}"
source "$DIFFINK_ROOT/jobs/setup_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [ "${MODE:-train}" = "train" ]; then
    args=(--config "${CONFIG:-configs/vae_iam_three_region.yaml}")
    if [ -n "${RESUME:-}" ]; then args+=(--resume "$RESUME"); fi
    python -u train_vae_three_region.py "${args[@]}"
elif [ "$MODE" = "val" ]; then
    : "${CHECKPOINT:?Set CHECKPOINT to a three-region best.pt}"
    args=(--checkpoint "$CHECKPOINT")
    if [ -n "${DATA_FILE:-}" ]; then args+=(--input "$DATA_FILE"); fi
    if [ -n "${SAMPLE_KEYS:-}" ]; then
        read -r -a sample_keys <<< "$SAMPLE_KEYS"
        args+=(--sample-keys "${sample_keys[@]}")
    fi
    if [ -n "${MAX_SAMPLES:-}" ] && [ "$MAX_SAMPLES" != "all" ]; then args+=(--max-samples "$MAX_SAMPLES"); fi
    if [ -n "${REFERENCE_INPUT:-}" ]; then args+=(--pretrained-reference "$REFERENCE_INPUT"); fi
    python -u val_vae_three_region.py "${args[@]}"
else
    echo 'MODE must be train or val' >&2; exit 2
fi
