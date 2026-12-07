#!/bin/bash
#SBATCH --job-name=dit_new_text
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=dit_new_text_%j.out
#SBATCH --error=dit_new_text_%j.err
set -euo pipefail
export DIFFINK_ROOT="${DIFFINK_ROOT:-/storage/homefs/mj24z011/DiffInk-IAM}"
source "$DIFFINK_ROOT/jobs/setup_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
args=(--config "${CONFIG:-configs/dit_iam_prefix_scaled_0125.yaml}" --checkpoint "${CHECKPOINT:-outputs/iam_dit_prefix_scaled_0125/run_tmdkmzqf/ckpt/dit_epoch_1000.pt}" --length-scale "${LENGTH_SCALE:-1.0}")
if [ "${OCR_EVAL:-1}" = "1" ]; then args+=(--ocr-eval); fi
if [ -n "${TEXT:-}" ]; then args+=(--text "$TEXT"); fi
python -u generate_dit_iam_text.py "${args[@]}"
