#!/bin/bash
#SBATCH --job-name=dit_ref_val
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=dit_reference_val_%j.out
#SBATCH --error=dit_reference_val_%j.err
set -euo pipefail
export DIFFINK_ROOT="${DIFFINK_ROOT:-/storage/homefs/mj24z011/DiffInk-IAM}"
source "$DIFFINK_ROOT/jobs/setup_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
: "${CHECKPOINT:?Set independent-reference checkpoint}"
args=(--checkpoint "$CHECKPOINT" --max-samples "${MAX_SAMPLES:-9}")
if [ -n "${TEXT:-}" ]; then
    : "${REFERENCE_KEY:?Set full reference key when TEXT is provided}"
    args+=(--text "$TEXT" --reference-key "$REFERENCE_KEY" --length-scale "${LENGTH_SCALE:-1}")
fi
if [ "${REFERENCE_ABLATION:-0}" = "1" ]; then args+=(--reference-ablation); fi
python -u val_dit_reference_iam.py "${args[@]}"
