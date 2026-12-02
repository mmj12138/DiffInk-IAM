#!/bin/bash
#SBATCH --job-name=iam_image_eval
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=iam_image_eval_%j.out
#SBATCH --error=iam_image_eval_%j.err
set -euo pipefail
export DIFFINK_ROOT="${DIFFINK_ROOT:-/storage/homefs/mj24z011/DiffInk-IAM}"
source "$DIFFINK_ROOT/jobs/setup_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TOKENIZERS_PARALLELISM=false
args=(--input "${INPUT:-outputs/iam_dit_prefix/step_20_cfg_1/svg_test_1jxryxwc}" --config "${CONFIG:-configs/pretrained_iam_eval.yaml}")
if [ -n "${LIMIT:-}" ]; then args+=(--limit "$LIMIT"); fi
if [ -n "${REFERENCE_INPUT:-}" ]; then args+=(--reference-input "$REFERENCE_INPUT"); fi
python -u val_pretrained_iam.py "${args[@]}"
