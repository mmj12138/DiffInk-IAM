#!/bin/bash
#SBATCH --job-name=iam_recognizer
#SBATCH --partition=gpu
#SBATCH --qos=job_gratis
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=iam_recognizer_%j.out
#SBATCH --error=iam_recognizer_%j.err
set -euo pipefail
export DIFFINK_ROOT="${DIFFINK_ROOT:-/storage/homefs/mj24z011/DiffInk-IAM}"
source "$DIFFINK_ROOT/jobs/setup_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
case "${TASK:-ocr}" in
    ocr) entry=train_ocr_iam.py ;;
    writer) entry=train_writer_iam.py ;;
    *) echo 'TASK must be ocr or writer' >&2; exit 2 ;;
esac
args=(--config "${CONFIG:-configs/iam_recognizers.yaml}")
if [ -n "${RESUME:-}" ]; then args+=(--resume "$RESUME"); fi
python -u "$entry" "${args[@]}"
