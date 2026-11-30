#!/bin/bash
# GPU check: driver/CUDA, model on the GPU, synthetic worst-case speed and memory, and a
# 2-epoch training run on synthetic tiles. No real data is read. About 10 minutes.
# Submit from the repository root (users/einroos/sat2puu):
#     sbatch rocket/jobs/gpu_check.sbatch
# The log folder must exist first: /gpfs/helios/projects/sat2puu/runs/slurm_logs
#SBATCH --job-name=sat2puu-gpu-check
#SBATCH --account=lt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), code $(cat VERSION 2>/dev/null || echo unknown)"
nvidia-smi

RUN_DIR=/gpfs/helios/projects/sat2puu/runs/$(date +%Y-%m-%d)_gpu_check_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR"
.venv/bin/python rocket/gpu_check.py --out "$RUN_DIR/gpu_check.json"

echo "--- synthetic training run on the GPU (fake tiles, not real data) ---"
FAKE="${TMPDIR:-$RUN_DIR}/fake_tiles_${SLURM_JOB_ID}"
.venv/bin/python rocket/fake_tiles.py --out "$FAKE" --tiles 2 --stands 1000 --max-cells 128
.venv/bin/python rocket/train.py --tiles-root "$FAKE" --tiles all --technical-split \
    --protected-column liis_protected --run-dir "$RUN_DIR/fake_train" --max-epochs 2 \
    --threads "$SLURM_CPUS_PER_TASK"
echo "finished at $(date -Is); results in $RUN_DIR"
