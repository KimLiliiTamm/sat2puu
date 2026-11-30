#!/bin/bash
# One training run of rocket/train.py on one GPU. All train.py flags are passed through.
# Submit from the repository root, e.g. a technical test on finished tiles:
#     sbatch rocket/jobs/train.sbatch \
#         --tiles-root /gpfs/helios/projects/sat2puu/users/miamelan/prepared/optical_sorted_71F22DoN \
#         --tiles 34VEL --technical-split --protected-column <column> --max-epochs 3 \
#         --run-dir /gpfs/helios/projects/sat2puu/runs/2026-12-01_technical_mean48_s42
# Continue an interrupted run: submit the same command again with --resume added.
# Change resources at submission if needed, e.g. sbatch --time=08:00:00 --mem=96G rocket/jobs/train.sbatch ...
# The log folder must exist: /gpfs/helios/projects/sat2puu/runs/slurm_logs
#SBATCH --job-name=sat2puu-train
#SBATCH --account=lt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), code $(cat VERSION 2>/dev/null || echo unknown)"
echo "arguments: $*"
nvidia-smi
.venv/bin/python rocket/train.py --threads "$SLURM_CPUS_PER_TASK" "$@"
echo "finished at $(date -Is)"
