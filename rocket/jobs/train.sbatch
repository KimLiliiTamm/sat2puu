#!/bin/bash
# One training run of rocket/train.py on one GPU. All train.py flags are passed through.
# Submit from the repository root, e.g. a technical test (eligible fit rows only) on three tiles:
#     sbatch --time=00:20:00 rocket/jobs/train.sbatch \
#         --roster /gpfs/helios/projects/sat2puu/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet \
#         --tiles 34VEK,34VEL,34VFK --technical-split --max-epochs 3 \
#         --run-dir /gpfs/helios/projects/sat2puu/runs/2026-12-01_technical_mean48_s42
# Continue an interrupted run: submit the same command again with --resume added.
# The data live on the GPU (about 19 GB for the national fit + validation stands), so the job needs
# little RAM. The first run on a new set of stands builds the training cache (about 8 minutes for the
# national set); build it beforehand on a CPU job with --prepare-only to keep the GPU busy only for training:
#     sbatch -p main --gres=none --cpus-per-task=1 --mem=8G --time=00:30:00 rocket/jobs/train.sbatch --prepare-only --roster ... --run-dir ...
# Right-size every run (UT HPC asks for 90-100% use of what is requested) from the run's run_history.json.
# Another GPU type when pegasus is busy: sbatch --gres=gpu:a100-80g:1 (or h200-141g / b200-180g).
# The log folder must exist: /gpfs/helios/projects/sat2puu/runs/slurm_logs
#SBATCH --job-name=sat2puu-train
#SBATCH --account=lt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), code $(cat VERSION 2>/dev/null || echo unknown)"
echo "arguments: $*"
nvidia-smi || true  # absent on a CPU node (--prepare-only)
.venv/bin/python rocket/train.py --threads "$SLURM_CPUS_PER_TASK" "$@"
echo "finished at $(date -Is)"
