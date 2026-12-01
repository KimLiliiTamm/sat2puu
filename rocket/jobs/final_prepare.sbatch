#!/bin/bash
# Builds the input caches of the evaluation stand sets on a CPU node while the members train
# (no model and no metric is involved). Submitted by rocket/jobs/final_run.sh.
#SBATCH --job-name=sat2puu-caches
#SBATCH --account=lt
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
source rocket/jobs/ensemble_settings.sh
.venv/bin/python rocket/final_eval.py prepare --ensemble "$P/runs/$ENSEMBLE" --roster "$ROSTER" --cache-root "$CACHE" --benchmark-ids "$BENCHMARK_IDS" --held-out-ids "$HELD_OUT_IDS"
echo "finished at $(date -Is)"
