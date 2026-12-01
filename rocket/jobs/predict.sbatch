#!/bin/bash
# Validation metrics of finished runs, alone and averaged (rocket/predict.py), on CPU.
# Give one ensemble folder (all its member_* runs are used) or several run folders:
#     sbatch rocket/jobs/predict.sbatch /gpfs/helios/projects/sat2puu/runs/<ENSEMBLE>
#     sbatch rocket/jobs/predict.sbatch <run folder> <run folder> ...
# Results go to <first argument>/validation/ (metrics.json, predictions.npz) and to the job log.
#SBATCH --job-name=sat2puu-predict
#SBATCH --account=lt
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
P=/gpfs/helios/projects/sat2puu
ROSTER=$P/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet
if [ "$#" -eq 1 ] && ls "$1"/member_*/model_final.pt >/dev/null 2>&1; then
    RUNS=$(for f in "$1"/member_*/model_final.pt; do dirname "$f"; done | sort)
else
    RUNS="$*"
fi
.venv/bin/python rocket/predict.py --threads "$SLURM_CPUS_PER_TASK" --roster "$ROSTER" --cache-root $P/runs/cache --out "$1/validation" $RUNS
