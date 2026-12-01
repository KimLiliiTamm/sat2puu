#!/bin/bash
# Validation metrics of finished runs, alone and averaged (rocket/predict.py), on CPU.
# Give one ensemble folder and how many members it must have, or several run folders:
#     sbatch rocket/jobs/predict.sbatch /gpfs/helios/projects/sat2puu/runs/<ENSEMBLE> 4
#     sbatch rocket/jobs/predict.sbatch <run folder> <run folder> ...
# The first form stops unless members 00 to N-1 have all finished.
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
if [ "$#" -eq 2 ] && [ -d "$1" ] && [[ "$2" =~ ^[0-9]+$ ]]; then
    RUNS=$(for i in $(seq 0 $(($2 - 1))); do ls -d "$1"/member_$(printf %02d "$i")_seed* 2>/dev/null || echo "$1/member_$(printf %02d "$i")_missing"; done)
    .venv/bin/python rocket/predict.py --threads "$SLURM_CPUS_PER_TASK" --roster "$ROSTER" --cache-root $P/runs/cache --out "$1/validation_$2" --members "$2" $RUNS
else
    .venv/bin/python rocket/predict.py --threads "$SLURM_CPUS_PER_TASK" --roster "$ROSTER" --cache-root $P/runs/cache --out "$1/validation" "$@"
fi
