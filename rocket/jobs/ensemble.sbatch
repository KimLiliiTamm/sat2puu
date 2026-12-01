#!/bin/bash
# The ensemble: one member per array task. Every member is the same training run with another seed.
# Submit from the repository root of your own clone (setup: docs/rocket_training.md):
#     sbatch --array=0-3 rocket/jobs/ensemble.sbatch          # members 0 to 3
# More members later: another range, e.g. --array=4-7. Submitting a member again continues it from
# its last checkpoint, and does nothing if it has finished. Each member takes about 25 minutes on
# one A100 and leaves model_final.pt in its folder. Then score them, alone and averaged:
#     sbatch rocket/jobs/predict.sbatch /gpfs/helios/projects/sat2puu/runs/<ENSEMBLE>
# Another GPU type when pegasus is busy: add --gres=gpu:a100-80g:1.
#SBATCH --job-name=sat2puu-member
#SBATCH --account=lt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%A_%a.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
P=/gpfs/helios/projects/sat2puu

# --- the settings of this ensemble. To train another one, pass other values, e.g.
#     sbatch --array=0-3 --export=ALL,ENSEMBLE=my_study,HIDDEN=96 rocket/jobs/ensemble.sbatch
ENSEMBLE=${ENSEMBLE:-ensemble_SETTINGS_NOT_FIXED_YET}
HIDDEN=${HIDDEN:-120}
RECIPE=${RECIPE:---bucket-batches 50 --ema-decay 0.9998 --max-epochs 60 --patience 60}
INPUTS=${INPUTS:-}
ROSTER=${ROSTER:-$P/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet}
SEEDS=(42 137 271 314 577 691 823 947 1009 1117 1223 1301 1409 1511 1601 1709 1811 1901 2003 2111 2203 2309 2411 2503 2609 2707)
# ---

SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
RUN=$P/runs/$ENSEMBLE/member_$(printf %02d "$SLURM_ARRAY_TASK_ID")_seed$SEED
RESUME=""
if [ -f "$RUN/last.pt" ]; then RESUME="--resume"; fi
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $(hostname) at $(date -Is), code $(cat VERSION 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "member $SLURM_ARRAY_TASK_ID, seed $SEED, folder $RUN $RESUME"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python rocket/train.py --threads "$SLURM_CPUS_PER_TASK" --roster "$ROSTER" --cache-root $P/runs/cache \
    --hidden $HIDDEN $RECIPE $INPUTS --seed "$SEED" --run-dir "$RUN" $RESUME
echo "finished at $(date -Is)"
