#!/bin/bash
# The ensemble: one member per array task. Every member is the same training run with another seed.
# From the repository root of your own clone on Rocket (setup: docs/rocket_training.md):
#     bash rocket/jobs/ensemble_check.sh 4                    # checks only, submits nothing
#     sbatch --array=0-3 rocket/jobs/ensemble.sbatch          # members 0 to 3
# When they have finished, score them alone and averaged:
#     sbatch rocket/jobs/predict.sbatch /gpfs/helios/projects/sat2puu/runs/<ENSEMBLE> 4
# More members later: another range, e.g. --array=4-7. Submitting a member again continues it from
# its last checkpoint, and does nothing if it has finished. The settings are in ensemble_settings.sh.
# A member takes about 30 minutes on one A100 (74 s per epoch at width 384, about 23 epochs) and about
# 24 GiB of GPU memory. Another card type when pegasus is busy: add --gres=gpu:a100-80g:1 (same price)
# or --gres=gpu:h200-141g:1 (twice as fast, four times the price).
#SBATCH --job-name=sat2puu-member
#SBATCH --account=lt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%A_%a.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
source rocket/jobs/ensemble_settings.sh

SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
RUN=$P/runs/$ENSEMBLE/member_$(printf %02d "$SLURM_ARRAY_TASK_ID")_seed$SEED
RESUME=""
if [ -f "$RUN/last.pt" ]; then
    RESUME="--resume"
elif [ -d "$RUN" ]; then  # the job died before its first checkpoint: nothing to continue; keep the leftovers aside and start again
    mv "$RUN" "$(dirname "$RUN")/unstarted_$(basename "$RUN")_$(date +%Y%m%dT%H%M%S)"
fi
echo "job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $(hostname) at $(date -Is), code $(cat VERSION 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo "train.py $(sha256sum rocket/train.py | cut -c1-12)")"
echo "member $SLURM_ARRAY_TASK_ID, seed $SEED, folder $RUN $RESUME"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python rocket/train.py --threads "$SLURM_CPUS_PER_TASK" --roster "$ROSTER" --cache-root "$CACHE" \
    --hidden $HIDDEN --extra-layers $LAYERS $RECIPE $INPUTS --seed "$SEED" --run-dir "$RUN" $RESUME
echo "finished at $(date -Is)"
