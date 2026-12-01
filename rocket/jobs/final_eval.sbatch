#!/bin/bash
# The final evaluation of the ensemble, in one job and in a fixed order (protocol: docs/final_evaluation.md):
# validation and its gate, the correction fitted on the calibration stands, then the one scoring of
# the test stands, of the held-out stands that earlier work had used, and of the other held-out sets, and the report. The gradient-boosting baselines
# are scored on the same stands. Submitted by rocket/jobs/final_run.sh.
#     sbatch rocket/jobs/final_eval.sbatch              # the real thing; submit it again to continue after an interruption
#     sbatch rocket/jobs/final_eval.sbatch rehearsal    # the same steps on validation stands only; reads no reserved stand
# Results: runs/<ENSEMBLE>/final/ (or rehearsal/): final_metrics.json, calibration.json, <set>/predictions.npz.
#SBATCH --job-name=sat2puu-final
#SBATCH --account=lt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
source rocket/jobs/ensemble_settings.sh
FLAG=""; OUT=$P/runs/$ENSEMBLE/final; LATER="test used benchmark blocks young"
if [ "${1:-}" = "rehearsal" ]; then FLAG="--rehearsal"; OUT=$P/runs/$ENSEMBLE/rehearsal; LATER="test used benchmark"; fi
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is): $ENSEMBLE, $MEMBERS members $FLAG"
mkdir -p "$OUT"
# one evaluation at a time in this folder
if ! mkdir "$OUT.lock" 2>/dev/null; then echo "Another evaluation is working in $OUT (remove $OUT.lock only if no such job is running)"; exit 1; fi
trap 'rmdir "$OUT.lock"' EXIT
for model in liis own; do
    if [ ! -f "$BASELINES/$model/model.json" ]; then echo "Baseline $BASELINES/$model is not trained; nothing was read"; exit 1; fi
done
DATA="--roster $ROSTER --cache-root $CACHE --benchmark-ids $BENCHMARK_IDS --held-out-ids $HELD_OUT_IDS"
step() { .venv/bin/python rocket/final_eval.py "$@" --ensemble "$P/runs/$ENSEMBLE" $FLAG; }
baselines() {  # the frozen gradient-boosting baselines on one stand set
    if [ ! -f "$OUT/features/$1.npz" ]; then
        .venv/bin/python rocket/stand_features.py --set "$1" $DATA --cells-dir "$COVERAGE" --out "$OUT/features" $FLAG
    fi
    for model in liis own; do
        if [ ! -f "$OUT/$1/baseline_$model.npz" ]; then
            .venv/bin/python rocket/xgb_baseline.py predict --model "$BASELINES/$model" --features "$OUT/features/$1.npz" --out "$OUT/$1/baseline_$model.npz"
        fi
    done
}
# every stage runs once; a job that was interrupted can be submitted again and continues where it stopped
scored() {  # the ensemble's predictions for one stand set
    if [ -f "$OUT/$1/predictions.npz" ]; then echo "$1: already scored"; else step predict --set "$1" --members "$MEMBERS" --cells-reference "$CELLS_REFERENCE" $DATA; fi
}

step sets $DATA                    # every stand set can be selected; a bad list stops here, before anything is scored
scored validation
if [ -z "$FLAG" ] && ! grep -q '"passed": true' "$OUT/gate.json" 2>/dev/null; then
    step gate --members "$MEMBERS" --max-ensemble "$GATE_ENSEMBLE_PP" --max-member "$GATE_MEMBER_PP"
fi
scored calibration
baselines calibration
if [ -f "$OUT/calibration.json" ]; then echo "correction: already fitted"; else step calibrate --members "$MEMBERS" --penalty "$PENALTY" --also "$PENALTIES_ALSO"; fi
for s in $LATER; do
    scored $s
    baselines $s
done
baselines validation
step report --members "$MEMBERS"
echo "finished at $(date -Is)"
