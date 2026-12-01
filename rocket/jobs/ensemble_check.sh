#!/bin/bash
# Checks before the final run is submitted (rocket/jobs/final_run.sh runs them first). Run from the
# repository root on Rocket. It submits nothing and computes nothing; it only looks at files and asks
# Slurm whether the jobs would be accepted.
#     bash rocket/jobs/ensemble_check.sh [number of members, default 4]
set -u
N=${1:-4}
source rocket/jobs/ensemble_settings.sh 2>/dev/null || { echo "Run this from the folder that holds rocket/ and sat2puu/"; exit 1; }
failed=0
check() {  # name, test command, what to do if it fails
    if eval "$2" > /dev/null 2>&1; then echo "ok    $1"; else echo "FAIL  $1  ->  $3"; failed=1; fi
}
echo "ensemble $ENSEMBLE: width $HIDDEN, extra layers $LAYERS, $N members (seeds ${SEEDS[*]:0:$N})"
echo "recipe: $RECIPE"
echo "inputs: $INPUTS"
echo "roster: $ROSTER"
echo "evaluation: gate $GATE_ENSEMBLE_PP pp (ensemble) and $GATE_MEMBER_PP pp (a member); correction penalty $PENALTY (also $PENALTIES_ALSO)"
check "code is recent enough" "grep -q -- '--cell-coverage' rocket/train.py && grep -q -- '--stop-on-average' rocket/train.py && grep -q 'layer_counts' rocket/train.py" "get the current main (docs/rocket_training.md, Set up on Rocket)"
check "Python environment" "[ -x .venv/bin/python ] && .venv/bin/python -c 'import torch, pandas, pyarrow, scipy, sklearn, xgboost, joblib'" "set up .venv as in docs/rocket_training.md (Set up on Rocket), including pyarrow"
check "roster" "[ -r $ROSTER ]" "cannot read $ROSTER"
check "training cache" "ls $CACHE/*/cache.json" "no cache in $CACHE; build it once with --prepare-only (docs/rocket_training.md)"
check "cell coverage tables" "[ \$(ls $COVERAGE/cells_*.parquet | wc -l) -eq \$(ls $P/data/reference/cells_*.parquet | wc -l) ]" "tables in $COVERAGE do not cover every tile; rocket/cell_coverage.py writes them"
check "benchmark list" "[ -r $BENCHMARK_IDS ]" "cannot read $BENCHMARK_IDS"
check "held-out stands" "[ -r $HELD_OUT_IDS ] && echo \"$INPUTS\" | grep -q -- \"--fit-exclude-ids $HELD_OUT_IDS\"" "cannot read $HELD_OUT_IDS, or INPUTS does not leave these stands out of fitting"
check "baselines fitted without the held-out stands" "grep -q \$(sha256sum $HELD_OUT_IDS | cut -d' ' -f1) $BASELINES/liis/model.json && grep -q \$(sha256sum $HELD_OUT_IDS | cut -d' ' -f1) $BASELINES/own/model.json" "refit the baselines with --exclude-ids $HELD_OUT_IDS"
check "baselines trained" "[ -f $BASELINES/liis/model.json ] && [ -f $BASELINES/own/model.json ]" "no trained baselines in $BASELINES (rocket/xgb_baseline.py fit)"
check "cell positions" "ls $CELLS_REFERENCE/cells_*.parquet" "no cells_<tile>.parquet in $CELLS_REFERENCE"
check "runs folder writable" "[ -w $P/runs ] && [ -w $P/runs/slurm_logs ]" "cannot write to $P/runs"
check "Slurm accepts the job" "sbatch --test-only --array=0-$((N - 1)) rocket/jobs/ensemble.sbatch" "see: sbatch --test-only --array=0-$((N - 1)) rocket/jobs/ensemble.sbatch"
check "Slurm accepts the evaluation jobs" "sbatch --test-only rocket/jobs/final_eval.sbatch && sbatch --test-only rocket/jobs/final_prepare.sbatch" "see: sbatch --test-only rocket/jobs/final_eval.sbatch"
for i in $(seq 0 $((N - 1))); do
    run=$P/runs/$ENSEMBLE/member_$(printf %02d "$i")_seed${SEEDS[$i]}
    if [ -f "$run/model_final.pt" ]; then echo "      member $i has finished already"
    elif [ -f "$run/last.pt" ]; then echo "      member $i has a checkpoint and will continue from it"; fi
done
if [ $failed -eq 0 ]; then
    echo "All checks passed."
else
    echo "Not ready: fix the FAIL lines first."
fi
exit $failed
