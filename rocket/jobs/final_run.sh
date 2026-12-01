#!/bin/bash
# The whole final run with one command, from the repository root on Rocket:
#     bash rocket/jobs/final_run.sh
# It runs the checks, then submits the members (one GPU job each), a CPU job that prepares the inputs of
# the evaluation, and the evaluation, which starts when every member has finished: validation gate,
# calibration, the one scoring of the test stands and the other held-out sets, the baselines, the report.
# Nothing is submitted if a check fails. Settings: rocket/jobs/ensemble_settings.sh. Protocol: docs/final_evaluation.md.
set -euo pipefail
for v in ENSEMBLE HIDDEN LAYERS RECIPE COVERAGE INPUTS ROSTER CACHE MEMBERS GATE_ENSEMBLE_PP GATE_MEMBER_PP PENALTY PENALTIES_ALSO BENCHMARK_IDS CELLS_REFERENCE BASELINES HELD_OUT_IDS; do
    if [ -n "${!v+x}" ]; then echo "NOTE: $v=${!v} comes from your shell, not from rocket/jobs/ensemble_settings.sh (unset it unless you mean it)"; fi
done
source rocket/jobs/ensemble_settings.sh 2>/dev/null || { echo "Run this from the folder that holds rocket/ and sat2puu/"; exit 1; }
F=$P/runs/$ENSEMBLE/final
if [ -e "$F/final_metrics.json" ]; then echo "The final run of $ENSEMBLE is complete: $F/final_metrics.json. Nothing submitted."; exit 0; fi
if [ -n "$(squeue -h -u "$USER" -n sat2puu-member,sat2puu-caches,sat2puu-final 2>/dev/null)" ]; then
    echo "Jobs of the final run are already queued or running (squeue -u $USER). Nothing submitted."; exit 1
fi
if [ -e "$F/gate.json" ] && ! grep -q '"passed": true' "$F/gate.json"; then
    echo "The validation gate did not pass ($F/gate.json): the reserved stands were not read. Talk to Osvald before doing anything else."; exit 1
fi
if [ -e "$F/validation/predictions.npz" ]; then
    echo "The evaluation of $ENSEMBLE has started and was interrupted. Continue it with:  sbatch rocket/jobs/final_eval.sbatch"; exit 1
fi
bash rocket/jobs/ensemble_check.sh "$MEMBERS"
caches=$(sbatch --parsable rocket/jobs/final_prepare.sbatch);                 echo "submitted: input caches, job $caches"
members=$(sbatch --parsable --array=0-$((MEMBERS - 1)) rocket/jobs/ensemble.sbatch);   echo "submitted: members, job $members (array 0-$((MEMBERS - 1)))"
final=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$members,afterany:$caches rocket/jobs/final_eval.sbatch)
echo "submitted: evaluation, job $final (starts when all members have finished)"
echo "Follow:   squeue -u $USER"
echo "Results:  $F/final_metrics.json   log: $P/runs/slurm_logs/sat2puu-final-$final.out"
echo "If a member fails, the evaluation is cancelled: run this script again (finished members exit within a minute, the failed one continues)."
