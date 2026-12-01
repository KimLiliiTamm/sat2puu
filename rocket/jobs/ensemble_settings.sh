# Settings of the final ensemble, read by ensemble.sbatch and ensemble_check.sh.
# Width 384 with one extra hidden layer per stage, compact inputs and cell coverage: the reasons
# are in docs/experiments.md. The number of members is the --array range given to sbatch.
# Another ensemble: export other values before sbatch, e.g.
#     ENSEMBLE=my_study HIDDEN=256 sbatch --array=0-3 --export=ALL rocket/jobs/ensemble.sbatch
P=/gpfs/helios/projects/sat2puu
ENSEMBLE=${ENSEMBLE:-ensemble_2026-12_w384}
HIDDEN=${HIDDEN:-384}
# extra hidden layers in the observation, cell and stand stage
LAYERS=${LAYERS:-1,1,1}
# stop eight epochs after the best epoch of the averaged weights and keep that epoch
RECIPE=${RECIPE:---bucket-batches 50 --ema-decay 0.9998 --stop-on-average --patience 8 --max-epochs 80}
# 14 optical values + 5 date features per observation; per cell the share of its area inside the polygon
COVERAGE=${COVERAGE:-$P/users/osvaldni/cell_coverage_2026-12-01}
# stands that earlier work had used and that the members do not train on: they are part of the test set, so that
# the test has the mix of all eligible stands (docs/final_evaluation.md)
HELD_OUT_IDS=${HELD_OUT_IDS:-$P/users/osvaldni/final_evaluation/held_out_used_stands.txt}
INPUTS=${INPUTS:---compact-inputs --cells-dir $COVERAGE --cell-coverage --fit-exclude-ids $HELD_OUT_IDS}
ROSTER=${ROSTER:-$P/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet}
CACHE=${CACHE:-$P/runs/cache}
# --- the final evaluation (rocket/jobs/final_eval.sbatch, protocol in docs/final_evaluation.md)
MEMBERS=${MEMBERS:-4}
# the evaluation reads the reserved stands only if validation is in this range (a check that training went as expected, set beforehand)
GATE_ENSEMBLE_PP=${GATE_ENSEMBLE_PP:-15.0}
GATE_MEMBER_PP=${GATE_MEMBER_PP:-15.3}
# the correction: PENALTY is the primary false-pure penalty, the others are reported next to it
PENALTY=${PENALTY:-1}
PENALTIES_ALSO=${PENALTIES_ALSO:-0,0.5,2}
# the stands kept out of every role for the comparison with Liis's models (the 1,696 held stands of docs/benchmark.md)
BENCHMARK_IDS=${BENCHMARK_IDS:-$P/users/osvaldni/final_evaluation/benchmark_sr2_held_1696.txt}
# the planner's cell tables (stand_id, x, y): give every stand its 5 km square for the intervals of the report
CELLS_REFERENCE=${CELLS_REFERENCE:-$P/data/reference}
# the gradient-boosting baselines, trained beforehand on the fit stands (rocket/xgb_baseline.py); one subfolder per baseline
BASELINES=${BASELINES:-$P/users/osvaldni/final_evaluation/baselines}
SEEDS=(42 137 271 314 577 691 823 947 1009 1117 1223 1301 1409 1511 1601 1709 1811 1901 2003 2111 2203 2309 2411 2503 2609 2707)
