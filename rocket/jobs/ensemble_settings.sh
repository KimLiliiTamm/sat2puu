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
INPUTS=${INPUTS:---compact-inputs --cells-dir $COVERAGE --cell-coverage}
ROSTER=${ROSTER:-$P/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet}
CACHE=${CACHE:-$P/runs/cache}
SEEDS=(42 137 271 314 577 691 823 947 1009 1117 1223 1301 1409 1511 1601 1709 1811 1901 2003 2111 2203 2309 2411 2503 2609 2707)
