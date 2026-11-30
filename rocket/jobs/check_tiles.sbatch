#!/bin/bash
# Read-only check of packed tiles (CPU only). Name the finished tiles explicitly, e.g.
#     sbatch rocket/jobs/check_tiles.sbatch --tiles 34VEL,35VLG
# Optionally point at another data folder:
#     sbatch --export=ALL,TILES_ROOT=/path/to/tiles rocket/jobs/check_tiles.sbatch --tiles 34VEL
# Submit from the repository root. The log folder must exist: /gpfs/helios/projects/sat2puu/runs/slurm_logs
#SBATCH --job-name=sat2puu-check-tiles
#SBATCH --account=lt
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/helios/projects/sat2puu/runs/slurm_logs/%x-%j.out

set -euo pipefail
umask 002
cd "$SLURM_SUBMIT_DIR"
TILES_ROOT=${TILES_ROOT:-/gpfs/helios/projects/sat2puu/users/miamelan/prepared/optical_sorted_71F22DoN}
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), code $(cat VERSION 2>/dev/null || echo unknown)"
echo "tiles root: $TILES_ROOT; arguments: $*"

RUN_DIR=/gpfs/helios/projects/sat2puu/runs/$(date +%Y-%m-%d)_check_tiles_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR"
.venv/bin/python rocket/check_tiles.py --tiles-root "$TILES_ROOT" "$@" --out "$RUN_DIR/check_tiles.json"
