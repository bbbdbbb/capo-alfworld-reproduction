#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
set -euo pipefail

root="${CAPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the handoff repository or set CAPO_ROOT}}"
cd "$root"
exec "$root/envs/train/bin/python" "$root/scripts/run.py" "$@"
