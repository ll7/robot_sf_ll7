#!/usr/bin/env bash
#SBATCH --job-name=legacy-wall-census
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
# Submission must supply an absolute --output in the durable campaign directory.
set -euo pipefail
umask 077

refuse() {
  printf 'Legacy census job refused: %s\n' "$1" >&2
  exit 2
}

[[ $# == 5 ]] || refuse "expected package, package SHA, producer, config and output"
package="$1"
package_sha="$2"
producer="$3"
config="$4"
results="$5"
producer_sha=66f402ba176b13e45210d0da0b2cf20fcdc0cc02

[[ ${SLURM_ARRAY_JOB_ID:-} =~ ^[0-9]+$ && ${SLURM_ARRAY_TASK_ID:-} =~ ^[0-9]+$ &&
   ${SLURM_CPUS_PER_TASK:-} == 1 ]] || refuse "expected a one-CPU array task"
[[ "$package" == /* && "$producer" == /* && "$results" == /* &&
   "$config" == "$package/configs/benchmarks/issue_10017_legacy_wall_census_v1.yaml" ]] ||
  refuse "expected absolute pinned inputs and durable output"
[[ "$package_sha" =~ ^[0-9a-f]{40}$ && -x "$producer/.venv/bin/python" &&
   -f "$results/plan.json" ]] || refuse "missing package SHA, producer environment or plan"
[[ "$(git -C "$package" rev-parse --verify HEAD 2>/dev/null)" == "$package_sha" &&
   "$(git -C "$producer" rev-parse --verify HEAD 2>/dev/null)" == "$producer_sha" ]] ||
  refuse "source revision does not match the submission pin"
[[ -z "$(git -C "$package" status --porcelain --untracked-files=normal)" ]] ||
  refuse "package checkout has changes"

workdir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/legacy-wall-census.XXXXXXXX" 2>/dev/null)" ||
  refuse "could not create private scratch"
results_verified=0
cleanup() {
  if (( results_verified )); then
    rm -rf -- "$workdir"
  else
    printf 'Job scratch retained pending result verification.\n' >&2
  fi
}
trap cleanup EXIT
mkdir "$workdir"/{cache,numba} 2>/dev/null || refuse "could not initialize private scratch"
cd "$producer" 2>/dev/null || refuse "could not enter producer checkout"
env -i "PATH=/usr/bin:/bin" "TMPDIR=$workdir" \
  "SLURM_ARRAY_JOB_ID=$SLURM_ARRAY_JOB_ID" "SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" \
  "XDG_CACHE_HOME=$workdir/cache" "NUMBA_CACHE_DIR=$workdir/numba" \
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  TORCH_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  "PYTHONPATH=$producer:$producer/fast-pysf" \
  timeout --signal=TERM --kill-after=10s 12m \
  "$producer/.venv/bin/python" "$package/scripts/validation/issue_10017_wall_contact/legacy_census.py" \
  --producer "$producer" --config "$config" --output "$results" \
  cell --index "$SLURM_ARRAY_TASK_ID" --scratch "$workdir"
results_verified=1
