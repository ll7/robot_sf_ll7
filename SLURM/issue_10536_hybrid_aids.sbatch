#!/usr/bin/env bash
#SBATCH --job-name=rsf-10536-aids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
umask 077

refuse() {
    printf '%s\n' "$1" >&2
    exit 2
}

[[ $# == 2 ]] || refuse "Expected the full source SHA and an absolute durable evidence root."
sha=$1
evidence_root=$2
[[ $sha =~ ^[0-9a-f]{40}$ && $evidence_root == /* && -d $evidence_root ]] ||
    refuse "Invalid source SHA or durable evidence root."
[[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ && ${SLURM_CPUS_PER_TASK:-} == 8 ]] ||
    refuse "Expected one Slurm allocation with eight CPUs."

checkout="$evidence_root/checkouts/$sha"
python="$checkout/.venv/bin/python"
export GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1
actual_sha="$(git -C "$checkout" rev-parse --verify HEAD 2>/dev/null)" ||
    refuse "Cannot resolve the commit-pinned checkout."
[[ $actual_sha == "$sha" && -x $python ]] || refuse "Wrong source or missing prebuilt environment."

workdir="$(mktemp -d -- "${SLURM_TMPDIR:-/tmp}/rsf-10536.${SLURM_JOB_ID}.XXXXXXXX" 2>/dev/null)" ||
    refuse "Cannot create private job scratch."
verified=0
cleanup() {
    if [[ $verified == 1 ]]; then
        rm -rf -- "$workdir"
    else
        printf '%s\n' "Job failed before durable verification. Job scratch remains until reclaimed." >&2
    fi
}
trap cleanup EXIT
export TMPDIR="$workdir" XDG_CACHE_HOME="$workdir/cache" MPLCONFIGDIR="$workdir/matplotlib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 WANDB_MODE=disabled
unset PYTHONHOME PYTHONPATH

cd "$checkout" 2>/dev/null || refuse "Cannot enter the commit-pinned checkout."
output="$evidence_root/results/issue_10536_hybrid_aids_v1/$sha/${SLURM_JOB_ID}"
"$python" -m scripts.benchmark.run_issue_10536_hybrid_aids acquire \
    --source-sha "$sha" --output "$output" --scratch "$workdir"
"$python" -m scripts.benchmark.run_issue_10536_hybrid_aids verify --output "$output"
verified=1
