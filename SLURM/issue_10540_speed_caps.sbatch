#!/usr/bin/env bash
#SBATCH --job-name=rsf-10540-caps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/dev/null

set -euo pipefail
umask 077

# Pass the commit-pinned checkout, SHA, staged receipt and fresh private durable
# output path. The Python process writes its log beside the result directory.
if [[ $# != 4 || ! ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ||
    ${SLURM_CPUS_PER_TASK:-} != 10 || ${SLURM_JOB_NUM_NODES:-} != 1 ]]; then
    echo "Expected a single-node 10-CPU allocation and four pinned inputs." >&2
    exit 2
fi
checkout="$1"
source_head="$2"
staging_receipt="$3"
results="$4"
results_parent="$(dirname -- "$results")"
results_log="$results_parent/$(basename -- "$results").log"
if [[ "$checkout" != /* || "$staging_receipt" != /* || "$results" != /* ||
    ! "$source_head" =~ ^[0-9a-f]{40}$ || ! -x "$checkout/.venv/bin/python" ||
    ! -r "$staging_receipt" || -e "$results" || -e "$results_log" ||
    ! -d "$results_parent" ]]; then
    echo "Prepare the pinned checkout, staged receipt and unused durable destination." >&2
    exit 2
fi
actual_head="$(git -C "$checkout" rev-parse --verify HEAD 2>/dev/null)" || exit 2
if [[ "$actual_head" != "$source_head" ]]; then
    echo "The checkout differs from the submitted SHA." >&2
    exit 2
fi

scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/rsf-10540-${SLURM_JOB_ID}.XXXXXXXX" 2>/dev/null)"
verified=0
trap '
    if [[ "$verified" == 1 ]]; then
        rm -rf -- "$scratch"
    else
        echo "Unverified results. Recover job-owned scratch by job ID while allocated." >&2
    fi
' EXIT
export TMPDIR="$scratch"
export XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/mpl"
export NUMBA_CACHE_DIR="$scratch/numba" PYTHONPYCACHEPREFIX="$scratch/pycache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export PYTHONPATH="$checkout:$checkout/fast-pysf"
export MPLBACKEND=Agg SDL_VIDEODRIVER=dummy CUDA_VISIBLE_DEVICES=""
export ROBOT_SF_DISABLE_MODEL_DOWNLOADS=1

cd -- "$checkout"
# Upstream diagnostics can contain absolute paths. Keep both streams in the job's
# private durable log. Noclobber prevents two jobs from sharing a destination.
if ! (
    set -o noclobber
    "$checkout/.venv/bin/python" -m tests.validation.issue_10540_speed_cap_campaign run \
        --config configs/benchmarks/issue_10540_equal_caps_v1.yaml \
        --source-head "$source_head" --checkpoint-receipt "$staging_receipt" \
        --scratch "$scratch" --output "$results" >"$results_log" 2>&1
); then
    echo "Campaign refused or failed. No verified matched result was published." >&2
    exit 1
fi
[[ -s "$results/COMPLETE" ]] || exit 1
verified=1
echo "Verified matched results for Slurm job $SLURM_JOB_ID."
