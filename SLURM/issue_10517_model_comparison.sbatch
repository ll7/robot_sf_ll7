#!/usr/bin/env bash
#SBATCH --job-name=rsf-10517-models
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00

# Supply an absolute --output in the durable results root at submission.
set +x
set -euo pipefail
umask 077

refuse() {
  printf '%s\n' "$1" >&2
  exit 2
}

[[ $# == 3 ]] || refuse 'Pass the shared checkout, full source SHA and durable results root.'
checkout=$1
source_sha=$2
results_root=$3
[[ "$checkout" == /* && "$results_root" == /* && "$source_sha" =~ ^[a-f0-9]{40}$ ]] ||
  refuse 'Absolute directories and a full source SHA are required.'
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ && "${SLURM_CPUS_PER_TASK:-}" == 8 ]] ||
  refuse 'Expected one Slurm job with eight allocated CPUs.'
[[ -d "$results_root" && -w "$results_root" ]] || refuse 'The durable results directory must already exist and be writable.'
[[ "$(git -C "$checkout" rev-parse --verify HEAD 2>/dev/null)" == "$source_sha" ]] ||
  refuse 'The shared checkout does not match the requested source SHA.'
[[ -x "$checkout/.venv/bin/python" ]] || refuse 'The shared checkout needs a prebuilt ORCA environment.'

workdir=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/rsf-10517.XXXXXXXX" 2>/dev/null) ||
  refuse 'Could not create private scratch.'
verified=0
trap 'if [[ "$verified" == 1 ]]; then
        if ! rm -rf -- "$workdir" 2>/dev/null || [[ -e "$workdir" ]]; then
          printf "Verified results, but scratch cleanup failed for job %s.\n" "$SLURM_JOB_ID" >&2
          exit 2
        fi
      else
        printf "Acquisition incomplete for job %s. Private scratch retained where supported.\n" "$SLURM_JOB_ID" >&2
      fi' EXIT

result="$results_root/$source_sha-$SLURM_JOB_ID"
mkdir -- "$result" 2>/dev/null || refuse 'The destination must be a new job directory.'
mkdir -- "$workdir/cache" "$workdir/tmp" 2>/dev/null || refuse 'Could not prepare scratch directories.'
cd "$checkout" 2>/dev/null || refuse 'Could not enter the pinned checkout.'

# Start with a minimal environment so inherited credentials and numerical overrides never enter the run.
if ! env -i PATH="/usr/bin:/bin" LC_ALL=C.UTF-8 PYTHONPATH="$checkout" \
  TMPDIR="$workdir/tmp" XDG_CACHE_HOME="$workdir/cache" PYTHONPYCACHEPREFIX="$workdir/cache/python" \
  NUMBA_CACHE_DIR="$workdir/cache/numba" MPLCONFIGDIR="$workdir/cache/mpl" \
  ROBOT_SF_ARTIFACT_ROOT="$workdir/artifacts" LOGURU_AUTOINIT=False PYGAME_HIDE_SUPPORT_PROMPT=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg SDL_VIDEODRIVER=dummy \
  "$checkout/.venv/bin/python" -m tests.validation.issue_10517_model_comparison campaign \
  --source-sha "$source_sha" --scratch "$workdir/native" --output "$workdir/results" 2>/dev/null; then
  refuse 'The native acquisition did not satisfy the campaign contract.'
fi

expected=(analysis.json hsfm_slow.jsonl provenance.json sf_slow.jsonl sf_typical.jsonl witness.json SHA256SUMS)
for file in "${expected[@]}"; do
  [[ -s "$workdir/results/$file" ]] || refuse 'An expected output is absent.'
  cp -- "$workdir/results/$file" "$result/$file" 2>/dev/null || refuse 'Durable copy failed.'
  cmp -s -- "$workdir/results/$file" "$result/$file" || refuse 'Durable copy differs from scratch.'
done
(cd "$result" && sha256sum --strict -c SHA256SUMS) || refuse 'Durable checksum verification failed.'
(cd "$result" && sha256sum SHA256SUMS > .verified && mv .verified VERIFIED) 2>/dev/null ||
  refuse 'Could not seal the verified result directory.'
verified=1
printf 'Verified 450 paired development episodes for job %s at source %s.\n' "$SLURM_JOB_ID" "$source_sha"
