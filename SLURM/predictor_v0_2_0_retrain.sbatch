#!/usr/bin/env bash
# Full retrain of the 0.2.0 pedestrian predictor from a clean clone at a pinned commit.
# PREPARED, NOT SUBMITTED. Site partition/QoS comes from the private overlay.
#
# Recipe: configs/training/predictive/predictor_v0_2_0_world_residual.yaml (world, held-out
# families, seed band, collection, residual head, early stopping, constant-velocity gate).
# Steps: clone -> checkout pinned commit -> refuse a dirty tree -> sync the job-owned
# environment -> draw or accept a master seed -> split -> collect (one process per shard)
# -> merge -> train (GPU) -> evaluate on the held-out test set -> for a recipe that names
# acceptance.development_seeds, collect and evaluate those development seeds as well.
# Datasets, checkpoint and reports go to RUN_DIR on durable storage; the clone and caches
# live in a job-owned WORKDIR.
#
# Usage:
#   sbatch --output=/durable/results/%j-predictor-v0-2-0.out \
#     SLURM/predictor_v0_2_0_retrain.sbatch <repo-url> <40-hex commit> <new run dir>
# Optional environment:
#   MASTER_SEED            master seed in 100000-199999 (default: drawn and logged)
#   BASELINE_CHECKPOINTS   space-separated label=path checkpoints also scored on the test set
#                          (and on the development seeds)
#   UV                     uv executable (default: uv on PATH)
#   UV_CACHE_DIR           uv cache (default: inside WORKDIR)
#   RECIPE                 recipe path inside the clone (default below; a smoke recipe may
#                          be an absolute path; its SHA-256 goes into the run record)
#
#SBATCH --job-name=rsf_predictor_v0_2_0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=output/slurm/%j-predictor-v0-2-0.out
set -euo pipefail

REPO_URL="${1:?repository URL required}"
PINNED_COMMIT="${2:?pinned 40-hex commit required}"
RUN_DIR="${3:?new durable run directory required}"
RECIPE="${RECIPE:-configs/training/predictive/predictor_v0_2_0_world_residual.yaml}"
UV="${UV:-uv}"

if [[ ! "$PINNED_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Pinned commit must be a full 40-hex SHA: $PINNED_COMMIT" >&2
  exit 2
fi
if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to reuse run directory: $RUN_DIR" >&2
  exit 2
fi
if [[ -n "${MASTER_SEED:-}" && ! "$MASTER_SEED" =~ ^1[0-9]{5}$ ]]; then
  echo "MASTER_SEED must be in 100000-199999" >&2
  exit 2
fi
mkdir -p -- "$(dirname -- "$RUN_DIR")"
mkdir -- "$RUN_DIR"
RUN_DIR="$(cd -- "$RUN_DIR" && pwd)"

WORKDIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}/$USER}/job-${SLURM_JOB_ID:-local-$$}"
mkdir -p -- "$WORKDIR"
RESULTS_VERIFIED=0
trap '
  if [[ "$RESULTS_VERIFIED" == 1 ]]; then
    cd / && rm -rf -- "$WORKDIR"
  else
    printf "WORKDIR kept: %s\nReason: results were not verified.\n" "$WORKDIR" >&2
  fi
' EXIT
export TMPDIR="$WORKDIR/tmp" UV_CACHE_DIR="${UV_CACHE_DIR:-$WORKDIR/uv-cache}"
export XDG_CACHE_HOME="$WORKDIR/cache"
mkdir -p -- "$TMPDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export LOGURU_LEVEL=WARNING

record() {
  # record <status>: write the run record (JSON) from the current shell state.
  STATUS="$1" "${PY:-python3}" - "$RUN_DIR/run_record.json" <<'PY'
import json, os, sys, datetime
path = sys.argv[1]
record = json.load(open(path)) if os.path.exists(path) else {}
record.update({
    "schema_version": "predictor_retrain_run_record.v1",
    "status": os.environ["STATUS"],
    "updated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    "repo_url": os.environ["REPO_URL"],
    "pinned_commit": os.environ["PINNED_COMMIT"],
    "checked_out_commit": os.environ.get("CHECKED_OUT", ""),
    "recipe": os.environ["RECIPE"],
    "recipe_sha256": os.environ.get("RECIPE_SHA256", ""),
    "master_seed": int(os.environ["MASTER_SEED"]) if os.environ.get("MASTER_SEED") else None,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    "run_dir": os.environ["RUN_DIR"],
})
json.dump(record, open(path, "w"), indent=2)
PY
}
export REPO_URL PINNED_COMMIT RUN_DIR RECIPE
record started
trap 'record failed || true' ERR

SRC="$WORKDIR/src"
git clone --quiet --no-checkout -- "$REPO_URL" "$SRC"
git -C "$SRC" checkout --quiet --detach "$PINNED_COMMIT"
CHECKED_OUT="$(git -C "$SRC" rev-parse --verify HEAD)"
export CHECKED_OUT
if [[ "$CHECKED_OUT" != "$PINNED_COMMIT" ]]; then
  record refused_commit_mismatch
  echo "Checked-out commit $CHECKED_OUT differs from $PINNED_COMMIT" >&2
  exit 2
fi
cd "$SRC"
"$UV" sync --frozen --extra training --extra benchmark
if [[ -n "$(git status --porcelain --untracked-files=all)" ]]; then
  record refused_dirty_tree
  git status --short >&2
  echo "Refusing a dirty tree at the pinned commit" >&2
  exit 2
fi
PY="$SRC/.venv/bin/python"
RECIPE_SHA256="$(sha256sum -- "$RECIPE" | cut -d' ' -f1)"
export RECIPE_SHA256
STEP=("$PY" scripts/training/predictor_v0_2_0_retrain.py)

if [[ -z "${MASTER_SEED:-}" ]]; then
  MASTER_SEED="$("${STEP[@]}" draw-master)"
fi
export MASTER_SEED
record running

# Training seeds come from the training band only; no evaluation or sealed list is read.
"${STEP[@]}" split --recipe "$RECIPE" --master-seed "$MASTER_SEED" --out "$RUN_DIR/split"

mkdir -- "$RUN_DIR/data" "$RUN_DIR/logs"
PROCS="${SLURM_CPUS_PER_TASK:-8}"
collect_shards() {
  # collect_shards <manifest dir> <data dir>: one collector process per shard manifest.
  find "$1" -name '*_shard*.yaml' -print0 | sort -z |
    xargs -0 -P "$PROCS" -I{} sh -c '
      name=$(basename "$1" .yaml)
      "$2" scripts/training/predictor_v0_2_0_retrain.py collect --recipe "$3" \
        --manifest "$1" --output "$4/$name.npz" > "$5/logs/$name.log" 2>&1
    ' _ {} "$PY" "$RECIPE" "$2" "$RUN_DIR"
}
collect_shards "$RUN_DIR/split" "$RUN_DIR/data"

for role in train val test; do
  "${STEP[@]}" merge --out "$RUN_DIR/data/$role.npz" "$RUN_DIR/data/${role}"_shard*.npz
done

"${STEP[@]}" train --recipe "$RECIPE" --train "$RUN_DIR/data/train.npz" \
  --val "$RUN_DIR/data/val.npz" --output-dir "$RUN_DIR/training" --seed "$MASTER_SEED" \
  > "$RUN_DIR/logs/train.log" 2>&1

evaluate_on() {
  # evaluate_on <dataset> <report>: the new checkpoint and any baselines, gate per group.
  local args=(evaluate --recipe "$RECIPE" --dataset "$1"
    --checkpoint "new=$RUN_DIR/training/predictive_model.pt" --candidate new --out "$2")
  local spec
  for spec in ${BASELINE_CHECKPOINTS:-}; do
    args+=(--checkpoint "$spec")
  done
  "${STEP[@]}" "${args[@]}"
}
evaluate_on "$RUN_DIR/data/test.npz" "$RUN_DIR/test_evaluation.json"

# Development seeds (1001-1200 only, as the recipe names them), same drivers and gate groups.
DEV_FILES=()
if "$PY" -c 'import sys, yaml
sys.exit(0 if (yaml.safe_load(open(sys.argv[1])).get("acceptance") or {}).get("development_seeds") else 1)' "$RECIPE"; then
  "${STEP[@]}" dev-split --recipe "$RECIPE" --master-seed "$MASTER_SEED" --out "$RUN_DIR/dev_split"
  mkdir -- "$RUN_DIR/dev_data"
  collect_shards "$RUN_DIR/dev_split" "$RUN_DIR/dev_data"
  "${STEP[@]}" merge --out "$RUN_DIR/dev_data/dev.npz" "$RUN_DIR/dev_data"/dev_shard*.npz
  evaluate_on "$RUN_DIR/dev_data/dev.npz" "$RUN_DIR/dev_evaluation.json"
  DEV_FILES=(dev_split/dev_split_summary.json dev_data/dev.npz dev_evaluation.json)
fi

for required in split/split_summary.json data/train.npz data/val.npz data/test.npz \
  training/predictive_model.pt training/training_summary.json test_evaluation.json \
  "${DEV_FILES[@]}"; do
  [[ -s "$RUN_DIR/$required" ]] || { record incomplete; echo "Missing $required" >&2; exit 1; }
done
(cd "$RUN_DIR" && sha256sum split/split_summary.json data/*.npz training/predictive_model.pt \
  training/training_summary.json test_evaluation.json "${DEV_FILES[@]}" > SHA256SUMS)
RESULTS_VERIFIED=1
record complete
echo "Run complete: $RUN_DIR (gate in test_evaluation.json and, if run, dev_evaluation.json)"
