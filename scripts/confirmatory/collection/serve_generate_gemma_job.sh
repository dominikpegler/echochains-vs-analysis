#!/bin/bash
#SBATCH --job-name=serve-generate-gemma-4-31b
#SBATCH --partition=zen3_0512_a100x2
#SBATCH --qos=zen3_0512_a100x2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2                 # full node: both A100 (2 x 40 GB) for TP=2
#SBATCH --time=3-00:00:00            # QOS max; use e.g. 00:30:00 for a first test
#SBATCH --output=%x-%j.log
##SBATCH --account=pXXXXX            # optional, otherwise default project is used

# ---- adjust these ----------------------------------------------------------
# Slurm runs a spooled copy, so BASH_SOURCE points at /var/spool/...;
# search upward from the submission directory for the repo root.
submit_dir="${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO_ROOT=""
_search="$submit_dir"
for _ in 1 2 3 4; do
  if [[ -x "$_search/scripts/confirmatory/collection/serve_model_and_generate.sh" ]]; then
    REPO_ROOT="$_search"
    break
  fi
  _search="$(dirname "$_search")"
done
if [[ -z "$REPO_ROOT" ]]; then
  echo "error: cannot find the repo from $submit_dir" >&2
  echo "       submit from the repo root or from scripts/confirmatory/collection/" >&2
  exit 1
fi
RUN_SCRIPT="$REPO_ROOT/scripts/confirmatory/collection/serve_model_and_generate.sh"   # your path
MODEL="google/gemma-4-31B-it"                      # check the exact HF id
SERVED_NAME="gemma-4-31b-it"
PORT=8892
# ----------------------------------------------------------------------------

module purge
module load miniconda3/24.1.2
eval "$(conda shell.bash hook)"
export VLLM_ENV="${VLLM_ENV:-$DATA/envs/vllm_env}"
conda activate "$VLLM_ENV" || {
  echo "error: cannot activate $VLLM_ENV (set VLLM_ENV to override)" >&2
  exit 1
}

# Keep the weights out of the small $HOME quota
export HF_HOME="${DATA:-$HOME}/hf_cache"

echo "Job:        $SLURM_JOB_ID on $(hostname)"
echo "Partition:  $SLURM_JOB_PARTITION  QOS: $SLURM_JOB_QOS"
echo "GPUs:       $CUDA_VISIBLE_DEVICES"
echo "Endpoint:   http://localhost:$PORT/v1"
nvidia-smi -L

# Serve gemma-4-31B-it, then run all 12 task x condition cells against it.
# Decoding is passed explicitly because the short served name is not in the
# generator's VENDOR_DECODE table (Gemma 4 card: temperature 1.0, top_p 0.95).
# --rerun-failed-pass: after the first pass, finish paused cells and retry
# the chains recorded as failed, all against the same running server.
exec "$RUN_SCRIPT" \
  --model "$MODEL" \
  --served-name "$SERVED_NAME" \
  --port "$PORT" \
  --tp 2 \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-mem-util 0.97 \
  --temperature 1.0 \
  --top-p 0.95 \
  --rerun-failed-pass \
  --nworkers 32
