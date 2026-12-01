#!/bin/bash
#SBATCH --job-name=resume-llama-fic017
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.log
# Resume one cell at replicate 0 against a freshly served Llama-3.1-8B.
#
# Used by scripts/tmp/chain_repair_llama_hop.py after a hop response has been
# injected into the response cache.  Unlike the full job runner, this touches
# only take_inspiration / uniform_list: the other cells are complete and would
# only be read and skipped, and the server would be restarted for nothing.
# The generator still walks the cell's 450 chains, skips the 449 complete ones,
# and continues the repaired chain from its last cached hop.
#
# Submit from the repo root or from scripts/confirmatory, after a repair:
#   sbatch --account=p201444 scripts/tmp/resume_one_cell_llama.sh

set -euo pipefail

submit_dir="${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO_ROOT=""
_search="$submit_dir"
for _ in 1 2 3 4; do
  if [[ -x "$_search/scripts/confirmatory/serve_model.sh" ]]; then
    REPO_ROOT="$_search"
    break
  fi
  _search="$(dirname "$_search")"
done
if [[ -z "$REPO_ROOT" ]]; then
  echo "error: cannot find the repo from $submit_dir" >&2
  echo "       submit from the repo root or from scripts/confirmatory/" >&2
  exit 1
fi

module --force purge
module load EESSI/2025.06
module load Miniforge3/25.3.0-3
eval "$(conda shell.bash hook)"
export VLLM_ENV="${VLLM_ENV:-$DATA/envs/vllm_env}"
conda activate "$VLLM_ENV" || {
  echo "error: cannot activate $VLLM_ENV (set VLLM_ENV to override)" >&2
  exit 1
}

export HF_HOME="${DATA:-$HOME}/hf_cache"
export SLURM=0   # serve_model.sh must run inline inside this allocation

MODEL="meta-llama/Llama-3.1-8B-Instruct"
SERVED_NAME="Llama-3.1-8B"
PORT=8892
API_KEY="${API_KEY:-local}"
ENDPOINT="http://localhost:$PORT/v1"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-1800}"

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "stopping server (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Job:       $SLURM_JOB_ID on $(hostname)"
echo "Repo:      $REPO_ROOT"
echo "Model:     $MODEL (as $SERVED_NAME) on $ENDPOINT"
nvidia-smi -L

"$REPO_ROOT/scripts/confirmatory/serve_model.sh" \
  --model "$MODEL" \
  --served-name "$SERVED_NAME" \
  --port "$PORT" \
  --tp 1 \
  --dtype bfloat16 \
  --max-model-len 16384 \
  --gpu-mem-util 0.97 \
  --api-key "$API_KEY" &
SERVER_PID=$!

echo "waiting for the endpoint (timeout ${SERVER_TIMEOUT}s)"
ready=0
deadline=$((SECONDS + SERVER_TIMEOUT))
while (( SECONDS < deadline )); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "error: the server process exited before becoming ready" >&2
    exit 1
  fi
  if python - "$PORT" "$SERVED_NAME" "$API_KEY" <<'PY'
import json, sys, urllib.request
port, name, key = sys.argv[1:4]
req = urllib.request.Request(
    f"http://localhost:{port}/v1/models",
    headers={"Authorization": f"Bearer {key}"})
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.load(resp)
except Exception:
    sys.exit(1)
sys.exit(0 if name in [m.get("id") for m in data.get("data", [])] else 1)
PY
  then
    ready=1
    break
  fi
  sleep 10
done
if (( ! ready )); then
  echo "error: the endpoint did not become ready within ${SERVER_TIMEOUT}s" >&2
  exit 1
fi
echo "endpoint ready: $ENDPOINT"

export OPENAI_BASE_URL="$ENDPOINT"
export OPENAI_API_KEY="$API_KEY"

python "$REPO_ROOT/scripts/confirmatory/generate_chains_confirmatory.py" \
  --backend openai_compatible \
  --model "$SERVED_NAME" \
  --task take_inspiration \
  --condition uniform_list \
  --replicate 0 \
  --chains 5 \
  --hops 200 \
  --max-retries 3 \
  --partial-flush-every 25 \
  --workers 32 \
  --temperature 0.6 \
  --top-p 0.9

echo "cell run finished; check the base FAILED_MSG_* record and the status"
