#!/bin/bash
#SBATCH --job-name=resume-qwen-repair
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.log

# Resume the three Qwen uniform_list cells at replicate 1 with the opt-in
# structural-repair hook.  The current round-2 FAILED records are archived
# first (as .json.hop<N>.original), so the plain resume does not skip them.
# The chains replay the round-1 injected hop from cache, call the model for
# the next hop, and the hook accepts the narrow structural breaks.
#
# Submit from the repo root or scripts/tmp:
#   sbatch --account=p201444 scripts/tmp/resume_qwen_repair_cells.sh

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
  echo "       submit from the repo root or from scripts/tmp/" >&2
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
export SLURM=0

MODEL="Qwen/Qwen3-32B"
SERVED_NAME="Qwen3-32B"
PORT=8892
API_KEY="${API_KEY:-local}"
ENDPOINT="http://localhost:$PORT/v1"
SERVER_TIMEOUT="${SERVER_TIMEOUT:-1800}"
DATA_ROOT="/data/fs201444/dp27730/data_export/echochains-vs-analysis"
LOGS_ROOT="$DATA_ROOT/data/confirmatory/logs"
CACHE_ROOT="$DATA_ROOT/data/confirmatory/cache"
SEEDS_FILE="$DATA_ROOT/data/confirmatory/corpus/sampler/vs_confirmatory_seeds_final.jsonl"
TARGETS="$REPO_ROOT/scripts/tmp/qwen_round2_failures.txt"
GENERATOR="$REPO_ROOT/scripts/confirmatory/generate_chains_confirmatory.py"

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
echo "Data:      $DATA_ROOT"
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

# Archive the round-2 FAILED records so the replicate-1 resume reruns them.
python - "$LOGS_ROOT" "$TARGETS" <<'PY'
import json
import sys
from pathlib import Path

logs_root = Path(sys.argv[1])
targets_path = Path(sys.argv[2])
model_root = logs_root / "Qwen3-32B" / "confirmatory"
for raw in targets_path.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    task, condition, seed, chain = line.split()
    cell = model_root / task / condition
    record = cell / f"FAILED_MSG_{seed}_chain_{int(chain):03d}_rep1.json"
    if not record.exists():
        print(f"archive: no record {record.name} (already archived or completed)")
        continue
    failed_hop = json.loads(record.read_text(encoding="utf-8")).get("failed_hop")
    target = record.with_name(record.name + f".hop{failed_hop}.original")
    counter = 1
    while target.exists():
        target = record.with_name(
            record.name + f".hop{failed_hop}.{counter}.original")
        counter += 1
    record.rename(target)
    print(f"archived {record.name} -> {target.name}")
PY

for task in paraphrase improve take_inspiration; do
  echo "=== resume $task / uniform_list at replicate 1 ==="
  python "$GENERATOR" \
    --backend openai_compatible \
    --model "$SERVED_NAME" \
    --task "$task" \
    --condition uniform_list \
    --replicate 1 \
    --chains 5 \
    --hops 200 \
    --max-retries 3 \
    --partial-flush-every 25 \
    --workers 32 \
    --temperature 0.7 \
    --top-p 0.8 \
    --repair-structural \
    --logs-root "$LOGS_ROOT" \
    --cache-root "$CACHE_ROOT" \
    --seeds-file "$SEEDS_FILE"
done

echo "resume finished; run --status --model Qwen3-32B to verify"
