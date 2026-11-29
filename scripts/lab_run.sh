#!/usr/bin/env bash
# Run the DeepSeek evaluation inside a BITS lab notebook (Prayogshala, A100, NVIDIA driver 535).
# Run from the repository folder:   bash scripts/lab_run.sh
# Ollama 0.12.6 is the newest build that accepts the lab driver. Never upgrade it.
set -euo pipefail

OLLAMA_DIR="$HOME/ollama012"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/tmp/ollama_models}"   # /tmp is wiped on restart: the model is pulled again
MODEL_TAG="deepseek-r1:14b"
MODEL_KEY="deepseek-r1-14b"

echo "== 1. Ollama 0.12.6"
if [ ! -x "$OLLAMA_DIR/bin/ollama" ]; then
  mkdir -p "$OLLAMA_DIR" && cd "$OLLAMA_DIR"
  curl -fL -o o.tgz https://github.com/ollama/ollama/releases/download/v0.12.6/ollama-linux-amd64.tgz
  tar -xzf o.tgz && rm o.tgz
  cd - >/dev/null
fi
if ! curl -fs http://localhost:11434/api/version >/dev/null; then
  nohup "$OLLAMA_DIR/bin/ollama" serve > "$OLLAMA_DIR/serve.log" 2>&1 &
  sleep 10
fi
grep -i "inference compute" "$OLLAMA_DIR/serve.log" || true     # must say library=cuda, not cpu
"$OLLAMA_DIR/bin/ollama" version || true

echo "== 2. Pull $MODEL_TAG"
"$OLLAMA_DIR/bin/ollama" pull "$MODEL_TAG"

echo "== 3. Python environment"
python3 -m venv .venv-lab
# shellcheck disable=SC1091
source .venv-lab/bin/activate
pip install -q -r requirements.txt

echo "== 4. Tests and checks (no model calls)"
python -m pytest -q tests
python evaluate.py --check-golden
python token_count.py --all

echo "== 5. Smoke test, 2 cases"
python evaluate.py --model "$MODEL_KEY" --prompt defect_classifier --limit 2 --out eval/_smoke

echo "== 6. Full evaluation"
python evaluate.py --model "$MODEL_KEY" --prompt all --all-versions --repair

echo "== 7. Package results"
tar -czf deepseek_results.tgz eval/results/"$MODEL_KEY" eval/results/summary.csv
echo "Done. Download deepseek_results.tgz from the notebook file browser."
