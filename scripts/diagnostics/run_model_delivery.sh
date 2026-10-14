#!/bin/bash
# Restartable small mechanical learning continuation; NEVER starts heavy/500K trading.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
PYTHON="$REPO/../miniconda3/envs/trading_env/bin/python"
PID_FILE="$REPO/data/observability/model_delivery.pid"
LOG_FILE="$REPO/data/observability/model_delivery_training.log"
if [[ "${1:-}" != "--worker" ]]; then
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    printf 'Existing job PID %s (check /proc/PID/cmdline before stopping)\n' "$(cat "$PID_FILE")"
    exit 0
  fi
  nohup bash "$0" --worker >> "$LOG_FILE" 2>&1 < /dev/null &
  echo "$!" > "$PID_FILE"
  printf 'Detached model job PID=%s log=%s\n' "$!" "$LOG_FILE"
  exit 0
fi
export PYTHONPATH="$REPO/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$REPO/data/observability"
OUT="$REPO/models/system_one_controlled_v1"
mkdir -p "$OUT"
if [[ ! -f "$OUT/last.pt" ]]; then
  cp "$REPO/models/observability_supervised_smoke/last.pt" "$OUT/last.pt"
  cp "$REPO/models/observability_supervised_smoke/best.pt" "$OUT/best.pt"
fi
"$PYTHON" -u -m adan_trading_bot.offline.train_plan_system_one \
  --train data/plan_dataset/spot_diagnostics/train_sample_v1 \
  --val data/plan_dataset/spot_diagnostics/val_sample_v1 \
  --out models/system_one_controlled_v1 --resume --steps 240 --batch 64 \
  --eval-every 40 --ckpt-every 40 --early-stopping-evals 3 --seed 1729
"$PYTHON" -m adan_trading_bot.models.plan_inference \
  --checkpoint models/system_one_controlled_v1/best_calibrated.pt \
  --report data/observability/controlled_model_prediction.json
"$PYTHON" - <<'PY'
import json
from pathlib import Path
p=Path('data/observability/execution_model_state.json');s=json.loads(p.read_text())
reports=sorted(Path('models/system_one_controlled_v1').glob('report_*.json'),key=lambda p:int(p.stem.split('_')[-1]))
r=json.loads(reports[-1].read_text())
s['phases']['supervised_model']={'status':'PASS','log':'data/observability/model_delivery_training.log',
 'result':{'checkpoint':'models/system_one_controlled_v1/best_calibrated.pt','updates':r['steps'],
 'train_metrics':r['train_metrics'],'val_metrics':r['val_calibrated'],'beats_prior':r['beats_prior_baseline'],
 'fee_verified':False,'heavy_training':False,'scope':'bounded mechanical learning, not economic authorization'}}
s['phases']['inference_delivery']={'status':'PASS','log':'data/observability/controlled_model_prediction.json',
 'result':json.loads(Path('data/observability/controlled_model_prediction.json').read_text())}
p.write_text(json.dumps(s,indent=2)+'\n')
PY
