#!/bin/bash
# Finite fallback, same pre-registered gate. No 500K/heavy job is launched by this script.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)";cd "$REPO"
PY="$REPO/../miniconda3/envs/trading_env/bin/python"
export PYTHONPATH="$REPO/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TMPDIR="$REPO/data/observability"
if [[ "${1:-}" != '--worker' ]];then
 PID=data/observability/doge_gate.pid
 if [[ -f "$PID" ]] && kill -0 "$(cat "$PID")" 2>/dev/null;then echo "DOGE job already active $(cat "$PID")";exit 0;fi
 nohup bash "$0" --worker >> data/observability/doge_gate_pipeline.log 2>&1 < /dev/null &
 echo "$!" > "$PID";echo "DOGE detached PID=$!";exit 0
fi
for tf in 1h 4h;do
 for split in train val;do
  DATA="data/plan_dataset/spot_diagnostics/doge_${tf}_${split}_v1"
  # A train generation may have been launched before this restartable wrapper.
  while "$PY" - "$tf" "$split" <<'PY'
import sys,psutil
found=False
for p in psutil.process_iter(['name','cmdline']):
 c=p.info['cmdline'] or []
 if not (p.info['name'] or '').startswith('python'):continue
 if 'adan_trading_bot.offline.build_plan_dataset' in c and '--asset' in c and 'DOGEUSDT' in c:
  try:found=found or (c[c.index('--decision-timeframe')+1]==sys.argv[1] and c[c.index('--split')+1]==sys.argv[2])
  except ValueError:pass
sys.exit(0 if found else 1)
PY
  do sleep 3;done
  if [[ ! -f "$DATA/manifest.json" ]];then
   "$PY" -u -m adan_trading_bot.offline.build_plan_dataset --asset DOGEUSDT --decision-timeframe "$tf" \
     --split "$split" --stride 1 --max-states 3200 --diagnostic-unverified-fees --output "$DATA" \
     > "data/observability/doge_${tf}_${split}_build.log" 2>&1
  fi
 done
 "$PY" -u scripts/diagnostics/model_economic_gate.py \
   --train "data/plan_dataset/spot_diagnostics/doge_${tf}_train_v1" \
   --val "data/plan_dataset/spot_diagnostics/doge_${tf}_val_v1" \
   --output "data/observability/model_delivery/doge_${tf}_gate" \
   > "data/observability/doge_${tf}_gate.log" 2>&1
done
"$PY" - <<'PY'
import json
from pathlib import Path
p=Path('data/observability/execution_model_state.json');s=json.loads(p.read_text())
results={tf:json.loads(Path(f'data/observability/model_delivery/doge_{tf}_gate/gate_report.json').read_text()) for tf in ('1h','4h')}
s['phases']['doge_fallback']={'status':'PASS' if any(r['heavy_training_authorized'] for r in results.values()) else 'FAIL',
 'log':'data/observability/doge_gate_pipeline.log','result':{tf:{'decision':r['decision'],'train_pairs':r['train_pairs'],
 'val_pairs':r['val_pairs'],'models':r['models']} for tf,r in results.items()}}
p.write_text(json.dumps(s,indent=2)+'\n')
print({tf:r['decision'] for tf,r in results.items()})
PY
