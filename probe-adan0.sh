#!/bin/bash
set -eu
cd /home/ubuntu/webapp/MORNINGSTAR/ADAN0
umask 077
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2
d=reports/adan_v3/bridge48
mkdir -p "$d"
exec 9>"$d/lock"
flock -n 9 || { echo "Diagnostic déjà actif"; exit 1; }
export PYTHON_DOTENV_DISABLED=1 OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR="$PWD/.adan-ml/numba" MPLCONFIGDIR="$PWD/.adan-ml/mpl"
for py in .adan-ml/venv/bin/python /home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python .venv-mlflow/bin/python .venv/bin/python python3.12 python3; do
    if "$py" -c 'import importlib,importlib.metadata as m; names={"torch":"torch","gymnasium":"gymnasium","stable_baselines3":"stable-baselines3","sb3_contrib":"sb3-contrib","pandas":"pandas","pyarrow":"pyarrow","yaml":"PyYAML","pandas_ta":"pandas-ta"}; versions={}; [(importlib.import_module(k),versions.__setitem__(k,m.version(v))) for k,v in names.items()]; print("Dépendances importées:",versions)' 2>/dev/null; then
        echo "Python $py"
        log="$d/host_$$.log"
        "$py" scripts/validation/probe_48h.py >"$log" 2>&1 || { tail -n 1 "$log"; exit 1; }
        tail -n 1 "$log"
        exit 0
    fi
done
echo "Environnement ML incomplet ou absent"
exit 2
