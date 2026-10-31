#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_logs.py — Agente ADAN de la flotte : analyse de santé MLOps
« mémoire + cerveau + mains » (pattern : scripts/twin_orchestrator.py, version ADAN).

  MÉMOIRE  : SQLite adan_metrics.db (agrégation SQL, idempotent). N'écrit QUE là
             et dans reports/adan/*.md — lecture SEULE de tout artefact d'entraînement
             (data/, models/, logs/). data/plan_dataset/test* scellé : JAMAIS lu.
             Frais 0.5%/0.2% = scénarios (fee_verified=false) — pas d'exécution réelle.
  CERVEAU  : LLM local STATELESS, résumé compact < 2000 tokens (jamais les logs bruts).
             HTTP != 200 ou JSON malformé -> repli déterministe, le rapport continue.
  MAINS    : ce script (stdlib uniquement : urllib, sqlite3, json, glob, pathlib, re, hashlib, shutil).

USAGE :
  python3 scripts/analyze_logs.py run                    # cerveau une fois
  python3 scripts/analyze_logs.py run --skip-brain       # 100% déterministe
  python3 scripts/analyze_logs.py run --db /tmp/x.db --max-summary-chars 8000
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG — SEULE section où ADAN est codé en dur. Un autre projet réutilise
# ce squelette en remplaçant SOURCES / PROC_PATTERNS / ENDPOINTS / specs.
# ═══════════════════════════════════════════════════════════════════════════

SOURCE_TAG = "analyze_logs"          # colonne `source` de la table metrics
REPO = Path(__file__).resolve().parents[1]
DB_DEFAULT = REPO / "adan_metrics.db"
REPORTS_DIR = REPO / "reports" / "adan"
HTTP_TIMEOUT_S = 120                 # endpoints & cerveau (charge machine 40-50)
SUMMARY_TOKEN_RATIO = 4.0            # estimation tokens ≈ chars / 4
TOKEN_BUDGET = 2000                  # résumé < 2000 tokens par appel cerveau

# --- artefacts ADAN (lecture seule) ---------------------------------------
SOURCES = [   # (name, path relatif, kind) — kind : json | jsonl
    ("auto_state", "data/observability/AUTO_STATE.json", "json"),
    ("sel_ext_5000", "data/observability/long5000/selection_test_extended.jsonl", "jsonl"),
    ("ab_1729", "data/observability/interaction_ab.json", "json"),
    ("ab_2718", "data/observability/interaction_ab_seed2718.json", "json"),
    ("ab_3407", "data/observability/interaction_ab_seed3407.json", "json"),
    ("directional", "data/observability/directional_metric.json", "json"),
    ("challenger", "data/observability/challenger_benchmark.json", "json"),
    ("report_5000", "models/plan_system_one_v2_long/cascade_seed1729/report_5000.json", "json"),
    ("report_300", "models/plan_system_one_v2/cascade_seed1729/report_300.json", "json"),
]
RUNS_GLOB = "data/observability/runs/*/summary.json"   # optionnel (si présent)

LOG_DIR = "logs"
LOG_WINDOW_S = 3600                  # fichiers modifiés dans la dernière heure
LOG_TAIL_LINES = 2000                # tail 2000 lignes / fichier
LOG_TAIL_BYTES = 512 * 1024          # lecture par la fin (rapide)
LOG_ERROR_RE = re.compile(r"\b(ERROR|CRITICAL)\b|Traceback")
LOG_EXTS = (".log", ".json", ".jsonl", ".txt", ".out")   # .gz et .pid écartés

PROC_PATTERNS = {                    # name -> sous-chaînes à trouver dans /proc/*/cmdline
    "backend": ["uvicorn", "app.main"],
    "pipeline": ["scripts/auto/pipeline.py"],
    "train": ["train_plan_system_one"],
}
_COMM_HINTS = {                      # fallback si cmdline vide (zombi) : comm = /proc/<pid>/comm
    "backend": ["uvicorn"],
    "pipeline": ["pipeline.py"],
    "train": ["train_plan"],
}
TRAIN_STATE_VALUE = {"R": 1, "S": 0, "D": 0, "T": 2, "t": 2, "Z": 3}   # absent -> 0
PROC_SCAN_BUDGET_S = 90.0            # garde-fou si la machine est saturée (load élevé)

ENDPOINTS = [   # (id, url, requis) ; extracteurs spécifiques dans collect()
    ("health", "http://127.0.0.1:8770/api/health", True),
    ("quant_validate", "http://127.0.0.1:8770/api/quant/validate", True),
    ("data_audit", "http://127.0.0.1:8770/api/quant/data-audit", False),
    ("metrics_validate", "http://127.0.0.1:8770/api/metrics/validate", True),
]

# --- extraction déclarative (chemins JSON dans les payloads déjà chargés) ---
METRIC_SPECS = [   # (metric_key, source_name, json_path, unit)
    ("steps_5000", "report_5000", "config.steps", "count"),
    ("steps_300", "report_300", "config.steps", "count"),
    ("val_nll_outcome_cal_5000", "report_5000", "val_calibrated.nll_outcome", "nats"),
    ("val_nll_outcome_cal_300", "report_300", "val_calibrated.nll_outcome", "nats"),
    ("val_nll_last_history_5000", "report_5000", "history[-1].val_nll_outcome", "nats"),
    ("temperature_outcome", "report_5000", "temperatures.outcome", "ratio"),
    ("directional_delta_nll_full_constrained", "directional",
     "comparisons_vs_5m_only.full_constrained.delta_nll_vs_5m_only", "nats"),
    ("directional_ci_low", "directional",
     "comparisons_vs_5m_only.full_constrained.delta_nll_ci95[0]", "nats"),
    ("directional_ci_high", "directional",
     "comparisons_vs_5m_only.full_constrained.delta_nll_ci95[1]", "nats"),
]
AB_SOURCES = [("1729", "ab_1729"), ("2718", "ab_2718"), ("3407", "ab_3407")]
for _SEED, _SRC in AB_SOURCES:
    METRIC_SPECS.append((f"ab_delta_nll_{_SEED}", _SRC, "nll.delta_B_minus_A_50k", "nats"))
    METRIC_SPECS.append((f"ab_delta_eco_{_SEED}", _SRC, "economics.paired_delta_B_minus_A_r", "r"))

# filtrage de lignes d'un fichier jsonl : première ligne où <where> vaut, puis <path>
ROW_FILTER_SPECS = [   # (metric_key, source_name, where_dict, value_path, unit)
    ("selection_delta_r_2022_fee005", "sel_ext_5000", {"year": 2022, "fee_rt": 0.005, "gate": "train_median"}, "delta_r", "r"),
    ("selection_delta_r_2023_fee005", "sel_ext_5000", {"year": 2023, "fee_rt": 0.005, "gate": "train_median"}, "delta_r", "r"),
]


def _challenger_best_nll(payloads):
    ch = (payloads.get("challenger") or {}).get("challengers")
    if not isinstance(ch, list):
        return None
    vals = []
    for c in ch:
        if isinstance(c, dict):
            v = _resolve(c, "prediction_metrics.50k_subset.nll_outcome")
            if isinstance(v, (int, float)):
                vals.append(float(v))
    return min(vals) if vals else None


def _challenger_n_models(payloads):
    ch = (payloads.get("challenger") or {}).get("challengers")
    return float(len(ch)) if isinstance(ch, list) else None


DERIVERS = {   # (metric_key, unit) -> fn(payloads) -> valeur numérique
    ("challenger_n_models", "count"): _challenger_n_models,
    ("challenger_best_nll", "nats"): _challenger_best_nll,
}

# --- cerveau (contrat EXACT, cf. docstring) --------------------------------
LLM_URL = "http://127.0.0.1:8780/v1/default/chat/completions"
LLM_TOKEN = "10f53ece14511ede17638716e4291beb360bd137c437ad79a371ce57a0445409"
LLM_MAX_TOKENS = 600
LLM_TEMPERATURE = 0.6

SYSTEM_PROMPT = (
    "Tu es un expert MLOps. Voici le résumé agrégé des métriques du bot ADAN0 "
    "(supervised plan model BTC 5m/1h/4h + frais scénarisés ; TEST scellé non lu ; "
    "pas d'exécution réelle). Rédige un rapport de santé du modèle, identifie les "
    "anomalies et propose des optimisations concrètes. Réponds UNIQUEMENT en JSON "
    '{"sante": "OK|WARN|CRIT", "verdict": "...", '
    '"anomalies": [{"quoi","pourquoi","criticite"}], '
    '"optimisations": [{"quoi","attendu"}], "priorites": ["..."].')

# --- seuils d'alerte --------------------------------------------------------
MEM_WARN_MIB = 2048.0
DISK_WARN_PCT, DISK_HIGH_PCT = 80.0, 90.0
LOG_WARN_ERRORS = 100.0


# ═══════════════════════════ helpers génériques ════════════════════════════

_IDX_TOKEN = re.compile(r"^(?P<base>[^\[\]]*)((?:\[-?\d+\])*)$")
_IDX_ONE = re.compile(r"\[(-?\d+)\]")


def _resolve(obj, path):
    """'a.b[i].c[-1].d' -> valeur ; le moindre chaînon absent -> None (jamais d'invention)."""
    cur = obj
    for tok in str(path).split("."):
        m = _IDX_TOKEN.match(tok)
        if not m:
            return None
        base, idxs = m.group("base"), _IDX_ONE.findall(m.group(2) or "")
        if base:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(base) if not base.lstrip("-").isdigit() else cur.get(int(base))
            if cur is None:
                return None
        for i in idxs:
            try:
                cur = cur[int(i)]
            except Exception:
                return None
    return cur


def _fnum(v):
    """int/float -> float ; chaîne numérique -> float ; sinon None (jamais inventé)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    return None


def _proc_state(pid):
    try:
        st = open("/proc/%s/stat" % pid).read()
        return st[st.rindex(")") + 2:].split()[0]
    except Exception:
        return "?"


def _proc_rss_kb(pid):
    try:
        return int(open("/proc/%s/statm" % pid).read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 1024
    except Exception:
        return None


def _proc_comm(pid):
    try:
        st = open("/proc/%s/stat" % pid).read()
        return st[st.index("(") + 1:st.rindex(")")]
    except Exception:
        return ""


def _scan_procs(patterns, budget_s=PROC_SCAN_BUDGET_S):
    """name -> None ou {pid, state (R/S/T/t/D/Z), rss_kb, n_pids} (état le plus sévère retenu).
    PIDs triés DESC (processus récents d'abord), early-exit dès que tous les motifs sont
    trouvés, budget temps en secondes (garde-fou charge élevée). Renvoie (out, meta) où
    meta {"missing": [...], "interrupted": bool}."""
    _SEV = {"Z": 3, "T": 2, "t": 2, "R": 1, "S": 0, "D": 0}
    hits = {name: [] for name in patterns}
    t0 = time.time()
    interrupted = False
    try:
        pids = sorted((int(p) for p in os.listdir("/proc") if p.isdigit()), reverse=True)
    except Exception:
        pids = []
    for pid in pids:
        if all(hits[n] for n in patterns or []):
            break
        if time.time() - t0 > budget_s:
            interrupted = True
            break
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                c = f.read(4096).replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception:
            continue
        if not c:                      # kernel threads / zombies : cmdline vide
            try:
                st = open("/proc/%d/stat" % pid).read()
                state = st[st.rindex(")") + 2:].split()[0]
            except Exception:
                continue
            if state == "Z":           # zombi : argv illisible -> horizon comm
                comm = _proc_comm(pid)
                for name, hints in _COMM_HINTS.items():
                    if any(h in comm for h in hints):
                        hits[name].append((pid, state))
            continue
        for name, subs in patterns.items():
            if all(s in c for s in subs):
                hits[name].append((pid, _proc_state(pid)))
    out = {}
    for name in patterns:
        cand = hits[name]
        if not cand:
            out[name] = None
            continue
        cand.sort(key=lambda ps: _SEV.get(ps[1], 0), reverse=True)
        pid, state = cand[0]
        out[name] = {"pid": pid, "state": state, "rss_kb": _proc_rss_kb(pid), "n_pids": len(cand)}
    meta = {"missing": [n for n in patterns if out[n] is None], "interrupted": interrupted}
    return out, meta


def _tail_lines(path, nbytes, max_lines):
    """Dernières lignes d'un fichier (lecture par la fin) ; [] si erreur."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > nbytes:
                f.seek(-nbytes, os.SEEK_END)
            blob = f.read(nbytes)
        lines = blob.decode("utf-8", "replace").splitlines()
        return lines[-max_lines:]
    except Exception:
        return []


def _scan_logs(root, window_s, tail_lines, tail_bytes):
    """Compte ERROR|Traceback|CRITICAL dans les fichiers log récents (mtime < window_s)."""
    now = time.time()
    n_files = n_lines = n_errors = 0
    for path in glob.glob(os.path.join(str(root), "**", "*"), recursive=True):
        if not os.path.isfile(path):
            continue
        name, ext = os.path.splitext(os.path.basename(path))
        if path.endswith(".gz") or name.endswith(".pid") or ext.lower() not in LOG_EXTS:
            continue
        try:
            if now - os.path.getmtime(path) > window_s:
                continue
        except Exception:
            continue
        lines = _tail_lines(path, tail_bytes, tail_lines)
        n_files += 1
        n_lines += len(lines)
        n_errors += sum(1 for ln in lines if LOG_ERROR_RE.search(ln))
    return {"files": n_files, "lines_scanned": n_lines, "error_lines": n_errors}


def _http_json(url, timeout):
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "adan-analyze-logs/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            body = json.loads(raw) if raw else {}
            return r.status, body, (time.time() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}"), (time.time() - t0) * 1000.0
        except Exception:
            return e.code, {}, (time.time() - t0) * 1000.0
    except Exception as e:
        return 0, {"__error__": "%s: %s" % (type(e).__name__, e)}, (time.time() - t0) * 1000.0


def _sha_short(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _div_sum(body, split):
    """Somme des divergences oracle (champ field_divergences) d'un split du data-audit."""
    v = _resolve(body, "splits.%s.oracle_report.field_divergences" % split)
    if isinstance(v, dict):
        nums = [x for x in v.values() if isinstance(x, (int, float))]
        return float(sum(nums)) if nums else None
    return _fnum(_resolve(body, "leakage_audit.%s_oracle_divergences" % split))


# ═══════════════════════════ 1. COLLECTE (générique) ════════════════════════

def collect(args):
    """Lecture seule de tout ce qui est déclaré en CONFIG + proc/sys/endpoints.
    Clé absente -> None -> 'INDISPONIBLE' (jamais inventée)."""
    t0 = time.time()
    snap = {"ts": int(time.time()), "repo": str(REPO), "sources": {}, "payloads": {}, "runs": []}
    # ---- fichiers sources (sha courts, taille, mtime, parse) ----
    for name, rel, kind in SOURCES:
        p = REPO / rel
        entry = {"path": rel, "kind": kind, "present": 0}
        if p.exists():
            entry.update({"present": 1, "size": p.stat().st_size,
                          "mtime": int(p.stat().st_mtime), "sha": _sha_short(p)})
            try:
                with open(p, encoding="utf-8") as f:
                    raw = f.read()
                if kind == "jsonl":
                    rows = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
                    entry["counts"] = {"rows": len(rows)}
                    snap["payloads"][name] = rows
                else:
                    snap["payloads"][name] = json.loads(raw)
            except Exception as e:
                entry["err"] = "%s: %s" % (type(e).__name__, e)
                snap["payloads"][name] = None
        snap["sources"][name] = entry
    # ---- runs/*/summary.json (présents uniquement) ----
    for p in sorted(glob.glob(str(REPO / RUNS_GLOB))):
        run = {"path": str(Path(p).relative_to(REPO))}
        try:
            run.update({"size": os.path.getsize(p), "mtime": int(os.path.getmtime(p)),
                        "sha": _sha_short(p), "payload": json.load(open(p))})
        except Exception:
            run.update({"payload": None})
        snap["runs"].append(run)
    # ---- processus / système ----
    snap["procs"], scan_meta = _scan_procs(PROC_PATTERNS)
    snap["proc_scan_missing"] = scan_meta["missing"]
    snap["proc_scan_interrupted"] = scan_meta["interrupted"]
    try:
        la = open("/proc/loadavg").read().split()
    except Exception:
        la = []
    try:
        mem_avail = None
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                mem_avail = float(line.split()[1]) / 1024.0
                break
    except Exception:
        mem_avail = None
    du = shutil.disk_usage(REPO)
    snap["sys"] = {
        "load1": _fnum(la[0]) if la else None,
        "load5": _fnum(la[1]) if len(la) > 1 else None,
        "load15": _fnum(la[2]) if len(la) > 2 else None,
        "mem_avail_mib": mem_avail,
        "disk_used_pct": round(100.0 * du.used / du.total, 2),
        "disk_free_gib": round(du.free / 2**30, 1),
    }
    # ---- logs ----
    snap["logs"] = _scan_logs(REPO / LOG_DIR, LOG_WINDOW_S, LOG_TAIL_LINES, LOG_TAIL_BYTES)
    # ---- endpoints (mots MAINS : lecture HTTP seule) ----
    eps = {}
    for eid, url, _required in ENDPOINTS:
        code, body, lat = _http_json(url, HTTP_TIMEOUT_S)
        ep = {"url": url, "http": code, "status": None, "lat_ms": round(lat, 1), "verbose": {}}
        if isinstance(body, dict):
            if eid == "data_audit":
                ep["verbose"] = {"oracle_div_train": _div_sum(body, "train"),
                                 "oracle_div_val": _div_sum(body, "val")}
                ep["status"] = body.get("status")
            else:
                ep["status"] = body.get("status") if isinstance(body.get("status"), str) else None
        eps[eid] = ep
    snap["endpoints"] = eps
    snap["collect_wall_s"] = round(time.time() - t0, 2)
    return snap


# ═══════════════════════════ 2. DÉRIVATION DES MÉTRIQUES ════════════════════

def derive_metrics(snap):
    """rows = [(key, value|None, unit, source)], m = {key: value|null}, facts = {}."""
    rows, m, facts = [], {}, {}
    P = snap.get("payloads", {})

    def M(key, value, unit, source=SOURCE_TAG):
        v = _fnum(value) if value is not None else None
        m[key] = v
        rows.append((key, v, unit, source))

    # --- processus ---
    pr = snap.get("procs", {})
    for name in PROC_PATTERNS:
        info = pr.get(name)
        M("%s_alive" % name, 1 if info else 0, "bool")
        if name == "train":
            st = (info or {}).get("state", "absent")
            M("train_seed2718_state", TRAIN_STATE_VALUE.get(st, 0) if info else 0,
              "enum_0absent_1R_2Suspended_3Zombie")
            facts["train_state"] = st
        if info:
            M("%s_rss_kb" % name, info.get("rss_kb"), "KiB")
            facts["%s_pid" % name] = str(info["pid"])
            facts["%s_state" % name] = info.get("state")

    # --- système ---
    y = snap.get("sys", {})
    M("load1", y.get("load1"), "load")
    M("mem_avail_mib", y.get("mem_avail_mib"), "MiB")
    M("disk_used_pct", y.get("disk_used_pct"), "pct")
    facts["load5"] = y.get("load5")
    facts["load15"] = y.get("load15")

    # --- logs ---
    lg = snap.get("logs", {})
    M("log_errors_lasth", lg.get("error_lines"), "lines")
    M("log_files_lasth", lg.get("files"), "count")
    M("log_lines_scanned", lg.get("lines_scanned"), "lines")

    # --- extracteurs déclaratifs ---
    for spec in METRIC_SPECS:
        key, src, path, unit = spec
        M(key, _resolve(P.get(src), path), unit)
    for key, src, where, vpath, unit in ROW_FILTER_SPECS:
        value = None
        seq = P.get(src)
        if isinstance(seq, list):
            for row in seq:
                if isinstance(row, dict) and all(row.get(k) == v for k, v in where.items()):
                    value = _resolve(row, vpath)
                    break
        M(key, value, unit)
    for (key, unit), fn in DERIVERS.items():
        try:
            v = fn(P)
        except Exception:
            v = None
        M(key, v, unit)

    # --- endpoints ---
    eps = snap.get("endpoints", {})
    for eid, ep in eps.items():
        ok = 1 if ep.get("http") == 200 else 0
        M("endpoint_%s_ok" % eid, ok, "bool")
        M("endpoint_latency_ms", ep.get("lat_ms"), "ms", source=eid)   # PK (ts,key,source) par endpoint
        if eid == "quant_validate":
            st = ep.get("status")
            M("quant_validate_status", 1 if st == "valid" else (2 if st else 0),
              "enum_0down_1valid_2degraded")
        if eid == "metrics_validate":
            st = ep.get("status")
            M("metrics_validate_status", 1 if st == "valid" else (2 if st else 0),
              "enum_0down_1valid_2degraded")
        if eid == "data_audit":
            M("oracle_div_train", (ep.get("verbose") or {}).get("oracle_div_train"), "count")
            M("oracle_div_val", (ep.get("verbose") or {}).get("oracle_div_val"), "count")

    # --- facts textuels (résumé/rapport) ---
    for _seed, src in AB_SOURCES:
        nl = (P.get(src) or {}).get("nll") if isinstance(P.get(src), dict) else None
        facts["ab_verdict_%s" % _seed] = (nl or {}).get("verdict") if nl else None
        facts["ab_fee_verified_%s" % _seed] = (P.get(src) or {}).get("fee_verified") if isinstance(P.get(src), dict) else None
    a = P.get("auto_state") or {}
    facts["auto_phase"] = a.get("phase") if a else None
    facts["auto_iter"] = a.get("iteration") if a else None
    facts["auto_status"] = a.get("status") if a else None
    facts["auto_i400_ok"] = _resolve(a, "result.snapshot_integrity_check.i_400.integrity_ok") if a else None
    facts["registry_unknown"] = _resolve(a, "result.registry_audit.unknown_count") if a else None
    facts["registry_unsafe"] = _resolve(a, "result.registry_audit.unsafe_count") if a else None
    facts["sel_rows"] = len(P.get("sel_ext_5000") or []) if isinstance(P.get("sel_ext_5000"), list) else None
    return rows, m, facts


# ═══════════════════════════ ANOMALIES DÉTERMINISTES ════════════════════════

def build_anomalies(snap, m, facts):
    A = []

    def add(kind, sev, detail):
        A.append({"kind": kind, "severity": sev, "detail": (detail or "")[:350]})

    pr = snap.get("procs", {})
    eps = snap.get("endpoints", {})
    y = snap.get("sys", {})
    lg = snap.get("logs", {})
    # processus
    for name in ("backend", "pipeline"):
        info = pr.get(name)
        if info:
            add("%s_present" % name, "INFO", "pid=%s state=%s rss=%sKo" % (info["pid"], info["state"], info["rss_kb"]))
        else:
            add("%s_absent" % name, "WARN", "aucun /proc/<pid>/cmdline ne contient %s" % " + ".join(PROC_PATTERNS[name]))
    tr = pr.get("train")
    if not tr:
        add("train_absent", "WARN", "aucun train_plan_system_one (train_seed2718_state=0)")
    elif tr["state"] == "Z":
        add("train_zombie", "HIGH", "pid=%s state=Z (process tiret terminé non récolté)" % tr["pid"])
    elif tr["state"] in ("T", "t"):
        add("train_suspended", "HIGH", "pid=%s state=T : entraînement SUSPENDU (SIGSTOP/sérialisation arrêtée)" % tr["pid"])
    else:
        add("train_running", "INFO", "pid=%s state=%s rss=%sKo" % (tr["pid"], tr["state"], tr["rss_kb"]))
    if snap.get("proc_scan_missing") and snap.get("proc_scan_interrupted"):
        add("proc_scan_incomplet", "WARN",
            "scan /proc interrompu (budget %ss) : %s non résolus" % (PROC_SCAN_BUDGET_S, ", ".join(snap["proc_scan_missing"])))
    # endpoints
    h = eps.get("health") or {}
    if h.get("http") == 200:
        add("endpoint_health_ok", "INFO", "HTTP 200 lat=%.1fms status=%s" % (h.get("lat_ms") or 0.0, h.get("status")))
    else:
        add("endpoint_health_down", "HIGH", "backend 8770 injoignable HTTP=%s" % h.get("http"))
    for eid in ("quant_validate", "metrics_validate"):
        e = eps.get(eid) or {}
        if e.get("http") != 200:
            add("endpoint_%s_down" % eid, "HIGH", "HTTP=%s (cross-check quant/metrics perdue)" % e.get("http"))
        elif e.get("status") != "valid":
            add("endpoint_%s_invalid" % eid, "WARN", "status=%s attendu 'valid'" % e.get("status"))
        else:
            add("endpoint_%s_valid" % eid, "INFO", "status=valid lat=%.1fms" % (e.get("lat_ms") or 0.0))
    da = eps.get("data_audit") or {}
    if da.get("http") != 200:
        add("data_audit_absent", "WARN", "HTTP=%s (audit oracle non consultable)" % da.get("http"))
    else:
        for sp in ("train", "val"):
            v = (da.get("verbose") or {}).get("oracle_div_train" if sp == "train" else "oracle_div_val")
            if isinstance(v, (int, float)) and v > 0:
                add("oracle_divergence_%s" % sp, "HIGH", "%s divergences oracle sur %s (cohérence dataset)" % (v, sp))
            else:
                add("oracle_divergence_%s" % sp, "INFO", "divergences=%s" % (v if v is not None else "INDISPONIBLE"))
    # logs
    nerr = m.get("log_errors_lasth")
    if not isinstance(nerr, (int, float)):
        add("logs_indisponible", "WARN", "scanne logs/ impossible")
    elif nerr >= LOG_WARN_ERRORS:
        add("logs_errors", "WARN", "%d lignes ERROR|Traceback|CRITICAL (tail 2000/f, mtime<1h, %d fichiers)" % (nerr, m.get("log_files_lasth") or 0))
    elif nerr > 0:
        add("logs_errors", "INFO", "%d lignes ERROR|Traceback|CRITICAL (tail 2000/f, mtime<1h)" % nerr)
    # ressources
    if isinstance(m.get("mem_avail_mib"), (int, float)) and m["mem_avail_mib"] < MEM_WARN_MIB:
        add("mem_low", "WARN", "MemAvailable=%.0f MiB < %.0f" % (m["mem_avail_mib"], MEM_WARN_MIB))
    if isinstance(m.get("disk_used_pct"), (int, float)):
        if m["disk_used_pct"] >= DISK_HIGH_PCT:
            add("disk_high", "HIGH", "disque %.0f%% utilisé (seuil %d)" % (m["disk_used_pct"], DISK_HIGH_PCT))
        elif m["disk_used_pct"] >= DISK_WARN_PCT:
            add("disk_high", "WARN", "disque %.0f%% utilisé (seuil %d)" % (m["disk_used_pct"], DISK_WARN_PCT))
    # sélection (frais scénarisés 0.5%) / AB / directional
    for key in ("selection_delta_r_2022_fee005", "selection_delta_r_2023_fee005"):
        v = m.get(key)
        if v is None:
            add("selection_indisponible", "WARN", "%s=INDISPONIBLE" % key)
        elif v <= 0:
            add("selection_edge_non_positive", "WARN", "%s=%.4f r <=0 : la sélection ne bat pas le hasard (frais 0.5%% scénario)" % (key, v))
        else:
            add("selection_ok", "INFO", "%s=%.4f r >0 (frais 0.5%% scénarios, TEST scellé non lu)" % (key, v))
    dl, cl, ch = m.get("directional_delta_nll_full_constrained"), m.get("directional_ci_low"), m.get("directional_ci_high")
    if dl is None or cl is None or ch is None:
        add("directional_indisponible", "WARN", "1h/4h vs 5m_only : INDISPONIBLE")
    elif ch < 0:
        add("directional_gains", "INFO", "Δnll=%.6f CI95[%.5f,%.5f] : 1h/4h aide, borne haute < 0" % (dl, cl, ch))
    else:
        add("directional_ci_inclut_zero", "INFO", "Δnll=%.6f CI95[%.5f,%.5f] inclut 0 : gain non prouvé" % (dl, cl, ch))
    # artefacts indisponibles
    missing = [s[0] for s in SOURCES
               if snap["sources"].get(s[0], {}).get("present") == 0 or snap["sources"].get(s[0], {}).get("err")]
    if missing:
        add("artefacts_indisponibles", "WARN", ", ".join(missing))
    a_status = facts.get("auto_status")
    if a_status is None:
        add("auto_state_absent", "WARN", "AUTO_STATE.json absent/illisible")
    elif str(a_status).upper() != "OK":
        add("auto_state_partiel", "WARN", "phase=%s iter=%s status=%s" % (facts.get("auto_phase"), facts.get("auto_iter"), a_status))
    else:
        add("auto_state", "INFO", "phase=%s iter=%s status=OK" % (facts.get("auto_phase"), facts.get("auto_iter")))
    return A


def verdict_local(anomalies):
    sev = [a["severity"] for a in anomalies]
    if "HIGH" in sev:
        return "CRIT"
    if "WARN" in sev:
        return "WARN"
    return "OK"


def _repli_deterministe(snap, m, facts, anomalies):
    sante = verdict_local(anomalies)
    actives = [a for a in anomalies if a["severity"] in ("HIGH", "WARN")]
    return {
        "sante": sante,
        "verdict": "REPLI DÉTERMINISTE (sans cerveau LLM) : " + (
            "anomalies actives : %s." % ", ".join(a["kind"] for a in actives[:6]) if actives
            else "aucune anomalie HIGH/WARN ; pipeline, endpoints et artefacts OK."),
        "anomalies": [{"quoi": a["kind"], "pourquoi": a["detail"], "criticite": a["severity"]} for a in actives],
        "optimisations": ([{"quoi": "Traiter d'abord : %s" % actives[0]["kind"],
                            "attendu": "Retour au nominal, anomalie clôturée au prochain run"}] if actives else []),
        "priorites": [a["kind"] for a in actives[:5]],
    }


# ═══════════════════════════ 3. RÉSUMÉ COMPACT ══════════════════════════════

def _fmt(v):
    """None -> INDISPONIBLE ; flottants arrondis 6 déc. ; bool -> 0/1."""
    if v is None:
        return "INDISPONIBLE"
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, float):
        return round(v, 6)
    return v


def build_summary(snap, m, facts, anomalies, max_chars):
    """JSON compact < 2000 tokens estimés (chars/4) — en clair, prêt à consommer."""
    pr = snap.get("procs", {})
    y = snap.get("sys", {})
    lg = snap.get("logs", {})
    eps = snap.get("endpoints", {})
    P = snap.get("payloads", {})
    pr_line = lambda inf: ("pid=%s state=%s rss=%sKo" % (inf["pid"], inf["state"], inf["rss_kb"])) if inf else "ABSENT"
    sel = P.get("sel_ext_5000") if isinstance(P.get("sel_ext_5000"), list) else []
    sel_rows = [{"year": r.get("year"), "fee_rt": r.get("fee_rt"), "gate": r.get("gate"),
                 "selected_ev_r": _fmt(r.get("selected_ev_r")), "random_ev_r": _fmt(r.get("random_ev_r")),
                 "delta_r": _fmt(r.get("delta_r"))} for r in sel if isinstance(r, dict)]
    _ab_src = {seed: src for seed, src in AB_SOURCES}
    ab = {}
    for seed in ("1729", "2718", "3407"):
        src = _ab_src.get(seed)
        ab[seed] = "Δnll=%s ci95=[%s, %s] verdict=%s eco=%s fee_verified=%s" % (
            _fmt(_resolve(P.get(src), "nll.delta_B_minus_A_50k")),
            _fmt(_resolve(P.get(src), "nll.delta_B_minus_A_ci95[0]")),
            _fmt(_resolve(P.get(src), "nll.delta_B_minus_A_ci95[1]")),
            facts.get("ab_verdict_%s" % seed) or "INDISPONIBLE",
            _fmt(m.get("ab_delta_eco_%s" % seed)),
            facts.get("ab_fee_verified_%s" % seed))
    da = eps.get("data_audit") or {}
    S = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(snap["ts"])),
        "proces": {
            "backend": pr_line(pr.get("backend")),
            "pipeline": pr_line(pr.get("pipeline")),
            "train": pr_line(pr.get("train")),
            "endpoints": {eid: "HTTP %s status=%s lat=%.1fms" % (e.get("http"), e.get("status") or "INDISPONIBLE", e.get("lat_ms") or 0.0)
                          for eid, e in eps.items()},
            "oracle_divergences": {"train": _fmt((da.get("verbose") or {}).get("oracle_div_train")),
                                    "val": (da.get("verbose") or {}).get("oracle_div_val")},
        },
        "ressources": {
            "load1/5/15": [_fmt(y.get("load1")), _fmt(y.get("load5")) if "load5" in y else "INDISPONIBLE", _fmt(y.get("load15"))],
            "mem_avail_mib": _fmt(y.get("mem_avail_mib")),
            "disk_used_pct": _fmt(y.get("disk_used_pct")),
            "logs_1h": {"fichiers": _fmt(lg.get("files")), "lignes_tail2000": _fmt(lg.get("lines_scanned")),
                        "erreur_lignes": _fmt(lg.get("error_lines"))},
        },
        "entrainement": {
            "train_state": (pr.get("train") or {}).get("state", "absent"),
            "train_state_db": m.get("train_seed2718_state"),
            "auto": {"phase": facts.get("auto_phase") or "INDISPONIBLE", "iter": _fmt(facts.get("auto_iter")),
                      "status": facts.get("auto_status") or "INDISPONIBLE",
                      "i400_integrity_ok": _fmt(facts.get("auto_i400_ok")),
                      "registry_unknown": _fmt(facts.get("registry_unknown")), "registry_unsafe": _fmt(facts.get("registry_unsafe"))},
            "report_5000": {"steps": _fmt(m.get("steps_5000")), "nll_outcome_cal": _fmt(m.get("val_nll_outcome_cal_5000")),
                             "nll_last_hist": _fmt(m.get("val_nll_last_history_5000")),
                             "temperature_outcome": _fmt(m.get("temperature_outcome"))},
            "report_300": {"steps": _fmt(m.get("steps_300")), "nll_outcome_cal": _fmt(m.get("val_nll_outcome_cal_300"))},
            "challengers": {"n_models": _fmt(m.get("challenger_n_models")), "best_nll_50k": _fmt(m.get("challenger_best_nll"))},
        },
        "selection": {"note": "frais 0.5%/0.2% = scénarios (fee_verified=false) ; TEST data/plan_dataset/test* scellé NON lu",
                      "rows": sel_rows},
        "directional": {"delta_nll_full_constrained": _fmt(m.get("directional_delta_nll_full_constrained")),
                         "ci95": [_fmt(m.get("directional_ci_low")), _fmt(m.get("directional_ci_high"))]},
        "ab_masks": ab,
        "anomalies": ["%s [%s] %s" % (a["kind"], a["severity"], a["detail"]) for a in anomalies],
    }
    out = json.dumps(S, ensure_ascii=False, separators=(",", ":"))
    if len(out) > max_chars:               # réduction douce : lignes de sélection d'abord
        for keep in (len(sel_rows), 6, 2):
            S["selection"]["rows"] = sel_rows[:keep]
            out = json.dumps(S, ensure_ascii=False, separators=(",", ":"))
            if len(out) <= max_chars:
                break
    if len(out) > max_chars:               # dernier recours : dure troncature (marquée)
        out = json.dumps({"_tronque": True, **S}, ensure_ascii=False, separators=(",", ":"))[:max_chars]
    return out


# ═══════════════════════════ 4. CERVEAU (contrat exact) ═════════════════════

def brain_call(system, user, max_tokens, temperature, timeout):
    """HTTP POST stricte ; renvoie (dict|None, note). Échec -> (None, raison) : repli."""
    payload = json.dumps({
        "model": "default",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens, "temperature": temperature,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(LLM_URL, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer %s" % LLM_TOKEN,
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            body = r.read().decode()
    except urllib.error.HTTPError as e:
        return None, "HTTP %s" % e.code
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)
    if status != 200:
        return None, "HTTP %s" % status
    try:
        data = json.loads(body)
    except Exception as e:
        return None, "corps non-JSON : %s" % e
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or ""
    if not content:
        content = msg.get("reasoning_content") or ""   # content vide -> reasoning_content
    i, j = content.find("{"), content.rfind("}")   # texte entre première { et dernière }
    if i == -1 or j <= i:
        return None, "content sans JSON (empty=%s, len=%s)" % (content == "", len(content))
    try:
        return json.loads(content[i:j + 1]), "OK"
    except Exception as e:
        return None, "json.loads() malformé : %s" % e


# ═══════════════════════════ 5. RAPPORT (markdown FR) ═══════════════════════

def write_report(path, snap, m, facts, anomalies, summary, brain_dict, brain_note, args):
    pr, y, lg, eps = snap.get("procs", {}), snap.get("sys", {}), snap.get("logs", {}), snap.get("endpoints", {})
    u = lambda v: (f"{v:.1f}" if isinstance(v, float) else str(v)) if v is not None else "INDISPONIBLE"
    proc_line = lambda inf: (f"pid={inf['pid']} state={inf['state']} rss={inf['rss_kb']} Ko ×{inf['n_pids']}"
                             if inf else "ABSENT (aucun /proc/<pid> correspondant)")
    L = [
        f"# Rapport de santé ADAN0 — {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(snap['ts']))}",
        "",
        f"*Agent `scripts/analyze_logs.py` — lecture SEULE de data/, models/, logs/ ; écrits : `{args.db}` + ce rapport. "
        f"TEST `data/plan_dataset/test*` scellé, jamais lu. Frais 0.5%/0.2% = scénarios (fee_verified=false), pas d'exécution réelle. "
        f"Collecte en {snap['collect_wall_s']}s.*",
        "",
        "## 1. Sources examinées (sha256 courts + counts)",
        "",
        "| source | chemin | sha256[0:12] | taille | mtime | statut |",
        "|---|---|---|---|---|---|",
    ]
    for name, rel, kind in SOURCES:
        s = snap["sources"][name]
        if not s["present"]:
            L.append(f"| {name} | `{rel}` | — | — | — | **INDISPONIBLE**{(' ' + s['err']) if 'err' in s else ' (fichier absent)'} |")
            continue
        mt = time.strftime("%m-%d %H:%M:%S", time.localtime(s["mtime"]))
        counts = (" counts=" + json.dumps(s["counts"])) if "counts" in s else ""
        err = (" **" + s["err"] + "**") if "err" in s else ""
        L.append(f"| {name} | `{rel}` | `{s['sha']}` | {s['size']} | {mt} | présent{counts}{err} |")
    L.append(f"| runs/*/summary.json | `{RUNS_GLOB}` | — | — | — | présent ×{len(snap['runs'])} |")
    L += [
        "",
        "## 2. Processus & ressources",
        "",
        f"- **backend** `-m uvicorn app.main` — {proc_line(pr.get('backend'))} ; endpoint 8770 : "
        + "; ".join(f"{eid}→HTTP {e['http']} ({e.get('status') or 'INDISPONIBLE'}, {e['lat_ms']} ms)" for eid, e in eps.items()),
        f"- **pipeline** `scripts/auto/pipeline.py` — {proc_line(pr.get('pipeline'))}",
        f"- **train** `train_plan_system_one` — {proc_line(pr.get('train'))} → train_seed2718_state={u(m.get('train_seed2718_state'))} "
        "(0=absent, 1=Running, 2=Suspended, 3=Zombie)",
        f"- **système** : load 1/5/15 = {u(y.get('load1'))} / {u(y.get('load5'))} / {u(y.get('load15'))} ; "
        f"MemAvailable = {u(y.get('mem_avail_mib'))} MiB ; disque {u(y.get('disk_used_pct'))}% (libre {u(y.get('disk_free_gib'))} GiB)",
        f"- **logs/** (mtime < 1 h, tail {LOG_TAIL_LINES} lignes/fichier, {lg.get('files')} fichiers, {lg.get('lines_scanned')} lignes scannées) : "
        f"**{lg.get('error_lines')} lignes ERROR|Traceback|CRITICAL**",
        f"- **oracle divergences** (data-audit) : train={u((eps.get('data_audit', {}).get('verbose') or {}).get('oracle_div_train'))} "
        f"val={u((eps.get('data_audit', {}).get('verbose') or {}).get('oracle_div_val'))}",
        "",
        "## 3. Résumé compact consommé par le cerveau (< 2000 tokens estimés)",
        "",
        "```json",
        summary,
        "```",
        "",
        "## 4. Cerveau (LLM local — 'Echo' ANALYSTE)",
        "",
    ]
    if brain_dict is not None:
        L += [f"*Cerveau OK ({brain_note}). Réponse brute :*", "", "```json",
              json.dumps(brain_dict, ensure_ascii=False, indent=2), "```", ""]
    else:
        repli = _repli_deterministe(snap, m, facts, anomalies)
        L += [f"**REPLI DÉTERMINISTE** — motif : `{brain_note}`. Le rapport continue sans cerveau. Verdict local : **{verdict_local(anomalies)}**.", "",
              "```json", json.dumps(repli, ensure_ascii=False, indent=2), "```", ""]
    L += [
        "## 5. Verdict local + anomalies déterministes",
        "",
        f"**Santé locale : {verdict_local(anomalies)}**",
        "",
        "| kind | severity | détail |",
        "|---|---|---|",
    ]
    for a in anomalies:
        L.append("| %s | %s | %s |" % (a["kind"], a["severity"], a["detail"].replace("|", "\\|")))
    L += ["", "---", f"*MÉMOIRE : `{args.db}` (tables metrics/anomalies/reports, idempotent — agrégation SQL). "
          f"Rapports : UNIQUEMENT `reports/adan/` (jamais reports/siga/).*", ""]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return path


# ═══════════════════════════ AGRÉGATION (SQLite) ════════════════════════════

def aggregate(db, samples):
    """samples = {ts, metric_rows:[(k,v,unit,src)], anomalies:[(kind,sev,detail)],
    report:{name,path,brain_ok}} — idempotent via PRIMARY KEY + INSERT OR REPLACE."""
    ts = samples["ts"]
    con = sqlite3.connect(db)
    cur = con.cursor()
    cur.executescript(
        "CREATE TABLE IF NOT EXISTS metrics(ts INT, key TEXT, value REAL, unit TEXT, source TEXT,"
        " PRIMARY KEY(ts,key,source));"
        "CREATE TABLE IF NOT EXISTS anomalies(ts INT, kind TEXT, severity TEXT, detail TEXT,"
        " PRIMARY KEY(ts,kind));"
        "CREATE TABLE IF NOT EXISTS reports(ts INT, name TEXT, path TEXT, brain_ok INT,"
        " PRIMARY KEY(ts,name));"
    )
    cur.executemany("INSERT OR REPLACE INTO metrics(ts,key,value,unit,source) VALUES(?,?,?,?,?)",
                    [(ts, k, v, u, s) for k, v, u, s in samples["metric_rows"]])
    cur.executemany("INSERT OR REPLACE INTO anomalies(ts,kind,severity,detail) VALUES(?,?,?,?)",
                    [(ts, k, sev, d) for k, sev, d in samples["anomalies"]])
    cur.execute("INSERT OR REPLACE INTO reports(ts,name,path,brain_ok) VALUES(?,?,?,?)",
                (ts, samples["report"]["name"], samples["report"]["path"],
                 1 if samples["report"]["brain_ok"] else 0))
    con.commit()
    cur.execute("SELECT COUNT(*) FROM metrics WHERE ts=?", (ts,))
    n_m = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM anomalies WHERE ts=?", (ts,))
    n_a = cur.fetchone()[0]
    con.close()
    return n_m, n_a


# ═══════════════════════════ 6. CLI ═════════════════════════════════════════

def main(argv=None):
    ap = argparse.ArgumentParser(description="ADAN logs-analyste : mémoire SQLite + cerveau LLM + résumés MLOps")
    ap.add_argument("cmd", choices=["run"], help="run = collecte(lecture seule) -> agrégation -> cerveau -> rapport")
    ap.add_argument("--skip-brain", action="store_true", help="repli déterministe, ne pas appeler le LLM")
    ap.add_argument("--db", default=str(DB_DEFAULT), help="chemin de la mémoire SQLite (défaut %s)" % DB_DEFAULT)
    ap.add_argument("--max-summary-chars", type=int, default=int(TOKEN_BUDGET * SUMMARY_TOKEN_RATIO),
                    help="budget chars du résumé cerveau (défaut 8000 ≈ 2000 tokens)")
    args = ap.parse_args(argv)

    t0 = time.time()
    ts = int(time.time())
    snap = collect(args)
    metric_rows, m, facts = derive_metrics(snap)
    anomalies = build_anomalies(snap, m, facts)
    summary = build_summary(snap, m, facts, anomalies, args.max_summary_chars)

    if args.skip_brain:
        brain_dict, brain_note, brain_ok = None, "--skip-brain demandé", 0
    else:
        brain_dict, brain_note = brain_call(SYSTEM_PROMPT, summary, LLM_MAX_TOKENS, LLM_TEMPERATURE, HTTP_TIMEOUT_S)
        brain_ok = 1 if brain_dict else 0

    report_name = "rapport-sante-" + time.strftime("%Y%m%d-%H%M", time.localtime(ts))
    report_path = REPORTS_DIR / (report_name + ".md")
    write_report(str(report_path), snap, m, facts, anomalies, summary, brain_dict, brain_note, args)

    n_m, n_a = aggregate(args.db, {
        "ts": ts,
        "metric_rows": metric_rows,
        "anomalies": [(a["kind"], a["severity"], a["detail"]) for a in anomalies],
        "report": {"name": report_name, "path": str(report_path), "brain_ok": brain_ok},
    })

    # —— one-page summary (stdout) ——
    y = snap["sys"]
    print("=" * 78)
    print("ADAN analyze_logs — %s — %.1fs | collecte %.1fs" % (
        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)), time.time() - t0, snap["collect_wall_s"]))
    print("=" * 78)
    for name in ("backend", "pipeline", "train"):
        i = snap["procs"].get(name)
        print("  %-9s %s" % (name, ("pid=%s state=%s rss=%sKo" % (i["pid"], i["state"], i["rss_kb"])) if i else "ABSENT"))
    print("  load1/5/15 = %s / %s / %s | mem=%s MiB | disque=%s%% | log_err(1h tail2000)=%s (%s fichiers)" % (
        y.get("load1"), y.get("load5"), y.get("load15"), _fmt(y.get("mem_avail_mib")),
        y.get("disk_used_pct"), m.get("log_errors_lasth"), m.get("log_files_lasth")))
    for eid, e in snap["endpoints"].items():
        print("  endpoint  %-18s HTTP %-4s status=%-9s %sms" % (eid, e["http"], e.get("status") or "INDISPONIBLE", e["lat_ms"]))
    print("  metriques : nll_cal_5000=%s temp_outcome=%s sel2022=%s sel2023=%s dir_nll=%s" % (
        _fmt(m.get("val_nll_outcome_cal_5000")), _fmt(m.get("temperature_outcome")),
        _fmt(m.get("selection_delta_r_2022_fee005")), _fmt(m.get("selection_delta_r_2023_fee005")),
        _fmt(m.get("directional_delta_nll_full_constrained"))))
    print("  mémoire   : %s métriques, %s anomalies (ts=%s) -> %s" % (n_m, n_a, ts, args.db))
    print("  cerveau   : %s | santé locale : %s" % (
        ("OK — sante=%s" % brain_dict.get("sante")) if brain_dict else ("REPLI (%s)" % brain_note),
        verdict_local(anomalies)))
    for a in anomalies:
        if a["severity"] in ("HIGH", "WARN"):
            print("    ! %-4s %-24s %s" % (a["severity"], a["kind"], a["detail"][:100]))
    print("  rapport   : %s" % report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
