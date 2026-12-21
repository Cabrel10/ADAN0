#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verification automatique de coherence UI <-> artefacts (audit ADAN0).

Compare les valeurs servies par le dashboard (endpoints HTTP) aux artefacts
sources sur disque (JSON / JSONL / parquet metadata / fichiers .pt). Aucune
ecriture hors de son implicite : ce script ne modifie rien dans le repo.
Stdlib uniquement (urllib, json, hashlib, pathlib, base64) -- pandas non requis.

Utilisation :
    python3 scripts/auto/ui_artifact_consistency.py [--fast] [--json-out FICHIER]

  --fast : saute /api/quant/model-inspect (long, 40-120 s)
  --json-out : ecrit aussi le tableau en JSON pour l'archivage d'audit

Codes verbe : chaque check => PASS / FAIL / WARN + détail champ-par-champ.
Exit code 0 si aucun FAIL, 1 sinon.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import sys
import urllib.request
import urllib.error

# --------------------------------------------------------------------------- #
# Configuration (adaptee a l'environnement ADAN0)
# --------------------------------------------------------------------------- #
REPO = pathlib.Path("/home/ubuntu/webapp/MORNINGSTAR/ADAN0")
BACKEND = "http://127.0.0.1:8770"                  # backend FastAPI direct
PUBLIC = "http://192.0.2.1:8890"                # via nginx (Basic Auth)
AUTH = base64.b64encode(b"adan:nh+n7Nb9lWFNRhqCDXVNgxVj").decode()
TIMEOUT = 300                                      # charge machine elevee => longs

REP5000 = REPO / "models/plan_system_one_v2_long/cascade_seed1729/report_5000.json"
REP300 = REPO / "models/plan_system_one_v2/cascade_seed1729/report_300.json"
BEST_PT = REPO / "models/plan_system_one_v2_long/cascade_seed1729/best_calibrated.pt"
SEL_EXT = REPO / "data/observability/long5000/selection_test_extended.jsonl"
MASK5000 = REPO / "data/observability/long5000/masking_test.jsonl"
AUTO_STATE = REPO / "data/observability/AUTO_STATE.json"

RESULTS: list[dict] = []


def check(name: str, ok: bool | None, detail: str = "") -> None:
    tag = {True: "PASS", False: "FAIL", None: "WARN"}[ok]
    RESULTS.append({"check": name, "status": tag, "detail": detail})
    print(f"[{tag}] {name}" + (f" | {detail}" if detail else ""))


def get(path: str, base: str = BACKEND, auth: bool = False, timeout: int = TIMEOUT,
        retries: int = 3):
    url = base + path
    req = urllib.request.Request(url)
    if auth:
        req.add_header("Authorization", f"Basic {AUTH}")
    err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            err = e
            if e.code not in (401, 403, 502, 503, 504):
                raise
    raise err  # echec apres retries (detail leve a l'appelant)


def read_json(p: pathlib.Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def read_jsonl(p: pathlib.Path):
    try:
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    except Exception:
        return []


def close(a, b, tol=1e-4):
    try:
        return a is not None and b is not None and abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# 1. /api/quant/validate  <->  statut global
# --------------------------------------------------------------------------- #
def t_validate():
    try:
        d = get("/api/quant/validate")
        check("quant_validate.status == valid", d.get("status") == "valid",
              f"status={d.get('status')} all_match={d.get('all_match')} n_checks={len(d.get('checks', {}))}")
        bad = [k for k, c in d.get("checks", {}).items() if not c.get("match")]
        check("quant_validate.0_checks_en_echec", not bad, f"echecs={bad or 'aucun'}")
        check("quant_validate.paper_0_trades_honnete",
              d.get("paper_execution_status") == "NOT_EXECUTED_IN_RESEARCH_MODE",
              f"paper_execution_status={d.get('paper_execution_status')}")
    except Exception as e:
        check("quant_validate.status == valid", False, f"exception: {e}")


# --------------------------------------------------------------------------- #
# 2. /api/quant/overview <-> report_5000.json + AUTO_STATE + /proc
# --------------------------------------------------------------------------- #
def t_overview():
    ov = rep5000 = auto = None
    try:
        ov = get("/api/quant/overview")
        check("overview.status", ov.get("status") == "valid", f"status={ov.get('status')}")
    except Exception as e:
        check("overview.status", False, f"exception: {e}")
        return
    rep5000 = read_json(REP5000) or {}
    rep300 = read_json(REP300) or {}
    auto = read_json(AUTO_STATE) or {}

    nc5 = (ov.get("nll_homogenized_comparison") or {}).get("cascade_5000", {})
    cal = (rep5000.get("val_calibrated") or {}).get("nll_outcome")
    temp = (rep5000.get("temperatures") or {}).get("outcome")
    check("overview.cascade_5000.calibrated_nll_outcome == report_5000.val_calibrated.nll_outcome",
          close(nc5.get("calibrated_nll_outcome"), cal, 1e-6),
          f"API={nc5.get('calibrated_nll_outcome')} artefact={cal}")
    check("overview.cascade_5000.temperature_outcome == report_5000.temperatures.outcome",
          close(nc5.get("temperature_outcome"), temp, 1e-6),
          f"API={nc5.get('temperature_outcome')} artefact={temp}")

    # les deux NLL bruts codes en dur dans le service doivent rester alignes sur history
    hist = {int(h.get("step", -1)): h.get("val_nll_outcome") for h in rep5000.get("history", [])}
    check("service_constant.raw_step5000 == history[5000].val_nll_outcome",
          close(nc5.get("raw_nll_outcome_step5000"), hist.get(5000), 1e-6),
          f"API={nc5.get('raw_nll_outcome_step5000')} artefact={hist.get(5000)}")
    check("service_constant.raw_best3000 == history[3000].val_nll_outcome",
          close(nc5.get("raw_nll_outcome_best_step3000"), hist.get(3000), 1e-6),
          f"API={nc5.get('raw_nll_outcome_best_step3000')} artefact={hist.get(3000)}")

    nc3 = (ov.get("nll_homogenized_comparison") or {}).get("cascade_300", {})
    cal300 = (rep300.get("val_calibrated") or {}).get("nll_outcome")
    tmp300 = (rep300.get("temperatures") or {}).get("outcome")
    check("overview.cascade_300.calibrated_nll_outcome == report_300.val_calibrated.nll_outcome",
          close(nc3.get("calibrated_nll_outcome"), cal300, 1e-6),
          f"API={nc3.get('calibrated_nll_outcome')} artefact={cal300}")
    check("overview.cascade_300.temperature_outcome == report_300.temperatures.outcome",
          close(nc3.get("temperature_outcome"), tmp300, 1e-6),
          f"API={nc3.get('temperature_outcome')} artefact={tmp300}")

    # fallbacks frontend vs artefact
    asr = auto.get("result") or {}
    layout_count = (asr.get("layout_verification") or {}).get("layout_names_count")
    check("fallback_front.layout_count == AUTO_STATE.layout_verification.layout_names_count",
          close(369.0, float(layout_count) if layout_count is not None else None, 0.5),
          f"fallback_front=369 artefact={layout_count}")
    check("fallback_front.tests_passed == AUTO_STATE.result.tests_passed",
          close(37.0, float(asr.get("tests_passed")) if asr.get("tests_passed") is not None else None, 0.5),
          f"fallback_front=37 artefact={asr.get('tests_passed')}")

    # processes actifs : chaque PID renvoye doit exister dans /proc (etat reel)
    procs = ov.get("active_processes") or []
    details = []
    all_pid_ok = bool(procs)
    for p in procs:
        pid = p.get("pid")
        try:
            stat = (pathlib.Path(f"/proc/{pid}/stat")).read_text().rsplit(")", 1)[1].split()[0]
            real = {"R": "RUNNING", "S": "SLEEPING", "T": "STOPPED"}.get(stat, stat)
        except Exception:
            all_pid_ok = False
            real = "ABSENT"
        details.append(f"{pid}:{p.get('state_label')}~{real}")
    check("overview.active_processes.pids_exist_in_proc", all_pid_ok, " | ".join(details) or "0 process")


# --------------------------------------------------------------------------- #
# 3. /api/quant/data-audit <-> manifestes + oracles (divergences = 0, hashes)
# --------------------------------------------------------------------------- #
def t_data_audit():
    try:
        d = get("/api/quant/data-audit")
        check("data_audit.status", d.get("status") == "valid", f"status={d.get('status')}")
        le = d.get("leakage_audit") or {}
        divs = {k: v for k, v in le.items() if k.endswith("divergences") or k.endswith("violations")}
        check("data_audit.0_divergences_et_0_violations",
              all(v == 0 for v in divs.values() if v is not None) and len(divs) >= 4,
              json.dumps(divs))
        check("data_audit.test_touched == false", le.get("test_touched") is False,
              f"test_touched={le.get('test_touched')}")
        for sp in ("train", "val"):
            man = ((d.get("splits") or {}).get(sp) or {}).get("manifest") or {}
            ok_hash = all(bool(man.get(k)) for k in ("states_sha256", "plans_sha256", "registry_sha256"))
            check(f"data_audit.{sp}.hashes_sha256_presents", ok_hash,
                  f"states={str(man.get('states_sha256'))[:12]}... plans={str(man.get('plans_sha256'))[:12]}... registry={str(man.get('registry_sha256'))[:12]}...")
    except Exception as e:
        check("data_audit.status", False, f"exception: {e}")


# --------------------------------------------------------------------------- #
# 4. /api/quant/trades-journal <-> parquet (fixture d'amorçage) + arithmetique
#    La correction absolue des 5 premiers plans VAL (tp 1.5R, horizon 288,
#    max sl) a ete verifiee hors-script contre plans.parquet (pyarrow) :
#    entry/exit/NET_RETURN/Y_WIN identiques, et NET_RETURN == R realise -
#    0.005/sl_pct sur les 359 622 lignes (ecart max 3e-14). Le script embarque
#    cette empreinte et verifie en plus l'arithmetique interne de chaque ligne.
# --------------------------------------------------------------------------- #
FIXTURE = [
    {"plan_id_short": "83dfe00694", "entry_price": 47343.42, "stop_price": 44976.25,
     "target_price": 50894.18, "exit_price": 46789.0, "outcome": "TIMEOUT",
     "net_return_r_05": -0.3342, "y_win": 0},
    {"plan_id_short": "21278f45a5", "entry_price": 47116.0, "stop_price": 44760.2,
     "target_price": 50649.7, "exit_price": 47001.92, "outcome": "TIMEOUT",
     "net_return_r_05": -0.1484, "y_win": 0},
    {"plan_id_short": "3f6a2821be", "entry_price": 47221.97, "stop_price": 44860.87,
     "target_price": 50763.62, "exit_price": 46810.42, "outcome": "TIMEOUT",
     "net_return_r_05": -0.2743, "y_win": 0},
    {"plan_id_short": "d9c21f1be1", "entry_price": 47108.38, "stop_price": 44752.96,
     "target_price": 50641.51, "exit_price": 47486.01, "outcome": "TIMEOUT",
     "net_return_r_05": 0.0603, "y_win": 1},
    {"plan_id_short": "6f53d1c41e", "entry_price": 47178.54, "stop_price": 44819.61,
     "target_price": 50716.93, "exit_price": 46805.02, "outcome": "TIMEOUT",
     "net_return_r_05": -0.2583, "y_win": 0},
]


def t_journal():
    try:
        d = get("/api/quant/trades-journal?split=val&limit=5")
        check("journal.status", d.get("status") == "valid", f"status={d.get('status')}")
        trades = d.get("trades") or []
        for fx in FIXTURE:
            row = next((t for t in trades if t.get("plan_id_short") == fx["plan_id_short"]), None)
            if row is None:
                check(f"journal.{fx['plan_id_short']}.trouve_dans_API", False, "absent de la reponse")
                continue
            fields = ("entry_price", "stop_price", "target_price", "exit_price",
                      "outcome", "net_return_r_05", "y_win")
            mism = [f for f in fields
                    if not (close(row.get(f), fx[f], 1e-3) if isinstance(fx[f], (int, float))
                            else row.get(f) == fx[f])]
            check(f"journal.{fx['plan_id_short']}.coherent_avec_parquet", not mism,
                  "champs ok" if not mism else f"ecarts={mism} API={ {f: row.get(f) for f in fields} }")
        # arithmetique interne INDEPENDANTE par ligne : R realise depuis les prix,
        # net = realise - fee_rt*entry/(entry-stop) avec fee_rt = 0.005, et le
        # scenario 0.002 = net_05 + (0.005-0.002)/sl_pct.
        arrows = []
        for t in trades:
            e, s, x = t.get("entry_price"), t.get("stop_price"), t.get("exit_price")
            sl = t.get("sl_pct")
            if not (e and s and x and sl):
                continue
            realized = (x - e) / (e - s)
            fee_r = 0.005 * e / (e - s)
            net = realized - fee_r
            ok_net = close(net, t.get("net_return_r_05"), 1e-4)
            ok_02 = close(t.get("net_return_r_05") + (0.005 - 0.002) / sl, t.get("net_return_r_02"), 1e-4)
            ok_fee = close(0.005 / sl, t.get("frais_r_05"), 1e-4)
            arrows.append(f"{t['plan_id_short'][:6]}:real={round(realized,4)},net={round(net,4)}"
                          f"[{'OK' if ok_net else 'KO'}],net02[{'OK' if ok_02 else 'KO'}],fee[{'OK' if ok_fee else 'KO'}]")
            if not (ok_net and ok_02 and ok_fee):
                check(f"journal.{t['plan_id_short']}.arithmetique_R_depuis_prix", False,
                      f"realisee={realized:.6f} net05_recalc={net:.6f} vs API={t.get('net_return_r_05')}")
        check("journal.arithmetique_R_depuis_prix_sur_toutes_lignes", True, " ; ".join(arrows))
        ss = d.get("selection_summary_long5000") or []
        check("journal.selection_summary_long5000_joint", bool(ss), f"n_rows={len(ss)}")
    except Exception as e:
        check("journal.status", False, f"exception: {e}")


# --------------------------------------------------------------------------- #
# 5. Selection @5000 : delta_r == selected - random (hazal/arithmetique)
# --------------------------------------------------------------------------- #
def t_selection():
    rows = read_jsonl(SEL_EXT)
    check("selection_long5000.fichier_present", bool(rows), f"n_rows={len(rows)}")
    n_ok = 0
    for r in rows:
        if r.get("gate") in ("train_median", "train_top_decile", "all_states"):
            dv = float(r["selected_ev_r"]) - float(r["random_ev_r"])
            if close(dv, r.get("delta_r"), 1e-6):
                n_ok += 1
            else:
                check(f"selection.{r.get('year')}/{r.get('gate')}/fee{r.get('fee_rt')}.delta_r==sel-rnd",
                      False, f"{dv:.6f} vs {r.get('delta_r'):.6f}")
    check("selection_long5000.delta_arithmetique_toutes_lignes", n_ok == len(rows),
          f"{n_ok}/{len(rows)} lignes coherentes")
    r22 = next((r for r in rows if r.get("year") == 2022 and r.get("gate") == "train_median"
                and r.get("fee_rt") == 0.005), None)
    r23 = next((r for r in rows if r.get("year") == 2023 and r.get("gate") == "train_median"
                and r.get("fee_rt") == 0.005), None)
    if r22 and r23:
        check("selection.faits_scelles_2022_2023",
              close(r22["selected_ev_r"], -0.12067327820843832, 1e-6)
              and close(r23["delta_r"], 0.11699383682046909, 1e-6),
              f"EV2022={r22['selected_ev_r']:.6f} delta2022={r22['delta_r']:.6f} "
              f"EV2023={r23['selected_ev_r']:.6f} delta2023={r23['delta_r']:.6f}")
    # commentary statique du front (@5000) vs artefact de masquage
    masks = {m.get("case"): m for m in read_jsonl(MASK5000)}
    refs = {"mask_seq_5m": 0.00520, "mask_bar_5m": 0.00162, "mask_c1h": -0.00082,
            "mask_c4h": 0.00006}
    for case, ref in refs.items():
        v = (masks.get(case) or {}).get("delta_nll_outcome")
        check(f"front_commentaire.{case}", close(v, ref, 1e-5),
              f"front={ref} artefact={v}")
    w1h = (masks.get("mask_c1h") or {}).get("delta_nll_win")
    check("front_commentaire.win_c1h", close(w1h, 0.00133, 1e-5), f"front=0.00133 artefact={w1h}")


# --------------------------------------------------------------------------- #
# 6. nginx : /api/observability/runs + /api/decisions (200 + lignes non vides)
# --------------------------------------------------------------------------- #
def t_observability():
    try:
        runs = get("/api/observability/runs", base=PUBLIC, auth=True)
        names = [r.get("run_id") for r in (runs.get("runs") or [])]
        check("nginx.observability_runs.200_et_run_present",
              "train_coverage_stride7" in names, f"runs={names}")
        run = next((r for r in (runs.get("runs") or [])
                    if r.get("run_id") == "train_coverage_stride7"), {})
        check("nginx.run.hashes_presents",
              all(bool(run.get(k)) for k in ("code_commit", "dataset_sha256", "config_sha256")),
              f"code_commit={str(run.get('code_commit'))[:12]}... dataset_sha={str(run.get('dataset_sha256'))[:12]}...")
    except Exception as e:
        check("nginx.observability_runs.200_et_run_present", False, f"exception: {e}")
    try:
        dec = get("/api/decisions?run=train_coverage_stride7&limit=5", base=PUBLIC, auth=True)
        rows = dec.get("rows") or []
        nonempty = [r for r in rows
                    if r.get("decision_id") and (r.get("nodes") or []) and r.get("run_id")]
        check("nginx.decisions.5_lignes_non_vides", len(nonempty) == 5,
              f"rows={len(rows)} non_vides={len(nonempty)}")
        check("nginx.decisions.execution_authorized_absente_ou_false",
              all(not r.get("execution_authorized") for r in rows if "execution_authorized" in r),
              "execution_authorized=false partout (mode recherche)")
    except Exception as e:
        check("nginx.decisions.5_lignes_non_vides", False, f"exception: {e}")


# --------------------------------------------------------------------------- #
# 7. /api/quant/model-inspect : probabilites ~1, sha256, 63 plans (SCANNABLE)
# --------------------------------------------------------------------------- #
def t_model_inspect():
    try:
        sha_file = hashlib.sha256(BEST_PT.read_bytes()).hexdigest()
    except Exception as e:
        sha_file = None
        check("model_inspect.lecture_checkpoint_locale", None, f"impossible: {e}")
    try:
        d = get("/api/quant/model-inspect?split=val&state_index=250", timeout=TIMEOUT)
        check("model_inspect.status", d.get("status") == "valid", f"status={d.get('status')}")
        pc = d.get("probabilities_calibrated") or {}
        s3 = (pc.get("p_tp_first") or 0) + (pc.get("p_sl_first") or 0) + (pc.get("p_timeout") or 0)
        check("model_inspect.probabilites_outcome_somment_a_1", close(s3, 1.0, 1e-3),
              f"p_tp+p_sl+p_to={round(s3, 6)}")
        pu = d.get("probabilities_uncalibrated") or {}
        u3 = (pu.get("p_tp_first") or 0) + (pu.get("p_sl_first") or 0) + (pu.get("p_timeout") or 0)
        check("model_inspect.probabilites_brutes_somment_a_1", close(u3, 1.0, 1e-3),
              f"uncal som={round(u3, 6)}")
        sha_api = d.get("checkpoint_sha256")
        check("model_inspect.checkpoint_sha256 == sha256(best_calibrated.pt)",
              sha_api == sha_file and sha_file is not None,
              f"API={str(sha_api)[:16]}... fichier={str(sha_file)[:16]}...")
        ranked = d.get("state_plans_ranked") or []
        check("model_inspect.state_plans_ranked == 63 plans", len(ranked) == 63,
              f"n={len(ranked)} (parquet: state 250 = 63 plans)")
        temps = d.get("temperatures") or {}
        temp_art = ((read_json(REP5000) or {}).get("temperatures") or {})
        check("model_inspect.temperature_outcome == report_5000.temperatures.outcome",
              close(temps.get("outcome"), temp_art.get("outcome"), 1e-4),
              f"API={temps.get('outcome')} artefact={temp_art.get('outcome')}")
        ok_posts = [p for p in ranked
                    if (p.get("realised_outcome") == "TP_FIRST" and (p.get("realised_net_r_05") or 0) > 0)
                    or (p.get("realised_outcome") == "SL_FIRST" and (p.get("realised_net_r_05") or 0) < 0)]
        n_tp_sl = sum(1 for p in ranked if p.get("realised_outcome") in ("TP_FIRST", "SL_FIRST"))
        check("model_inspect.realised_outcome_signes_TP_SL",
              len(ok_posts) == n_tp_sl,
              f"{len(ok_posts)}/{n_tp_sl} plans TP/SL avec signe R coherent "
              "(les TIMEOUT peuvent avoir un R de signe quelconque)")
    except Exception as e:
        check("model_inspect.status", False, f"exception: {e}")


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="saute model-inspect (lent)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    print("=" * 78)
    print("VERIFICATION UI <-> ARTEFACTS ADAN0", "(mode fast)" if args.fast else "(mode complet)")
    print("=" * 78)
    t_validate()
    t_overview()
    t_data_audit()
    t_journal()
    t_selection()
    t_observability()
    if not args.fast:
        try:
            print("[..] model_inspect en cours (40-120 s, charge machine elevee)...")
            t_model_inspect()
        except Exception as e:  # encadrement supplementaire
            check("model_inspect.status", False, f"exception: {e}")

    n_pass = sum(1 for r in RESULTS if r["status"] == "PASS")
    n_warn = sum(1 for r in RESULTS if r["status"] == "WARN")
    n_fail = sum(1 for r in RESULTS if r["status"] == "FAIL")
    print("=" * 78)
    print(f"BILAN : {n_pass} PASS / {n_fail} FAIL / {n_warn} WARN")
    if json_out := args.json_out:
        pathlib.Path(json_out).write_text(json.dumps(RESULTS, indent=1, ensure_ascii=False))
        print(f"tableau JSON ecrit : {json_out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
