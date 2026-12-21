"""Portes du pré-vol §8 (18 nov) — VÉRIFICATEURS PURS, sans env ni SB3.

Chaque porte est une fonction qui reçoit des mesures déjà collectées et rend
`{"PASS": bool, ...détails}`. Deux règles de conception :

1. **Contrôle négatif obligatoire** : chaque vérificateur DOIT échouer sur
   l'artefact connu mauvais correspondant (run pre-§3, reward shaping pré-§4,
   obs S1 constante, masque inversé, croissance sans rebase). Les tests
   `tests/test_preflight_checks.py` exercent les deux sens — une porte qui ne
   sait pas dire NON n'est pas une porte.
2. **Aucune tolérance cachée** : les seuils sont des paramètres explicites,
   écrits dans dev.md §33 AVANT le run.

Aucune correction n'est appliquée ici : on mesure et on rend un verdict.
"""
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

WAIT, ENTER, HOLD, EXIT = 0, 1, 2, 3
VALID_INTENTS = (WAIT, ENTER, HOLD, EXIT)


def check_action_chain(chains: Sequence[dict]) -> Dict:
    """C1 — chaîne `sampled→validated→routed→attempted→result` complète.

    `chains` : un dict par pas, avec au moins `sampled`, `validated`,
    `routed`, `attempted`, `result`. `validated` doit être une intention
    SÉMANTIQUE 0..3 (jamais −1/0 brut d'un Box5). Un refus doit être
    VISIBLE (`result` explicite), jamais absent.
    """
    n = len(chains)
    missing = []
    bad_validated = []
    visible_refus = 0
    n_kill_terminals = 0
    for k, c in enumerate(chains):
        if not isinstance(c, dict):
            missing.append(k)
            continue
        # Kill-switch : cas TERMINAL explicite (pénalité terminale FIXE, jamais
        # un Δequity). Il n'y a pas de route à évaluer — on l'exempte des cinq
        # champs mais on le COMPTE : un kill ne doit pas devenir invisible.
        if str(c.get("result")) == "kill_switch_terminal":
            n_kill_terminals += 1
            continue
        if any(f not in c for f in ("sampled", "validated", "routed",
                                    "attempted", "result")):
            missing.append(k)
            continue
        raw = c["validated"]
        # `int()` seul MASQUERAIT le défaut pre-§3 : 0,35 (sortie Box5) se
        # tronque en 0 = WAIT et passerait pour une intention valide. On
        # exige donc une valeur ENTIÈRE (au sens sémantique) : booléens et
        # flottants non entiers sont des violations, pas des arrondis.
        if isinstance(raw, bool):
            bad_validated.append((k, raw))
            continue
        try:
            v = int(raw)
            integral = float(raw) == float(v)
        except (TypeError, ValueError, OverflowError):
            bad_validated.append((k, raw))
            continue
        if not integral:
            bad_validated.append((k, raw))
            continue
        if v not in VALID_INTENTS:
            bad_validated.append((k, v))
        if str(c.get("result")).lower() in ("rejected", "blocked", "refused"):
            visible_refus += 1
    return {
        "gate": "C1_action_chain",
        "n": n,
        "n_kill_terminals": n_kill_terminals,
        "missing": missing[:10],
        "bad_validated": bad_validated[:10],
        "visible_refusals": visible_refus,
        "PASS": bool(n > 0 and not missing and not bad_validated),
    }


def check_reward_accounting(records: Sequence[dict], tol: float = 1e-9) -> Dict:
    """C3 — `r == Δequity nette` hors kill terminal, conservation exacte.

    `records` : un dict par pas avec `reward`, `delta_equity_net` et
    `kill` (bool). Le kill est une PÉNALITÉ TERMINALE FIXE : il est exclu de
    l'égalité pas-à-pas et compté séparément (mandat §24).
    """
    n = len(records)
    viol = []
    kills = 0
    sum_r = 0.0
    sum_deq = 0.0
    for k, rec in enumerate(records):
        try:
            r = float(rec["reward"])
            deq = float(rec["delta_equity_net"])
        except (KeyError, TypeError, ValueError):
            viol.append((k, "champ manquant/invalide"))
            continue
        if rec.get("kill"):
            kills += 1
            continue
        if not np.isfinite(r) or not np.isfinite(deq):
            viol.append((k, "non fini"))
            continue
        sum_r += r
        sum_deq += deq
        if abs(r - deq) > tol:
            viol.append((k, round(r - deq, 12)))
    gap = abs(sum_r - sum_deq)
    return {
        "gate": "C3_reward_accounting",
        "n": n,
        "kills_excluded": kills,
        "max_gap": max((abs(v[1]) for v in viol
                        if isinstance(v[1], float)), default=0.0),
        "sum_reward": round(sum_r, 12),
        "sum_delta_equity": round(sum_deq, 12),
        "conservation_gap": gap,
        "violations": viol[:10],
        "PASS": bool(n > 0 and not viol and gap <= tol),
    }


def check_s1_coverage(eligible: int, associated: int,
                      pairs: Iterable[Tuple[int, int]],
                      min_coverage_frac: float = 0.99) -> Dict:
    """C4 — couverture des barres éligibles et causalité, pas unicité des scores.

    Une ligne S1 reste normalement identique pendant plusieurs barres de 5m.
    `pairs` contient (plan_ts, bar_ts) pour chaque association observée.
    """
    ps = list(pairs)
    bad = [(k, int(p), int(t)) for k, (p, t) in enumerate(ps)
           if int(p) > int(t)]
    eligible, associated = int(eligible), int(associated)
    frac = associated / eligible if eligible > 0 else 0.0
    return {
        "gate": "C4_s1_coverage_causality",
        "eligible_bars": eligible,
        "associated_bars": associated,
        "coverage_frac": round(frac, 6),
        "causal_pairs": len(ps),
        "causality_violations": bad[:10],
        "violations": bad[:10],
        "PASS": bool(eligible > 0 and associated <= eligible
                     and len(ps) == associated
                     and frac >= min_coverage_frac and not bad),
    }


def check_enriched_state_evolution(rows: Sequence[dict]) -> Dict:
    """C4/C5 — l'état enrichi évolue sous un score S1 réutilisé."""
    grouped = {}
    for row in rows:
        if not bool(row.get("state_active", True)):
            continue
        try:
            score = np.asarray(row["s1_scores"], dtype=np.float64).reshape(-1)
            state = np.asarray(row["plan_state"], dtype=np.float64).reshape(-1)
        except (KeyError, TypeError, ValueError):
            continue
        if not np.all(np.isfinite(score)) or not np.all(np.isfinite(state)):
            continue
        grouped.setdefault(score.tobytes(), []).append(state.tobytes())
    repeated = [states for states in grouped.values() if len(states) > 1]
    changed = sum(len(set(states)) > 1 for states in repeated)
    return {
        "gate": "C4_enriched_state_evolution",
        "repeated_score_groups": len(repeated),
        "evolving_groups": changed,
        "PASS": bool(repeated and changed == len(repeated)),
    }


def check_causality(pairs: Iterable[Tuple[int, int]]) -> Dict:
    """Backward-compatible standalone causal-order check."""
    ps = list(pairs)
    return check_s1_coverage(len(ps), len(ps), ps, min_coverage_frac=0.0)


def check_action_masks(states: Sequence[dict]) -> Dict:
    """C7 — contrat du masque, par état observé.

    `states` : dicts `{mask, in_pos, plan, gates_ok}`. Contrat patron §24 :
      position → {HOLD, EXIT} exactement ;
      flat + plan + gates → {WAIT, ENTER} exactement ;
      flat sinon → {WAIT} exactement.
    Les cooldowns ne doivent JAMAIS retirer WAIT/ENTER : ils ne sont pas
    dans l'état fourni, donc un masque qui les prendrait en compte serait
    détecté comme violation (il retirerait ENTER à tort).
    """
    bad = []
    for k, st in enumerate(states):
        try:
            mask = np.asarray(st["mask"], dtype=bool).reshape(-1)
        except (KeyError, TypeError, ValueError):
            bad.append((k, "masque absent/invalide"))
            continue
        if mask.size != 4:
            bad.append((k, f"taille {mask.size} != 4"))
            continue
        if st.get("in_pos"):
            expected = {HOLD, EXIT}
        elif st.get("plan") and st.get("gates_ok"):
            expected = {WAIT, ENTER}
        else:
            expected = {WAIT}
        got = {i for i in range(4) if mask[i]}
        if got != expected:
            bad.append((k, sorted(got), sorted(expected)))
    return {
        "gate": "C7_action_masks",
        "n": len(states),
        "violations": bad[:10],
        "PASS": bool(states and not bad),
    }


def check_growth_identity(trace, tol: float = 1e-9) -> Dict:
    """C12 — croissance géométrique : identité + resets sans richesse."""
    from adan_trading_bot.evaluation.growth import (
        growth_metrics, trajectory_from_trace,
    )
    path = trajectory_from_trace(trace)
    if not path:
        return {"gate": "C12_growth", "n": 0, "PASS": False}
    res = growth_metrics(path)
    expected = (np.log(res.shadow_final / res.shadow_initial)
                if res.shadow_initial > 0 and res.shadow_final > 0 else None)
    gap = (abs(res.log_growth_total - expected)
           if expected is not None else float("inf"))
    missing_reset = [
        k for k, item in enumerate(trace[:-1])
        if isinstance(item, dict) and item.get("kill")
        and not (isinstance(trace[k + 1], dict)
                 and trace[k + 1].get("reset"))
    ]
    return {
        "gate": "C12_growth",
        "n": res.n_steps,
        "n_resets": res.n_resets,
        "n_kills": res.n_kills,
        "log_total": res.log_growth_total,
        "log_expected": expected,
        "identity_gap": gap,
        "max_drawdown": res.max_drawdown,
        "missing_reset_after_kill": missing_reset[:10],
        "PASS": bool(np.isfinite(gap) and gap <= tol
                     and np.isfinite(res.log_growth_total)
                     and not missing_reset),
    }


def check_position_state(rows: Sequence[dict], tol: float = 1e-6) -> Dict:
    """C5 — `plan_state` (8) évolutif : bornes, monotonie, non-régression.

    `rows` : un dict par pas observé, avec `plan_state` (8 valeurs),
    `in_pos`, `entry` (prix d'entrée si position ouverte) et `plan_valid`
    (le plan S1 couvre-t-il encore la barre ?). Contrôle :
      * dimension 8 et valeurs finies ;
      * horizon ∈ [0,1], MFE ∈ [0,5], MAE ∈ [−5,0] ;
      * hors position : MFE = MAE = 0 (aucune excursion à mesurer) ;
      * par position (même entrée) : MFE non décroissant, MAE non croissant ;
      * MFE ≥ R courant ≥ MAE quand le plan est valide (dim [2] = R latent) ;
      * plan échu + position ouverte : dims 0..4 et horizon à 0 MAIS les
        excursions restent renseignées (bug corrigé au §6 : les perdre ferait
        croire à PPO que le trade n'a jamais été gagnant).
    """
    bad: List[tuple] = []
    prev_entry = None
    prev_mfe = prev_mae = 0.0
    n_pos = 0
    n_expired = 0
    for k, r in enumerate(rows):
        if not isinstance(r, dict) or "plan_state" not in r:
            bad.append((k, "plan_state absent"))
            continue
        ps = np.asarray(r["plan_state"], dtype=np.float64).reshape(-1)
        if ps.size != 8:
            bad.append((k, f"taille {ps.size} != 8"))
            continue
        if not np.all(np.isfinite(ps)):
            bad.append((k, "valeur non finie"))
            continue
        if not (-tol <= ps[7] <= 1.0 + tol):
            bad.append((k, f"horizon {ps[7]:.4f} hors [0,1]"))
        if not (-tol <= ps[5] <= 5.0 + tol):
            bad.append((k, f"MFE {ps[5]:.4f} hors [0,5]"))
        if not (-5.0 - tol <= ps[6] <= tol):
            bad.append((k, f"MAE {ps[6]:.4f} hors [-5,0]"))
        in_pos = bool(r.get("in_pos"))
        entry = r.get("entry")
        if not in_pos:
            if abs(ps[5]) > tol or abs(ps[6]) > tol:
                bad.append((k, "excursion non nulle hors position"))
            prev_entry, prev_mfe, prev_mae = None, 0.0, 0.0
            continue
        n_pos += 1
        if prev_entry is not None and entry == prev_entry:
            if ps[5] < prev_mfe - tol:
                bad.append((k, f"MFE décroissant {ps[5]:.6f} < {prev_mfe:.6f}"))
            if ps[6] > prev_mae + tol:
                bad.append((k, f"MAE croissant {ps[6]:.6f} > {prev_mae:.6f}"))
        plan_valid = bool(r.get("plan_valid", True))
        if plan_valid:
            if ps[5] < ps[2] - 1e-4:
                bad.append((k, "MFE < R courant"))
            if ps[2] < ps[6] - 1e-4:
                bad.append((k, "R courant < MAE"))
        else:
            n_expired += 1
            if np.any(np.abs(ps[:5]) > tol) or abs(ps[7]) > tol:
                bad.append((k, "plan échu : dims 0..4/horizon non nulles"))
            # Le plan qui expire ne doit PAS effacer les excursions d'une
            # position toujours ouverte (bug réel du §6).
            if prev_entry is not None and entry == prev_entry:
                if prev_mfe > tol and ps[5] <= tol:
                    bad.append((k, "excursions MFE perdues à l'expiration"))
                if prev_mae < -tol and ps[6] >= -tol:
                    bad.append((k, "excursions MAE perdues à l'expiration"))
        prev_entry, prev_mfe, prev_mae = entry, float(ps[5]), float(ps[6])
    return {
        "gate": "C5_position_state",
        "n": len(rows),
        "n_in_pos": n_pos,
        "n_plan_expired_in_pos": n_expired,
        "violations": bad[:10],
        "PASS": bool(rows and n_pos > 0 and not bad),
    }


def check_holding_consistency(receipts: Sequence[dict],
                              bar_seconds: float = 300.0,
                              tol_steps: float = 1.0) -> Dict:
    """C8 — compteur de détention remis à zéro à CHAQUE ouverture.

    `receipts` : clôtures du registre global (`_closed_trades_global`), avec
    `open_step`, `step` (clôture) et `duration_h`. Le bug des sweeps du
    16 nov cumulait les durées entre trades : la durée enregistrée ne
    correspondait plus à `clôture − ouverture`. Contrôle :
    `|duration_h − (step − open_step)·bar_seconds/3600| ≤ tol_steps barres`.
    Une durée NÉGATIVE ou un `open_step` postérieur à la clôture est aussi
    une violation (compteur non réinitialisé).
    """
    bad: List[tuple] = []
    for k, r in enumerate(receipts):
        if not isinstance(r, dict):
            bad.append((k, "entrée invalide"))
            continue
        op, st, dur = r.get("open_step"), r.get("step"), r.get("duration_h")
        if op is None or st is None or dur is None:
            bad.append((k, "open_step/step/duration_h manquant"))
            continue
        try:
            op, st, dur = int(op), int(st), float(dur)
        except (TypeError, ValueError):
            bad.append((k, "champ non numérique"))
            continue
        steps = st - op
        if steps < 0:
            bad.append((k, f"open_step {op} > step {st}"))
            continue
        expected = steps * float(bar_seconds) / 3600.0
        tolerance = tol_steps * float(bar_seconds) / 3600.0
        if abs(dur - expected) > tolerance + 1e-12:
            bad.append((k, f"durée {dur:.4f} h != attendu {expected:.4f} h"))
    return {
        "gate": "C8_holding_counter",
        "n": len(receipts),
        "violations": bad[:10],
        "PASS": bool(receipts and not bad),
    }


def check_chunk_coverage(chunks: Sequence[dict],
                         expected_chunks: Sequence[int] = (0, 1, 2, 3, 4),
                         min_coverage_frac: float = 0.99) -> Dict:
    """C9 — chunks chronologiques complets, non chevauchants et couverts."""
    expected = [int(x) for x in expected_chunks]
    by_id = {}
    invalid = []
    for row in chunks:
        try:
            idx = int(row["chunk"])
            if idx in by_id:
                invalid.append((idx, "chunk dupliqué"))
            by_id[idx] = row
        except (KeyError, TypeError, ValueError):
            invalid.append((None, "chunk invalide"))
    missing = [idx for idx in expected if idx not in by_id]
    extras = sorted(set(by_id) - set(expected))
    low_coverage, overlaps, intervals = [], [], []
    for idx in expected:
        row = by_id.get(idx)
        if row is None:
            continue
        try:
            n_expected = int(row["expected_bars"])
            n_visited = int(row["visited_bars"])
            start, end = int(row["start_ts"]), int(row["end_ts"])
            frac = n_visited / n_expected if n_expected > 0 else 0.0
            if frac < min_coverage_frac:
                low_coverage.append((idx, n_expected, n_visited, frac))
            if end < start:
                invalid.append((idx, "bornes inversées"))
            intervals.append((idx, start, end))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            invalid.append((idx, "mesure manquante/invalide"))
    intervals.sort(key=lambda x: x[1])
    for left, right in zip(intervals, intervals[1:]):
        if right[1] <= left[2]:
            overlaps.append((left[0], right[0], left[2], right[1]))
    return {
        "gate": "C9_chunk_coverage",
        "expected_chunks": expected,
        "observed_chunks": sorted(by_id),
        "missing_chunks": missing,
        "extra_chunks": extras,
        "low_coverage": low_coverage,
        "overlaps": overlaps,
        "invalid": invalid,
        "PASS": bool(expected and not missing and not extras and not low_coverage
                     and not overlaps and not invalid),
    }


def check_selectivity_qualification(rule: dict) -> Dict:
    """C10 — qualification gelée à EV>0,004, 100 trades et signe positif 22/23."""
    try:
        ev = float(rule["ev_net"])
        trades = int(rule["trades"])
        ev_2022 = float(rule["ev_2022"])
        ev_2023 = float(rule["ev_2023"])
        finite = bool(np.all(np.isfinite([ev, ev_2022, ev_2023])))
    except (KeyError, TypeError, ValueError):
        finite, ev, trades, ev_2022, ev_2023 = False, 0.0, 0, 0.0, 0.0
    checks = {
        "finite": finite,
        "net_ev_gt_0_004": bool(finite and ev > 0.004),
        "at_least_100_trades": trades >= 100,
        "positive_same_sign_2022_2023": bool(
            finite and ev_2022 > 0.0 and ev_2023 > 0.0),
    }
    return {"gate": "C10_selectivity", "checks": checks,
            "PASS": bool(all(checks.values()))}


def check_training_gates(metrics: dict) -> Dict:
    """C11 — critères préenregistrés G1–G6, sans lancer un entraînement."""
    try:
        checks = {
            "G1_enter_seen": int(metrics["enter_count"]) > 0,
            "G2_distribution_unlocked":
                not bool(metrics["distribution_locked"]),
            "G3_equity_mobile": bool(metrics["equity_mobile"]),
            "G4_integrity_at_least_50pct":
                float(metrics["integrity_frac"]) >= 0.5,
            "G5_disk_at_least_2gb":
                float(metrics["disk_free_gb"]) >= 2.0,
            "G6_holding_48h":
                (float(metrics["median_holding_h"]) >= 24.0
                 and float(metrics["holding_48h_frac"]) > 0.0),
        }
    except (KeyError, TypeError, ValueError):
        return {"gate": "C11_training_gates", "checks": {},
                "PASS": False, "error": "missing_or_invalid_metric"}
    return {"gate": "C11_training_gates", "checks": checks,
            "PASS": bool(all(checks.values()))}


def summarize(reports: Sequence[Dict]) -> Dict:
    """Agrège les portes : une seule rouge = NO-GO."""
    reports = list(reports)
    failed = [r.get("gate", "?") for r in reports if not r.get("PASS")]
    return {
        "n_gates": len(reports),
        "failed": failed,
        "PASS": bool(reports and not failed),
        "gates": reports,
    }
