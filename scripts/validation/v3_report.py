#!/usr/bin/env python
"""Build the durable VAL v3 report; never issue a verdict before 5/5 chunks."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WORKTREE = Path(os.environ.get(
    "ADAN_WORKTREE",
    "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"))
# Pure checks only. Importing the bot package initializes the trading stack.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" /
                       "adan_trading_bot" / "evaluation"))

RULES = ("R0_all_admissible", "R1_ptp_q4", "R2_ptp_p90",
         "R3_nrp_q75", "R4_ptp_q4_mae_ok", "R5_pwin_q75")


def _chronology_audit(chunks: dict, ids: list[int]) -> dict:
    missing_trace = []
    repeated = []
    inconsistent = []
    kill_reset_mismatch = []
    revisit_count = 0
    for chunk_id in ids:
        chunk = chunks[str(chunk_id)]
        for rule_name in RULES:
            row = chunk.get("rules", {}).get(rule_name, {})
            replay_count = int(row.get("steps_including_replays", 0)) - int(
                row.get("unique_bars", 0))
            revisit_count += max(0, replay_count)
            counts = row.get("timestamp_visit_counts")
            if not isinstance(counts, dict):
                missing_trace.append(f"{chunk_id}:{rule_name}")
                if replay_count > 0:
                    repeated.append(f"{chunk_id}:{rule_name}")
                continue
            visit_total = sum(int(v) for v in counts.values())
            steps = int(row.get("steps_including_replays", -1))
            if visit_total != steps or any(int(v) != 1 for v in counts.values()):
                inconsistent.append(f"{chunk_id}:{rule_name}")
            if replay_count > 0:
                repeated.append(f"{chunk_id}:{rule_name}")
            if int(row.get("growth_check", {}).get("n_kills", 0)) != int(
                    row.get("growth_check", {}).get("n_resets", 0)):
                kill_reset_mismatch.append(f"{chunk_id}:{rule_name}")
            kill_events = row.get("kill_events")
            n_kills = int(row.get("growth_check", {}).get("n_kills", 0))
            if not isinstance(kill_events, list):
                missing_trace.append(f"{chunk_id}:{rule_name}:kill_events")
            elif len(kill_events) != n_kills or any(
                    not isinstance(event, dict)
                    or int(event.get("chunk_id", -1)) != chunk_id
                    or event.get("portfolio_episode_id") is None
                    or str(event.get("timestamp_ns")) not in counts
                    for event in kill_events):
                kill_reset_mismatch.append(f"{chunk_id}:{rule_name}:kill_events")
            if row.get("repeated_timestamp_events"):
                repeated.append(f"{chunk_id}:{rule_name}")
    return {
        "PASS": not (missing_trace or repeated or inconsistent or kill_reset_mismatch),
        "missing_trace": missing_trace,
        "repeated_timestamps": repeated,
        "revisit_count": revisit_count,
        "inconsistent_counts": inconsistent,
        "kill_reset_mismatch": kill_reset_mismatch,
    }


def ordered_evidence(data):
    """Verify actual step order independently of JSON key sorting and union coverage."""
    issues = []
    previous = None
    if data.get("completed_chunks") != list(range(5)):
        issues.append("completed_chunks")
    for idx in range(5):
        chunk = data["chunks"][str(idx)]
        cov = chunk["coverage"]
        expected = chunk.get("expected_order_ns")
        if (not isinstance(expected, list) or not expected
                or any(type(t) is not int for t in expected)
                or len(expected) != cov["expected_bars"]
                or chunk.get("chunk") != idx or cov["chunk"] != idx
                or (expected[0], expected[-1]) != (cov["start_ts"], cov["end_ts"])
                or any(b <= a for a, b in zip(expected, expected[1:]))
                or (previous is not None and expected[0] <= previous)):
            issues.append(f"{idx}:window")
            continue
        if data.get("manifest", {}).get("trace_schema") == 3:
            import hashlib
            import struct
            windows = (data["manifest"].get("val_inputs") or {}).get("windows", [])
            if (len(windows) != 5 or windows[idx].get("chunk") != idx
                    or windows[idx].get("order_sha256") != hashlib.sha256(
                        struct.pack("<%dq" % len(expected), *expected)).hexdigest()):
                issues.append(f"{idx}:source")
        previous = expected[-1]
        valid = set(expected)
        for name in RULES:
            row = chunk["rules"][name]
            order = row.get("visit_order_ns")
            counts = row.get("timestamp_visit_counts")
            if (not isinstance(order, list) or not isinstance(counts, dict)
                    or len(order) != row.get("unique_bars")
                    or len(order) != row.get("steps_including_replays")
                    or len(order) != len(counts)
                    or len(order)*100 < 99*len(expected)
                    or any(type(t) is not int or t not in valid
                           or counts.get(str(t), counts.get(t)) != 1 for t in order)
                    or any(b <= a for a, b in zip(order, order[1:]))):
                issues.append(f"{idx}:{name}:order")
                continue
            events = row.get("kill_events", [])
            if data.get("manifest", {}).get("trace_schema") == 3:
                growth = row.get("growth_check", {})
                if (not growth.get("PASS") or growth.get("n_kills") != row.get("kills")
                        or growth.get("n_resets") != row.get("kills")):
                    issues.append(f"{idx}:{name}:capital")
                if isinstance(events, list):
                    for event in events:
                        step = event.get("step") if isinstance(event, dict) else None
                        if (type(step) is not int or not 1 <= step <= len(order)
                                or (step < len(order) and event.get("resume_ns") != order[step])
                                or (step == len(order) and (not event.get("last_bar")
                                                           or order[-1] != expected[-1]))):
                            issues.append(f"{idx}:{name}:resume")
            events = row.get("kill_events", [])
            if (not isinstance(events, list) or len(events) != row.get("kills")
                    or any(not isinstance(e, dict)
                           or type(e.get("step")) is not int
                           or not 1 <= e["step"] <= len(order)
                           or order[e["step"]-1] != e.get("timestamp_ns")
                           or e.get("portfolio_episode_id") != j
                           or (j and e["step"] <= events[j-1]["step"])
                           for j,e in enumerate(events))):
                issues.append(f"{idx}:{name}:kill")
    return issues


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_report(data: dict) -> str:
    from preflight_checks import (
        check_chunk_coverage, check_selectivity_qualification,
    )

    chunks = data.get("chunks", {})
    ids = sorted(int(k) for k in chunks)
    complete = ids == list(range(5))
    lines = [
        "# Sweep VAL v3 — rapport incrémental",
        "",
        f"Chunks terminés : **{len(ids)}/5** (`{', '.join(map(str, ids)) or 'aucun'}`).",
        "",
        ("Verdict global : **EN ATTENTE** — aucun verdict avant 5/5."
         if not complete else
         "Chunks 5/5 traités ; verdict soumis à la certification C9 chronologie."),
        "",
        "Seuils TRAIN gelés : ptp_q4=0.631989, ptp_p90=0.635697, "
        "nrp_q75=-0.056286, pwin_q75=0.613693, mae_median=0.640364.",
        "",
        "## Couverture par chunk",
        "",
        "| chunk | attendu | visité unique | couverture | doublons | trous 5m | première | dernière |",
        "|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    coverage_rows = []
    for k in ids:
        chunk = chunks[str(k)]
        cov = chunk["coverage"]
        coverage_rows.append(cov)
        lines.append(
            f"| {k} | {cov['expected_bars']} | {cov['visited_bars']} | "
            f"{_fmt(cov['coverage_frac'] * 100, 2)}% | {cov['duplicate_visits']} | "
            f"{cov['holes_5m']} | {cov['first_ts']} | {cov['last_ts']} |")
    c9 = (check_chunk_coverage(coverage_rows) if complete else None)
    if complete:
        chronology = _chronology_audit(chunks, ids)
        issues = ordered_evidence(data)
        c9_pass = bool(c9["PASS"] and chronology["PASS"] and not issues)
        lines.append("\nC9 ordre des visites — " + (", ".join(issues) or "OK"))
        lines.extend(["", f"C9 couverture + chronologie : **{'PASS' if c9_pass else 'FAIL'}** "
                      f"(chevauchements={len(c9['overlaps'])}, "
                      f"chunks manquants={len(c9['missing_chunks'])}, "
                      f"couverture insuffisante={len(c9['low_coverage'])}, "
                      f"mesures invalides={len(c9['invalid'])}, "
                      f"traces absentes={len(chronology['missing_trace'])}, "
                      f"chronologies répétées={len(chronology['repeated_timestamps'])}, "
                      f"revisites agrégées={chronology['revisit_count']}, "
                      f"comptages incohérents={len(chronology['inconsistent_counts'])}, "
                      f"kill/reset incohérents={len(chronology['kill_reset_mismatch'])})."])

    lines.extend([
        "",
        "## Résultats par règle et chunk",
        "",
        "| chunk | règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | slippage | sorties TP/SL/EXIT/48h | max DD |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ])
    for k in ids:
        chunk = chunks[str(k)]
        for rule_name in RULES:
            row = chunk["rules"][rule_name]
            wr = None if row["winrate"] is None else row["winrate"] * 100
            tp_before_sl = (None if row["p_tp_before_sl"] is None
                            else row["p_tp_before_sl"] * 100)
            lines.append(
                f"| {k} | {rule_name} | {row['plans_seen']} | "
                f"{row['plans_admissible']} | {row['enter_requests']} | "
                f"{row['opens']} | {row['trades']} | "
                f"{_fmt(wr, 1)}% | "
                f"{_fmt(tp_before_sl, 1)}% | "
                f"{_fmt(row['ev_net_per_trade'])} | {_fmt(row['fees_usd'])} | "
                f"{row['slippage_bps_per_fill']} bps/fill (embedded) | "
                f"{row['exits']['TP']}/{row['exits']['SL']}/"
                f"{row['exits']['EXIT']}/{row['exits']['48h']} | "
                f"{_fmt(row['max_drawdown'] * 100, 2)}% |")

    if complete and c9_pass:
        lines.extend(["", "## C10 — qualification gelée", ""])
        lines.extend([
            "| règle | trades | EV nette/trade ($) | EV 2022 | EV 2023 | qualifiée |",
            "|---|---:|---:|---:|---:|---|",
        ])
        qualified_rules = []
        for rule_name in RULES:
            trades = [
                trade for k in ids
                for trade in chunks[str(k)]["rules"][rule_name]["trade_records"]
            ]
            pnl = [float(t["pnl_net_usd"]) for t in trades]
            by_year = {
                year: [float(t["pnl_net_usd"]) for t in trades
                       if int(t["year"]) == year]
                for year in (2022, 2023)
            }
            ev = sum(pnl) / len(pnl) if pnl else 0.0
            ev22 = sum(by_year[2022]) / len(by_year[2022]) if by_year[2022] else 0.0
            ev23 = sum(by_year[2023]) / len(by_year[2023]) if by_year[2023] else 0.0
            verdict = check_selectivity_qualification({
                "ev_net": ev, "trades": len(pnl),
                "ev_2022": ev22, "ev_2023": ev23,
            })
            if verdict["PASS"]:
                qualified_rules.append(rule_name)
            lines.append(
                f"| {rule_name} | {len(pnl)} | {_fmt(ev)} | {_fmt(ev22)} | "
                f"{_fmt(ev23)} | {'PASS' if verdict['PASS'] else 'FAIL'} |")
        lines.extend([
            "",
            "Une règle ne peut être activée que si EV nette > 0,004, "
            "au moins 100 clôtures, et EV positive sur VAL 2022 et 2023. "
            "Sinon le mécanisme de sélection/KL reste dormant.",
            "",
            ("Règles qualifiées C10 : **" + ", ".join(qualified_rules) + "**."
             if qualified_rules else
             "Décision C10 : **aucune règle qualifiée**, KL dormant."),
        ])
    elif complete:
        lines.extend([
             "",
             "## C10 — NOT CERTIFIED",
             "",
             "C10 est suspendu : C9 chronologie n'est pas certifié. "
             "Les résultats financiers de ce sweep sont conservés à titre "
             "descriptif, sans pouvoir autoriser une règle.",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(data.get("chunks"), dict):
        raise ValueError("aggregate JSON must contain a chunks object")
    report = build_report(data)
    _atomic_write(args.output, report)
    print(f"REPORT {len(data['chunks'])}/5 -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
